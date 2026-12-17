#!/usr/bin/env python3
"""Train an Islay b8c64-v2 network from one or more raw replay .bin files."""

import argparse
import copy
import json
import math
import queue
import random
import threading
import time
from pathlib import Path

import numpy as np
import torch

from export import load_checkpoint, state_sha256
from model import ARCHITECTURE, ARCHITECTURE_V3, MODEL_SPECS, POLICY, build_model, model_spec, policy_value_terms
from replay import DTYPE, RECORD_BYTES, decode, validation_game


def open_replays(paths, preload_max_mib=2048):
    total_bytes = 0
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"replay file not found: {path}")
        size = path.stat().st_size
        if size == 0 or size % RECORD_BYTES:
            raise ValueError(f"replay file must be non-empty and divisible by {RECORD_BYTES} bytes: {path}")
        total_bytes += size

    preload = preload_max_mib > 0 and total_bytes <= preload_max_mib * 1024 * 1024
    sources = []
    ends = []
    total = 0
    for path in paths:
        records = np.fromfile(path, dtype=DTYPE) if preload else np.memmap(path, dtype=DTYPE, mode="r")
        if np.any(records["value_format"] > 2):
            raise ValueError(f"dataset contains unknown replay value format: {path}")
        sources.append(records)
        total += len(records)
        ends.append(total)
    return sources, np.asarray(ends, dtype=np.int64), preload


def gather_indices(sources, ends, indices):
    if len(sources) == 1:
        return sources[0][indices]
    owners = np.searchsorted(ends, indices, side="right")
    result = np.empty(len(indices), dtype=DTYPE)
    for owner in np.unique(owners):
        mask = owners == owner
        base = int(ends[owner - 1]) if owner else 0
        result[mask] = sources[int(owner)][indices[mask] - base]
    return result


def split_games(sources, ends, seed=20260909):
    train_parts = []
    val_parts = []
    game_keys = []
    for src_idx, records in enumerate(sources):
        base = int(ends[src_idx - 1]) if src_idx else 0
        gids = records["game_id"]
        # Split contiguous game blocks cleanly when records are ordered by game_id, falling back to unique scan.
        changes = np.flatnonzero(gids[1:] != gids[:-1]) + 1
        starts = np.concatenate(([0], changes))
        stops = np.concatenate((changes, [len(gids)]))
        block_gids = gids[starts]
        if len(np.unique(block_gids)) == len(block_gids):
            for s, e, gid in zip(starts, stops, block_gids):
                is_val = validation_game(int(gid) ^ (src_idx * 0x9E3779B97F4A7C15), seed)
                idx = np.arange(base + int(s), base + int(e), dtype=np.int64)
                (val_parts if is_val else train_parts).append(idx)
                game_keys.append((is_val, len(idx)))
        else:
            for gid in np.unique(gids):
                local = np.flatnonzero(gids == gid)
                is_val = validation_game(int(gid) ^ (src_idx * 0x9E3779B97F4A7C15), seed)
                idx = base + local.astype(np.int64)
                (val_parts if is_val else train_parts).append(idx)
                game_keys.append((is_val, len(idx)))

    if not train_parts or not val_parts:
        if len(game_keys) < 2:
            raise ValueError("dataset has too few games for train/validation split; generate more games")
        all_parts = train_parts + val_parts
        train_parts = all_parts[:-1]
        val_parts = [all_parts[-1]]

    return np.concatenate(train_parts), np.concatenate(val_parts)


def detect_init_arch(init_path):
    init_path = Path(init_path)
    if not init_path.is_file():
        raise FileNotFoundError(f"init model/checkpoint not found: {init_path}")
    if init_path.suffix.lower() != ".onnx":
        checkpoint = torch.load(init_path, map_location="cpu", weights_only=True)
        arch = checkpoint.get("architecture")
        if arch not in MODEL_SPECS:
            raise ValueError(f"unsupported checkpoint architecture: {arch}")
        return arch
    import onnx
    graph = onnx.load(str(init_path))
    meta = {p.key: p.value for p in graph.metadata_props}
    arch = meta.get("islay.arch", ARCHITECTURE)
    if arch not in MODEL_SPECS:
        raise ValueError(f"unsupported ONNX architecture: {arch}")
    return arch


def load_init_weights(model, init_path, arch):
    init_path = Path(init_path)
    if not init_path.is_file():
        raise FileNotFoundError(f"init model/checkpoint not found: {init_path}")

    if init_path.suffix.lower() != ".onnx":
        loaded, steps, ckpt_arch = load_checkpoint(init_path)
        if ckpt_arch != arch:
            raise ValueError(f"checkpoint architecture {ckpt_arch} does not match {arch}")
        model.load_state_dict(loaded.state_dict(), strict=True)
        return steps

    import onnx
    from onnx import numpy_helper

    graph = onnx.load(str(init_path))
    meta = {p.key: p.value for p in graph.metadata_props}
    if meta.get("islay.arch") not in (None, arch):
        raise ValueError(f"ONNX architecture {meta.get('islay.arch')} does not match {arch}")
    inits = {t.name: torch.from_numpy(numpy_helper.to_array(t).copy()) for t in graph.graph.initializer}
    state = model.state_dict()
    for name, tensor in list(state.items()):
        if name in inits and tuple(inits[name].shape) == tuple(tensor.shape):
            state[name] = inits[name].to(dtype=tensor.dtype)
        elif name.endswith(".1.bias"):
            folded_bias = name[: -len(".1.bias")] + ".0.weight_bias"
            if folded_bias in inits and tuple(inits[folded_bias].shape) == tuple(tensor.shape):
                prefix = name[: -len(".bias")]
                state[name] = inits[folded_bias].to(dtype=tensor.dtype)
                state[prefix + ".weight"] = torch.ones_like(tensor)
                state[prefix + ".running_mean"] = torch.zeros_like(tensor)
                state[prefix + ".running_var"] = torch.full_like(tensor, 1.0 - 1e-5)
    model.load_state_dict(state, strict=True)
    steps_str = meta.get("islay.training_steps", "0")
    return int(steps_str) if steps_str.isdigit() else 0


def export_onnx(model, arch, training_steps, output_path, overwrite=False):
    try:
        import onnx
    except ImportError as error:
        raise RuntimeError("ONNX export requires the 'onnx' package") from error

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.suffix.lower() != ".onnx":
        raise ValueError("--output-network must end in .onnx")
    if output_path.exists() and not overwrite:
        raise ValueError("network output already exists: " + str(output_path))

    spec = model_spec(arch)
    model_cpu = copy.deepcopy(model).cpu().float().eval()
    torch.onnx.export(
        model_cpu,
        torch.zeros(2, spec["planes"], 8, 8),
        str(output_path),
        input_names=["board"],
        output_names=["policy_logits", "wdl", "margin"],
        opset_version=18,
        dynamo=True,
        dynamic_shapes=({0: torch.export.Dim("batch", min=1, max=128)},),
        external_data=False,
    )

    graph = onnx.load(str(output_path))
    metadata = {
        "islay.arch": arch,
        "islay.encoding": spec["encoding"],
        "islay.policy": POLICY,
        "islay.value": "relative-wdl-margin-v2",
        "islay.checkpoint_sha256": state_sha256(model_cpu),
        "islay.training_steps": str(training_steps),
    }
    onnx.helper.set_model_props(graph, metadata)
    onnx.checker.check_model(graph, full_check=True)
    onnx.save_model(graph, str(output_path), save_as_external_data=False)
    return metadata


def save_checkpoint(model, arch, training_steps, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cpu_state = {k: v.detach().cpu().float() for k, v in model.state_dict().items()}
    param_count = sum(p.numel() for p in model.parameters())
    torch.save(
        {
            "schema": 1,
            "architecture": arch,
            "parameters": param_count,
            "training_steps": int(training_steps),
            "state_dict": cpu_state,
        },
        path,
    )


def build_optimizer(params, kind, lr, weight_decay, momentum):
    params = [p for p in params if p.requires_grad]
    decay = [p for p in params if p.ndim >= 2]
    no_decay = [p for p in params if p.ndim < 2]
    groups = [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]
    if kind == "adamw":
        if params and params[0].device.type == "mps":
            return torch.optim.AdamW(groups, lr=lr, fused=True)
        return torch.optim.AdamW(groups, lr=lr, foreach=True)
    return torch.optim.SGD(groups, lr=lr, momentum=momentum, foreach=True)


@torch.no_grad()
def clip_grad_norm_mps(params, limit):
    grads = [p.grad for p in params if p.grad is not None]
    if not grads:
        return
    # One norm replaces the per-parameter norm dispatches on MPS.
    norm = torch.linalg.vector_norm(torch.cat([grad.reshape(-1) for grad in grads]))
    torch._foreach_mul_(grads, (limit / (norm + 1e-6)).clamp_max(1.0))


def build_scheduler(optimizer, kind, target_steps, warmup_steps, min_lr_ratio=0.05):
    if kind == "multistep":
        return torch.optim.lr_scheduler.MultiStepLR(
            optimizer, milestones=[max(1, target_steps // 3), max(2, 2 * target_steps // 3)], gamma=0.1
        )

    def lr_lambda(step):
        if warmup_steps > 0 and step < warmup_steps:
            return 0.1 + 0.9 * (step + 1) / warmup_steps
        denom = max(1, target_steps - warmup_steps)
        progress = min(1.0, max(0.0, (step - warmup_steps) / denom))
        return min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def make_ema_state(ema_model, model):
    return (
        list(ema_model.parameters()),
        list(model.parameters()),
        [b for b in ema_model.buffers() if b.is_floating_point()],
        [b for b in model.buffers() if b.is_floating_point()],
    )


def update_ema(ema_state, ema_decay, step, ema_every=1):
    ema_params, mod_params, ema_bufs, mod_bufs = ema_state
    decay = ema_decay ** ema_every if ema_every > 1 else ema_decay
    effective_decay = min(decay, (1.0 + step) / (10.0 + step))
    one_minus = 1.0 - effective_decay
    with torch.no_grad():
        torch._foreach_lerp_(ema_params, mod_params, one_minus)
        if ema_bufs:
            torch._foreach_copy_(ema_bufs, mod_bufs)


@torch.inference_mode()
def evaluate_split(model, sources, ends, indices, batch_size, device, wdl_w, margin_w, soft_policy,
                   input_planes=2, use_bf16=False):
    was_training = model.training
    model.eval()
    total_n = 0
    total_pol = torch.zeros((), device=device, dtype=torch.float32)
    sum_pol = torch.zeros((), device=device, dtype=torch.float32)
    sum_kl = torch.zeros((), device=device, dtype=torch.float32)
    sum_wdl = torch.zeros((), device=device, dtype=torch.float32)
    sum_mar = torch.zeros((), device=device, dtype=torch.float32)
    sum_top1 = torch.zeros((), device=device, dtype=torch.float32)

    eval_bs = max(batch_size, 512)
    for start in range(0, len(indices), eval_bs):
        chunk = indices[start : start + eval_bs]
        batch = decode(gather_indices(sources, ends, chunk), None, soft_policy=soft_policy, input_planes=input_planes)
        board = torch.from_numpy(batch["board"]).to(device)
        policy = torch.from_numpy(batch["policy"]).to(device)
        wdl = torch.from_numpy(batch["wdl"]).to(device)
        margin = torch.from_numpy(batch["margin"]).to(device)
        legal = torch.from_numpy(batch["legal"]).to(device)
        pmask = torch.from_numpy(batch["policy_mask"]).to(device)

        with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
            pred_p, pred_w, pred_m = model(board)
        pred_p = pred_p.float()
        pred_w = pred_w.float()
        pred_m = pred_m.float()
        pl, wl, ml, _ = policy_value_terms(pred_p, pred_w, pred_m, policy, wdl, margin, legal, include_entropy=False)
        target_entropy = -(policy * torch.where(policy > 0, policy.clamp_min(1e-12).log(), torch.zeros_like(policy))).sum(dim=1)
        total_n += len(chunk)
        total_pol += pmask.sum()
        sum_pol += (pl * pmask).sum()
        sum_kl += ((pl - target_entropy) * pmask).sum()
        sum_wdl += wl.sum()
        sum_mar += ml.sum()
        masked_logits = pred_p.masked_fill(~legal, -torch.inf)
        sum_top1 += ((masked_logits.argmax(dim=1) == policy.argmax(dim=1)) & (pmask > 0)).sum()

    if was_training:
        model.train()
    pol_denom = max(1.0, float(total_pol.item()))
    pol_avg = float(sum_pol.item()) / pol_denom
    wdl_avg = float(sum_wdl.item()) / total_n
    mar_avg = float(sum_mar.item()) / total_n
    return {
        "loss": pol_avg + wdl_w * wdl_avg + margin_w * mar_avg,
        "policy": pol_avg,
        "kl": float(sum_kl.item()) / pol_denom,
        "wdl": wdl_avg,
        "margin": mar_avg,
        "top1": float(sum_top1.item()) / pol_denom,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", "--replay", dest="data", type=Path, nargs="+", required=True,
                        help="one or more raw replay .bin files")
    parser.add_argument("--epochs", type=int, required=True, help="full passes over training samples")
    parser.add_argument("--batch", "--batch-size", dest="batch", type=int, default=256,
                        help="mini-batch size (default: 256)")
    parser.add_argument("--optimizer", choices=("adamw", "sgd"), default="adamw",
                        help="optimizer (default: adamw)")
    parser.add_argument("--scheduler", choices=("cosine", "multistep"), default="cosine",
                        help="LR schedule (default: cosine)")
    parser.add_argument("--lr", type=float, default=None,
                        help="initial learning rate (default: 0.002 for adamw, 0.01 for sgd)")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="L2 decay on matrix weights (default: 1e-4)")
    parser.add_argument("--momentum", type=float, default=0.9, help="SGD momentum (default: 0.9)")
    parser.add_argument("--warmup-frac", type=float, default=0.05, help="fraction of steps for linear warmup")
    parser.add_argument("--wdl-weight", type=float, default=1.0, help="WDL loss weight (default: 1.0)")
    parser.add_argument("--margin-weight", type=float, default=0.25, help="margin loss weight (default: 0.25)")
    parser.add_argument("--ema-decay", type=float, default=0.999, help="EMA decay (0 disables EMA, default: 0.999)")
    parser.add_argument("--ema-every", type=int, default=1, help="update EMA weights every N steps (default: 1)")
    parser.add_argument("--grad-clip", type=float, default=5.0, help="gradient norm clip (0 disables, default: 5.0)")
    parser.add_argument("--bf16", action="store_true", help="bfloat16 autocast on CUDA (uses safe FP32 on MPS/CPU)")
    parser.add_argument("--preload-max-mib", type=int, default=2048,
                        help="preload replay files into RAM up to this total MiB (0 forces memmap, default: 2048)")
    parser.add_argument("--arch", choices=tuple(MODEL_SPECS), default=None,
                        help=f"network architecture (default: {ARCHITECTURE_V3}, or matches --init)")
    parser.add_argument("--init", type=Path, default=None, help="optional .pt checkpoint or .onnx model to warm-start")
    parser.add_argument("--save-checkpoint", type=Path, default=None, help="optional output .pt checkpoint path")
    parser.add_argument("--hard-policy", action="store_true", help="legacy one-hot policy target when temperature==0")
    parser.add_argument("--no-best-val", action="store_true", help="export final model instead of best validation EMA")
    parser.add_argument("--overwrite", action="store_true", help="overwrite existing output network/checkpoint")
    parser.add_argument("--log-every", type=int, default=None, help="steps between train progress logs")
    parser.add_argument("--seed", type=int, default=20260910, help="training RNG seed (default: 20260910)")
    parser.add_argument("--device", choices=("auto", "cuda", "mps", "cpu"), default="auto", help="compute device")
    parser.add_argument("--output-network", "--output-name", dest="output_network", type=Path,
                        default=Path("model.onnx"), help="output ONNX network")
    args = parser.parse_args()

    if args.epochs < 1 or args.epochs > 1000000:
        parser.error("--epochs must be in 1..1000000")
    if args.batch < 1 or args.batch > 65536:
        parser.error("--batch must be in 1..65536")
    lr = args.lr if args.lr is not None else (0.002 if args.optimizer == "adamw" else 0.01)
    if not math.isfinite(lr) or lr <= 0 or lr > 1:
        parser.error("--lr must be finite and in (0,1]")
    if not 0.0 <= args.ema_decay < 1.0:
        parser.error("--ema-decay must be in [0, 1)")
    if args.ema_every < 1:
        parser.error("--ema-every must be >= 1")
    if not math.isfinite(args.grad_clip) or args.grad_clip < 0:
        parser.error("--grad-clip must be finite and >= 0")
    if args.output_network.exists() and not args.overwrite:
        parser.error("--output-network already exists (pass --overwrite to replace): " + str(args.output_network))
    if args.save_checkpoint and args.save_checkpoint.exists() and not args.overwrite:
        parser.error("--save-checkpoint already exists (pass --overwrite to replace): " + str(args.save_checkpoint))

    if args.device == "auto":
        if torch.cuda.is_available():
            device_name = "cuda"
        elif torch.backends.mps.is_available():
            device_name = "mps"
        else:
            device_name = "cpu"
    else:
        device_name = args.device
    device = torch.device(device_name)

    sources, ends, preloaded = open_replays(args.data, preload_max_mib=args.preload_max_mib)
    train_indices, validation_indices = split_games(sources, ends, seed=20260909)
    batch_size = args.batch
    steps_per_epoch = (len(train_indices) + batch_size - 1) // batch_size
    target_steps = args.epochs * steps_per_epoch
    log_every = args.log_every if args.log_every else max(10, min(100, steps_per_epoch // 4))

    random.seed(args.seed)
    np_rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)

    arch = args.arch or (detect_init_arch(args.init) if args.init else ARCHITECTURE_V3)
    spec = model_spec(arch)
    input_planes = spec["planes"]

    use_bf16 = bool(args.bf16 and device_name == "cuda")
    model = build_model(arch)
    init_steps = load_init_weights(model, args.init, arch) if args.init else 0
    model = model.to(device).train()

    use_ema = args.ema_decay > 0.0
    ema_model = copy.deepcopy(model).to(device) if use_ema else None
    if ema_model is not None:
        for p in ema_model.parameters():
            p.requires_grad_(False)
    ema_state = make_ema_state(ema_model, model) if ema_model is not None else None

    model_params = list(model.parameters())
    optimizer = build_optimizer(model_params, args.optimizer, lr, args.weight_decay, args.momentum)
    warmup_steps = min(500, int(target_steps * args.warmup_frac)) if target_steps >= 20 else 0
    scheduler = build_scheduler(optimizer, args.scheduler, target_steps, warmup_steps)
    soft_policy = not args.hard_policy

    print(json.dumps({
        "arch": arch,
        "planes": input_planes,
        "device": device_name,
        "bf16": use_bf16,
        "preloaded": preloaded,
        "data": [str(p) for p in args.data],
        "samples": int(ends[-1]),
        "train_samples": len(train_indices),
        "validation_samples": len(validation_indices),
        "epochs": args.epochs,
        "optimizer": args.optimizer,
        "fused_optimizer": bool(optimizer.defaults.get("fused")),
        "scheduler": args.scheduler,
        "lr": lr,
        "batch": batch_size,
        "steps": target_steps,
        "init_steps": init_steps,
        "soft_policy": soft_policy,
        "ema_decay": args.ema_decay,
    }), flush=True)

    pin_mem = device_name == "cuda"
    batch_queue = queue.Queue(maxsize=4)
    stop_event = threading.Event()
    loader_error = []

    def loader_worker():
        try:
            step_idx = 0
            n_train = len(train_indices)
            while step_idx < target_steps and not stop_event.is_set():
                perm = train_indices[np_rng.permutation(n_train)]
                for start in range(0, n_train, batch_size):
                    if stop_event.is_set() or step_idx >= target_steps:
                        break
                    chunk = perm[start : start + batch_size]
                    if len(chunk) < batch_size:
                        chunk = np.concatenate((chunk, perm[: batch_size - len(chunk)]))
                    symmetries = np_rng.integers(0, 8, size=batch_size)
                    dec = decode(gather_indices(sources, ends, chunk), symmetries,
                                 soft_policy=soft_policy, input_planes=input_planes)
                    tensors = (
                        torch.from_numpy(dec["board"]),
                        torch.from_numpy(dec["policy"]),
                        torch.from_numpy(dec["wdl"]),
                        torch.from_numpy(dec["margin"]),
                        torch.from_numpy(dec["legal"]),
                        torch.from_numpy(dec["policy_mask"]),
                    )
                    if pin_mem:
                        tensors = tuple(t.pin_memory() for t in tensors)
                    while not stop_event.is_set():
                        try:
                            batch_queue.put(tensors, timeout=0.1)
                            break
                        except queue.Full:
                            continue
                    step_idx += 1
        except BaseException as exc:
            loader_error.append(exc)
        finally:
            batch_queue.put(None)

    loader_thread = threading.Thread(target=loader_worker, daemon=True)
    loader_thread.start()

    best_val_loss = float("inf")
    best_state = None
    best_step = 0
    last_val = None

    val_time = 0.0
    started = time.perf_counter()
    steady_started = None
    clip_grad_norm = clip_grad_norm_mps if device_name == "mps" else torch.nn.utils.clip_grad_norm_

    try:
        for step in range(1, target_steps + 1):
            item = batch_queue.get()
            if item is None:
                if loader_error:
                    raise loader_error[0]
                raise RuntimeError("data loader stopped unexpectedly")

            board_cpu, policy_cpu, wdl_cpu, margin_cpu, legal_cpu, pmask_cpu = item
            board = board_cpu.to(device, non_blocking=pin_mem)
            policy = policy_cpu.to(device, non_blocking=pin_mem)
            wdl = wdl_cpu.to(device, non_blocking=pin_mem)
            margin = margin_cpu.to(device, non_blocking=pin_mem)
            legal = legal_cpu.to(device, non_blocking=pin_mem)
            pmask = pmask_cpu.to(device, non_blocking=pin_mem)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_name, dtype=torch.bfloat16, enabled=use_bf16):
                pred_policy, pred_wdl, pred_margin = model(board)
            policy_loss, wdl_loss, margin_loss, _ = policy_value_terms(
                pred_policy.float(), pred_wdl.float(), pred_margin.float(),
                policy, wdl, margin, legal, include_entropy=False)
            p_mean = (policy_loss * pmask).sum() / pmask.sum().clamp_min(1.0)
            w_mean = wdl_loss.mean()
            m_mean = margin_loss.mean()
            loss = p_mean + args.wdl_weight * w_mean + args.margin_weight * m_mean

            loss.backward()
            if args.grad_clip > 0:
                clip_grad_norm(model_params, args.grad_clip)
            optimizer.step()

            scheduler.step()
            if ema_state is not None and (step % args.ema_every == 0 or step == target_steps):
                update_ema(ema_state, args.ema_decay, step, ema_every=args.ema_every)

            if step == 1:
                if device_name == "mps":
                    torch.mps.synchronize()
                steady_started = time.perf_counter()

            if step == 1 or step % log_every == 0 or step == target_steps:
                if device_name == "mps" and step > 1:
                    torch.mps.synchronize()
                loss_val = float(loss.detach())
                if not math.isfinite(loss_val):
                    raise RuntimeError("non-finite training loss")
                if step > 1 and steady_started is not None:
                    elapsed = max(1e-6, time.perf_counter() - steady_started - val_time)
                    speed = (step - 1) / elapsed
                else:
                    elapsed = max(1e-6, time.perf_counter() - started - val_time)
                    speed = step / elapsed
                pos_s = speed * batch_size
                current_epoch = (step - 1) // steps_per_epoch + 1
                pct = 100.0 * step / target_steps
                print(
                    f"[Epoch {current_epoch}/{args.epochs} | Step {step}/{target_steps} ({pct:.1f}%)] "
                    f"Loss: {loss_val:.4f} (Pol: {float(p_mean.detach()):.4f}, "
                    f"WDL: {float(w_mean.detach()):.4f}, Margin: {float(m_mean.detach()):.4f}) | "
                    f"LR: {optimizer.param_groups[0]['lr']:.6f} | Speed: {speed:.1f} steps/s ({pos_s:,.0f} pos/s)",
                    flush=True,
                )

            if step % steps_per_epoch == 0 or step == target_steps:
                t_val0 = time.perf_counter()
                eval_model = ema_model if ema_model is not None else model
                last_val = evaluate_split(eval_model, sources, ends, validation_indices, batch_size, device,
                                          args.wdl_weight, args.margin_weight, soft_policy,
                                          input_planes=input_planes, use_bf16=use_bf16)
                val_time += time.perf_counter() - t_val0
                current_epoch = (step - 1) // steps_per_epoch + 1
                print(
                    f"[Val Epoch {current_epoch}/{args.epochs} | Step {step}] "
                    f"Loss: {last_val['loss']:.4f} (Pol: {last_val['policy']:.4f}, KL: {last_val['kl']:.4f}, "
                    f"WDL: {last_val['wdl']:.4f}, Margin: {last_val['margin']:.4f}) | "
                    f"Top1: {last_val['top1'] * 100.0:.2f}%",
                    flush=True,
                )
                if last_val["loss"] < best_val_loss:
                    best_val_loss = last_val["loss"]
                    best_step = step
                    best_state = {k: v.detach().cpu().float().clone() for k, v in eval_model.state_dict().items()}
    finally:
        stop_event.set()
        loader_thread.join(timeout=2.0)

    export_model = (ema_model if ema_model is not None else model).cpu().float()
    selected_step = init_steps + target_steps
    if not args.no_best_val and best_state is not None:
        export_model.load_state_dict(best_state, strict=True)
        selected_step = init_steps + best_step

    if args.save_checkpoint:
        save_checkpoint(export_model, arch, selected_step, args.save_checkpoint)

    metadata = export_onnx(export_model, arch, selected_step, args.output_network, overwrite=args.overwrite)
    print(json.dumps({
        "network": str(args.output_network.resolve()),
        "checkpoint": str(args.save_checkpoint.resolve()) if args.save_checkpoint else None,
        "training_steps": selected_step,
        "best_val_loss": best_val_loss,
        "best_step": best_step,
        "final_val": last_val,
        "metadata": metadata,
    }), flush=True)


if __name__ == "__main__":
    main()
