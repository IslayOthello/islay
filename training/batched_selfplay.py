"""Shared-model batched self-play with resumable shards or one raw replay file."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import time

from batch_inference import Backend
from batch_workers import MAX_REPLAY_PLIES, SLOT_BYTES, Workers
from generate_openings import legal_moves
from replay import RECORD_BYTES, SCHEMA, VALUE_TARGET, manifest, sha256, shards
from selfplay import sync_directory, verify_shard, write_json

MIB = 1024 * 1024


def worker_memory_mib():
    try:
        physical_bytes = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except (OSError, ValueError):
        return 512
    return max(512, min(4096, physical_bytes // (4 * MIB)))


def verified_cohort(workers, verifier, config, start, path):
    frames = workers.cohort(start)
    with path.open("xb") as file:
        for frame in frames:
            file.write(frame)
        file.flush()
        os.fsync(file.fileno())
    lengths = [len(frame) // RECORD_BYTES for frame in frames]
    checked = verify_shard(verifier, path, config, start, config["workers"])
    if checked["samples"] != sum(lengths):
        raise ValueError("shared frame sample mismatch")
    return lengths


def progress(completed, target, initial, samples, started, *, committed):
    elapsed = max(1e-6, time.perf_counter() - started)
    games_per_second = (completed - initial) / elapsed
    key = "committed_games" if committed else "generated_games"
    print(json.dumps({key: completed, "target_games": target, "percent": round(100 * completed / target, 1),
                      "session_samples": samples, "games_per_second": round(games_per_second, 2),
                      "samples_per_second": round(samples / elapsed, 2), "elapsed_seconds": round(elapsed, 1),
                      "eta_seconds": round((target - completed) / games_per_second, 1)}), flush=True)


def read_openings(text):
    openings = []
    for lineno, line in enumerate(text.splitlines(), 1):
        fields = line.split("#", 1)[0].split()
        if not fields:
            continue
        if len(fields) != 3 or fields[0] != "fen" or fields[2] not in ("black", "white"):
            raise ValueError(f"invalid opening FEN on line {lineno}")
        diagram = fields[1].upper().replace("*", "X")
        if len(diagram) != 64 or set(diagram) - set("XO-"):
            raise ValueError(f"invalid opening diagram on line {lineno}")
        black = sum(1 << i for i, square in enumerate(diagram) if square == "X")
        white = sum(1 << i for i, square in enumerate(diagram) if square == "O")
        if (black | white).bit_count() < 4 or not (legal_moves(black, white) or legal_moves(white, black)):
            raise ValueError(f"unplayable opening FEN on line {lineno}")
        openings.append((black, white, 0) if fields[2] == "black" else (white, black, 1))
    if not openings:
        raise ValueError("openings file contains no playable FEN positions")
    return openings


def run_bin(args, output, backend, config, openings, check_sources, max_mib):
    output.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    samples = 0
    verifier = args.verifier.resolve()
    with tempfile.TemporaryDirectory(prefix=".islay-replay-", dir=output.parent) as temporary:
        staging = Path(temporary)
        pending = staging / "replay.bin"
        cohort = staging / "cohort.bin"
        with pending.open("xb") as file, Workers(
            args.worker.resolve(), backend, config, openings, target_games=args.games
        ) as workers:
            for start in range(0, args.games, args.workers):
                lengths = verified_cohort(workers, verifier, config, start, cohort)
                if file.tell() + cohort.stat().st_size > max_mib * MIB:
                    raise ValueError("replay byte cap reached; increase --max-mib")
                check_sources()
                with cohort.open("rb") as source:
                    shutil.copyfileobj(source, file)
                cohort.unlink()
                samples += sum(lengths)
                progress(start + args.workers, args.games, 0, samples, started, committed=False)
            metrics = dict(workers.metrics)
            file.flush()
            os.fsync(file.fileno())
        # Publish atomically without replacing a path that appeared during generation.
        os.link(pending, output)
        sync_directory(output.parent)
    elapsed = time.perf_counter() - started
    metrics.update(new_games=args.games, total_games=args.games, samples=samples, dataset_bytes=output.stat().st_size,
                   seconds=elapsed, startup=backend.startup, output=str(output),
                   games_per_hour=args.games * 3600 / elapsed)
    return metrics


def run(args):
    config = {k: getattr(args, k) for k in ("workers", "backend", "seed", "simulations", "fast_simulations",
                                           "full_search_prob", "cache_mib",
                                           "epsilon", "alpha", "temperature_plies", "timeout_ms", "fp16")}
    if (sys.byteorder != "little" or not 1 <= args.workers <= 128 or not 0 < args.games <= 1000000000
            or args.games % args.workers or not 1 <= args.simulations <= 1000000
            or not 0 <= args.fast_simulations <= args.simulations or not 0 < args.full_search_prob <= 1.0
            or not 0 <= args.seed < 1 << 64 or not 0 <= args.cache_mib <= 4096
            or not 0 <= args.epsilon <= 1 or not 0.01 <= args.alpha <= 100 or not 0 <= args.opening_prob <= 1
            or not 0 <= args.temperature_plies <= 128 or not 100 <= args.timeout_ms <= 120000
            or (args.max_mib is not None and args.max_mib < 1)
            or (args.worker_mib is not None and args.worker_mib < 1)):
        raise ValueError("invalid batch configuration; games must be whole cohorts")
    raw_output = args.output.suffix.lower() == ".bin"
    max_mib = args.max_mib
    if max_mib is None:
        max_mib = (args.games * MAX_REPLAY_PLIES * RECORD_BYTES + MIB - 1) // MIB if raw_output else 256
    output = args.output.parent.resolve() / args.output.name
    if raw_output and os.path.lexists(output):
        raise FileExistsError(f"replay output already exists: {output}")
    assets = {"model.onnx": args.model}
    if args.checkpoint is not None:
        assets["checkpoint.pt"] = args.checkpoint
    for name, path in assets.items():
        limit = 64 if name == "model.onnx" else 32
        if not path.is_file() or not 0 < path.stat().st_size <= limit * MIB: raise ValueError("invalid model asset size")
    source_hashes = {path: sha256(path) for path in (*assets.values(), args.worker, args.verifier)}
    openings = ()
    if args.openings is not None:
        data = args.openings.read_bytes()
        openings = read_openings(data.decode("utf-8"))
        source_hashes[args.openings] = hashlib.sha256(data).hexdigest()
        config["opening_prob"] = args.opening_prob
        config["openings_sha256"] = source_hashes[args.openings]
    if not raw_output and sum(path.stat().st_size for path in assets.values()) + 65536 > max_mib * MIB:
        raise ValueError("model snapshots exceed storage cap")
    identity = json.loads(subprocess.check_output([str(args.worker.resolve()), "--identity"], text=True, timeout=20))
    protocols = ("islay-shm-v2",) if openings else ("islay-shm-v1", "islay-shm-v2")
    if identity.get("protocol") not in protocols or identity.get("slot_bytes") != SLOT_BYTES:
        raise ValueError("worker protocol mismatch; rebuild islay-selfplay-worker")
    tree_mib = args.tree_mib
    if tree_mib is None:
        expansion_bytes = identity.get("max_expansion_bytes", 0)
        if expansion_bytes <= 0:
            raise ValueError("rebuild islay-selfplay-worker for automatic tree sizing, or set --tree-mib")
        # Reserve for one expansion per simulation, the initial root expansion and the root node.
        tree_mib = ((args.simulations + 2) * expansion_bytes + MIB - 1) // MIB
    if not 1 <= tree_mib <= 4096:
        raise ValueError("expected --tree-mib in [1, 4096]")
    config["tree_mib"] = tree_mib
    worker_mib = args.worker_mib if args.worker_mib is not None else worker_memory_mib()
    worker_bytes = args.workers * ((tree_mib + args.cache_mib) * MIB + SLOT_BYTES)
    if worker_bytes > worker_mib * MIB:
        required_mib = (worker_bytes + MIB - 1) // MIB
        raise ValueError(f"{args.workers} workers at --tree-mib {tree_mib} need --worker-mib {required_mib} "
                         f"or more; current limit is {worker_mib} MiB. Reduce --workers to fit.")
    print(json.dumps({"workers": args.workers, "simulations": args.simulations, "tree_mib": tree_mib,
                      "worker_mib": worker_mib, "max_mib": max_mib}), flush=True)

    def check_sources():
        if any(sha256(path) != expected for path, expected in source_hashes.items()):
            raise ValueError("generation input changed during run")

    if raw_output:
        backend = Backend(args.checkpoint, args.model, args.backend, args.workers, fp16=args.fp16)
        check_sources()
        return run_bin(args, output, backend, config, openings, check_sources, max_mib)

    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    with open(root / ".lock", "a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        # Validate model/ONNX identity and numeric parity before generating any training data.
        backend = Backend(args.checkpoint, args.model, args.backend, args.workers, fp16=args.fp16)
        check_sources()
        directory = Path(__file__).parent
        meta = {"schema": SCHEMA, "record_bytes": RECORD_BYTES, "value_target": VALUE_TARGET,
                "rule": "Othello", "encoding": "relative-2x8x8-a1-v1",
                "architecture": backend.arch, "policy": "visits-tau1-prefix-tau0-lowest-v1",
                "rng": "splitmix64-boxmuller-marsaglia-v1", "split": "mix64-game-seed-mod10-v1", "c_puct": 1.5,
                **config, "engine_sha256": source_hashes[args.worker], "verifier_sha256": source_hashes[args.verifier],
                "model_sha256": source_hashes[args.model], "checkpoint_sha256": source_hashes.get(args.checkpoint),
                "runtime": backend.identity, "platform": platform.platform(), "python": sys.version,
                "batch_policy": "fixed-padded-cohort-v1-cache-reset-per-game",
                "code": {name: sha256(directory / name) for name in ("batched_selfplay.py", "batch_workers.py",
                         "batch_inference.py", "shm_region.py", "model.py", "export.py", "train.py", "selfplay.py",
                         "replay.py")}}
        if openings:
            meta["code"]["generate_openings.py"] = sha256(directory / "generate_openings.py")
        dataset = hashlib.sha256(json.dumps(meta, sort_keys=True).encode()).hexdigest()
        if (root / "manifest.json").exists():
            if manifest(root) != meta: raise ValueError("resume requires identical model, backend, cohort width, config and code")
        else:
            if any(p.name != ".lock" for p in root.iterdir()): raise ValueError("incomplete initialization; use a fresh directory")
            with tempfile.TemporaryDirectory(prefix=".init-", dir=root) as temporary:
                staging = Path(temporary)
                for name, source in assets.items():
                    shutil.copyfile(source, staging / name)
                    if sha256(staging / name) != source_hashes[source]: raise ValueError("model changed during snapshot")
                    with (staging / name).open("rb") as file: os.fsync(file.fileno())
                write_json(staging / "manifest.json", meta)
                for name in (*assets, "manifest.json"):
                    os.rename(staging / name, root / name)
                sync_directory(root)

        def check_assets():
            check_sources()
            if any(sha256(root / name) != source_hashes[source] for name, source in assets.items()):
                raise ValueError("modified replay model snapshot")

        check_assets()
        existing = shards(root, meta)
        completed = sum(info["games"] for _, info in existing)
        for path, info in existing:
            if info["games"] != args.workers or info["start"] % args.workers: raise ValueError("non-cohort replay shard")
            verify_shard(args.verifier.resolve(), path, meta, info["start"], info["games"])
        if completed >= args.games: return {"new_games": 0, "total_games": completed, "startup": backend.startup}
        used = sum(p.stat().st_size for p in root.rglob("*") if p.is_file())
        started = time.perf_counter()
        initial = completed
        samples = 0
        with Workers(args.worker.resolve(), backend, config, openings, target_games=args.games) as workers:
            while completed < args.games:
                reserve = args.workers * MAX_REPLAY_PLIES * RECORD_BYTES + 65536
                if used + reserve > max_mib * MIB: raise ValueError("replay byte cap reached; nothing evicted")
                with tempfile.TemporaryDirectory(prefix=".pending-", dir=root) as temporary:
                    staging = Path(temporary)
                    lengths = verified_cohort(workers, args.verifier.resolve(), meta, completed, staging / "samples.bin")
                    check_assets()
                    info = {"dataset": dataset, "start": completed, "games": args.workers, "samples": sum(lengths),
                            "lengths": lengths, "sha256": sha256(staging / "samples.bin")}
                    write_json(staging / "index.json", info)
                    sync_directory(staging)
                    destination = root / f"shard-{completed:012d}"
                    if destination.exists(): raise ValueError("refusing to overwrite a committed cohort")
                    size = sum(p.stat().st_size for p in staging.iterdir())
                    if size > reserve: raise ValueError("cohort exceeds storage reserve")
                    os.rename(staging, destination)
                    sync_directory(root)
                    used += size
                completed += args.workers
                samples += sum(lengths)
                progress(completed, args.games, initial, samples, started, committed=True)
            metrics = dict(workers.metrics)
        metrics.update(new_games=completed - initial, total_games=completed, dataset_bytes=used,
                       seconds=time.perf_counter() - started, startup=backend.startup)
        metrics["games_per_hour"] = metrics["new_games"] * 3600 / metrics["seconds"]
        return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("worker", "verifier", "model"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="new .bin file or a resumable shard directory")
    parser.add_argument("--checkpoint", type=Path, help="matching training checkpoint (optional for Islay ONNX exports)")
    parser.add_argument("--openings", type=Path, help="FEN book written by generate_openings.py")
    parser.add_argument("--opening-prob", type=float, default=0.75, help="fraction of games that draw a FEN opening")
    parser.add_argument("--backend", choices=("ort-cpu", "ort-coreml", "torch-cpu", "torch-mps"), default="ort-cpu")
    parser.add_argument("--fp16", action="store_true", help="Use FP16 inference on torch-mps for higher throughput")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--games", type=int, default=128, help="total whole-cohort target, including committed games")
    parser.add_argument("--seed", type=int, default=20260909)
    parser.add_argument("--simulations", type=int, default=128)
    parser.add_argument("--fast-simulations", type=int, default=0, help="KataGo playout cap randomization fast sims (0=off)")
    parser.add_argument("--full-search-prob", type=float, default=1.0, help="Probability of full search when fast-simulations > 0")
    parser.add_argument("--tree-mib", type=int, help="MiB per tree (default: sized for --simulations)")
    parser.add_argument("--cache-mib", type=int, default=1)
    parser.add_argument("--epsilon", type=float, default=0.25)
    parser.add_argument("--alpha", type=float, default=0.3)
    parser.add_argument("--temperature-plies", type=int, default=16)
    parser.add_argument("--timeout-ms", type=int, default=30000)
    parser.add_argument("--worker-mib", type=int, help="total tree/cache and shm cap (default: based on installed RAM)")
    parser.add_argument("--max-mib", type=int, help="replay size limit (default: sized for .bin, 256 for shards)")
    args = parser.parse_args()
    print(json.dumps(run(args), indent=2, allow_nan=False))


if __name__ == "__main__": main()
