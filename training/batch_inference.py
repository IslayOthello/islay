"""One model owner for fixed-shape batches using ORT or Torch."""
import time

import numpy as np
import onnx
import onnxruntime as ort
import torch

from export import load_checkpoint, state_sha256
from model import POLICY, build_model, encode, model_spec
from replay import encode_planes, sha256
from train import load_init_weights


def ort_session(model, coreml_batch=None):
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    options.add_session_config_entry("session.inter_op.allow_spinning", "0")
    providers = ["CPUExecutionProvider"]
    if coreml_batch is not None:
        if "CoreMLExecutionProvider" not in ort.get_available_providers():
            raise ValueError("ort-coreml requires ONNX Runtime with the CoreML provider")
        options.add_free_dimension_override_by_name("batch", coreml_batch)
        providers.insert(0, ("CoreMLExecutionProvider",
                             {"MLComputeUnits": "ALL", "RequireStaticInputShapes": "1"}))
    session = ort.InferenceSession(str(model), options, providers=providers)
    if coreml_batch is not None and ("CoreMLExecutionProvider" not in session.get_providers()
                                    or session.get_inputs()[0].shape[0] != coreml_batch):
        raise ValueError("ort-coreml requires an active CoreML provider and the Islay ONNX batch dimension")
    return session


class Backend:
    def __init__(self, checkpoint, model, kind, batch, fp16=False):
        if kind not in ("ort-cpu", "ort-coreml", "torch-cpu", "torch-mps") or not 1 <= batch <= 128:
            raise ValueError("invalid inference backend/batch")
        if fp16 and kind != "torch-mps":
            raise ValueError("fp16 inference is only supported with torch-mps")
        if model.stat().st_size > 64 * 1048576 or (checkpoint and checkpoint.stat().st_size > 32 * 1048576):
            raise ValueError("oversized inference assets")
        started = time.perf_counter_ns()
        self.kind, self.batch, self.fp16 = kind, batch, bool(fp16)
        self.device = "mps" if kind == "torch-mps" else "cpu"
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        if self.device == "mps" and not torch.backends.mps.is_available():
            raise ValueError("MPS explicitly requested but unavailable")
        graph = onnx.load(model, load_external_data=False)
        if any(t.data_location == onnx.TensorProto.EXTERNAL for t in graph.graph.initializer):
            raise ValueError("expected a single-file ONNX model")
        reference = ort_session(model)
        props = reference.get_modelmeta().custom_metadata_map
        identity = props.get("islay.checkpoint_sha256", "")
        if len(identity) != 64 or set(identity) - set("0123456789abcdef"):
            raise ValueError("invalid ONNX checkpoint identity")
        self.arch = props.get("islay.arch")
        spec = model_spec(self.arch)
        self.planes = spec["planes"]
        if checkpoint is None:
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(0)
                network = build_model(self.arch).eval()
            steps = load_init_weights(network, model, self.arch)
        else:
            network, steps, arch = load_checkpoint(checkpoint)
            if arch != self.arch or (identity != sha256(checkpoint) and identity != state_sha256(network)):
                raise ValueError("ONNX/checkpoint identity or architecture mismatch")
        expected = {"islay.encoding": spec["encoding"], "islay.policy": POLICY,
                    "islay.value": "relative-wdl-margin-v2", "islay.training_steps": str(steps)}
        if any(props.get(k) != v for k, v in expected.items()):
            raise ValueError("ONNX/checkpoint identity or architecture mismatch")
        if ([i.name for i in reference.get_inputs()] != ["board"]
                or reference.get_inputs()[0].shape[1:] != [self.planes, 8, 8]
                or reference.get_inputs()[0].type != "tensor(float)"
                or [i.name for i in reference.get_outputs()] != ["policy_logits", "wdl", "margin"]):
            raise ValueError("invalid ONNX inference interface")
        self.network = network.to(self.device).eval() if kind.startswith("torch-") else None
        if self.network is not None and self.fp16:
            self.network = self.network.half()
        self.session = reference if kind == "ort-cpu" else None
        if kind == "ort-coreml":
            self.session = ort_session(model, batch)
        # Deterministic, model-independent boards including forced pass/terminal and all cells.
        boards = [(2, 1), (1, 2), (0, 0), ((1 << 64) - 1, 0)]
        rng = np.random.default_rng(20260912)
        for _ in range(128):
            cells = rng.integers(0, 3, size=64)
            boards.append((sum(1 << i for i in range(64) if cells[i] == 1),
                           sum(1 << i for i in range(64) if cells[i] == 2)))
        error = 0.0
        for start in range(0, len(boards), batch):
            chosen = boards[start:start + batch]
            chosen += [(0, 0)] * (batch - len(chosen))
            planes = self.model_input(encode(chosen).numpy())
            expected_p, expected_wdl, expected_margin = reference.run(None, {"board": planes})
            expected_output = np.concatenate((expected_p, expected_wdl, expected_margin), axis=1)
            if self.session is not None:
                with torch.inference_mode():
                    p, wdl, margin = network(torch.from_numpy(planes))
                    checkpoint_output = np.concatenate((p.numpy(), wdl.numpy(), margin.numpy()), axis=1)
                np.testing.assert_allclose(checkpoint_output, expected_output, rtol=1e-4, atol=2e-5)
            actual = checkpoint_output if kind == "ort-cpu" else self.infer(planes)
            rtol, atol = (2e-2, 5e-3) if self.fp16 or kind == "ort-coreml" else (1e-4, 2e-5)
            np.testing.assert_allclose(actual, expected_output, rtol=rtol, atol=atol)
            error = max(error, float(np.abs(actual - expected_output).max()))
        self.identity = {"backend": kind, "batch": batch, "torch": str(torch.__version__),
                         "ort": ort.__version__, "numpy": np.__version__, "fp32": not self.fp16 and kind != "ort-coreml",
                         "fp16": self.fp16,
                         "checkpoint_sha256": identity, "training_steps": steps}
        self.startup = {"load_parity_us": (time.perf_counter_ns() - started) / 1000, "max_parity_error": error}

    def model_input(self, boards):
        return encode_planes(boards.astype(np.uint8), self.planes) if self.planes == 6 else boards

    def forward(self, boards):
        if boards.shape != (self.batch, 2, 8, 8) or boards.dtype != np.float32:
            raise ValueError("inference batch shape/dtype mismatch")
        return self.infer(self.model_input(boards))

    def infer(self, planes):
        if self.session is not None:
            p, wdl, margin = self.session.run(None, {"board": planes})
        else:
            with torch.inference_mode():
                inp = torch.from_numpy(planes).to(self.device, dtype=torch.float16 if self.fp16 else torch.float32)
                p, wdl, margin = self.network(inp)
                p, wdl, margin = p.float().cpu().numpy(), wdl.float().cpu().numpy(), margin.float().cpu().numpy()
        if p.shape != (self.batch, 65) or wdl.shape != (self.batch, 1) or margin.shape != (self.batch, 1):
            raise ValueError("inference output shape mismatch")
        result = np.concatenate((p, wdl, margin), axis=1)
        if not np.isfinite(result).all() or (np.abs(wdl) > 1).any() or (np.abs(margin) > 1).any():
            raise ValueError("non-finite/out-of-range inference result")
        return result
