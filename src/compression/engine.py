"""Build the TensorRT Engine exactly like a release does, and measure its Top-1 on the same GPU type.

Needs the image nvcr.io/nvidia/tensorrt:26.09-py3 (trtexec, polygraphy) and an NVIDIA L4.
"""
from __future__ import annotations

import importlib.util
import subprocess
from pathlib import Path

import numpy as np

_spec = importlib.util.spec_from_file_location("build_engine", Path(__file__).resolve().parents[2] / "infra/release/build_engine.py")
build_engine = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(build_engine)


def build(meta: dict, onnx: Path, plan: Path) -> None:
    result = subprocess.run(build_engine.trtexec_command(meta, onnx, plan), capture_output=True, text=True)
    if result.returncode != 0 or not plan.is_file():
        raise RuntimeError("trtexec failed:\n" + (result.stdout + result.stderr)[-3000:])


def predictions(plan: Path, images: np.ndarray) -> np.ndarray:
    from polygraphy.backend.common import BytesFromPath
    from polygraphy.backend.trt import EngineFromBytes, TrtRunner

    size, out = build_engine.MAX_BATCH, []
    with TrtRunner(EngineFromBytes(BytesFromPath(str(plan)))) as runner:
        for i in range(0, len(images), size):
            result = runner.infer({"input": images[i:i + size]})
            out.append(np.asarray(next(iter(result.values()))).argmax(1))
    return np.concatenate(out)
