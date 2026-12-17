"""FP16 and INT8 versions of an FP32 ONNX model.

TensorRT 11 has no --fp16 / --int8 / --calib any more: an Engine runs in the precision written in the
ONNX. So each target precision is its own file (ADR-0001):

  FP16  weights and operations in FP16, input and output stay FP32
  INT8  QuantizeLinear / DequantizeLinear with scales measured on training images

Where the Q/DQ pairs go follows TensorRT's rules: symmetric, weights per channel, no quantized bias, and
at each residual Add only the shortcut is quantized, so that Conv + Add + ReLU still fuse into one kernel.
The last layer (5,120 of the 557 million MACs) stays in floating point: it costs nothing and protects Top-1.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper
from onnxconverter_common import float16
from onnxruntime.quantization import CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType, quantize_static

METHODS = {"minmax": CalibrationMethod.MinMax, "entropy": CalibrationMethod.Entropy, "percentile": CalibrationMethod.Percentile}


def precision_of(model: onnx.ModelProto) -> str:
    """The precision an ONNX model is written in: what TensorRT 11 will build."""
    if any(n.op_type == "QuantizeLinear" for n in model.graph.node):
        return "INT8"
    types = {t.data_type for t in model.graph.initializer if t.dims}
    return "FP16" if TensorProto.FLOAT16 in types else "FP32"


def to_fp16(source: Path, target: Path) -> None:
    model = float16.convert_float_to_float16(onnx.load(str(source)), keep_io_types=True)
    onnx.checker.check_model(model)
    onnx.save(model, str(target))


class _Images(CalibrationDataReader):
    def __init__(self, name: str, images: np.ndarray, batch: int = 50):
        self.batches = iter([{name: images[i:i + batch]} for i in range(0, len(images), batch)])

    def get_next(self):
        return next(self.batches, None)


def to_int8(source: Path, target: Path, calibration: np.ndarray, method: str) -> None:
    name = onnx.load(str(source), load_external_data=False).graph.input[0].name
    quantize_static(str(source), str(target), _Images(name, calibration), quant_format=QuantFormat.QDQ,
                    op_types_to_quantize=["Conv", "Add", "GlobalAveragePool"], per_channel=True,
                    activation_type=QuantType.QInt8, weight_type=QuantType.QInt8, calibrate_method=METHODS[method],
                    extra_options={"ActivationSymmetric": True, "WeightSymmetric": True, "QuantizeBias": False,
                                   "OpTypesToExcludeOutputQuantization": ["Conv", "Add", "GlobalAveragePool"]})
    model = onnx.load(str(target))
    free_main_branch(model)
    onnx.checker.check_model(model)
    onnx.save(model, str(target))


def free_main_branch(model: onnx.ModelProto) -> int:
    """Drop the Q/DQ pair between the last 3x3 convolution of a block and its Add; returns how many."""
    graph = model.graph
    made_by = {o: n for n in graph.node for o in n.output}
    changed = 0
    for add in (n for n in graph.node if n.op_type == "Add"):
        for i, tensor in enumerate(add.input):
            dq = made_by.get(tensor)
            q = made_by.get(dq.input[0]) if dq is not None and dq.op_type == "DequantizeLinear" else None
            conv = made_by.get(q.input[0]) if q is not None and q.op_type == "QuantizeLinear" else None
            if conv is not None and conv.op_type == "Conv" and [3, 3] in [list(helper.get_attribute_value(a)) for a in conv.attribute
                                                                         if a.name == "kernel_shape"]:
                add.input[i] = q.input[0]
                changed += 1
    used = {t for n in graph.node for t in n.input} | {o.name for o in graph.output}
    while dead := [n for n in graph.node if not any(o in used for o in n.output)]:
        for n in dead:
            graph.node.remove(n)
        used = {t for n in graph.node for t in n.input} | {o.name for o in graph.output}
    for t in [t for t in graph.initializer if t.name not in used]:
        graph.initializer.remove(t)
    return changed


def onnx_predictions(path: Path, images: np.ndarray, batch: int = 200, threads: int = 4) -> np.ndarray:
    """Predicted classes with ONNX Runtime on the CPU. Graph optimizations are off: the Q/DQ arithmetic is
    computed as written, without the 8-bit CPU kernels (they saturate on CPUs without VNNI)."""
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    options.intra_op_num_threads = threads
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    name = session.get_inputs()[0].name
    return np.concatenate([session.run(None, {name: images[i:i + batch]})[0].argmax(1) for i in range(0, len(images), batch)])
