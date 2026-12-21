"""A fake hailo_platform, installed before any src import (HailoRT is not available on CI)."""
import enum
import sys
import types
from types import SimpleNamespace as NS

import numpy as np
import pytest


class FormatType(enum.Enum):
    UINT8 = 0
    UINT16 = 1
    FLOAT32 = 2


class HailoSchedulingAlgorithm(enum.Enum):
    ROUND_ROBIN = 0


_TYPES = {np.dtype(np.uint8): FormatType.UINT8, np.dtype(np.uint16): FormatType.UINT16, np.dtype(np.float32): FormatType.FLOAT32}


class FakeHailo:
    def __init__(self):
        self.hefs = {}
        self.created = 0
        self.released = 0
        self.last_inputs = {}

    def add_hef(self, path, inputs, outputs, quant=None, results=None):
        self.hefs[str(path)] = NS(inputs=inputs, outputs=outputs, quant=quant or {}, results=results or {})


_state = FakeHailo()


def _info(name, shape, dtype, nms, quant):
    scale, zp = quant.get(name, (1.0, 0.0))
    return NS(
        name=name, shape=shape,
        quant_info=NS(qp_scale=scale, qp_zp=zp),
        format=NS(type=_TYPES[np.dtype(dtype)], order=NS(name="HAILO_NMS_BY_CLASS" if nms else "NHWC")),
    )


class HEF:
    def __init__(self, path):
        self.spec = _state.hefs[str(path)]

    def get_input_vstream_infos(self):
        return [_info(n, s, d, False, self.spec.quant) for n, s, d in self.spec.inputs]

    def get_output_vstream_infos(self):
        return [_info(n, s, d, nm, self.spec.quant) for n, s, d, nm in self.spec.outputs]


class _Stream:
    def __init__(self, shape, dtype):
        self.shape = shape
        self.format = NS(type=_TYPES[np.dtype(dtype)])

    def set_format_type(self, t):
        self.format.type = t


class _Buffer:
    def __init__(self, value=None):
        self.value = value

    def set_buffer(self, v):
        self.value = v

    def get_buffer(self):
        return self.value


class _Bindings:
    def __init__(self, output_buffers):
        self.inputs = {}
        self.outputs = {k: _Buffer(v) for k, v in output_buffers.items()}

    def input(self, name):
        return self.inputs.setdefault(name, _Buffer())

    def output(self, name):
        return self.outputs[name]


class _Configured:
    def __init__(self, spec):
        self.spec = spec

    def create_bindings(self, output_buffers):
        return _Bindings(output_buffers)

    def run(self, bindings, timeout_ms):
        _state.last_inputs = {n: b.value for n, b in bindings[0].inputs.items()}
        for name, value in self.spec.results.items():
            bindings[0].outputs[name].value = value


class _InferModel:
    def __init__(self, spec):
        self.spec = spec
        self._in = {n: _Stream(s, d) for n, s, d in spec.inputs}
        self._out = {n: _Stream(s, d) for n, s, d, _ in spec.outputs}
        self.input_names = list(self._in)
        self.output_names = list(self._out)

    def set_batch_size(self, n):
        assert n == 1

    def input(self, name=None):
        return self._in[name or self.input_names[0]]

    def output(self, name=None):
        return self._out[name or self.output_names[0]]

    def configure(self):
        return _Configured(self.spec)


class VDevice:
    @staticmethod
    def create_params():
        return NS()

    def __init__(self, params):
        _state.created += 1

    def create_infer_model(self, path):
        return _InferModel(_state.hefs[str(path)])

    def release(self):
        _state.released += 1


_module = types.ModuleType("hailo_platform")
_module.HEF, _module.VDevice = HEF, VDevice
_module.FormatType, _module.HailoSchedulingAlgorithm = FormatType, HailoSchedulingAlgorithm
sys.modules["hailo_platform"] = _module


@pytest.fixture
def fake_hailo():
    global _state
    _state = FakeHailo()
    return _state
