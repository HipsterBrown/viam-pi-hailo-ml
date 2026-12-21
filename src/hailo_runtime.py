import subprocess
import threading
from typing import Mapping, NamedTuple, Optional, Sequence

import numpy as np
from hailo_platform import HEF, FormatType, HailoSchedulingAlgorithm, VDevice
from viam.logging import getLogger

LOGGER = getLogger(__name__)

INFERENCE_TIMEOUT_S = 10
MODELS_DIR = "/usr/share/hailo-models"
HAILO10H_SUPPORTED = False
MODEL_FAMILIES = {
    "yolov6n_h8": "h8",
    "yolov8s_h8": "h8",
    "yolov6n_h8l": "h8l",
    "yolov8s_h8l": "h8l",
    "yolox_s_leaky_h8l_rpi": "h8l",
    "yolov8m_h10": "h10",
    "yolov11m_h10": "h10",
}
FAMILY_ARCHS = {"h8": {"HAILO8"}, "h8l": {"HAILO8L", "HAILO8"}, "h10": {"HAILO10H"}}
HEF_FAMILIES = {"HAILO8": "h8", "HAILO8L": "h8l", "HAILO10H": "h10"}
DEFAULT_MODELS = {
    "HAILO8L": "yolov8s_h8l",
    "HAILO8": "yolov8s_h8",
    "HAILO10H": "yolov8m_h10",
}


def hailo_architecture() -> Optional[str]:
    try:
        out = subprocess.run(
            ["hailortcli", "fw-control", "identify"],
            capture_output=True,
            text=True,
            timeout=10,
        ).stdout
        for line in out.splitlines():
            if line.startswith("Device Architecture:"):
                return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return None


def hef_architecture(hef_path: str) -> Optional[str]:
    marker = "Architecture HEF was compiled for:"
    try:
        out = subprocess.run(
            ["hailortcli", "parse-hef", hef_path],
            capture_output=True,
            text=True,
            timeout=10,
        ).stdout
        for line in out.splitlines():
            if marker in line:
                return line.split(marker, 1)[1].strip().upper() or None
    except Exception:
        pass
    return None


def resolve_model(model: Optional[str], arch: Optional[str]) -> str:
    if arch == "HAILO10H" or (
        model and MODEL_FAMILIES[model] == "h10"
    ):
        if not HAILO10H_SUPPORTED:
            raise ValueError("Hailo-10H support is coming in 0.2.1")
    model = model or DEFAULT_MODELS.get(arch, "yolov8s_h8l")
    family = MODEL_FAMILIES[model]
    if arch is not None and arch not in FAMILY_ARCHS[family]:
        raise ValueError(
            f"model {model} is built for {family}, but this device is {arch}"
        )
    return model


def check_hef_arch(
    name: str, hef_arch: Optional[str], device_arch: Optional[str]
) -> None:
    if "HAILO10H" in (hef_arch, device_arch) and not HAILO10H_SUPPORTED:
        raise ValueError("Hailo-10H support is coming in 0.2.1")
    if hef_arch is None:
        LOGGER.warning(
            f"could not read the chip {name} was compiled for; skipping the model/chip check"
        )
        return
    family = HEF_FAMILIES.get(hef_arch)
    if family is None:
        raise ValueError(f"model {name} is built for unsupported chip {hef_arch}")
    if device_arch is not None and device_arch not in FAMILY_ARCHS[family]:
        raise ValueError(
            f"model {name} is built for {family}, but this device is {device_arch}"
        )


class TensorSpec(NamedTuple):
    name: str
    shape: tuple[int, ...]
    dtype: np.dtype
    quant: Optional[tuple[float, float]]  # (scale, zero_point)
    nms: bool


def flatten_nms(by_class: Sequence[np.ndarray]) -> np.ndarray:
    """Per-class [y0, x0, y1, x1, score] lists -> float32 (N, 6), class id last, best first."""
    rows = [
        np.column_stack([np.asarray(a), np.full(len(a), i)])
        for i, a in enumerate(by_class)
        if np.size(a)
    ]
    if not rows:
        return np.zeros((0, 6), np.float32)
    out = np.concatenate(rows).astype(np.float32)
    return out[np.argsort(-out[:, 4], kind="stable")]


_DTYPES = {
    FormatType.UINT8: np.dtype(np.uint8),
    FormatType.UINT16: np.dtype(np.uint16),
    FormatType.FLOAT32: np.dtype(np.float32),
}

_device_lock = threading.Lock()
_device = None
_device_refs = 0


def _acquire_device():
    global _device, _device_refs
    with _device_lock:
        if _device is None:
            params = VDevice.create_params()
            params.scheduling_algorithm = HailoSchedulingAlgorithm.ROUND_ROBIN
            _device = VDevice(params)
        _device_refs += 1
        return _device


def _release_device() -> None:
    global _device, _device_refs
    with _device_lock:
        _device_refs -= 1
        if _device_refs == 0:
            device, _device = _device, None
            device.release()


class HailoModel:
    """One HEF on the shared VDevice. infer() is synchronous; callers serialise it."""

    def __init__(self, hef_path: str):
        self._closed = True
        hef = HEF(hef_path)
        in_infos = {i.name: i for i in hef.get_input_vstream_infos()}
        out_infos = {i.name: i for i in hef.get_output_vstream_infos()}
        device = _acquire_device()
        self._closed = False
        try:
            self._model = device.create_infer_model(hef_path)
            self._model.set_batch_size(1)
            nms = {n: "NMS" in i.format.order.name for n, i in out_infos.items()}
            for name in self._model.input_names:
                self._model.input(name).set_format_type(in_infos[name].format.type)
            for name in self._model.output_names:
                self._model.output(name).set_format_type(
                    FormatType.FLOAT32 if nms[name] else out_infos[name].format.type
                )
            self.inputs = [
                self._spec(self._model.input(n), in_infos[n], False)
                for n in self._model.input_names
            ]
            self.outputs = [
                self._spec(self._model.output(n), out_infos[n], nms[n])
                for n in self._model.output_names
            ]
            self._configured = self._model.configure()
        except BaseException:
            self.close()
            raise

    @staticmethod
    def _spec(stream, info, nms: bool) -> TensorSpec:
        dtype = _DTYPES[stream.format.type]
        q = info.quant_info
        quant = None if dtype == np.float32 else (float(q.qp_scale), float(q.qp_zp))
        return TensorSpec(info.name, tuple(stream.shape), dtype, quant, nms)

    def infer(self, tensors: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        if self._closed:
            raise RuntimeError("model is closed")
        specs = {s.name: s for s in self.inputs}
        if set(tensors) != set(specs):
            raise ValueError(f"expected inputs {sorted(specs)}, got {sorted(tensors)}")
        for name, spec in specs.items():
            t = tensors[name]
            if t.shape != spec.shape:
                raise ValueError(f"input {name} expects shape {spec.shape}, got {t.shape}")
            if t.dtype != spec.dtype:
                raise ValueError(f"input {name} expects dtype {spec.dtype}, got {t.dtype}")
        bindings = self._configured.create_bindings(
            output_buffers={s.name: np.empty(s.shape, s.dtype) for s in self.outputs}
        )
        for name, t in tensors.items():
            bindings.input(name).set_buffer(np.ascontiguousarray(t))
        self._configured.run([bindings], INFERENCE_TIMEOUT_S * 1000)
        return {
            s.name: flatten_nms(bindings.output(s.name).get_buffer())
            if s.nms
            else bindings.output(s.name).get_buffer()
            for s in self.outputs
        }

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._configured = None
        self._model = None
        _release_device()
