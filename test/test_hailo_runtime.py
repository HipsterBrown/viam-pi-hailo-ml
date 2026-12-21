from unittest.mock import MagicMock

import numpy as np
import pytest

import hailo_runtime as rt


def test_flatten_nms_sorts_and_tags_class():
    out = rt.flatten_nms([
        np.array([[0.1, 0.1, 0.2, 0.2, 0.6]]),
        np.array([[0.3, 0.3, 0.4, 0.4, 0.9], [0.5, 0.5, 0.6, 0.6, 0.7]]),
    ])
    assert out.shape == (3, 6) and out.dtype == np.float32
    np.testing.assert_allclose(out[:, 4], [0.9, 0.7, 0.6], rtol=1e-6)
    assert out[:, 5].tolist() == [1, 1, 0]


def test_flatten_nms_empty():
    assert rt.flatten_nms([np.zeros((0, 5)), np.zeros((0,))]).shape == (0, 6)


def test_hef_architecture_parses(monkeypatch):
    run = MagicMock(return_value=MagicMock(stdout="Architecture HEF was compiled for: hailo8l\n"))
    monkeypatch.setattr(rt.subprocess, "run", run)
    assert rt.hef_architecture("m.hef") == "HAILO8L"
    assert run.call_args.args[0] == ["hailortcli", "parse-hef", "m.hef"]


def test_hef_architecture_failure_returns_none(monkeypatch):
    monkeypatch.setattr(rt.subprocess, "run", MagicMock(side_effect=FileNotFoundError))
    assert rt.hef_architecture("m.hef") is None


def test_check_hef_arch_unknown_warns(monkeypatch):
    log = MagicMock()
    monkeypatch.setattr(rt, "LOGGER", log)
    rt.check_hef_arch("m", None, "HAILO8")
    assert "could not read the chip m was compiled for" in log.warning.call_args.args[0]


@pytest.mark.parametrize("hef,device,error", [
    ("HAILO8L", "HAILO8", None),
    ("HAILO8", "HAILO8L", "model m is built for h8, but this device is HAILO8L"),
    (None, "HAILO8", None),
    ("HAILO8L", None, None),
    ("HAILO10H", "HAILO10H", "coming in 0.2.1"),
])
def test_check_hef_arch(hef, device, error):
    if error is None:
        rt.check_hef_arch("m", hef, device)
    else:
        with pytest.raises(ValueError, match=error):
            rt.check_hef_arch("m", hef, device)


# --- HailoModel against the fake hailo_platform ---

NMS_RESULT = [np.array([[0.1, 0.1, 0.5, 0.5, 0.4]]), np.array([[0.2, 0.2, 0.6, 0.6, 0.8]])]


@pytest.fixture
def hef(fake_hailo, tmp_path):
    path = str(tmp_path / "m.hef")
    raw = np.arange(4, dtype=np.uint8)
    fake_hailo.add_hef(
        path,
        inputs=[("in", (640, 640, 3), np.uint8)],
        outputs=[("raw", (4,), np.uint8, False), ("nms", (2, 5, 5), np.float32, True)],
        quant={"raw": (0.5, 3.0)},
        results={"raw": raw, "nms": NMS_RESULT},
    )
    return path


def frame():
    return np.zeros((640, 640, 3), np.uint8)


def test_model_reports_native_specs(hef):
    m = rt.HailoModel(hef)
    try:
        assert m.inputs[0].dtype == np.uint8 and m.inputs[0].shape == (640, 640, 3)
        raw, nms = m.outputs
        assert raw.dtype == np.uint8 and raw.quant == (0.5, 3.0) and not raw.nms
        assert nms.nms is True and nms.dtype == np.float32
    finally:
        m.close()


def test_infer_returns_flattened_nms_and_native_outputs(hef):
    m = rt.HailoModel(hef)
    try:
        out = m.infer({"in": frame()})
    finally:
        m.close()
    assert out["raw"].dtype == np.uint8 and out["raw"].tolist() == [0, 1, 2, 3]
    assert out["nms"].shape == (2, 6) and out["nms"].dtype == np.float32
    np.testing.assert_allclose(out["nms"][:, 4], [0.8, 0.4], rtol=1e-6)
    assert out["nms"][:, 5].tolist() == [1, 0]


@pytest.mark.parametrize("tensors,match", [
    ({"wrong": frame()}, "expected inputs.*'in'"),
    ({"in": np.zeros((320, 320, 3), np.uint8)}, r"input in expects shape \(640, 640, 3\)"),
    ({"in": np.zeros((640, 640, 3), np.float32)}, "input in expects dtype uint8, got float32"),
])
def test_infer_rejects_bad_input(hef, tensors, match):
    m = rt.HailoModel(hef)
    try:
        with pytest.raises(ValueError, match=match):
            m.infer(tensors)
    finally:
        m.close()


def test_shared_device_refcount(hef, fake_hailo):
    a, b = rt.HailoModel(hef), rt.HailoModel(hef)
    try:
        assert fake_hailo.created == 1
        a.close()
        assert fake_hailo.released == 0
        out = b.infer({"in": frame()})
        assert out["raw"].shape == (4,) and out["nms"].shape == (2, 6)
    finally:
        a.close()
        b.close()
    assert fake_hailo.released == 1
    b.close()
    assert fake_hailo.released == 1


def test_infer_passes_caller_tensor_and_rejects_closed(hef, fake_hailo):
    m = rt.HailoModel(hef)
    x = np.full((640, 640, 3), 7, np.uint8)
    try:
        m.infer({"in": x})
        np.testing.assert_array_equal(fake_hailo.last_inputs["in"], x)
    finally:
        m.close()
    with pytest.raises(RuntimeError, match="model is closed"):
        m.infer({"in": x})


# --- moved from test_hailort_vision.py ---

@pytest.mark.parametrize("model,arch,ok", [
    ("yolov8s_h8l", "HAILO8L", True), ("yolov8s_h8l", "HAILO8", True), ("yolov8s_h8l", "HAILO10H", False),
    ("yolov8s_h8", "HAILO8", True), ("yolov8s_h8", "HAILO8L", False), ("yolov8s_h8", "HAILO10H", False),
    ("yolov8m_h10", "HAILO8", False), ("yolov8m_h10", "HAILO8L", False), ("yolov8m_h10", "HAILO10H", True),
])
def test_resolve_model_compat(model, arch, ok, monkeypatch):
    monkeypatch.setattr(rt, "HAILO10H_SUPPORTED", True)
    if ok:
        assert rt.resolve_model(model, arch) == model
    else:
        family = rt.MODEL_FAMILIES[model]
        with pytest.raises(ValueError, match=f"model {model} is built for {family}, but this device is {arch}"):
            rt.resolve_model(model, arch)


def test_resolve_model_defaults():
    assert rt.resolve_model(None, "HAILO8L") == "yolov8s_h8l"
    assert rt.resolve_model(None, "HAILO8") == "yolov8s_h8"


def test_resolve_model_unknown_arch():
    assert rt.resolve_model(None, None) == "yolov8s_h8l"
    assert rt.resolve_model("yolov8s_h8", None) == "yolov8s_h8"


def test_hailo10h_disabled(monkeypatch):
    with pytest.raises(ValueError, match="Hailo-10H support is coming in 0.2.1"):
        rt.resolve_model(None, "HAILO10H")
    with pytest.raises(ValueError, match="Hailo-10H support is coming in 0.2.1"):
        rt.resolve_model("yolov8m_h10", None)
    monkeypatch.setattr(rt, "HAILO10H_SUPPORTED", True)
    assert rt.resolve_model(None, "HAILO10H") == "yolov8m_h10"


def test_architecture_probe_failure(monkeypatch):
    monkeypatch.setattr(rt.subprocess, "run", MagicMock(side_effect=FileNotFoundError))
    assert rt.hailo_architecture() is None
