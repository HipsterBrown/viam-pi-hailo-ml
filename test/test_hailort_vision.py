import asyncio
import io
import sys
import time
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest

# Stubs must be in place before hailort_vision is imported.
_picamera2 = MagicMock()
_devices = MagicMock()
_devices.Hailo = MagicMock(side_effect=lambda *a, **k: MagicMock())
_devices.hailo_architecture = MagicMock(return_value="HAILO8L")
_picamera2.devices = _devices
sys.modules["picamera2"] = _picamera2
sys.modules["picamera2.devices"] = _devices
sys.modules["hailo_platform"] = MagicMock()

from PIL import Image  # noqa: E402
from viam.components.camera import Camera  # noqa: E402
from viam.media.video import CameraMimeType, NamedImage, ViamImage  # noqa: E402
from viam.proto.app.robot import ComponentConfig  # noqa: E402
from viam.proto.common import ResponseMetadata  # noqa: E402
from viam.utils import dict_to_struct  # noqa: E402

import hailort_vision as hv  # noqa: E402
from hailort_vision import HailoRT, VisionConfig, resolve_model  # noqa: E402
from pydantic import ValidationError  # noqa: E402

real_hailo_architecture = hv.hailo_architecture


@pytest.fixture(autouse=True)
def hailo_env(monkeypatch, tmp_path):
    monkeypatch.setattr(hv, "hailo_architecture", MagicMock(return_value="HAILO8L"))
    for name in hv.MODEL_FAMILIES:
        (tmp_path / f"{name}.hef").touch()
    monkeypatch.setattr(hv, "MODELS_DIR", str(tmp_path))


def make_config(attrs: dict) -> ComponentConfig:
    return ComponentConfig(name="vision-1", attributes=dict_to_struct(attrs))


def make_service(attrs: dict) -> HailoRT:
    return HailoRT.new(make_config(attrs), {})


def jpeg_image(width: int, height: int) -> NamedImage:
    buf = io.BytesIO()
    Image.new("RGB", (width, height)).save(buf, format="JPEG")
    return NamedImage("img", buf.getvalue(), CameraMimeType.JPEG)


def fake_camera(images) -> MagicMock:
    cam = MagicMock()
    cam.get_images = AsyncMock(return_value=(images, ResponseMetadata()))
    return cam


def test_new_calls_reconfigure():
    svc = make_service({})
    assert svc.hailo is not None and svc.threshold == 0.5


def test_validate_config_returns_two_lists():
    assert HailoRT.validate_config(make_config({})) == ([], [])


def test_validate_config_requires_camera():
    assert HailoRT.validate_config(make_config({"camera_name": "cam"})) == (["cam"], [])


def test_unknown_config_keys_warn(monkeypatch):
    log = MagicMock()
    monkeypatch.setattr(hv, "LOGGER", log)
    make_service({"modle": "x", "labels_path": "assets/coco.txt"})
    assert "modle" in log.warning.call_args.args[0]


def test_get_detections_3d_not_implemented():
    with pytest.raises(NotImplementedError):
        asyncio.run(make_service({}).get_detections_3d("cam"))


def test_get_camera_image_empty_raises():
    svc = make_service({})
    svc.DEPS = {Camera.get_resource_name("cam"): fake_camera(images=[])}
    with pytest.raises(ValueError, match="cam"):
        asyncio.run(svc.get_camera_image("cam"))


def test_get_camera_image_missing_dependency():
    svc = make_service({})
    with pytest.raises(ValueError, match="cam is not available.*camera_name.*depends_on"):
        asyncio.run(svc.get_camera_image("cam"))


def test_get_camera_image_picks_first_supported_mime():
    depth = NamedImage("d", b"x", CameraMimeType.VIAM_RAW_DEPTH)
    image = jpeg_image(64, 48)
    svc = make_service({})
    svc.DEPS = {Camera.get_resource_name("cam"): fake_camera(images=[depth, image])}
    assert asyncio.run(svc.get_camera_image("cam")) is image


def test_get_camera_image_no_supported_mime():
    depth = NamedImage("d", b"x", CameraMimeType.VIAM_RAW_DEPTH)
    svc = make_service({})
    svc.DEPS = {Camera.get_resource_name("cam"): fake_camera(images=[depth])}
    with pytest.raises(ValueError, match="cam.*image/vnd.viam.dep"):
        asyncio.run(svc.get_camera_image("cam"))


def test_capture_all_fetches_image_once():
    image = jpeg_image(64, 48)
    cam = fake_camera(images=[image])
    svc = make_service({})
    svc.DEPS = {Camera.get_resource_name("cam"): cam}
    svc.get_detections = AsyncMock(return_value=[])
    result = asyncio.run(
        svc.capture_all_from_camera(
            "cam", return_image=True, return_detections=True
        )
    )
    assert cam.get_images.await_count == 1
    assert result.image is image
    assert result.detections == []


def png(width, height, mode="RGB", color=(255, 0, 0)):
    buf = io.BytesIO()
    Image.new(mode, (width, height), color).save(buf, format="PNG")
    return ViamImage(buf.getvalue(), CameraMimeType.PNG)


def preprocess_service():
    svc = make_service({})
    svc.hailo.get_input_shape.return_value = (640, 640, 3)
    return svc


def test_preprocess_letterbox_and_bgr():
    svc = preprocess_service()
    frame, w, h, iw, ih = svc._preprocess_image(png(320, 480))
    assert (w, h, iw, ih) == (320, 480, 640, 640)
    assert frame.shape == (640, 640, 3) and frame.dtype == np.uint8
    assert frame.flags.c_contiguous
    assert (frame[:, :100] == 0).all()
    assert tuple(frame[320, 320]) == (0, 0, 255)


def test_preprocess_top_aligned():
    svc = preprocess_service()
    frame, *_ = svc._preprocess_image(png(640, 320))
    assert tuple(frame[10, 320]) == (0, 0, 255)
    assert (frame[400:] == 0).all()


@pytest.mark.parametrize("mode,color", [("L", 128), ("RGBA", (255, 0, 0, 255))])
def test_preprocess_converts_mode(mode, color):
    svc = preprocess_service()
    frame, *_ = svc._preprocess_image(png(100, 100, mode, color))
    assert frame.shape == (640, 640, 3)


@pytest.mark.parametrize("model,arch,ok", [
    ("yolov8s_h8l", "HAILO8L", True), ("yolov8s_h8l", "HAILO8", True), ("yolov8s_h8l", "HAILO10H", False),
    ("yolov8s_h8", "HAILO8", True), ("yolov8s_h8", "HAILO8L", False), ("yolov8s_h8", "HAILO10H", False),
    ("yolov8m_h10", "HAILO8", False), ("yolov8m_h10", "HAILO8L", False), ("yolov8m_h10", "HAILO10H", True),
])
def test_resolve_model_compat(model, arch, ok, monkeypatch):
    monkeypatch.setattr(hv, "HAILO10H_SUPPORTED", True)
    if ok:
        assert resolve_model(model, arch) == model
    else:
        family = hv.MODEL_FAMILIES[model]
        with pytest.raises(ValueError, match=f"model {model} is built for {family}, but this device is {arch}"):
            resolve_model(model, arch)


def test_resolve_model_defaults():
    assert resolve_model(None, "HAILO8L") == "yolov8s_h8l"
    assert resolve_model(None, "HAILO8") == "yolov8s_h8"


def test_resolve_model_unknown_arch():
    assert resolve_model(None, None) == "yolov8s_h8l"
    assert resolve_model("yolov8s_h8", None) == "yolov8s_h8"


@pytest.mark.parametrize("raw,default", [("HAILO8", "yolov8s_h8"), ("HAILO8L", "yolov8s_h8l"), (" hailo8l\n", "yolov8s_h8l")])
def test_arch_family_mapping(raw, default, monkeypatch):
    monkeypatch.setattr(hv, "hailo_architecture", MagicMock(return_value=raw))
    assert make_service({}).model_path.endswith(f"{default}.hef")


def test_hailo10h_disabled(monkeypatch):
    with pytest.raises(ValueError, match="Hailo-10H support is coming in 0.2.1"):
        resolve_model(None, "HAILO10H")
    with pytest.raises(ValueError, match="Hailo-10H support is coming in 0.2.1"):
        resolve_model("yolov8m_h10", None)
    monkeypatch.setattr(hv, "HAILO10H_SUPPORTED", True)
    assert resolve_model(None, "HAILO10H") == "yolov8m_h10"


def test_removed_models_rejected():
    for m in ("resnet_v1_50_h8l", "scrfd_2.5g_h8l"):
        with pytest.raises(ValidationError):
            VisionConfig(model=m)


def test_architecture_probe_failure_falls_back(monkeypatch):
    monkeypatch.setattr(hv.subprocess, "run", MagicMock(side_effect=FileNotFoundError))
    assert real_hailo_architecture() is None
    monkeypatch.setattr(hv, "hailo_architecture", real_hailo_architecture)
    assert make_service({}).model_path.endswith("yolov8s_h8l.hef")


def test_missing_model_file_names_package(monkeypatch, tmp_path):
    svc = make_service({})
    empty = tmp_path / "empty"
    empty.mkdir()
    monkeypatch.setattr(hv, "MODELS_DIR", str(empty))
    with pytest.raises(FileNotFoundError, match="hailo-models") as e:
        svc.reconfigure(make_config({}), {})
    assert str(empty) in str(e.value)


def _record_hailo(monkeypatch):
    made = []

    def factory(path):
        m = MagicMock()
        made.append(m)
        return m

    monkeypatch.setattr(hv, "Hailo", factory)
    return made


def test_reconfigure_closes_previous_hailo_once(monkeypatch):
    made = _record_hailo(monkeypatch)
    svc = make_service({})
    svc.reconfigure(make_config({}), {})
    assert len(made) == 2
    made[0].close.assert_called_once()
    made[1].close.assert_not_called()


def test_failed_reconfigure_then_close_is_safe(monkeypatch):
    made = _record_hailo(monkeypatch)
    svc = make_service({})
    with pytest.raises(ValueError):
        svc.reconfigure(make_config({"model": "yolov8s_h8"}), {})
    asyncio.run(svc.close())
    made[0].close.assert_called_once()


def test_parse_by_class():
    svc = make_service({})
    out = [np.array([[0.0, 0.5, 0.5, 1.0, 0.9]], dtype=np.float32), np.zeros((0, 5), np.float32)]
    dets = svc._extract_detections(out, 320, 480, 640, 640)
    assert len(dets) == 1 and dets[0].class_name == "person"
    assert (dets[0].x_min, dets[0].y_min, dets[0].x_max, dets[0].y_max) == (159, 0, 320, 240)
    assert dets[0].confidence == pytest.approx(0.9)


def test_parse_empty_and_below_threshold():
    svc = make_service({})
    out = [np.zeros((0, 5)), np.zeros((0,)), np.array([[0.0, 0.0, 1.0, 1.0, 0.3]])]
    assert svc._extract_detections(out, 320, 480, 640, 640) == []


def test_parse_unknown_shape_raises():
    svc = make_service({})
    with pytest.raises(ValueError, match=r"\(1, 8400, 85\)"):
        svc._extract_detections(np.zeros((1, 8400, 85), np.float32), 320, 480, 640, 640)


def test_parse_box_in_letterbox_padding_dropped():
    svc = make_service({})
    out = [np.array([[0.0, 0.0, 0.5, 0.1, 0.9]], dtype=np.float32)]
    assert svc._extract_detections(out, 320, 480, 640, 640) == []


def test_parse_clamps_all_edges():
    svc = make_service({})
    out = [np.array([[-0.1, -0.1, 1.2, 1.2, 0.9]], dtype=np.float32)]
    d = svc._extract_detections(out, 320, 480, 640, 640)[0]
    assert (d.x_min, d.y_min, d.x_max, d.y_max) == (0, 0, 320, 480)


def test_label_falls_back_to_class_id(tmp_path):
    labels = tmp_path / "labels.txt"
    labels.write_text("person")
    svc = make_service({"labels_path": str(labels)})
    box = np.array([[0.0, 0.5, 0.5, 1.0, 0.9]], dtype=np.float32)
    dets = svc._extract_detections([box, box], 320, 480, 640, 640)
    assert [d.class_name for d in dets] == ["person", "1"]


def test_get_detections_end_to_end():
    svc = preprocess_service()
    box = np.array([[0.0, 0.5, 0.5, 1.0, 0.9]], dtype=np.float32)
    svc.hailo.run.return_value = [[box, np.zeros((0, 5), np.float32)]]
    dets = asyncio.run(svc.get_detections(png(320, 480)))
    assert [(d.class_name, d.x_min, d.x_max) for d in dets] == [("person", 159, 320)]


def test_get_detections_times_out(monkeypatch):
    monkeypatch.setattr(hv, "INFERENCE_TIMEOUT_S", 0.05)
    svc = preprocess_service()
    svc.hailo.run.side_effect = lambda frame: time.sleep(0.3)
    with pytest.raises(TimeoutError, match="timed out"):
        asyncio.run(svc.get_detections(png(64, 48)))


def test_close_then_new_service_opens_fresh_hailo(monkeypatch):
    made = _record_hailo(monkeypatch)
    asyncio.run(make_service({}).close())
    make_service({})
    assert len(made) == 2
    made[0].close.assert_called_once()
    made[1].close.assert_not_called()


def test_close_gives_up_waiting_for_busy_lock(monkeypatch):
    monkeypatch.setattr(hv, "INFERENCE_TIMEOUT_S", 0.05)
    made = _record_hailo(monkeypatch)
    svc = make_service({})

    async def go():
        await svc._infer_lock.acquire()
        await svc.close()

    asyncio.run(go())
    made[0].close.assert_called_once()
    assert svc.hailo is None
