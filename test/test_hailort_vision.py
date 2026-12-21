import asyncio
import io
import sys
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

from hailort_vision import HailoRT  # noqa: E402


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


def test_get_detections_3d_not_implemented():
    with pytest.raises(NotImplementedError):
        asyncio.run(make_service({}).get_detections_3d("cam"))


def test_get_camera_image_empty_raises():
    svc = make_service({})
    svc.DEPS = {Camera.get_resource_name("cam"): fake_camera(images=[])}
    with pytest.raises(ValueError, match="cam"):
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
