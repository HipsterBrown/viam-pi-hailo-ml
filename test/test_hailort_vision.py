import asyncio
import io
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest
from PIL import Image
from pydantic import ValidationError
from viam.components.camera import Camera
from viam.media.video import CameraMimeType, NamedImage, ViamImage
from viam.proto.app.robot import ComponentConfig
from viam.proto.common import ResponseMetadata
from viam.services.mlmodel import Metadata, MLModel, TensorInfo
from viam.utils import dict_to_struct

import hailo_runtime as rt
import hailort_vision as hv
from hailort_vision import HailoRT, VisionConfig

NMS_EXTRA = {"format": "hailo_nms", "labels": "assets/coco.txt"}
BOX = np.array([[0.0, 0.5, 0.5, 1.0, 0.9, 0.0]], np.float32)


@pytest.fixture(autouse=True)
def hailo_env(monkeypatch, tmp_path):
    monkeypatch.setattr(rt, "hailo_architecture", MagicMock(return_value="HAILO8L"))
    monkeypatch.setattr(rt, "hef_architecture", MagicMock(return_value="HAILO8L"))
    for name in rt.MODEL_FAMILIES:
        (tmp_path / f"{name}.hef").touch()
    monkeypatch.setattr(rt, "MODELS_DIR", str(tmp_path))
    monkeypatch.setattr(rt, "_device", None)
    monkeypatch.setattr(rt, "_device_refs", 0)


def make_config(attrs: dict) -> ComponentConfig:
    return ComponentConfig(name="vision-1", attributes=dict_to_struct(attrs))


def tensor(name, shape, dtype="uint8", **extra):
    return TensorInfo(name=name, data_type=dtype, shape=shape, extra=dict_to_struct(extra))


def metadata(type="hailo", inputs=None, outputs=None):
    return Metadata(
        name="m", type=type,
        input_info=[tensor("input", [640, 640, 3])] if inputs is None else inputs,
        output_info=[tensor("nms", [-1, 6], "float32", **NMS_EXTRA)] if outputs is None else outputs,
    )


class FakeMLModel:
    def __init__(self, md=None, out=BOX, out_name="nms"):
        self._md, self.out, self.out_name, self.calls, self.closed = md or metadata(), out, out_name, [], False

    async def metadata(self):
        return self._md

    async def infer(self, tensors, *, timeout=None):
        self.calls.append((tensors, timeout))
        return {self.out_name: self.out}

    async def close(self):
        self.closed = True


def build(attrs=None, ml=None, deps=None):
    """Build a service; call inside a running loop, as the SDK does."""
    ml = ml or FakeMLModel()
    deps = {MLModel.get_resource_name("m"): ml, **(deps or {})}
    return HailoRT.new(make_config({"mlmodel_name": "m", **(attrs or {})}), deps)


def serve(fn, attrs=None, ml=None, deps=None):
    """Run `await fn(svc)` against a service built in the same loop; closes the service."""
    async def go():
        svc = build(attrs, ml, deps)
        try:
            return await fn(svc)
        finally:
            await svc.close()

    return asyncio.run(go())


def png(width, height, mode="RGB", color=(255, 0, 0)):
    buf = io.BytesIO()
    Image.new(mode, (width, height), color).save(buf, format="PNG")
    return ViamImage(buf.getvalue(), CameraMimeType.PNG)


def jpeg_image(width: int, height: int) -> NamedImage:
    buf = io.BytesIO()
    Image.new("RGB", (width, height)).save(buf, format="JPEG")
    return NamedImage("img", buf.getvalue(), CameraMimeType.JPEG)


def fake_camera(images) -> MagicMock:
    cam = MagicMock()
    cam.get_images = AsyncMock(return_value=(images, ResponseMetadata()))
    return cam


def test_validate_config_returns_two_lists():
    assert HailoRT.validate_config(make_config({})) == ([], [])


def test_validate_config_declares_mlmodel_dependency():
    assert HailoRT.validate_config(make_config({"camera_name": "cam", "mlmodel_name": "m"})) == (["cam", "m"], [])
    assert HailoRT.validate_config(make_config({"camera_name": "cam"})) == (["cam"], [])


def test_model_and_mlmodel_name_conflict():
    with pytest.raises(ValidationError):
        VisionConfig(model="yolov8s_h8", mlmodel_name="m")


def test_removed_models_rejected():
    for m in ("resnet_v1_50_h8l", "scrfd_2.5g_h8l"):
        with pytest.raises(ValidationError):
            VisionConfig(model=m)


def test_unknown_config_keys_warn(monkeypatch):
    log = MagicMock()
    monkeypatch.setattr(hv, "LOGGER", log)
    serve(AsyncMock(), {"modle": "x"})
    assert "modle" in log.warning.call_args.args[0]


def test_get_detections_3d_not_implemented():
    with pytest.raises(NotImplementedError):
        serve(lambda svc: svc.get_detections_3d("cam"))


def test_get_camera_image_empty_raises():
    deps = {Camera.get_resource_name("cam"): fake_camera(images=[])}
    with pytest.raises(ValueError, match="cam"):
        serve(lambda svc: svc.get_camera_image("cam"), deps=deps)


def test_get_camera_image_missing_dependency():
    with pytest.raises(ValueError, match="cam is not available.*camera_name.*depends_on"):
        serve(lambda svc: svc.get_camera_image("cam"))


def test_get_camera_image_picks_first_supported_mime():
    depth = NamedImage("d", b"x", CameraMimeType.VIAM_RAW_DEPTH)
    image = jpeg_image(64, 48)
    deps = {Camera.get_resource_name("cam"): fake_camera(images=[depth, image])}
    assert serve(lambda svc: svc.get_camera_image("cam"), deps=deps) is image


def test_get_camera_image_no_supported_mime():
    depth = NamedImage("d", b"x", CameraMimeType.VIAM_RAW_DEPTH)
    deps = {Camera.get_resource_name("cam"): fake_camera(images=[depth])}
    with pytest.raises(ValueError, match="cam.*image/vnd.viam.dep"):
        serve(lambda svc: svc.get_camera_image("cam"), deps=deps)


def test_capture_all_fetches_image_once():
    image = jpeg_image(64, 48)
    cam = fake_camera(images=[image])

    async def go(svc):
        svc.get_detections = AsyncMock(return_value=[])
        return await svc.capture_all_from_camera("cam", return_image=True, return_detections=True)

    result = serve(go, deps={Camera.get_resource_name("cam"): cam})
    assert cam.get_images.await_count == 1
    assert result.image is image
    assert result.detections == []


def test_shim_parity_with_0_2_0():
    # the 0.2.0 end-to-end expectation: 320x480 image, box on class 0 -> person, x 159..320
    ml = FakeMLModel(out=BOX)
    dets = serve(lambda svc: svc.get_detections(png(320, 480)), ml=ml)
    assert [(d.class_name, d.x_min, d.y_min, d.x_max, d.y_max) for d in dets] == [("person", 159, 0, 320, 240)]
    assert dets[0].confidence == pytest.approx(0.9)
    (tensors, timeout), = ml.calls
    assert timeout == rt.INFERENCE_TIMEOUT_S and tensors["input"].shape == (640, 640, 3)


def test_shim_builds_private_hailo_mlmodel(fake_hailo, tmp_path):
    fake_hailo.add_hef(
        tmp_path / "yolov8s_h8l.hef",
        inputs=[("input", (640, 640, 3), np.uint8)],
        outputs=[("nms", (80, 5, 100), np.float32, True)],
        results={"nms": [BOX[:, :5]] + [np.zeros((0, 5), np.float32)] * 79},
    )

    async def go():
        svc = HailoRT.new(make_config({}), {})
        dets = await svc.get_detections(png(320, 480))
        shim = svc.mlmodel
        await svc.close()
        return dets, shim

    dets, shim = asyncio.run(go())
    assert [(d.class_name, d.x_min, d.x_max) for d in dets] == [("person", 159, 320)]
    assert shim.name_ == "vision-1-mlmodel" and fake_hailo.released == 1


def test_missing_model_file_names_package(monkeypatch, tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    monkeypatch.setattr(rt, "MODELS_DIR", str(empty))

    async def go():
        HailoRT.new(make_config({}), {})

    with pytest.raises(FileNotFoundError, match="hailo-models"):
        asyncio.run(go())


def test_uses_named_mlmodel_dependency(monkeypatch):
    monkeypatch.setattr(hv, "HailoMLModel", MagicMock(side_effect=AssertionError("built a shim")))
    ml = FakeMLModel()

    async def go(svc):
        assert svc.mlmodel is ml
        return await svc.get_detections(png(320, 480))

    serve(go, ml=ml)
    assert not ml.closed  # never close the dependency


@pytest.mark.parametrize(
    "md,match",
    [
        (metadata(type="tflite"), "tflite"),
        (metadata(inputs=[tensor("a", [8, 8, 3]), tensor("b", [8, 8, 3])]), "one input.*2"),
        (metadata(outputs=[tensor("x", [4]), tensor("y", [4])]), "no decodable output.*x.*y"),
    ],
)
def test_unusable_model_errors_on_every_call(md, match, monkeypatch):
    log = MagicMock()
    monkeypatch.setattr(hv, "LOGGER", log)

    async def go(svc):
        for _ in range(2):
            with pytest.raises(ValueError, match=match):
                await svc.get_detections(png(32, 32))

    serve(go, ml=FakeMLModel(md))
    log.error.assert_called_once()
    assert match.split(".*")[0] in log.error.call_args.args[0]


def test_close_cancels_pending_plan_without_logging(monkeypatch):
    log = MagicMock()
    monkeypatch.setattr(hv, "LOGGER", log)

    class Slow(FakeMLModel):
        async def metadata(self):
            await asyncio.sleep(10)

    async def go():
        svc = build(ml=Slow())
        await asyncio.sleep(0)
        await svc.close()
        await asyncio.sleep(0)
        return svc._ready.cancelled()

    assert asyncio.run(go())
    log.error.assert_not_called()


def test_close_closes_private_shim_only(fake_hailo, tmp_path):
    fake_hailo.add_hef(
        tmp_path / "yolov8s_h8l.hef",
        inputs=[("input", (640, 640, 3), np.uint8)],
        outputs=[("nms", (80, 5, 100), np.float32, True)],
    )

    async def go():
        svc = HailoRT.new(make_config({}), {})
        await svc.close()

    asyncio.run(go())
    assert fake_hailo.released == 1
    ml = FakeMLModel()
    serve(AsyncMock(), ml=ml)
    assert not ml.closed


def _plan(w=640, h=640, batched=False):
    return hv.Plan("input", h, w, np.dtype(np.uint8), batched, "nms", [])


@pytest.mark.parametrize("mode", ["letterbox_top", "letterbox_center", "stretch"])
@pytest.mark.parametrize("order", ["bgr", "rgb"])
def test_preprocess_modes(mode, order):
    svc = build_sync({"resize_mode": mode, "color_order": order})
    frame, lb = svc._preprocess_image(png(320, 480), _plan())
    assert frame.shape == (640, 640, 3) and frame.dtype == np.uint8 and frame.flags.c_contiguous
    assert (lb.width, lb.height) == (320, 480)
    red = (0, 0, 255) if order == "bgr" else (255, 0, 0)
    if mode == "stretch":
        assert tuple(frame[0, 0]) == red and tuple(frame[639, 639]) == red
        assert (lb.pad_x, lb.pad_y) == (0, 0)
    else:
        assert (frame[:, :100] == 0).all() and tuple(frame[320, 320]) == red  # 427 wide, centred in x
        assert lb.pad_y == 0  # 480 tall fills the input
    # wide image: padding lives below (top) or above and below (center)
    frame, lb = svc._preprocess_image(png(640, 320), _plan())
    if mode == "letterbox_top":
        assert tuple(frame[10, 320]) == red and (frame[400:] == 0).all()
    elif mode == "letterbox_center":
        assert (frame[:100] == 0).all() and (frame[540:] == 0).all() and tuple(frame[320, 320]) == red
        assert lb.pad_y == 160
    else:
        assert tuple(frame[639, 0]) == red


def test_preprocess_adds_batch_axis():
    frame, _ = build_sync()._preprocess_image(png(64, 48), _plan(batched=True))
    assert frame.shape == (1, 640, 640, 3)


@pytest.mark.parametrize("mode,color", [("L", 128), ("RGBA", (255, 0, 0, 255))])
def test_preprocess_converts_mode(mode, color):
    frame, _ = build_sync()._preprocess_image(png(100, 100, mode, color), _plan())
    assert frame.shape == (640, 640, 3)


def build_sync(attrs=None):
    async def go():
        return build(attrs)

    return asyncio.run(go())


def decode(svc, rows, size=(320, 480), labels=("person",), mode="letterbox_top"):
    _, lb = svc._preprocess_image(png(*size), _plan())
    return svc._extract_detections(np.array(rows, np.float32).reshape(-1, 6), lb, list(labels))


def test_decode_maps_back_through_letterbox_center():
    svc = build_sync({"resize_mode": "letterbox_center"})
    # 640x320 image centred vertically: image rows span 0.25..0.75 of the input
    d, = decode(svc, [[0.25, 0.0, 0.75, 1.0, 0.9, 0]], size=(640, 320))
    assert (d.x_min, d.y_min, d.x_max, d.y_max) == (0, 0, 640, 320)


def test_decode_maps_back_through_stretch():
    svc = build_sync({"resize_mode": "stretch"})
    d, = decode(svc, [[0.0, 0.5, 0.5, 1.0, 0.9, 0]])
    assert (d.x_min, d.y_min, d.x_max, d.y_max) == (160, 0, 320, 240)


def test_decode_empty_and_below_threshold():
    svc = build_sync()
    assert decode(svc, []) == []
    assert decode(svc, [[0, 0, 1, 1, 0.3, 0]]) == []


def test_decode_wrong_shape_raises():
    svc = build_sync()
    _, lb = svc._preprocess_image(png(32, 32), _plan())
    with pytest.raises(ValueError, match=r"\(1, 8400, 85\)"):
        svc._extract_detections(np.zeros((1, 8400, 85), np.float32), lb, [])


def test_decode_box_in_letterbox_padding_dropped():
    assert decode(build_sync(), [[0.0, 0.0, 0.5, 0.1, 0.9, 0]]) == []


def test_decode_clamps_all_edges():
    d, = decode(build_sync(), [[-0.1, -0.1, 1.2, 1.2, 0.9, 0]])
    assert (d.x_min, d.y_min, d.x_max, d.y_max) == (0, 0, 320, 480)


def test_label_falls_back_to_class_id():
    dets = decode(build_sync(), [[0.0, 0.5, 0.5, 1.0, 0.9, 0], [0.0, 0.5, 0.5, 1.0, 0.9, 1]])
    assert [d.class_name for d in dets] == ["person", "1"]


def test_close_waits_for_inflight_inference(fake_hailo, tmp_path):
    fake_hailo.add_hef(
        tmp_path / "yolov8s_h8l.hef",
        inputs=[("input", (640, 640, 3), np.uint8)],
        outputs=[("nms", (80, 5, 100), np.float32, True)],
    )

    async def go():
        svc = HailoRT.new(make_config({}), {})
        await svc._shim._infer_lock.acquire()  # stands in for an in-flight inference
        closing = asyncio.create_task(svc.close())
        await asyncio.sleep(0.05)
        assert not closing.done() and fake_hailo.released == 0
        svc._shim._infer_lock.release()
        await closing

    asyncio.run(go())
    assert fake_hailo.released == 1


def cls_ml(out, dtype="float32", n=4, **extra):
    md = metadata(outputs=[tensor("logits", [1, n], dtype, labels="assets/coco.txt", **extra)])
    return FakeMLModel(md, out=np.asarray(out, dtype), out_name="logits")


def classify(ml, count=2, image=None):
    return serve(lambda svc: svc.get_classifications(image or png(32, 32), count), ml=ml)


def test_classification_top_k_dequantizes():
    ml = cls_ml([[0, 13, 225, 12]], "uint8", quantization={"scale": 0.004, "zero_point": 0})
    top = classify(ml)
    assert [c.class_name for c in top] == ["car", "bicycle"]  # coco.txt entries 2 and 1
    assert top[0].confidence == pytest.approx(0.9) and top[1].confidence == pytest.approx(0.052)


def test_classification_softmax_applied_to_logits():
    top = classify(cls_ml([[1.0, 2.0, 3.0, 0.0]]), count=4)
    e = np.exp([1.0, 2.0, 3.0, 0.0])
    assert [c.confidence for c in top] == pytest.approx(sorted(e / e.sum(), reverse=True))
    assert top[0].class_name == "car"


def test_classification_probabilities_not_re_softmaxed():
    top = classify(cls_ml([0.1, 0.2, 0.6, 0.1]), count=4)  # 1-D output also accepted by decode
    assert [c.confidence for c in top] == pytest.approx([0.6, 0.2, 0.1, 0.1])


def test_classification_accepts_1x1xc_output():
    md = metadata(outputs=[tensor("logits", [1, 1, 4], "float32", labels="assets/coco.txt")])
    ml = FakeMLModel(md, out=np.asarray([[[0.1, 0.2, 0.6, 0.1]]], "float32"), out_name="logits")
    top = classify(ml, count=1)
    assert top[0].class_name == "car"


def test_classification_unlabelled_class_uses_index():
    top = classify(cls_ml([0.0] * 99 + [1.0], n=100), count=1)
    assert top[0].class_name == "99" and top[0].confidence == pytest.approx(1.0)


def test_classification_keeps_scores_below_threshold():
    assert len(classify(cls_ml([[0.25] * 4]), count=4)) == 4


def test_properties_reflect_model():
    assert serve(lambda svc: svc.get_properties()).detections_supported
    p = serve(lambda svc: svc.get_properties(), ml=cls_ml([[0.5, 0.5, 0, 0]]))
    assert p.classifications_supported and not p.detections_supported
    p = serve(lambda svc: svc.get_properties())
    assert not p.classifications_supported


def test_wrong_task_raises():
    with pytest.raises(ValueError, match="detections"):
        serve(lambda svc: svc.get_classifications(png(32, 32), 1))
    with pytest.raises(ValueError, match="classifications"):
        serve(lambda svc: svc.get_detections(png(32, 32)), ml=cls_ml([[1.0, 0, 0, 0]]))


def test_capture_all_returns_classifications():
    cam = fake_camera(images=[jpeg_image(64, 48)])
    result = serve(
        lambda svc: svc.capture_all_from_camera("cam", return_classifications=True),
        ml=cls_ml([[0.1, 0.2, 0.6, 0.1]]),
        deps={Camera.get_resource_name("cam"): cam},
    )
    assert [c.class_name for c in result.classifications] == ["car"]


def test_get_classifications_from_camera():
    cam = fake_camera(images=[jpeg_image(64, 48)])
    top = serve(
        lambda svc: svc.get_classifications_from_camera("cam", 2),
        ml=cls_ml([[0.1, 0.2, 0.6, 0.1]]),
        deps={Camera.get_resource_name("cam"): cam},
    )
    assert len(top) == 2


def test_capture_all_skips_unsupported_task():
    image = jpeg_image(64, 48)
    cam = fake_camera(images=[image])
    result = serve(
        lambda svc: svc.capture_all_from_camera(
            "cam", return_image=True, return_detections=True, return_classifications=True
        ),
        deps={Camera.get_resource_name("cam"): cam},
    )
    assert result.image is image and len(result.detections) == 1 and not result.classifications
