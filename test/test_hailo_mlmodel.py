import asyncio
import time
from unittest.mock import MagicMock

import numpy as np
import pytest
from pydantic import ValidationError
from viam.proto.app.robot import ComponentConfig
from viam.services.mlmodel.utils import flat_tensors_to_ndarrays, ndarrays_to_flat_tensors
from viam.utils import dict_to_struct, struct_to_dict

import hailo_mlmodel as hm
import hailo_runtime as rt
from hailo_mlmodel import HailoMLModel, MLModelConfig

NMS = np.array([[0.1, 0.2, 0.3, 0.4, 0.9, 1.0]], np.float32)


@pytest.fixture(autouse=True)
def env(monkeypatch, tmp_path):
    monkeypatch.setattr(rt, "hailo_architecture", MagicMock(return_value="HAILO8"))
    monkeypatch.setattr(rt, "hef_architecture", MagicMock(return_value="HAILO8"))
    for name in rt.MODEL_FAMILIES:
        (tmp_path / f"{name}.hef").touch()
    monkeypatch.setattr(rt, "MODELS_DIR", str(tmp_path))
    # services here are never closed; don't leak the shared device into other tests
    monkeypatch.setattr(rt, "_device", None)
    monkeypatch.setattr(rt, "_device_refs", 0)


@pytest.fixture
def hef(fake_hailo, tmp_path):
    def add(path):
        fake_hailo.add_hef(
            path,
            inputs=[("input", (640, 640, 3), np.uint8)],
            outputs=[("nms", (80, 5, 100), np.float32, True), ("feat", (4,), np.uint8, False)],
            quant={"feat": (0.5, 3.0)},
            results={"nms": [np.zeros((0, 5), np.float32)] * 80, "feat": np.ones(4, np.uint8)},
        )
        return str(path)

    for name in rt.MODEL_FAMILIES:
        add(tmp_path / f"{name}.hef")
    return add


def make(attrs, name="ml"):
    return HailoMLModel.new(ComponentConfig(name=name, attributes=dict_to_struct(attrs)), {})


def test_config_rejects_model_and_model_path():
    with pytest.raises(ValidationError):
        MLModelConfig(model="yolov8s_h8", model_path="/x.hef")


def test_validate_config_returns_two_lists():
    assert HailoMLModel.validate_config(ComponentConfig(name="ml")) == ([], [])


def test_unknown_config_keys_warn(hef, monkeypatch):
    log = MagicMock()
    monkeypatch.setattr(hm, "LOGGER", log)
    make({"modle": "x"})
    assert "modle" in log.warning.call_args.args[0]


def test_builtin_default_by_chip(hef, fake_hailo, tmp_path):
    svc = make({})
    assert svc.hef_path == f"{tmp_path}/yolov8s_h8.hef"


def test_model_path_chip_mismatch(hef, monkeypatch, tmp_path):
    monkeypatch.setattr(rt, "hailo_architecture", MagicMock(return_value="HAILO8L"))
    path = hef(tmp_path / "custom.hef")
    (tmp_path / "custom.hef").touch()
    with pytest.raises(ValueError, match=f"model {path} is built for h8, but this device is HAILO8L"):
        make({"model_path": path})


def test_model_path_missing_file(hef, tmp_path):
    with pytest.raises(FileNotFoundError, match="nope.hef"):
        make({"model_path": str(tmp_path / "nope.hef")})


def test_labels_txt_beside_model_path_is_used(hef, tmp_path):
    d = tmp_path / "m"
    d.mkdir()
    path = hef(d / "custom.hef")
    (d / "custom.hef").touch()
    (d / "labels.txt").touch()
    assert make({"model_path": path}).labels_path == str(d / "labels.txt")
    assert make({"model_path": path, "label_path": "/l.txt"}).labels_path == "/l.txt"
    (d / "labels.txt").unlink()
    assert make({"model_path": path}).labels_path is None


def test_builtin_labels_default_to_coco(hef):
    assert make({}).labels_path == "assets/coco.txt"


def test_metadata_describes_tensors(hef, tmp_path):
    md = asyncio.run(make({}, name="ml").metadata())
    assert md.name == "ml" and md.type == "hailo" and md.description == f"{tmp_path}/yolov8s_h8.hef"
    (i,) = md.input_info
    assert (i.name, i.data_type, list(i.shape)) == ("input", "uint8", [640, 640, 3])
    nms, feat = md.output_info
    assert list(nms.shape) == [-1, 6] and nms.data_type == "float32"
    e = struct_to_dict(nms.extra)
    assert e["format"] == "hailo_nms" and e["labels"] == "assets/coco.txt" and "quantization" not in e
    assert struct_to_dict(feat.extra)["quantization"] == {"scale": 0.5, "zero_point": 3.0}
    assert "format" not in struct_to_dict(feat.extra)


def test_infer_passes_through(hef, fake_hailo):
    fake_hailo.hefs[next(k for k in fake_hailo.hefs if k.endswith("yolov8s_h8.hef"))].results["nms"] = [NMS[:, :5]] + [np.zeros((0, 5), np.float32)] * 79
    out = asyncio.run(make({}).infer({"input": np.zeros((640, 640, 3), np.uint8)}))
    assert out["nms"].shape == (1, 6) and out["nms"][0, 5] == 0
    assert out["feat"].tolist() == [1, 1, 1, 1]


def test_empty_nms_survives_flat_tensor_round_trip(hef):
    out = asyncio.run(make({}).infer({"input": np.zeros((640, 640, 3), np.uint8)}))
    back = flat_tensors_to_ndarrays(ndarrays_to_flat_tensors({"nms": out["nms"]}))["nms"]
    assert back.shape == (0, 6) and back.dtype == np.float32


def test_infer_timeout(hef, monkeypatch):
    svc = make({})
    monkeypatch.setattr(rt, "INFERENCE_TIMEOUT_S", 0.05)
    svc.model.infer = lambda t: time.sleep(0.3)
    with pytest.raises(TimeoutError, match="Hailo inference timed out after 0.05 s"):
        asyncio.run(svc.infer({}))


def test_close_releases_model(hef, fake_hailo):
    svc = make({})
    asyncio.run(svc.close())
    assert fake_hailo.released == 1
    with pytest.raises(RuntimeError, match="closed"):
        svc.model.infer({})
