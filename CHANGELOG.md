# Changelog

## 0.3.0

- New `hipsterbrown:pi-hailo-ml:hailo-mlmodel` ML model service: run any Hailo HEF (`model_path` or `model`) with `infer()`, with `label_path` and tensor metadata.
- The vision service decodes through an ML model service. New optional `mlmodel_name` attribute; configs without it keep working through an internal ML model service.
- Classification models are supported (`get_classifications`); `capture_all` skips the task the model does not support.
- New vision attributes `color_order` (`bgr` or `rgb`) and `resize_mode` (`letterbox_top`, `letterbox_center`, `stretch`); defaults match 0.2.0.
- `python3-picamera2` is no longer required; setup no longer checks for it.

## 0.2.0

- Support Raspberry Pi OS Trixie as well as Bookworm.
- Update viam-sdk to 0.86.1.
- Drop the OpenCV dependency; images are prepared with Pillow.
- `setup.sh` checks that the apt-installed Hailo prerequisites are present and rebuilds the venv on every run.
- The default model is now chosen by chip. A Hailo-8 with no `model` set now uses `yolov8s_h8` (it used `yolov8s_h8l` before).
- Removed `resnet_v1_50_h8l` and `scrfd_2.5g_h8l`; they never returned detections.
- Clear errors for a chip/model mismatch and for unrecognized model output.
- Camera images come from `get_images()`: the first JPEG, PNG or RGBA image is used.
- New optional `camera_name` attribute declares the camera dependency.
- Inference runs off the event loop with a 10 s timeout.
- Setup builds the venv with `python3 -m venv` and pip from pinned requirements (no uv on the device), and installs `python3-venv` if it is missing.
