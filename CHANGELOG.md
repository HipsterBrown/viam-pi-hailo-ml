# Changelog

## 0.2.0

- Support Raspberry Pi OS Trixie as well as Bookworm.
- Update viam-sdk to 0.86.1.
- Drop the OpenCV dependency; images are prepared with Pillow.
- `setup.sh` checks that the apt-installed Hailo prerequisites are present and rebuilds the venv on every run.
- The default model is now chosen by chip. A Hailo-8 with no `model` set now uses `yolov8s_h8` (it used `yolov8s_h8l` before).
- Removed `resnet_v1_50_h8l` and `scrfd_2.5g_h8l`; they never returned detections.
- Clear errors for a chip/model mismatch and for unrecognized model output.
