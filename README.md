# `pi-hailo-ml` module

This [module](https://docs.viam.com/registry/modular-resources/) implements the [`rdk:service:vision`](https://docs.viam.com/appendix/apis/services/vision/) and [`rdk:service:mlmodel`](https://docs.viam.com/appendix/apis/services/mlmodel/) APIs for the [Raspberry Pi AI Kit](https://www.raspberrypi.com/documentation/accessories/ai-kit.html#ai-kit) and [Raspberry Pi AI HAT+](https://www.raspberrypi.com/documentation/accessories/ai-hat-plus.html#ai-hat-plus).

With this model, you can perform efficient AI inferencing, such as real-time object detection, while using minimum CPU resources compared to inferencing directly on the CPU.

## Requirements

This module needs a Raspberry Pi 5 with one of these Hailo accelerators, running 64-bit Raspberry Pi OS Bookworm or Trixie:

| Board | Chip | Supported |
| ----- | ---- | --------- |
| AI Kit | Hailo-8L | Yes |
| AI HAT+ (13 TOPS) | Hailo-8L | Yes |
| AI HAT+ (26 TOPS) | Hailo-8 | Yes |
| AI HAT+ 2 | Hailo-10H | Coming in 0.2.1 |

The same apt packages are used on Bookworm and Trixie. Install them and reboot:

```console
sudo apt update
sudo apt install dkms
sudo apt install hailo-all hailo-models python3-venv
sudo reboot
```

After the reboot, check that the module can see the chip:

```console
hailortcli fw-control identify
```

`python3-picamera2` is no longer needed.

The module's setup step installs `python3-venv` itself if it is missing, but no other apt packages. If another prerequisite is missing, setup stops and tells you which one.

## Configure your pi-hailo-ml Vision service

Navigate to the [**CONFIGURE** tab](https://docs.viam.com/configure/) of your [machine](https://docs.viam.com/fleet/machines/) in the [Viam app](https://app.viam.com/).
[Add `hipsterbrown:pi-hailo-ml` to your machine](https://docs.viam.com/configure/#services).

### Attributes

The following attributes are available for `hipsterbrown:vision:hailo-rt` vision service:

| Name    | Type   | Required?    | Default | Description |
| ------- | ------ | ------------ | ------- | ----------- |
| `camera_name` | string | Optional | none | Name of the camera to read images from. Set it, or add the camera to `depends_on`, to use the `*_from_camera` calls |
| `mlmodel_name` | string | Optional | none | Name of a `hipsterbrown:pi-hailo-ml:hailo-mlmodel` service to decode. Must be this module's service. The vision service waits for it to start. Not allowed together with `model` |
| `model` | string * | Optional     | chosen by chip (see below) | Which pre-compiled ML model to use (when `mlmodel_name` is not set) |
| `labels_path` | string | Optional | 'assets/coco.txt' | Path to plain text file with the list of associated image labels for the model |
| `color_order` | string | Optional | `bgr` | `bgr` or `rgb`: channel order the model expects |
| `resize_mode` | string | Optional | `letterbox_top` | `letterbox_top`, `letterbox_center` or `stretch`: how images are fitted to the model input |
| `default_minimum_confidence` | number | Optional | 0.50 | Number between 0 and 1 as a minimum percentage of confidence for the returned outputs from the model |

_* This value must be one of the pre-compiled models for your chip, see below._

**Model Selection:**

If you leave `model` out, the module detects the chip and picks a default:

| Chip | Default model |
| ---- | ------------- |
| Hailo-8L | `yolov8s_h8l` |
| Hailo-8 | `yolov8s_h8` |
| Hailo-10H | `yolov8m_h10` (0.2.1) |

You can set `model` to any other model built for your chip. Models come from the `hailo-models` package. Learn more in the [Hailo Model Zoo](https://github.com/hailo-ai/hailo_model_zoo).

- Hailo-8 (`h8`): `yolov6n_h8`, `yolov8s_h8`
- Hailo-8L (`h8l`): `yolov6n_h8l`, `yolov8s_h8l`, `yolox_s_leaky_h8l_rpi`
- Hailo-10H (`h10`): `yolov8m_h10`, `yolov11m_h10` (0.2.1)

Hailo-8L models also run on a Hailo-8. Hailo-8 models do not run on a Hailo-8L.

### Example configuration

```json
{
    "model": "yolox_s_leaky_h8l_rpi"
}
```

Detections are returned sorted by score, highest first.

To use your own model, or to share one model between services, pair the vision service with the ML model service below:

```json
{
    "mlmodel_name": "my-hailo-model",
    "camera_name": "my-camera",
    "color_order": "rgb"
}
```

Configs without `mlmodel_name` keep working as before: the vision service creates its own model from `model` and `labels_path`.

Detection models return detections. Classification models return classifications via `get_classifications`. `capture_all` skips whichever task the model does not support. A classification model without `labels` in its metadata falls back to the vision `labels_path`, which defaults to the COCO labels, so set `label_path` on the ML model service (or `labels_path` on the vision service) for classifiers.

## Configure the Hailo ML model service

Add the `hipsterbrown:pi-hailo-ml:hailo-mlmodel` service (`rdk:service:mlmodel`) to run a Hailo HEF model and call it with `infer()`. Inputs must already be the model's size and dtype; the service does no resizing or conversion, and a wrong name, shape or dtype raises a `ValueError` naming what the model expects.

### Attributes

| Name | Type | Required? | Default | Description |
| ---- | ---- | --------- | ------- | ----------- |
| `model_path` | string | Optional | none | Path to a `.hef` file, for example `${packages.ml_model.<name>}/model.hef` |
| `model` | string | Optional | chosen by chip | A pre-compiled model name from `hailo-models` (see above). Not allowed together with `model_path` |
| `label_path` | string | Optional | see below | Path to a text file with one label per line |

Labels are looked up in this order: `label_path`; for `model_path`, a `labels.txt` next to the `.hef`; for `model`, `assets/coco.txt`. With `model_path` and neither, there are no labels.

### Example configuration

Using a model from the Viam registry:

```json
{
    "model_path": "${packages.ml_model.my-hef-model}/model.hef",
    "label_path": "${packages.ml_model.my-hef-model}/labels.txt"
}
```

### Metadata conventions

`metadata()` reports `type` `hailo`. Per-tensor `extra` fields:

- `format`: `hailo_nms` on NMS outputs. These are flattened to a float32 `(N, 6)` tensor of `y_min, x_min, y_max, x_max, score, class_id`, normalised 0 to 1 and sorted by score. Shape is `(-1, 6)`; an empty result is `(0, 6)`.
- `quantization`: `{"scale", "zero_point"}` on quantized tensors. Other outputs keep their native dtype.
- `labels`: on outputs, a file path on the machine running the module, not the label contents.

### Next steps

Compile other ML models you've trained or found from a model zoo like [HuggingFace](https://huggingface.co/models?pipeline_tag=image-classification&sort=trending). https://github.com/hailo-ai/hailo-rpi5-examples?tab=readme-ov-file#hailo-dataflow-compiler-dfc

_Guide coming soon._

Add support for custom model paths to use any supported models from the [Hailo Model Zoo](https://github.com/hailo-ai/hailo_model_zoo).

## Troubleshooting

**Setup stops with `missing: ...`**

Setup checks for `hailo_platform`, `python3-venv` (installed automatically if missing) and `/usr/share/hailo-models`. Each missing item is printed on its own `missing:` line. Install the packages, then restart viam-server (`sudo systemctl restart viam-agent`) or use the machine's restart in the Viam app:

```console
sudo apt install hailo-all hailo-models python3-venv
```

**`Hailo-10H support is coming in 0.2.1`**

You have an AI HAT+ 2 (Hailo-10H), which 0.2.0 does not support yet. Use an AI HAT+ (Hailo-8/8L), or wait for 0.2.1.

**`<path>.hef not found; install the hailo-models package`**

The model file is missing from `/usr/share/hailo-models`. Run `sudo apt install hailo-models`, then restart the module.

**`Unable to locate package hailo-all`**

Run `sudo apt update` and try again. This is common on a fresh Trixie install.

**`model <name> is built for <family>, but this device is <chip>`**

The configured `model` does not match the chip in your board. Remove `model` to use the default for your chip, or pick one from the list above.

**`no decodable output` (vision service logs)**

The ML model service named by `mlmodel_name` returned something the vision service cannot decode. It needs one input and either one `hailo_nms` output or one classification output. Every vision call raises the same error until it is fixed. Also check that `mlmodel_name` names a `hipsterbrown:pi-hailo-ml:hailo-mlmodel` service, not another ML model service.

**Mis-matching Hailo firmware and drivers**

If you see an error related to the Hailo firmware (`hailofw` or `hailo-dkms`) version not matching the runtime drivers (`hailort` or `python3-hailort`), install the correct version of the software from the [Hailo Developer Zone](https://hailo.ai/developer-zone/software-downloads/).
You should search for "Vision Processors", selecting the following form options:

- "Archive" instead of "Latest releases"
- "HailoRT" in "Software Sub-Package"
- "ARM64" for "Architecture"
- "Linux" for "OS"
- Whichever Python version is on your device, 3.11 on Bookworm, 3.13 on Trixie

Download the "HailoRT - PCIe driver Ubuntu package (deb)", "HailoRT - Python package (whl)", and "HailoRT - Ubuntu package (deb)" of the version you want, then copy them over to your device.

Install the `.deb` packages using `apt`:

```console
sudo apt install ./path/to/package.deb
```

Install the Python `.whl` package using the system's `pip` command:

```console
sudo python3 -m pip install ./path/to/package.whl --break-system-packages
```

The `--break-system-packages` flag is used to override the recommendation about installing packages in virtual environments and replace the system's version of the `python3-hailort` package.

You may need to remove this module from your machine configuration, save, then re-add it to use the new system packages on your device.
