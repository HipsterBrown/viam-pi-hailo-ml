import asyncio
import os
import subprocess
from typing import ClassVar, List, Literal, Mapping, Optional, Self, Sequence, Tuple, cast

from viam.components.camera import Camera
from viam.logging import getLogger
from viam.media.video import CameraMimeType, ViamImage
from viam.media.utils.pil import viam_to_pil_image
from viam.proto.app.robot import ComponentConfig
from viam.proto.common import PointCloudObject, ResourceName
from viam.proto.service.vision import Classification, Detection, Detection3D
from viam.resource.base import ResourceBase
from viam.resource.easy_resource import EasyResource
from viam.resource.types import Model, ModelFamily
from viam.services.vision import Vision, CaptureAllResult
from viam.utils import ValueTypes, struct_to_dict

from picamera2.devices import Hailo


from pydantic import BaseModel, Field

import numpy as np
from PIL import Image

LOGGER = getLogger(__name__)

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
DEFAULT_MODELS = {
    "HAILO8L": "yolov8s_h8l",
    "HAILO8": "yolov8s_h8",
    "HAILO10H": "yolov8m_h10",
}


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


class VisionConfig(BaseModel):
    model: Optional[Literal[tuple(MODEL_FAMILIES)]] = None
    camera_name: Optional[str] = None
    labels_path: str = Field(default="assets/coco.txt")
    default_minimum_confidence: float = Field(le=1.0, ge=0.0, default=0.50)


class HailoRT(Vision, EasyResource):
    MODEL: ClassVar[Model] = Model(ModelFamily("hipsterbrown", "vision"), "hailo-rt")

    @classmethod
    def new(
        cls, config: ComponentConfig, dependencies: Mapping[ResourceName, ResourceBase]
    ) -> Self:
        self = super().new(config, dependencies)
        self.reconfigure(config, dependencies)
        return self

    @classmethod
    def validate_config(
        cls, config: ComponentConfig
    ) -> Tuple[Sequence[str], Sequence[str]]:
        camera_name = VisionConfig(**struct_to_dict(config.attributes)).camera_name
        return ([camera_name] if camera_name else []), []

    def reconfigure(
        self, config: ComponentConfig, dependencies: Mapping[ResourceName, ResourceBase]
    ):
        self._infer_lock = asyncio.Lock()
        self._close_hailo()
        self.DEPS = dependencies
        attrs = struct_to_dict(config.attributes)
        unknown = sorted(set(attrs) - set(VisionConfig.model_fields))
        if unknown:
            LOGGER.warning(f"ignoring unknown config attributes: {', '.join(unknown)}")
        self.config = VisionConfig(**attrs)

        with open(self.config.labels_path, "r") as f:
            self.labels = f.read().splitlines()

        arch = (hailo_architecture() or "").upper() or None
        if arch is None:
            LOGGER.warning(
                "could not detect Hailo architecture; skipping the model/chip check"
                + ("" if self.config.model else "; using yolov8s_h8l")
            )
        else:
            LOGGER.info(f"detected Hailo architecture {arch}")
        model = resolve_model(self.config.model, arch)
        self.model_path = f"{MODELS_DIR}/{model}.hef"
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(
                f"{self.model_path} not found; install the hailo-models package"
            )
        self.threshold = self.config.default_minimum_confidence
        self.hailo = Hailo(self.model_path)

    async def get_camera_image(self, camera_name: str) -> ViamImage:
        camera = cast(Camera, self.DEPS.get(Camera.get_resource_name(camera_name)))
        if camera is None:
            raise ValueError(
                f"camera {camera_name} is not available to this service; set camera_name or add it to depends_on"
            )
        images, _ = await camera.get_images()
        supported = (CameraMimeType.JPEG, CameraMimeType.PNG, CameraMimeType.VIAM_RGBA)
        for image in images:
            if image.mime_type in supported:
                return image
        raise ValueError(
            f"camera {camera_name} returned no JPEG, PNG or RGBA image; got {[str(i.mime_type) for i in images]}"
        )

    async def capture_all_from_camera(
        self,
        camera_name: str,
        return_image: bool = False,
        return_classifications: bool = False,
        return_detections: bool = False,
        return_object_point_clouds: bool = False,
        return_detections_3d: bool = False,
        *,
        extra: Optional[Mapping[str, ValueTypes]] = None,
        timeout: Optional[float] = None,
    ) -> CaptureAllResult:
        LOGGER.debug(
            f"Processing capture request for {camera_name} with arguments: return_image ({return_image}), return_classifications ({return_classifications}), return_detections ({ return_detections})"
        )
        result = CaptureAllResult()
        image = await self.get_camera_image(camera_name)
        if return_image:
            result.image = image

        if return_detections:
            result.detections = await self.get_detections(image)

        return result

    def _extract_detections(
        self, hailo_output, width, height, resized_width, resized_height
    ) -> List[Detection]:
        if not isinstance(hailo_output, (list, tuple)) or not all(
            np.size(e) == 0 or (np.ndim(e) == 2 and np.shape(e)[1] == 5)
            for e in hailo_output
        ):
            try:
                shape = np.shape(hailo_output)
            except ValueError:  # ragged list
                shape = [np.shape(e) for e in hailo_output]
            raise ValueError(
                f"unrecognized Hailo output: type {type(hailo_output).__name__}, shape {shape}"
            )

        results: List[Detection] = []
        scale = min(resized_width / width, resized_height / height)
        pad_width = (resized_width - int(width * scale)) // 2

        for class_id, detections in enumerate(hailo_output):
            for detection in detections:
                score = detection[4]
                if score >= self.threshold:
                    y0, x0, y1, x1 = detection[:4]

                    x0 = int(x0 * resized_width)
                    y0 = int(y0 * resized_height)
                    x1 = int(x1 * resized_width)
                    y1 = int(y1 * resized_height)

                    x0 = min(width, max(0, int((x0 - pad_width) / scale)))
                    y0 = min(height, max(0, int(y0 / scale)))
                    x1 = min(width, max(0, int((x1 - pad_width) / scale)))
                    y1 = min(height, max(0, int(y1 / scale)))
                    if x1 <= x0 or y1 <= y0:
                        continue

                    results.append(
                        Detection(
                            x_min=x0,
                            y_min=y0,
                            x_max=x1,
                            y_max=y1,
                            confidence=score,
                            class_name=(
                                self.labels[class_id]
                                if class_id < len(self.labels)
                                else str(class_id)
                            ),
                        )
                    )

        return results

    def _preprocess_image(self, image: ViamImage) -> tuple[np.ndarray, int, int, int, int]:
        input_height, input_width, _ = self.hailo.get_input_shape()
        pil_image = viam_to_pil_image(image).convert("RGB")
        image_width, image_height = pil_image.size
        scale = min(input_width / image_width, input_height / image_height)
        new_width = int(image_width * scale)
        new_height = int(image_height * scale)

        LOGGER.debug(
            f"Input size: ({input_width, input_height}), Image size: ({image_height, image_width})"
        )
        resized = pil_image.resize((new_width, new_height), Image.BICUBIC)
        canvas = Image.new("RGB", (input_width, input_height))
        canvas.paste(resized, ((input_width - new_width) // 2, 0))
        frame = np.ascontiguousarray(np.asarray(canvas)[:, :, ::-1])  # RGB -> BGR

        return frame, image_width, image_height, input_width, input_height

    async def get_detections_from_camera(
        self,
        camera_name: str,
        *,
        extra: Optional[Mapping[str, ValueTypes]] = None,
        timeout: Optional[float] = None,
    ) -> List[Detection]:
        return await self.get_detections(await self.get_camera_image(camera_name))

    async def get_detections(
        self,
        image: ViamImage,
        *,
        extra: Optional[Mapping[str, ValueTypes]] = None,
        timeout: Optional[float] = None,
    ) -> List[Detection]:
        async with self._infer_lock:
            # ponytail: a timed-out run keeps its worker thread; the next call can overlap it. Fine unless the driver hangs repeatedly. close() may then free the device under the still-running thread, and hailo.close() blocks the loop if the driver is hung.
            try:
                return await asyncio.wait_for(
                    asyncio.to_thread(self._detect, image), INFERENCE_TIMEOUT_S
                )
            except TimeoutError:
                raise TimeoutError(
                    f"Hailo inference timed out after {INFERENCE_TIMEOUT_S:g} s"
                ) from None

    def _detect(self, image: ViamImage) -> List[Detection]:
        frame, width, height, input_width, input_height = self._preprocess_image(image)
        results = self.hailo.run(frame)
        if len(results) == 1:
            results = results[0]
        return self._extract_detections(results, width, height, input_width, input_height)

    async def get_classifications_from_camera(
        self,
        camera_name: str,
        count: int,
        *,
        extra: Optional[Mapping[str, ValueTypes]] = None,
        timeout: Optional[float] = None,
    ) -> List[Classification]:
        raise NotImplementedError()

    async def get_classifications(
        self,
        image: ViamImage,
        count: int,
        *,
        extra: Optional[Mapping[str, ValueTypes]] = None,
        timeout: Optional[float] = None,
    ) -> List[Classification]:
        raise NotImplementedError()

    async def get_detections_3d(
        self,
        camera_name: str,
        *,
        extra: Optional[Mapping[str, ValueTypes]] = None,
        timeout: Optional[float] = None,
    ) -> List[Detection3D]:
        raise NotImplementedError()

    async def get_object_point_clouds(
        self,
        camera_name: str,
        *,
        extra: Optional[Mapping[str, ValueTypes]] = None,
        timeout: Optional[float] = None,
    ) -> List[PointCloudObject]:
        raise NotImplementedError()

    async def get_properties(
        self,
        *,
        extra: Optional[Mapping[str, ValueTypes]] = None,
        timeout: Optional[float] = None,
    ) -> Vision.Properties:
        properties = Vision.Properties()
        properties.object_point_clouds_supported = False
        properties.detections_supported = True
        properties.classifications_supported = False
        return properties

    def _close_hailo(self):
        hailo = getattr(self, "hailo", None)
        try:
            if hailo is not None:
                hailo.close()
        finally:
            self.hailo = None

    async def close(self):
        acquired = False
        try:
            await asyncio.wait_for(self._infer_lock.acquire(), INFERENCE_TIMEOUT_S)
            acquired = True
        except TimeoutError:
            LOGGER.warning("inference still running at close; closing Hailo anyway")
        try:
            self._close_hailo()
        finally:
            if acquired:
                self._infer_lock.release()
