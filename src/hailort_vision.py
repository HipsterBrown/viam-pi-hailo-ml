import os
import subprocess
from functools import lru_cache
from typing import ClassVar, List, Literal, Mapping, Optional, Self, Sequence, Tuple, cast

from viam.components.camera import Camera
from viam.logging import getLogger
from viam.media.video import ViamImage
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

try:
    from picamera2.devices import hailo_architecture
except ImportError:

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


from pydantic import BaseModel, Field

import numpy as np
from PIL import Image

LOGGER = getLogger(__name__)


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
_ARCH: Optional[str] = None


def get_architecture() -> Optional[str]:
    global _ARCH
    if _ARCH is None:
        raw = hailo_architecture()
        if raw:
            _ARCH = raw.strip().upper()
    return _ARCH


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
    model: Optional[
        Literal[
            "yolov6n_h8",
            "yolov8s_h8",
            "yolov6n_h8l",
            "yolov8s_h8l",
            "yolox_s_leaky_h8l_rpi",
            "yolov8m_h10",
            "yolov11m_h10",
        ]
    ] = None
    labels_path: str = Field(default="assets/coco.txt")
    default_minimum_confidence: float = Field(le=1.0, ge=0.0, default=0.50)


class HailoRT(Vision, EasyResource):
    MODEL: ClassVar[Model] = Model(ModelFamily("hipsterbrown", "vision"), "hailo-rt")

    @classmethod
    def new(
        cls, config: ComponentConfig, dependencies: Mapping[ResourceName, ResourceBase]
    ) -> Self:
        """This method creates a new instance of this Vision service.
        The default implementation sets the name from the `config` parameter and then calls `reconfigure`.

        Args:
            config (ComponentConfig): The configuration for this resource
            dependencies (Mapping[ResourceName, ResourceBase]): The dependencies (both implicit and explicit)

        Returns:
            Self: The resource
        """
        self = super().new(config, dependencies)
        self.reconfigure(config, dependencies)
        return self

    @classmethod
    def validate_config(
        cls, config: ComponentConfig
    ) -> Tuple[Sequence[str], Sequence[str]]:
        """This method allows you to validate the configuration object received from the machine,
        as well as to return any implicit dependencies based on that `config`.

        Args:
            config (ComponentConfig): The configuration for this resource

        Returns:
            Tuple[Sequence[str], Sequence[str]]: Required and optional implicit dependencies
        """
        VisionConfig(**struct_to_dict(config.attributes))
        return [], []

    def reconfigure(
        self, config: ComponentConfig, dependencies: Mapping[ResourceName, ResourceBase]
    ):
        """This method allows you to dynamically update your service when it receives a new `config` object.

        Args:
            config (ComponentConfig): The new configuration
            dependencies (Mapping[ResourceName, ResourceBase]): Any dependencies (both implicit and explicit)
        """
        self._close_hailo()
        self.DEPS = dependencies
        self.config = VisionConfig(**struct_to_dict(config.attributes))

        with open(self.config.labels_path, "r") as f:
            self.labels = f.read().splitlines()

        arch = get_architecture()
        if arch is None:
            LOGGER.warning("could not detect Hailo architecture; assuming Hailo-8L")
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
        camera_resource = self.DEPS.get(Camera.get_resource_name(camera_name))
        camera = cast(Camera, camera_resource)
        images, _ = await camera.get_images()
        if not images:
            raise ValueError(f"camera {camera_name} returned no images")
        return images[0]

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
        properties = await self.get_properties()
        result = CaptureAllResult()
        image = await self.get_camera_image(camera_name)
        if return_image:
            result.image = image

        if return_detections and properties.detections_supported:
            result.detections = await self.get_detections(image)

        if return_classifications and properties.classifications_supported:
            result.classifications = await self.get_classifications(image, 1)

        return result

    def _get_label_for_index(self, index: int) -> str:
        labels = self._get_labels(self.config.labels_path)
        return labels[index]

    @lru_cache
    def _get_labels(self, _labels_path: str) -> List[str]:
        """labels_path is used to break the cache if the configuration changes"""
        labels = self.labels
        return labels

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
                if len(detection) == 0:
                    continue

                score = detection[4]
                if score >= self.threshold:
                    y0, x0, y1, x1 = detection[:4]

                    x0 = int(x0 * resized_width)
                    y0 = int(y0 * resized_height)
                    x1 = int(x1 * resized_width)
                    y1 = int(y1 * resized_height)

                    x0 = max(0, int((x0 - pad_width) / scale))
                    y0 = max(0, int(y0 / scale))
                    x1 = min(width, int((x1 - pad_width) / scale))
                    y1 = min(height, int(y1 / scale))

                    results.append(
                        Detection(
                            x_min=x0,
                            y_min=y0,
                            x_max=x1,
                            y_max=y1,
                            confidence=score,
                            class_name=self._get_label_for_index(class_id),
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
        processed_image, og_width, og_height, input_width, input_height = (
            self._preprocess_image(image)
        )
        results = self.hailo.run(processed_image)
        del processed_image
        if len(results) == 1:
            results = results[0]

        detections = self._extract_detections(
            results, og_width, og_height, input_width, input_height
        )
        return detections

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
        if hailo is not None:
            hailo.close()
        self.hailo = None

    async def close(self):
        self._close_hailo()
