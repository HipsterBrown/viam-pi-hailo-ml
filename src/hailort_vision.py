import asyncio
from typing import ClassVar, List, Literal, Mapping, NamedTuple, Optional, Self, Sequence, Tuple, cast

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
from viam.services.mlmodel import MLModel
from viam.services.vision import Vision, CaptureAllResult
from viam.utils import ValueTypes, dict_to_struct, struct_to_dict

import hailo_runtime as rt
from hailo_mlmodel import HailoMLModel

from pydantic import BaseModel, Field, model_validator

import numpy as np
from PIL import Image

LOGGER = getLogger(__name__)


class VisionConfig(BaseModel):
    model: Optional[Literal[tuple(rt.MODEL_FAMILIES)]] = None
    mlmodel_name: Optional[str] = None
    camera_name: Optional[str] = None
    labels_path: str = Field(default="assets/coco.txt")
    default_minimum_confidence: float = Field(le=1.0, ge=0.0, default=0.50)
    color_order: Literal["bgr", "rgb"] = "bgr"
    resize_mode: Literal["letterbox_top", "letterbox_center", "stretch"] = "letterbox_top"

    @model_validator(mode="after")
    def _one_source(self):
        if self.model and self.mlmodel_name:
            raise ValueError("set either model or mlmodel_name, not both")
        return self


class Letterbox(NamedTuple):
    """Maps normalised boxes on the model input back to pixels of the source image."""

    width: int
    height: int
    scale_x: float
    scale_y: float
    pad_x: int
    pad_y: int
    input_width: int
    input_height: int


class Plan(NamedTuple):
    input_name: str
    height: int
    width: int
    dtype: np.dtype
    batched: bool
    nms_name: Optional[str]  # set for detection models
    labels: List[str]
    cls_name: Optional[str] = None  # set for classification models
    quant: Optional[dict] = None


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
        cfg = VisionConfig(**struct_to_dict(config.attributes))
        return [n for n in (cfg.camera_name, cfg.mlmodel_name) if n], []

    def reconfigure(
        self, config: ComponentConfig, dependencies: Mapping[ResourceName, ResourceBase]
    ):
        self.DEPS = dependencies
        attrs = struct_to_dict(config.attributes)
        unknown = sorted(set(attrs) - set(VisionConfig.model_fields))
        if unknown:
            LOGGER.warning(f"ignoring unknown config attributes: {', '.join(unknown)}")
        self.config = VisionConfig(**attrs)
        self.threshold = self.config.default_minimum_confidence

        self._shim = None
        if self.config.mlmodel_name:
            self.mlmodel = dependencies[MLModel.get_resource_name(self.config.mlmodel_name)]
        else:
            shim = {"label_path": self.config.labels_path}
            if self.config.model:
                shim["model"] = self.config.model
            self.mlmodel = self._shim = HailoMLModel.new(
                ComponentConfig(name=f"{config.name}-mlmodel", attributes=dict_to_struct(shim)), {}
            )
        self._ready = asyncio.get_running_loop().create_task(self._load_plan())
        self._ready.add_done_callback(self._log_plan_error)

    @staticmethod
    def _log_plan_error(task: "asyncio.Task"):
        if not task.cancelled() and task.exception():
            LOGGER.error(f"cannot use the ML model service: {task.exception()}")

    async def _load_plan(self) -> Plan:
        md = await self.mlmodel.metadata()
        if md.type != "hailo":
            raise ValueError(f"ML model service has type {md.type!r}, expected 'hailo'")
        if len(md.input_info) != 1:
            raise ValueError(
                f"expected a model with one input, found {len(md.input_info)}: {[i.name for i in md.input_info]}"
            )
        outputs = {o.name: struct_to_dict(o.extra) for o in md.output_info}
        nms = [n for n, e in outputs.items() if e.get("format") == "hailo_nms"]
        others = [o for o in md.output_info if o.name not in nms]
        if nms:
            name = nms[0]
        elif len(others) == 1 and (len(others[0].shape) == 1 or (len(others[0].shape) == 2 and others[0].shape[0] == 1)):
            name = others[0].name
        else:
            raise ValueError(
                f"no decodable output: expected one hailo_nms output or one (C,) / (1, C) classification output, found {[(o.name, list(o.shape)) for o in md.output_info]}"
            )
        inp = md.input_info[0]
        shape = tuple(inp.shape)
        if len(shape) not in (3, 4):
            raise ValueError(f"unsupported input shape {shape} for {inp.name}")
        label_path = outputs[name].get("labels") or self.config.labels_path
        with open(label_path) as f:
            labels = f.read().splitlines()
        return Plan(
            input_name=inp.name, height=shape[-3], width=shape[-2], dtype=np.dtype(inp.data_type),
            batched=len(shape) == 4, nms_name=name if nms else None, labels=labels,
            cls_name=None if nms else name, quant=outputs[name].get("quantization"),
        )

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

        plan = await self._ready if return_detections or return_classifications else None
        if return_detections and plan.nms_name:
            result.detections = await self.get_detections(image)
        if return_classifications and plan.cls_name:
            result.classifications = await self.get_classifications(image, 1)

        return result

    def _extract_detections(self, nms, lb: Letterbox, labels: List[str]) -> List[Detection]:
        nms = np.asarray(nms)
        if nms.ndim != 2 or nms.shape[1] != 6:
            raise ValueError(f"unrecognized NMS output: shape {nms.shape}, expected (N, 6)")
        results: List[Detection] = []
        for y0, x0, y1, x1, score, class_id in nms:
            if score < self.threshold:
                continue
            x0 = min(lb.width, max(0, int((int(x0 * lb.input_width) - lb.pad_x) / lb.scale_x)))
            y0 = min(lb.height, max(0, int((int(y0 * lb.input_height) - lb.pad_y) / lb.scale_y)))
            x1 = min(lb.width, max(0, int((int(x1 * lb.input_width) - lb.pad_x) / lb.scale_x)))
            y1 = min(lb.height, max(0, int((int(y1 * lb.input_height) - lb.pad_y) / lb.scale_y)))
            if x1 <= x0 or y1 <= y0:
                continue
            class_id = int(class_id)
            results.append(
                Detection(
                    x_min=x0,
                    y_min=y0,
                    x_max=x1,
                    y_max=y1,
                    confidence=score,
                    class_name=labels[class_id] if class_id < len(labels) else str(class_id),
                )
            )
        return results

    def _preprocess_image(self, image: ViamImage, plan: Plan) -> tuple[np.ndarray, Letterbox]:
        pil_image = viam_to_pil_image(image).convert("RGB")
        w, h = pil_image.size
        iw, ih = plan.width, plan.height
        mode = self.config.resize_mode
        if mode == "stretch":
            canvas = pil_image.resize((iw, ih), Image.BICUBIC)
            lb = Letterbox(w, h, iw / w, ih / h, 0, 0, iw, ih)
        else:
            scale = min(iw / w, ih / h)
            nw, nh = int(w * scale), int(h * scale)
            canvas = Image.new("RGB", (iw, ih))
            pad_x, pad_y = (iw - nw) // 2, (ih - nh) // 2 if mode == "letterbox_center" else 0
            canvas.paste(pil_image.resize((nw, nh), Image.BICUBIC), (pad_x, pad_y))
            lb = Letterbox(w, h, scale, scale, pad_x, pad_y, iw, ih)
        frame = np.asarray(canvas)
        if self.config.color_order == "bgr":
            frame = frame[:, :, ::-1]
        if plan.batched:
            frame = frame[None]
        return np.ascontiguousarray(frame, dtype=plan.dtype), lb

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
        plan = await self._ready
        if plan.nms_name is None:
            raise ValueError("this model supports classifications, not detections")
        frame, lb = await asyncio.to_thread(self._preprocess_image, image, plan)
        out = await self.mlmodel.infer({plan.input_name: frame}, timeout=rt.INFERENCE_TIMEOUT_S)
        return self._extract_detections(out[plan.nms_name], lb, plan.labels)

    async def get_classifications_from_camera(
        self,
        camera_name: str,
        count: int,
        *,
        extra: Optional[Mapping[str, ValueTypes]] = None,
        timeout: Optional[float] = None,
    ) -> List[Classification]:
        return await self.get_classifications(await self.get_camera_image(camera_name), count)

    async def get_classifications(
        self,
        image: ViamImage,
        count: int,
        *,
        extra: Optional[Mapping[str, ValueTypes]] = None,
        timeout: Optional[float] = None,
    ) -> List[Classification]:
        plan = await self._ready
        if plan.cls_name is None:
            raise ValueError("this model supports detections, not classifications")
        frame, _ = await asyncio.to_thread(self._preprocess_image, image, plan)
        out = await self.mlmodel.infer({plan.input_name: frame}, timeout=rt.INFERENCE_TIMEOUT_S)
        scores = np.asarray(out[plan.cls_name], np.float64).reshape(-1)
        if plan.quant:
            scores = (scores - plan.quant["zero_point"]) * plan.quant["scale"]
        if not ((scores >= 0).all() and (scores <= 1).all() and abs(scores.sum() - 1) <= 0.01):
            e = np.exp(scores - scores.max())
            scores = e / e.sum()
        return [
            Classification(class_name=plan.labels[i] if i < len(plan.labels) else str(i), confidence=float(scores[i]))
            for i in np.argsort(-scores)[:count]
        ]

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
        plan = await self._ready
        properties.detections_supported = plan.nms_name is not None
        properties.classifications_supported = plan.cls_name is not None
        return properties

    async def close(self):
        self._ready.cancel()
        if self._shim is not None:
            await self._shim.close()
