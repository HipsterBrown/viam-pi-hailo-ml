import asyncio
import os
from typing import ClassVar, Dict, Literal, Mapping, Optional, Self, Sequence, Tuple

from numpy.typing import NDArray
from pydantic import BaseModel, model_validator
from viam.logging import getLogger
from viam.proto.app.robot import ComponentConfig
from viam.proto.common import ResourceName
from viam.resource.base import ResourceBase
from viam.resource.easy_resource import EasyResource
from viam.resource.types import Model, ModelFamily
from viam.services.mlmodel import Metadata, MLModel, TensorInfo
from viam.utils import ValueTypes, dict_to_struct, struct_to_dict

import hailo_runtime as rt

LOGGER = getLogger(__name__)


class MLModelConfig(BaseModel):
    model_path: Optional[str] = None
    model: Optional[Literal[tuple(rt.MODEL_FAMILIES)]] = None
    label_path: Optional[str] = None

    @model_validator(mode="after")
    def _one_source(self):
        if self.model_path and self.model:
            raise ValueError("set either model_path or model, not both")
        return self


class HailoMLModel(MLModel, EasyResource):
    MODEL: ClassVar[Model] = Model(ModelFamily("hipsterbrown", "pi-hailo-ml"), "hailo-mlmodel")

    @classmethod
    def new(
        cls, config: ComponentConfig, dependencies: Mapping[ResourceName, ResourceBase]
    ) -> Self:
        self = super().new(config, dependencies)
        self.reconfigure(config, dependencies)
        return self

    @classmethod
    def validate_config(cls, config: ComponentConfig) -> Tuple[Sequence[str], Sequence[str]]:
        return [], []

    def reconfigure(
        self, config: ComponentConfig, dependencies: Mapping[ResourceName, ResourceBase]
    ):
        self._infer_lock = asyncio.Lock()
        self._close_model()
        attrs = struct_to_dict(config.attributes)
        unknown = sorted(set(attrs) - set(MLModelConfig.model_fields))
        if unknown:
            LOGGER.warning(f"ignoring unknown config attributes: {', '.join(unknown)}")
        self.config = MLModelConfig(**attrs)
        self.name_ = config.name

        arch = (rt.hailo_architecture() or "").upper() or None
        if arch is None:
            LOGGER.warning(
                "could not detect Hailo architecture; skipping the model/chip check"
                + ("" if self.config.model or self.config.model_path else "; using yolov8s_h8l")
            )
        else:
            LOGGER.info(f"detected Hailo architecture {arch}")

        if self.config.model_path:
            self.hef_path = self.config.model_path
            if not os.path.exists(self.hef_path):
                raise FileNotFoundError(f"{self.hef_path} not found")
            rt.check_hef_arch(self.hef_path, rt.hef_architecture(self.hef_path), arch)
            beside = os.path.join(os.path.dirname(self.hef_path), "labels.txt")
            default_labels = beside if os.path.exists(beside) else None
        else:
            self.hef_path = f"{rt.MODELS_DIR}/{rt.resolve_model(self.config.model, arch)}.hef"
            if not os.path.exists(self.hef_path):
                raise FileNotFoundError(
                    f"{self.hef_path} not found; install the hailo-models package"
                )
            default_labels = "assets/coco.txt"
        self.labels_path: Optional[str] = self.config.label_path or default_labels
        self.model = rt.HailoModel(self.hef_path)

    def _info(self, spec: "rt.TensorSpec", output: bool) -> TensorInfo:
        extra: dict = {}
        if spec.quant:
            extra["quantization"] = {"scale": spec.quant[0], "zero_point": spec.quant[1]}
        if spec.nms:
            extra["format"] = "hailo_nms"
        if self.labels_path and output:
            extra["labels"] = self.labels_path
        return TensorInfo(
            name=spec.name,
            data_type=spec.dtype.name,
            shape=[-1, 6] if spec.nms else list(spec.shape),
            extra=dict_to_struct(extra),
        )

    async def metadata(
        self, *, extra: Optional[Mapping[str, ValueTypes]] = None, timeout: Optional[float] = None
    ) -> Metadata:
        return Metadata(
            name=self.name_,
            type="hailo",
            description=self.hef_path,
            input_info=[self._info(s, False) for s in self.model.inputs],
            output_info=[self._info(s, True) for s in self.model.outputs],
        )

    async def infer(
        self,
        input_tensors: Dict[str, NDArray],
        *,
        extra: Optional[Mapping[str, ValueTypes]] = None,
        timeout: Optional[float] = None,
    ) -> Dict[str, NDArray]:
        async with self._infer_lock:
            # ponytail: a timed-out run keeps its worker thread; the next call can overlap it. Fine unless the driver hangs repeatedly.
            try:
                return await asyncio.wait_for(
                    asyncio.to_thread(self.model.infer, input_tensors), rt.INFERENCE_TIMEOUT_S
                )
            except TimeoutError:
                raise TimeoutError(
                    f"Hailo inference timed out after {rt.INFERENCE_TIMEOUT_S:g} s"
                ) from None

    def _close_model(self):
        model = getattr(self, "model", None)
        if model is not None:
            model.close()

    async def close(self):
        acquired = False
        try:
            await asyncio.wait_for(self._infer_lock.acquire(), rt.INFERENCE_TIMEOUT_S)
            acquired = True
        except TimeoutError:
            LOGGER.warning("inference still running at close; closing Hailo anyway")
        try:
            self._close_model()
        finally:
            if acquired:
                self._infer_lock.release()
