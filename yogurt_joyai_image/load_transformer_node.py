import comfy.model_management

from .pipeline_handle import JOYAI_IMAGE_TRANSFORMER_TYPE
from .shared import (
    JOYAI_IMAGE_EMPTY_OPTION,
    list_joyai_image_transformers,
    load_transformer_model,
    resolve_joyai_image_transformer_path,
)


class JoyAIImageTransformerLoader:
    @classmethod
    def INPUT_TYPES(cls):
        model_names = list_joyai_image_transformers()
        return {
            "required": {
                "model_name": (
                    model_names if model_names else [JOYAI_IMAGE_EMPTY_OPTION],
                    {"tooltip": "Select a JoyAI Image transformer checkpoint from models/JoyAI-Image-Edit/transformer."},
                ),
                "precision": (["auto", "fp32", "fp16", "bf16"], {"default": "auto"}),
            }
        }

    RETURN_TYPES = (JOYAI_IMAGE_TRANSFORMER_TYPE,)
    RETURN_NAMES = ("transformer",)
    FUNCTION = "load"
    OUTPUT_NODE = False

    _NODE_NAME = "Load JoyAI Image Transformer"
    CATEGORY = "YogurtJoyAIImage/Image"
    DESCRIPTION = "Load the JoyAI Image MMDiT transformer checkpoint."

    def load(self, model_name: str, precision: str):
        comfy.model_management.throw_exception_if_processing_interrupted()
        if not model_name or model_name == JOYAI_IMAGE_EMPTY_OPTION:
            raise FileNotFoundError("No JoyAI Image transformer checkpoint found in models/JoyAI-Image-Edit/transformer.")

        model_path = resolve_joyai_image_transformer_path(model_name)
        handle = load_transformer_model(model_path=model_path, precision_name=precision)
        return (handle,)
