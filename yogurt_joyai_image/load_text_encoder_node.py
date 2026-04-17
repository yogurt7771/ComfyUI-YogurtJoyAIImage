import comfy.model_management

from .pipeline_handle import JOYAI_IMAGE_TEXT_ENCODER_TYPE
from .shared import (
    JOYAI_IMAGE_EMPTY_OPTION,
    list_joyai_image_text_encoders,
    load_text_encoder_model,
    resolve_joyai_image_text_encoder_path,
)


class JoyAIImageTextEncoderLoader:
    @classmethod
    def INPUT_TYPES(cls):
        model_names = list_joyai_image_text_encoders()
        return {
            "required": {
                "model_name": (
                    model_names if model_names else [JOYAI_IMAGE_EMPTY_OPTION],
                    {"tooltip": "Select a JoyAI Image text-encoder folder from models/JoyAI-Image-Edit (for example JoyAI-Image-Und)."},
                ),
                "precision": (["auto", "fp32", "fp16", "bf16"], {"default": "auto"}),
            }
        }

    RETURN_TYPES = (JOYAI_IMAGE_TEXT_ENCODER_TYPE,)
    RETURN_NAMES = ("text_encoder",)
    FUNCTION = "load"
    OUTPUT_NODE = False

    _NODE_NAME = "Load JoyAI Image Text Encoder"
    CATEGORY = "YogurtJoyAIImage/Image"
    DESCRIPTION = "Load the JoyAI Image Qwen3-VL text encoder and tokenizer."

    def load(self, model_name: str, precision: str):
        comfy.model_management.throw_exception_if_processing_interrupted()
        if not model_name or model_name == JOYAI_IMAGE_EMPTY_OPTION:
            raise FileNotFoundError("No JoyAI Image text encoder folder found in models/JoyAI-Image-Edit.")

        model_path = resolve_joyai_image_text_encoder_path(model_name)
        handle = load_text_encoder_model(model_path=model_path, precision_name=precision)
        return (handle,)
