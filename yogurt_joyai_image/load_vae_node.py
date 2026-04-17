import comfy.model_management

from .pipeline_handle import JOYAI_IMAGE_VAE_TYPE
from .shared import (
    JOYAI_IMAGE_EMPTY_OPTION,
    list_joyai_image_vaes,
    load_vae_model,
    resolve_joyai_image_vae_path,
)


class JoyAIImageVAELoader:
    @classmethod
    def INPUT_TYPES(cls):
        model_names = list_joyai_image_vaes()
        return {
            "required": {
                "model_name": (
                    model_names if model_names else [JOYAI_IMAGE_EMPTY_OPTION],
                    {"tooltip": "Select a JoyAI Image VAE checkpoint from models/JoyAI-Image-Edit/vae."},
                ),
                "precision": (["auto", "fp32", "fp16", "bf16"], {"default": "auto"}),
            }
        }

    RETURN_TYPES = (JOYAI_IMAGE_VAE_TYPE,)
    RETURN_NAMES = ("vae",)
    FUNCTION = "load"
    OUTPUT_NODE = False

    _NODE_NAME = "Load JoyAI Image VAE"
    CATEGORY = "YogurtJoyAIImage/Image"
    DESCRIPTION = "Load the JoyAI Image WanVAE checkpoint."

    def load(self, model_name: str, precision: str):
        comfy.model_management.throw_exception_if_processing_interrupted()
        if not model_name or model_name == JOYAI_IMAGE_EMPTY_OPTION:
            raise FileNotFoundError("No JoyAI Image VAE checkpoint found in models/JoyAI-Image-Edit/vae.")

        model_path = resolve_joyai_image_vae_path(model_name)
        handle = load_vae_model(model_path=model_path, precision_name=precision)
        return (handle,)
