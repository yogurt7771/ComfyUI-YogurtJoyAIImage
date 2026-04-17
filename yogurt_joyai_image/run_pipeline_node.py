from typing import Optional

import torch

from .pipeline_handle import (
    JOYAI_IMAGE_TEXT_ENCODER_TYPE,
    JOYAI_IMAGE_TRANSFORMER_TYPE,
    JOYAI_IMAGE_VAE_TYPE,
    JoyAIImageTextEncoderHandle,
    JoyAIImageTransformerHandle,
    JoyAIImageVAEHandle,
)
from .shared import run_pipeline


class JoyAIImageEditPipeline:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "transformer": (JOYAI_IMAGE_TRANSFORMER_TYPE,),
                "text_encoder": (JOYAI_IMAGE_TEXT_ENCODER_TYPE,),
                "vae": (JOYAI_IMAGE_VAE_TYPE,),
                "prompt": ("STRING", {"multiline": True, "default": ""}),
                "negative_prompt": ("STRING", {"multiline": True, "default": ""}),
                "steps": ("INT", {"default": 50, "min": 1, "max": 1000}),
                "guidance_scale": ("FLOAT", {"default": 5.0, "min": 0.0, "max": 20.0, "step": 0.1}),
                "seed": ("INT", {"default": 42, "min": 0, "max": 2147483647, "control_after_generate": "randomize"}),
                "height": ("INT", {"default": 1024, "min": 256, "max": 2048, "step": 32}),
                "width": ("INT", {"default": 1024, "min": 256, "max": 2048, "step": 32}),
            },
            "optional": {
                "image": ("IMAGE",),
                "basesize": ("INT", {"default": 1024, "min": 512, "max": 2048, "step": 128}),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "generate"
    OUTPUT_NODE = False

    _NODE_NAME = "JoyAI Image Edit Pipeline"
    CATEGORY = "YogurtJoyAIImage/Image"
    DESCRIPTION = "Run JoyAI Image in text-to-image or image-edit mode."

    def generate(
        self,
        transformer: JoyAIImageTransformerHandle,
        text_encoder: JoyAIImageTextEncoderHandle,
        vae: JoyAIImageVAEHandle,
        prompt: str,
        negative_prompt: str,
        steps: int,
        guidance_scale: float,
        seed: int,
        height: int,
        width: int,
        image: Optional[torch.Tensor] = None,
        basesize: int = 1024,
    ):
        image_tensor = run_pipeline(
            transformer=transformer,
            text_encoder=text_encoder,
            vae=vae,
            prompt=prompt,
            negative_prompt=negative_prompt,
            steps=steps,
            guidance_scale=guidance_scale,
            seed=seed,
            height=height,
            width=width,
            image=image,
            basesize=basesize,
        )
        return (image_tensor,)
