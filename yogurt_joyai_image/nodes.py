import comfy.model_management

from .pipeline_handle import (
    JOYAI_IMAGE_TEXT_ENCODER_TYPE,
    JOYAI_IMAGE_TRANSFORMER_TYPE,
    JOYAI_IMAGE_VAE_TYPE,
)
from .shared import (
    JOYAI_IMAGE_EMPTY_OPTION,
    JOYAI_IMAGE_LOAD_DEVICE_OPTIONS,
    JOYAI_IMAGE_MEMORY_MODE_OPTIONS,
    list_joyai_image_text_encoders,
    list_joyai_image_transformers,
    list_joyai_image_vaes,
    load_text_encoder_model,
    load_transformer_model,
    load_vae_model,
    resolve_joyai_image_text_encoder_path,
    resolve_joyai_image_transformer_path,
    resolve_joyai_image_vae_path,
    run_pipeline,
)


PRECISION = (["auto", "fp32", "fp16", "bf16"], {"default": "auto"})
LOAD_DEVICE = (JOYAI_IMAGE_LOAD_DEVICE_OPTIONS, {"default": "cpu"})


def model_choices(names):
    return names if names else [JOYAI_IMAGE_EMPTY_OPTION]


class YogurtJoyAIImageTransformerLoader:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model_name": (model_choices(list_joyai_image_transformers()), {"tooltip": "Select a JoyAI Image transformer checkpoint from models/JoyAI-Image-Edit/transformer."}),
            "precision": PRECISION,
            "load_device": LOAD_DEVICE,
        }}

    RETURN_TYPES = (JOYAI_IMAGE_TRANSFORMER_TYPE,)
    RETURN_NAMES = ("transformer",)
    FUNCTION = "load"
    CATEGORY = "YogurtJoyAIImage/Loaders"
    DESCRIPTION = "Load the JoyAI Image MMDiT transformer checkpoint."

    def load(self, model_name, precision, load_device):
        comfy.model_management.throw_exception_if_processing_interrupted()
        if model_name == JOYAI_IMAGE_EMPTY_OPTION:
            raise FileNotFoundError("No JoyAI Image transformer checkpoint found in models/JoyAI-Image-Edit/transformer.")
        model_path = resolve_joyai_image_transformer_path(model_name)
        return (load_transformer_model(model_path=model_path, precision_name=precision, load_device_name=load_device),)


class YogurtJoyAIImageTextEncoderLoader:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model_name": (model_choices(list_joyai_image_text_encoders()), {"tooltip": "Select a JoyAI Image text-encoder folder from models/JoyAI-Image-Edit (for example JoyAI-Image-Und)."}),
            "precision": PRECISION,
            "load_device": LOAD_DEVICE,
        }}

    RETURN_TYPES = (JOYAI_IMAGE_TEXT_ENCODER_TYPE,)
    RETURN_NAMES = ("text_encoder",)
    FUNCTION = "load"
    CATEGORY = "YogurtJoyAIImage/Loaders"
    DESCRIPTION = "Load the JoyAI Image Qwen3-VL text encoder and tokenizer."

    def load(self, model_name, precision, load_device):
        comfy.model_management.throw_exception_if_processing_interrupted()
        if model_name == JOYAI_IMAGE_EMPTY_OPTION:
            raise FileNotFoundError("No JoyAI Image text encoder folder found in models/JoyAI-Image-Edit.")
        model_path = resolve_joyai_image_text_encoder_path(model_name)
        return (load_text_encoder_model(model_path=model_path, precision_name=precision, load_device_name=load_device),)


class YogurtJoyAIImageVAELoader:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model_name": (model_choices(list_joyai_image_vaes()), {"tooltip": "Select a JoyAI Image VAE checkpoint from models/JoyAI-Image-Edit/vae."}),
            "precision": PRECISION,
            "load_device": LOAD_DEVICE,
        }}

    RETURN_TYPES = (JOYAI_IMAGE_VAE_TYPE,)
    RETURN_NAMES = ("vae",)
    FUNCTION = "load"
    CATEGORY = "YogurtJoyAIImage/Loaders"
    DESCRIPTION = "Load the JoyAI Image WanVAE checkpoint."

    def load(self, model_name, precision, load_device):
        comfy.model_management.throw_exception_if_processing_interrupted()
        if model_name == JOYAI_IMAGE_EMPTY_OPTION:
            raise FileNotFoundError("No JoyAI Image VAE checkpoint found in models/JoyAI-Image-Edit/vae.")
        model_path = resolve_joyai_image_vae_path(model_name)
        return (load_vae_model(model_path=model_path, precision_name=precision, load_device_name=load_device),)


class YogurtJoyAIImageEditPipeline:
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
                "memory_mode": (JOYAI_IMAGE_MEMORY_MODE_OPTIONS, {"default": "model_cpu_offload"}),
            },
            "optional": {
                "image": ("IMAGE",),
                "basesize": ("INT", {"default": 1024, "min": 512, "max": 2048, "step": 128}),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "generate"
    CATEGORY = "YogurtJoyAIImage"
    DESCRIPTION = "Run JoyAI Image in text-to-image or image-edit mode. Connect image to edit it."

    def generate(self, transformer, text_encoder, vae, prompt, negative_prompt, steps, guidance_scale, seed, height, width, memory_mode, image=None, basesize=1024):
        return (run_pipeline(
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
            memory_mode=memory_mode,
            image=image,
            basesize=basesize,
        ),)


NODE_CLASS_MAPPINGS = {cls.__name__: cls for cls in (YogurtJoyAIImageTransformerLoader, YogurtJoyAIImageTextEncoderLoader, YogurtJoyAIImageVAELoader, YogurtJoyAIImageEditPipeline)}
NODE_DISPLAY_NAME_MAPPINGS = {
    "YogurtJoyAIImageTransformerLoader": "Yogurt JoyAI Image Transformer Loader",
    "YogurtJoyAIImageTextEncoderLoader": "Yogurt JoyAI Image Text Encoder Loader",
    "YogurtJoyAIImageVAELoader": "Yogurt JoyAI Image VAE Loader",
    "YogurtJoyAIImageEditPipeline": "Yogurt JoyAI Image Edit Pipeline",
}
