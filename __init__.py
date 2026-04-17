print("Loading Yogurt JoyAI Image...")

import inspect
import os

import folder_paths

from .yogurt_joyai_image import *

JOYAI_IMAGE_FOLDER_NAME = "JoyAI-Image-Edit"
JOYAI_IMAGE_TRANSFORMER_FOLDER_NAME = "joyai_image_transformer"
JOYAI_IMAGE_TEXT_ENCODER_FOLDER_NAME = "joyai_image_text_encoder"
JOYAI_IMAGE_VAE_FOLDER_NAME = "joyai_image_vae"

JOYAI_IMAGE_MODELS_DIR = os.path.join(folder_paths.models_dir, JOYAI_IMAGE_FOLDER_NAME)
JOYAI_IMAGE_TRANSFORMER_DIR = os.path.join(JOYAI_IMAGE_MODELS_DIR, "transformer")
JOYAI_IMAGE_TEXT_ENCODER_DIR = JOYAI_IMAGE_MODELS_DIR
JOYAI_IMAGE_VAE_DIR = os.path.join(JOYAI_IMAGE_MODELS_DIR, "vae")

_SUPPORTED_PT_EXTENSIONS = set(
    getattr(
        folder_paths,
        "supported_pt_extensions",
        {".ckpt", ".pt", ".pt2", ".bin", ".pth", ".safetensors", ".pkl", ".sft"},
    )
)


def _register_model_folder(folder_name: str, model_dir: str, extensions) -> None:
    if folder_name not in folder_paths.folder_names_and_paths:
        folder_paths.folder_names_and_paths[folder_name] = ([model_dir], extensions)
        return
    folder_paths.add_model_folder_path(folder_name, model_dir)


_register_model_folder(
    JOYAI_IMAGE_TRANSFORMER_FOLDER_NAME,
    JOYAI_IMAGE_TRANSFORMER_DIR,
    _SUPPORTED_PT_EXTENSIONS,
)
_register_model_folder(
    JOYAI_IMAGE_TEXT_ENCODER_FOLDER_NAME,
    JOYAI_IMAGE_TEXT_ENCODER_DIR,
    {"folder"},
)
_register_model_folder(
    JOYAI_IMAGE_VAE_FOLDER_NAME,
    JOYAI_IMAGE_VAE_DIR,
    _SUPPORTED_PT_EXTENSIONS,
)

NODE_CLASS_MAPPINGS = {}
NODE_DISPLAY_NAME_MAPPINGS = {}

for name, obj in list(globals().items()):
    if inspect.isclass(obj) and hasattr(obj, "_NODE_NAME"):
        node_name = f"YogurtJoyAIImage{name}"
        NODE_CLASS_MAPPINGS[node_name] = obj
        NODE_DISPLAY_NAME_MAPPINGS[node_name] = f"{obj._NODE_NAME} (Yogurt JoyAI Image)"

print(f"Yogurt JoyAI Image loaded: {tuple(NODE_DISPLAY_NAME_MAPPINGS.values())}")

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
