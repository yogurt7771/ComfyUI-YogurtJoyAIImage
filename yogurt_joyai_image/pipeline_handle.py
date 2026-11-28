from dataclasses import dataclass
from typing import Any


JOYAI_IMAGE_TRANSFORMER_TYPE = "YOGURT_JOYAI_IMAGE_TRANSFORMER"
JOYAI_IMAGE_TEXT_ENCODER_TYPE = "YOGURT_JOYAI_IMAGE_TEXT_ENCODER"
JOYAI_IMAGE_VAE_TYPE = "YOGURT_JOYAI_IMAGE_VAE"


@dataclass
class JoyAIImageTransformerHandle:
    model: Any
    model_path: str
    precision: str
    load_device: str


@dataclass
class JoyAIImageTextEncoderHandle:
    text_encoder: Any
    tokenizer: Any
    model_path: str
    precision: str
    load_device: str


@dataclass
class JoyAIImageVAEHandle:
    vae: Any
    model_path: str
    precision: str
    load_device: str
