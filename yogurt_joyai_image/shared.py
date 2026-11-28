import os
from types import SimpleNamespace
from typing import Callable, Optional

import numpy as np
import torch
from PIL import Image

import comfy.model_management
import folder_paths

from .pipeline_handle import (
    JoyAIImageTextEncoderHandle,
    JoyAIImageTransformerHandle,
    JoyAIImageVAEHandle,
)

JOYAI_IMAGE_TRANSFORMER_FOLDER_NAME = "joyai_image_transformer"
JOYAI_IMAGE_TEXT_ENCODER_FOLDER_NAME = "joyai_image_text_encoder"
JOYAI_IMAGE_VAE_FOLDER_NAME = "joyai_image_vae"

JOYAI_IMAGE_MODELS_DIR = os.path.join(folder_paths.models_dir, "JoyAI-Image-Edit")


def _register_model_folder(folder_name: str, model_dir: str, extensions) -> None:
    if folder_name not in folder_paths.folder_names_and_paths:
        folder_paths.folder_names_and_paths[folder_name] = ([model_dir], extensions)
        return
    folder_paths.add_model_folder_path(folder_name, model_dir)


_register_model_folder(JOYAI_IMAGE_TRANSFORMER_FOLDER_NAME, os.path.join(JOYAI_IMAGE_MODELS_DIR, "transformer"), folder_paths.supported_pt_extensions)
_register_model_folder(JOYAI_IMAGE_TEXT_ENCODER_FOLDER_NAME, JOYAI_IMAGE_MODELS_DIR, {"folder"})
_register_model_folder(JOYAI_IMAGE_VAE_FOLDER_NAME, os.path.join(JOYAI_IMAGE_MODELS_DIR, "vae"), folder_paths.supported_pt_extensions)

JOYAI_IMAGE_EMPTY_OPTION = "[No JoyAI Image models found]"
JOYAI_IMAGE_LOAD_DEVICE_OPTIONS = ["cpu", "accelerator"]
JOYAI_IMAGE_MEMORY_MODE_OPTIONS = [
    "model_cpu_offload",
    "sequential_cpu_offload",
    "keep_in_memory",
]


def device_to_string(device: torch.device) -> str:
    if getattr(device, "index", None) is None:
        return str(device)
    return f"{device.type}:{device.index}"


def resolve_load_device(load_device_name: str, execution_device: torch.device) -> torch.device:
    if load_device_name == "cpu":
        return torch.device("cpu")
    if load_device_name == "accelerator":
        return execution_device
    raise ValueError(f"Unsupported load device: {load_device_name}")


def resolve_precision_name(precision_name: str, device: torch.device) -> str:
    if precision_name == "auto":
        if comfy.model_management.should_use_bf16(device):
            return "bf16"
        if getattr(device, "type", "cpu") != "cpu":
            return "fp16"
        return "fp32"

    if precision_name not in {"fp32", "fp16", "bf16"}:
        raise ValueError(f"Unsupported precision: {precision_name}")
    return precision_name


def resolve_precision_dtype(precision_name: str, device: torch.device):
    from .joyai_modules.utils.constants import PRECISION_TO_TYPE

    resolved_name = resolve_precision_name(precision_name, device)
    return resolved_name, PRECISION_TO_TYPE[resolved_name]


def tensor_to_pil(image: torch.Tensor) -> Image.Image:
    tensor = image.detach().cpu()
    if tensor.dim() == 4:
        tensor = tensor[0]
    if tensor.dim() != 3:
        raise ValueError(f"Expected image tensor with 3 dims, got shape: {tuple(tensor.shape)}")
    if tensor.shape[-1] == 1:
        tensor = tensor.repeat(1, 1, 3)
    elif tensor.shape[-1] > 3:
        tensor = tensor[..., :3]
    tensor = tensor.clamp(0.0, 1.0)
    array = (tensor.numpy() * 255.0).round().astype(np.uint8)
    return Image.fromarray(array)


def _list_model_folders(folder_name: str, marker_file: str) -> list[str]:
    paths = []
    for search_path in folder_paths.get_folder_paths(folder_name):
        if not os.path.exists(search_path):
            continue
        for root, _subdirs, files in os.walk(search_path, followlinks=True):
            if marker_file not in files:
                continue
            relative = os.path.relpath(root, start=search_path).replace("\\", "/")
            if relative == ".":
                relative = os.path.basename(root)
            paths.append(relative)
    return sorted(set(paths))


def _resolve_model_folder_path(folder_name: str, model_name: str, marker_file: str) -> str:
    model_name = os.path.relpath(os.path.join("/", model_name), "/")
    for search_path in folder_paths.get_folder_paths(folder_name):
        candidate = os.path.join(search_path, model_name)
        if os.path.isdir(candidate) and os.path.isfile(os.path.join(candidate, marker_file)):
            return candidate
    raise FileNotFoundError(f"JoyAI Image model '{model_name}' not found under '{folder_name}'.")


def list_joyai_image_transformers() -> list[str]:
    return folder_paths.get_filename_list(JOYAI_IMAGE_TRANSFORMER_FOLDER_NAME)


def resolve_joyai_image_transformer_path(model_name: str) -> str:
    model_name = os.path.relpath(os.path.join("/", model_name), "/")
    for search_path in folder_paths.get_folder_paths(JOYAI_IMAGE_TRANSFORMER_FOLDER_NAME):
        candidate = os.path.join(search_path, model_name)
        if os.path.isfile(candidate):
            return candidate
    raise FileNotFoundError(
        f"JoyAI Image transformer '{model_name}' not found under models/JoyAI-Image-Edit/transformer."
    )


def list_joyai_image_vaes() -> list[str]:
    return folder_paths.get_filename_list(JOYAI_IMAGE_VAE_FOLDER_NAME)


def resolve_joyai_image_vae_path(model_name: str) -> str:
    model_name = os.path.relpath(os.path.join("/", model_name), "/")
    for search_path in folder_paths.get_folder_paths(JOYAI_IMAGE_VAE_FOLDER_NAME):
        candidate = os.path.join(search_path, model_name)
        if os.path.isfile(candidate):
            return candidate
    raise FileNotFoundError(f"JoyAI Image VAE '{model_name}' not found under models/JoyAI-Image-Edit/vae.")


def list_joyai_image_text_encoders() -> list[str]:
    return _list_model_folders(JOYAI_IMAGE_TEXT_ENCODER_FOLDER_NAME, "config.json")


def resolve_joyai_image_text_encoder_path(model_name: str) -> str:
    return _resolve_model_folder_path(JOYAI_IMAGE_TEXT_ENCODER_FOLDER_NAME, model_name, "config.json")


def prepare_pipeline_inputs(
    prompt: str,
    negative_prompt: str,
    image: Optional[torch.Tensor],
    height: int,
    width: int,
    basesize: int,
    resize_fn: Optional[Callable[..., Image.Image]] = None,
):
    if image is None:
        return [prompt], [negative_prompt], None, int(height), int(width)

    if resize_fn is None:
        from .joyai_modules.utils import _dynamic_resize_from_bucket

        resize_fn = _dynamic_resize_from_bucket

    pil_image = tensor_to_pil(image)
    processed = resize_fn(pil_image, basesize=basesize)
    output_width, output_height = processed.size
    image_tokens = "<image>\n"
    prompts = [f"<|im_start|>user\n{image_tokens}{prompt}<|im_end|>\n"]
    negative_prompts = [f"<|im_start|>user\n{image_tokens}{negative_prompt}<|im_end|>\n"]
    return prompts, negative_prompts, [processed], int(output_height), int(output_width)


def extract_output_image_tensor(output) -> torch.Tensor:
    if isinstance(output, (tuple, list)):
        if not output:
            raise ValueError("JoyAI Image pipeline returned no outputs.")
        output = output[0]

    if not isinstance(output, torch.Tensor):
        raise TypeError(f"Unsupported JoyAI Image output type: {type(output)!r}")

    if output.dim() != 6:
        raise ValueError(f"Expected JoyAI Image output with 6 dims, got shape: {tuple(output.shape)}")

    image_tensor = output[0, -1, 0]
    image_tensor = torch.clamp(image_tensor, 0, 1)
    return image_tensor.permute(1, 2, 0).unsqueeze(0)


def apply_pipeline_memory_mode(pipe, memory_mode: str, device: torch.device, dtype: torch.dtype):
    if getattr(device, "type", "cpu") == "cpu" or memory_mode == "keep_in_memory":
        pipe.to(device=device, dtype=dtype)
        return pipe

    if memory_mode == "model_cpu_offload":
        pipe.enable_model_cpu_offload(device=device)
        return pipe

    if memory_mode == "sequential_cpu_offload":
        pipe.enable_sequential_cpu_offload(device=device)
        return pipe

    raise ValueError(f"Unsupported memory mode: {memory_mode}")


def load_transformer_model(
    model_path: str,
    precision_name: str,
    load_device_name: str = "cpu",
) -> JoyAIImageTransformerHandle:
    from .joyai_modules.models.mmdit.dit import Transformer3DModel

    execution_device = comfy.model_management.get_torch_device()
    load_device = resolve_load_device(load_device_name, execution_device)
    resolved_precision, dtype = resolve_precision_dtype(precision_name, execution_device)

    args = None
    config = {
        "hidden_size": 4096,
        "in_channels": 16,
        "heads_num": 32,
        "mm_double_blocks_depth": 40,
        "out_channels": 16,
        "patch_size": [1, 2, 2],
        "rope_dim_list": [16, 56, 56],
        "text_states_dim": 4096,
        "rope_type": "rope",
        "dit_modulation_type": "wanx",
        "theta": 10000,
        "attn_backend": "flash_attn",
        "dtype": dtype,
        "device": load_device,
    }

    model = Transformer3DModel(args, **config)

    state_dict = torch.load(model_path, map_location="cpu")
    if "model" in state_dict:
        state_dict = state_dict["model"]
    if state_dict is not None:
        load_state_dict = {}
        for key, value in state_dict.items():
            if key == "img_in.weight" and model.img_in.weight.shape != value.shape:
                resized = value.new_zeros(model.img_in.weight.shape)
                resized[:, : value.shape[1], :, :, :] = value
                value = resized
            load_state_dict[key] = value
        model.load_state_dict(load_state_dict, strict=True)

    model = model.to(device=load_device, dtype=dtype)
    model.requires_grad_(False)
    model.eval()
    comfy.model_management.soft_empty_cache()
    return JoyAIImageTransformerHandle(
        model=model,
        model_path=model_path,
        precision=resolved_precision,
        load_device=device_to_string(load_device),
    )


def load_text_encoder_model(
    model_path: str,
    precision_name: str,
    load_device_name: str = "cpu",
) -> JoyAIImageTextEncoderHandle:
    from .joyai_modules.models.mmdit.text_encoder import load_text_encoder

    execution_device = comfy.model_management.get_torch_device()
    load_device = resolve_load_device(load_device_name, execution_device)
    resolved_precision, dtype = resolve_precision_dtype(precision_name, execution_device)
    tokenizer, text_encoder = load_text_encoder(model_path, device=load_device, torch_dtype=dtype)
    text_encoder.requires_grad_(False)
    text_encoder.eval()
    comfy.model_management.soft_empty_cache()
    return JoyAIImageTextEncoderHandle(
        text_encoder=text_encoder,
        tokenizer=tokenizer,
        model_path=model_path,
        precision=resolved_precision,
        load_device=device_to_string(load_device),
    )


def load_vae_model(
    model_path: str,
    precision_name: str,
    load_device_name: str = "cpu",
) -> JoyAIImageVAEHandle:
    from .joyai_modules.models.mmdit.vae import WanxVAE

    execution_device = comfy.model_management.get_torch_device()
    load_device = resolve_load_device(load_device_name, execution_device)
    resolved_precision, dtype = resolve_precision_dtype(precision_name, execution_device)
    vae = WanxVAE(
        pretrained=model_path,
        torch_dtype=dtype,
        device=device_to_string(load_device),
    )
    vae.requires_grad_(False)
    vae.eval()
    comfy.model_management.soft_empty_cache()
    return JoyAIImageVAEHandle(
        vae=vae,
        model_path=model_path,
        precision=resolved_precision,
        load_device=device_to_string(load_device),
    )


def run_pipeline(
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
    memory_mode: str = "model_cpu_offload",
    image: Optional[torch.Tensor] = None,
    basesize: int = 1024,
) -> torch.Tensor:
    from .joyai_modules.models.pipeline import Pipeline
    from .joyai_modules.models.scheduler import FlowMatchDiscreteScheduler
    from .joyai_modules.utils import seed_everything

    comfy.model_management.throw_exception_if_processing_interrupted()
    device = comfy.model_management.get_torch_device()
    seed_everything(seed)

    scheduler = FlowMatchDiscreteScheduler(num_train_timesteps=1000, shift=4.0)
    cfg = SimpleNamespace(
        text_token_max_length=2048,
        dit_precision=transformer.precision,
        vae_precision=vae.precision,
        text_encoder_precision=text_encoder.precision,
        text_encoder_arch_config={
            "target": "yogurt_joyai_image.joyai_modules.models.mmdit.text_encoder.load_text_encoder",
            "params": {
                "text_encoder_ckpt": text_encoder.model_path,
            },
        },
    )

    pipeline = Pipeline(
        vae=vae.vae,
        tokenizer=text_encoder.tokenizer,
        text_encoder=text_encoder.text_encoder,
        transformer=transformer.model,
        scheduler=scheduler,
        args=cfg,
    )
    apply_pipeline_memory_mode(
        pipeline,
        memory_mode=memory_mode,
        device=device,
        dtype=resolve_precision_dtype(transformer.precision, device)[1],
    )

    prompts, negative_prompts, images, run_height, run_width = prepare_pipeline_inputs(
        prompt=prompt,
        negative_prompt=negative_prompt,
        image=image,
        height=height,
        width=width,
        basesize=basesize,
    )

    generator = torch.Generator(device=device).manual_seed(int(seed))
    with torch.no_grad():
        output = pipeline(
            prompt=prompts,
            negative_prompt=negative_prompts,
            images=images,
            height=run_height,
            width=run_width,
            num_frames=1,
            num_inference_steps=steps,
            guidance_scale=guidance_scale,
            generator=generator,
            num_videos_per_prompt=1,
            output_type="pt",
            return_dict=False,
        )

    comfy.model_management.soft_empty_cache()
    return extract_output_image_tensor(output)
