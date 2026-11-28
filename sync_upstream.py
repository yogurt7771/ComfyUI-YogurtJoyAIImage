from __future__ import annotations

import shutil
from pathlib import Path


IMPORT_REWRITES = {
    Path("utils/__init__.py"): [
        ("from modules.models.bucket import BucketGroup, generate_video_image_bucket", "from ..models.bucket import BucketGroup, generate_video_image_bucket"),
    ],
    Path("utils/fsdp_load.py"): [
        ("from modules.utils.logging import get_logger", "from .logging import get_logger"),
    ],
    Path("models/__init__.py"): [
        ("from modules.models.bucket import BucketGroup", "from .bucket import BucketGroup"),
        ("from modules.models.mmdit.dit import Transformer3DModel", "from .mmdit.dit import Transformer3DModel"),
        ("from modules.models.mmdit.text_encoder import load_text_encoder", "from .mmdit.text_encoder import load_text_encoder"),
        ("from modules.models.mmdit.vae import WanxVAE", "from .mmdit.vae import WanxVAE"),
        ("from modules.models.pipeline import Pipeline", "from .pipeline import Pipeline"),
        ("from modules.models.scheduler import FlowMatchDiscreteScheduler", "from .scheduler import FlowMatchDiscreteScheduler"),
        (
            "from modules.utils.fsdp_load import maybe_load_fsdp_model, pt_weights_iterator, safetensors_weights_iterator",
            "from ..utils.fsdp_load import maybe_load_fsdp_model, pt_weights_iterator, safetensors_weights_iterator",
        ),
        ("from modules.utils.logging import get_logger", "from ..utils.logging import get_logger"),
        ("from modules.utils.constants import PRECISION_TO_TYPE", "from ..utils.constants import PRECISION_TO_TYPE"),
        ("from modules.utils.utils import build_from_config", "from ..utils.utils import build_from_config"),
    ],
    Path("models/pipeline.py"): [
        ("from modules.models.mmdit.dit import Transformer3DModel", "from .mmdit.dit import Transformer3DModel"),
        ("device = self.transformer.device", "device = self._execution_device"),
    ],
    # Let CPU offload hooks move the VAE for encode/decode, keep the latent scale on the VAE's device,
    # and report a torch.device like diffusers models do.
    Path("models/mmdit/vae/wanvae.py"): [
        ("import torch.nn.functional as F\n", "import torch.nn.functional as F\nfrom diffusers.utils.accelerate_utils import apply_forward_hook\n"),
        (
            "        self.mean = torch.tensor(mean, dtype=self.dtype, device=device)\n"
            "        self.std = torch.tensor(std, dtype=self.dtype, device=device)\n"
            "        self.scale = [self.mean, 1.0 / self.std]\n",
            "        self.register_buffer(\"mean\", torch.tensor(mean, dtype=self.dtype, device=device), persistent=False)\n"
            "        self.register_buffer(\"std\", torch.tensor(std, dtype=self.dtype, device=device), persistent=False)\n",
        ),
        ("scale=self.scale", "scale=[self.mean, 1.0 / self.std]"),
        ("        self.device = device\n", ""),
        (
            "    def encode(self, videos, return_posterior=False, **kwargs):",
            "    @property\n    def device(self):\n        return self.mean.device\n\n"
            "    @apply_forward_hook\n    def encode(self, videos, return_posterior=False, **kwargs):",
        ),
        ("    def decode(self, zs, **kwargs):", "    @apply_forward_hook\n    def decode(self, zs, **kwargs):"),
    ],
    Path("models/mmdit/vae/__init__.py"): [
        ("from modules.models.mmdit.vae.wanvae import WanxVAE", "from .wanvae import WanxVAE"),
    ],
    Path("models/mmdit/dit/models.py"): [
        ("from modules.models.attention import attention, get_cu_seqlens", "from ...attention import attention, get_cu_seqlens"),
    ],
}


def rewrite_vendored_imports(vendored_root: Path) -> None:
    for relative_path, replacements in IMPORT_REWRITES.items():
        target = vendored_root / relative_path
        if not target.exists():
            raise FileNotFoundError(f"Expected vendored file not found: {target}")

        content = target.read_text(encoding="utf-8")
        for old, new in replacements:
            if old not in content:
                raise ValueError(f"Expected import line not found in {target}: {old}")
            content = content.replace(old, new)
        target.write_text(content, encoding="utf-8")


def sync_upstream(plugin_root: Path) -> Path:
    source_root = plugin_root / ".reference" / "JoyAI-Image" / "src" / "modules"
    if not source_root.exists():
        raise FileNotFoundError(f"Upstream modules directory not found: {source_root}")

    vendored_root = plugin_root / "yogurt_joyai_image" / "joyai_modules"
    if vendored_root.exists():
        shutil.rmtree(vendored_root)

    shutil.copytree(source_root, vendored_root)
    rewrite_vendored_imports(vendored_root)
    return vendored_root


def main() -> int:
    plugin_root = Path(__file__).resolve().parent
    vendored_root = sync_upstream(plugin_root=plugin_root)
    print(f"Synchronized JoyAI upstream modules into: {vendored_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
