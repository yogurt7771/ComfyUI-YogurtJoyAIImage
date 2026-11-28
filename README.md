# ComfyUI-YogurtNodes-JoyAIImage

在 ComfyUI 中运行 [JoyAI-Image-Edit](https://huggingface.co/jdopensource/JoyAI-Image-Edit) 文生图与指令图像编辑。上游推理代码已内置到 `yogurt_joyai_image/joyai_modules`，不修改 `sys.path`，也不需要另装上游包。

## 节点

| 节点 | 用途与输出 |
| --- | --- |
| Yogurt JoyAI Image Transformer Loader | 加载 MMDiT transformer，输出 `YOGURT_JOYAI_IMAGE_TRANSFORMER` |
| Yogurt JoyAI Image Text Encoder Loader | 加载 Qwen3-VL 文本编码器与分词器，输出 `YOGURT_JOYAI_IMAGE_TEXT_ENCODER` |
| Yogurt JoyAI Image VAE Loader | 加载 Wan2.1 VAE，输出 `YOGURT_JOYAI_IMAGE_VAE` |
| Yogurt JoyAI Image Edit Pipeline | 不接 `image` 为文生图；接入 `image` 为指令编辑，输出 `IMAGE` |

## 安装

将本目录放入 `ComfyUI/custom_nodes/`，在 **ComfyUI 使用的 Python 环境** 安装 `requirements.txt` 后重启。额外依赖为 `diffusers`、`accelerate`（CPU 卸载）、`flash-attn` 和 `loguru`；transformer 的注意力只走 `flash_attn_varlen_func`，Windows 需安装与当前 torch / CUDA 匹配的 flash-attn 预编译 wheel。

## 模型目录

下载官方 [jdopensource/JoyAI-Image-Edit](https://huggingface.co/jdopensource/JoyAI-Image-Edit)（约 48 GB），保持原目录结构：

```text
ComfyUI/models/JoyAI-Image-Edit/
├── transformer/transformer.pth
├── vae/Wan2.1_VAE.pth
└── JoyAI-Image-Und/
    ├── config.json
    ├── model-0000{1,2,3,4}-of-00004.safetensors
    └── ...
```

插件注册 `joyai_image_transformer`、`joyai_image_vae`、`joyai_image_text_encoder` 三个模型目录，均可在 `extra_model_paths.yaml` 追加外置路径。文本编码器列表为包含 `config.json` 的子目录。

## 参数

- `precision`：`auto` 在支持时用 bf16，否则 GPU 用 fp16、CPU 用 fp32。
- `load_device`：`cpu`（默认）先把权重放在内存；`accelerator` 直接加载到 GPU。
- `memory_mode`：`model_cpu_offload`（默认）按组件轮流上 GPU；`sequential_cpu_offload` 逐层卸载，显存最省但最慢；`keep_in_memory` 全部放到 GPU。
- `basesize`：编辑模式下输入图按此边长分桶缩放，输出尺寸跟随输入图；文生图使用 `width` / `height`。

## 示例工作流

`example_workflows/joyai_image_edit.json`：加载三个组件 → 加载图片 → 指令编辑 → 保存。断开 `image` 即为文生图。

## 上游同步

`.reference/JoyAI-Image` 放官方仓库的本地 clone（已 gitignore）。更新时：

```bash
git -C .reference/JoyAI-Image pull
python sync_upstream.py
```

脚本把上游 `src/modules` 复制为 `yogurt_joyai_image/joyai_modules`，并改写为包内相对导入。

## 参考

- [jd-opensource/JoyAI-Image](https://github.com/jd-opensource/JoyAI-Image)（Apache-2.0）
- [JoyAI-Image-Edit 模型卡](https://huggingface.co/jdopensource/JoyAI-Image-Edit)

本项目为独立集成，不附带或重新授权第三方模型权重；权重遵循其各自许可证。
