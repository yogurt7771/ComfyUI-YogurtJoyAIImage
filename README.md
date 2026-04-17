# ComfyUI-YogurtJoyAIImage

一个独立的 ComfyUI JoyAI-Image 编辑节点插件功能

- `Load JoyAI Image Transformer`
- `Load JoyAI Image Text Encoder`
- `Load JoyAI Image VAE`
- `JoyAI Image Edit Pipeline`

## 安装

1. 放到：

```text
ComfyUI/custom_nodes/ComfyUI-YogurtJoyAIImage
```

2. 安装依赖：

```bash
pip install -r custom_nodes/ComfyUI-YogurtJoyAIImage/requirements.txt
```

3. 重启 ComfyUI。

## 模型目录

```text
ComfyUI/
  models/
    JoyAI-Image-Edit/
      transformer/
        release/
          transformer.pth
      vae/
        release/
          Wan2.1_VAE.pth
      JoyAI-Image-Und/
        config.json
        model.safetensors
        ...
```

## 说明

- 上游 runtime 已内聚到插件包内，节点本身不再依赖外部路径注入
- 文生图和图像编辑共用同一个 Pipeline 节点；连接 `image` 即进入编辑模式

## 上游同步

当前插件目录内置了官方 `JoyAI-Image` submodule。更新流程：

```bash
git submodule update --init --remote custom_nodes/ComfyUI-YogurtJoyAIImage/JoyAI-Image
python custom_nodes/ComfyUI-YogurtJoyAIImage/sync_upstream.py
```

这样可以跟进上游最新代码，同时保持 `custom_nodes/ComfyUI-YogurtJoyAIImage` 运行时独立。
