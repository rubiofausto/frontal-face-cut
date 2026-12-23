# 正脸剪辑2

中文 | [English](README.en.md)

Windows 桌面工具：导入视频，自动找出某个人**正脸对着镜头**的片段，挑选、分割后一键导出成片。

流程：拖入/导入视频 → 分析 → 选目标人物 → 调正脸标准 → 勾选片段 → 预览 / 原片检查 → 导出。

界面有中文和英文，点右上角的「English / 中文」随时切换，已做的勾选和分割会保留。

## 为什么用它

- **省时间**：不用拖着进度条一段段找，自动列出目标人物正脸对镜头的片段
- **只留想要的人**：画面里有多个人时，可以锁定其中一个
- **标准自己定**：左右、上下角度和严苛度都能调
- **一次出片**：挑选、分割、预览、导出在一个软件里完成
- **本地处理**：视频在自己电脑上分析，不用上传

## 搭配 FaceFusion 使用更佳

先用本工具挑出正脸片段，再交给 [FaceFusion](https://github.com/facefusion/facefusion) 处理：

- 要处理的画面更少，更省时间
- 侧脸、大角度低头抬头的画面更少，这类画面通常更容易出瑕疵

两个软件相互独立，需要分别安装，本项目与 FaceFusion 官方无关。请只处理已获本人同意的素材，发布时注明经过 AI 处理。

## 运行环境

- Windows 10/11，Python 3.12
- 推荐 NVIDIA 显卡（识别用 CUDA/TensorRT，导出用 NVENC）；没有显卡会退回 CPU，速度慢很多
- `ffmpeg` / `ffprobe` 在 PATH 里
- `libmpv-2.dll` 放到 `bin/`（播放预览用，可从 mpv 的 Windows 开发包里取）

## 安装

```powershell
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
```

然后按 [models/README.md](models/README.md) 准备模型文件，双击 `启动.bat` 运行。

## 模型和许可

本仓库**不包含模型权重**。人脸检测、识别、性别年龄模型来自 InsightFace `buffalo_l`，
**其公开权重仅限非商业研究用途**，商用需向 InsightFace 另购许可。请自行下载并遵守其条款。

头部朝向模型来自 3DDFA_V2（MIT）。

其他依赖：PySide6（LGPL）、python-mpv / libmpv（LGPL 或 GPL，取决于你用的构建）、
FFmpeg（不随本项目分发）、onnxruntime、OpenCV、NumPy。

## 数据位置

- 分析缓存、设置：程序目录下 `cache/`
- TensorRT 引擎缓存：`%LOCALAPPDATA%\ZhengLian2\trt`
- 默认导出目录：`视频\正脸剪辑2`（界面里可改）

## 许可

代码以 [MIT](LICENSE) 发布。模型权重和第三方组件按各自许可。
