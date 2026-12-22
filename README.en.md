# Frontal Face Cut

[中文](README.md) | English

A Windows desktop tool. Import a video and it finds the shots where a chosen person **faces the camera**. Pick and split the clips, then export them in one click.

Steps: import a video → analyze → choose the person → set the frontal rule → select clips → preview → export.

The interface is in Chinese and English. It starts in Chinese: click **English** at the top right to switch. Your selections and splits are kept.

## Requirements

- Windows 10/11, Python 3.12
- An NVIDIA GPU is recommended (CUDA/TensorRT for analysis, NVENC for export). Without one it falls back to the CPU, which is much slower
- `ffmpeg` and `ffprobe` on your PATH
- `libmpv-2.dll` in `bin/` (used for playback; available in the mpv development builds for Windows)

## Install

```powershell
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
```

Then prepare the model files as described in [models/README.md](models/README.md) (Chinese) and double-click `启动.bat`.

## Models and licenses

This repository **does not include model weights**. Face detection, recognition and gender/age models come from InsightFace `buffalo_l`.
**The public weights are for non-commercial research only.** Commercial use needs a separate license from InsightFace. Download them yourself and follow their terms.

The head pose model comes from 3DDFA_V2 (MIT).

Other dependencies: PySide6 (LGPL), python-mpv / libmpv (LGPL or GPL, depending on your build), FFmpeg (not distributed here), onnxruntime, OpenCV, NumPy.

## Where data is stored

- Analysis cache and settings: `cache/` in the program folder
- TensorRT engine cache: `%LOCALAPPDATA%\ZhengLian2\trt`
- Default export folder: `Videos\正脸剪辑2` (can be changed in the app)

## License

Code is released under [MIT](LICENSE). Model weights and third-party components keep their own licenses.
