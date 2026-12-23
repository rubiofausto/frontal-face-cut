# Frontal Face Cut

[中文](README.md) | English

A Windows desktop tool. Import a video and it finds the shots where a chosen person **faces the camera**. Pick and split the clips, then export them in one click.

Steps: import a video → analyze → choose the person → set the frontal rule → select clips → preview → export.

The interface is in Chinese and English. It starts in Chinese: click **English** at the top right to switch. Your selections and splits are kept.

## Why use it

- **Saves time**: no scrubbing through the timeline. It lists the clips where the chosen person faces the camera
- **Keeps only the person you want**: lock onto one person when several are in the video
- **You set the standard**: adjust the left/right and up/down angles and the strictness
- **One app from start to finish**: select, split, preview and export in the same place
- **Runs locally**: videos are analyzed on your own computer, with no upload

## Works well with FaceFusion

Use this tool to pick the frontal clips first, then process them in [FaceFusion](https://github.com/facefusion/facefusion):

- Fewer frames to process, so it takes less time
- Fewer profile views and steep up/down angles, which are usually more prone to artifacts

The two programs are independent and installed separately. This project is not affiliated with FaceFusion. Only process footage of people who have given their consent, and label the result as AI-processed when you publish it.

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
