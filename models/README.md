# 模型文件

把下面这些文件放到本目录（`models/`）。它们不随仓库分发。

| 文件 | 来源 |
| --- | --- |
| `det_10g_384x640.onnx`、`det_10g_640x384.onnx` | InsightFace `buffalo_l` 里的 `det_10g.onnx`，固定输入尺寸（见下） |
| `w600k_r50.onnx` | InsightFace `buffalo_l` |
| `genderage.onnx` | InsightFace `buffalo_l` |
| `3ddfa_mb1_120.onnx`、`3ddfa_param_mean_std.npz` | 3DDFA_V2 的 `mb1_120x120` 权重导出为 ONNX，均值/方差另存为 npz（键名 `mean`、`std`） |
| `prep_nv12.onnx`（可选，显卡预处理） | `python tools/make_prep_onnx.py` 生成 |

**注意：InsightFace 公开权重仅限非商业研究用途。**

## 固定检测模型输入尺寸

```powershell
.venv\Scripts\python -m onnxruntime.tools.make_dynamic_shape_fixed --input_name input.1 --input_shape 1,3,384,640 det_10g.onnx det_10g_384x640.onnx
```

```powershell
.venv\Scripts\python -m onnxruntime.tools.make_dynamic_shape_fixed --input_name input.1 --input_shape 1,3,640,384 det_10g.onnx det_10g_640x384.onnx
```
