"""生成 models/prep_nv12.onnx：在显卡上把 NV12 原始画面转成 BGR 整图 + SCRFD 输入。

只在开发时运行一次（需要 onnx 库，程序运行时不需要）：
    python tools/make_prep_onnx.py [601|709]
输入  nv12   uint8 [H*3/2, W]   ffmpeg 直接输出的 NV12
      dsize  int64 [4]          找脸用的缩放尺寸 (1, 3, nh, nw)
      pads   int64 [8]          补边到 SCRFD 画布 (0,0,0,0, 0,0,CH-nh,CW-nw)
输出  bgr    uint8 [H, W, 3]    和 ffmpeg 转出的 bgr24 一样
      blob   float [1,3,CH,CW]  等同 cv2.dnn.blobFromImage(..., 1/128, mean 127.5, swapRB)
"""
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper as h, numpy_helper as nh

MAT = {  # 有限范围 YUV -> RGB 系数 (Y, U->G, V->R, U->B, V->G)
    "601": (1.164383, -0.391762, 1.596027, 2.017232, -0.812968),
    "709": (1.164383, -0.213249, 1.792741, 2.112402, -0.532909),
}


def build(std):
    ky, ug, vr, ub, vg = MAT[std]
    c = lambda name, v, dt=np.float32: nh.from_array(np.array(v, dt), name)
    inits = [c("c16", 16.0), c("c128", 128.0), c("ky", ky), c("ug", ug), c("vr", vr), c("ub", ub), c("vg", vg),
             c("zero", 0.0), c("c255", 255.0), c("i0", [0], np.int64), c("i1", [1], np.int64),
             c("i2", [2], np.int64), c("i3", [3], np.int64), c("big", [1 << 30], np.int64),
             c("up2", [2.0, 2.0, 1.0]), c("inv128", 1 / 128), c("m1275", 127.5), c("rgb", [2, 1, 0], np.int64)]
    n = [
        h.make_node("Shape", ["nv12"], ["shp"]),
        h.make_node("Slice", ["shp", "i0", "i1"], ["rows"]),          # H*3/2
        h.make_node("Slice", ["shp", "i1", "i2"], ["W"]),
        h.make_node("Mul", ["rows", "i2"], ["rows2"]),
        h.make_node("Div", ["rows2", "i3"], ["H"]),                   # H
        h.make_node("Slice", ["nv12", "i0", "H", "i0"], ["y8"]),      # [H,W]
        h.make_node("Slice", ["nv12", "H", "big", "i0"], ["uv8"]),    # [H/2,W]
        h.make_node("Div", ["H", "i2"], ["H2"]),
        h.make_node("Div", ["W", "i2"], ["W2"]),
        h.make_node("Concat", ["H2", "W2", "i2"], ["uvshape"], axis=0),
        h.make_node("Reshape", ["uv8", "uvshape"], ["uvs"]),          # [H/2,W/2,2]
        h.make_node("Cast", ["uvs"], ["uvf"], to=TensorProto.FLOAT),
        h.make_node("Resize", ["uvf", "", "up2"], ["uvu"], mode="nearest"),  # [H,W,2]
        h.make_node("Sub", ["uvu", "c128"], ["uvc"]),
        h.make_node("Split", ["uvc"], ["u3", "v3"], axis=2, num_outputs=2),
        h.make_node("Squeeze", ["u3", "i2"], ["u"]),
        h.make_node("Squeeze", ["v3", "i2"], ["v"]),
        h.make_node("Cast", ["y8"], ["yf"], to=TensorProto.FLOAT),
        h.make_node("Sub", ["yf", "c16"], ["y0"]),
        h.make_node("Mul", ["y0", "ky"], ["yy"]),
        h.make_node("Mul", ["v", "vr"], ["rv"]), h.make_node("Add", ["yy", "rv"], ["r"]),
        h.make_node("Mul", ["u", "ug"], ["gu"]), h.make_node("Mul", ["v", "vg"], ["gv"]),
        h.make_node("Add", ["yy", "gu"], ["g0"]), h.make_node("Add", ["g0", "gv"], ["g"]),
        h.make_node("Mul", ["u", "ub"], ["bu"]), h.make_node("Add", ["yy", "bu"], ["b"]),
        h.make_node("Unsqueeze", ["b", "i2"], ["b3"]),
        h.make_node("Unsqueeze", ["g", "i2"], ["g3"]),
        h.make_node("Unsqueeze", ["r", "i2"], ["r3"]),
        h.make_node("Concat", ["b3", "g3", "r3"], ["bgrf"], axis=2),
        h.make_node("Clip", ["bgrf", "zero", "c255"], ["bgrc"]),
        h.make_node("Round", ["bgrc"], ["bgrr"]),
        h.make_node("Cast", ["bgrr"], ["bgr"], to=TensorProto.UINT8),
        # 找脸输入：RGB、NCHW、抗锯齿缩小（接近 INTER_AREA）、补黑边、归一化
        h.make_node("Gather", ["bgrr", "rgb"], ["rgbf"], axis=2),
        h.make_node("Transpose", ["rgbf"], ["chw"], perm=[2, 0, 1]),
        h.make_node("Unsqueeze", ["chw", "i0"], ["nchw"]),
        h.make_node("Resize", ["nchw", "", "", "dsize"], ["small"], mode="linear", antialias=1),
        h.make_node("Pad", ["small", "pads", "zero"], ["padded"]),
        h.make_node("Sub", ["padded", "m1275"], ["cen"]),
        h.make_node("Mul", ["cen", "inv128"], ["blob"]),
    ]
    g = h.make_graph(n, "prep_nv12",
                     [h.make_tensor_value_info("nv12", TensorProto.UINT8, ["R", "W"]),
                      h.make_tensor_value_info("dsize", TensorProto.INT64, [4]),
                      h.make_tensor_value_info("pads", TensorProto.INT64, [8])],
                     [h.make_tensor_value_info("bgr", TensorProto.UINT8, ["H", "W", 3]),
                      h.make_tensor_value_info("blob", TensorProto.FLOAT, [1, 3, "CH", "CW"])], inits)
    m = h.make_model(g, opset_imports=[h.make_opsetid("", 19)])
    m.ir_version = 9
    onnx.checker.check_model(m)
    return m


if __name__ == "__main__":
    std = sys.argv[1] if len(sys.argv) > 1 else "709"
    out = sys.argv[2] if len(sys.argv) > 2 else str(Path(__file__).resolve().parent.parent / "models" / "prep_nv12.onnx")
    onnx.save(build(std), out)
    print("saved", out, std)
