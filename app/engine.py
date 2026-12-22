"""分析引擎：显卡解码 -> SCRFD 找脸 -> ArcFace 认人 -> 3DDFA_V2 朝向，同时记录画面差异用于找镜头切换。

结果缓存为 npz，同一个视频第二次打开直接读缓存。
"""

from __future__ import annotations

import hashlib
import os
import queue
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
# cv2（约 90MB）只在识别进程里用到，在 _worker_init 里再加载，主界面开得更快
ROOT = Path(__file__).resolve().parent.parent
_TRT_DIR = ROOT / ".venv" / "Lib" / "site-packages" / "tensorrt_libs"
if _TRT_DIR.exists():
    os.environ["PATH"] = str(_TRT_DIR) + os.pathsep + os.environ.get("PATH", "")
    if hasattr(os, "add_dll_directory"):
        os.add_dll_directory(str(_TRT_DIR))

import onnxruntime as ort  # noqa: E402

from .lang import L, UserError
# 注意：不在这里预加载 CUDA 库（约 1.3GB）。主界面用不到，只在识别进程里加载（见 _worker_init），开软件更快。

MODELS = ROOT / "models"
SAMPLE_FPS = 5   # 识别人脸：每秒 5 帧（实测改成 2 帧并不更快：瓶颈在显卡解码，不在识别）
CUT_FPS = 5      # 找镜头切换：每秒几张 32x18 小图（几乎不花时间）；须是 SAMPLE_FPS 的整数倍
STEP = CUT_FPS // SAMPLE_FPS
MIN_FACE_PX = 36  # 脸框高度小于这个像素（按 1080p 计）不分析，看不清朝向
CACHE_VERSION = 2
NO_WINDOW = 0x08000000 if os.name == "nt" else 0
BELOW_NORMAL = 0x00004000 if os.name == "nt" else 0  # 后台计算用“低于正常”优先级，用电脑时自动让路

ARC_TMPL = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                     [41.5493, 92.3655], [70.7299, 92.2041]], np.float32)


def cache_dir() -> Path:
    # 放在程序目录里：商店版 Python 会把 AppData 重定向到别处，不好找
    d = ROOT / "cache"
    d.mkdir(parents=True, exist_ok=True)
    return d


def cache_path(video: str) -> Path:
    st = os.stat(video)
    key = f"{os.path.abspath(video)}|{st.st_size}|{int(st.st_mtime)}|v{CACHE_VERSION}"
    return cache_dir() / (hashlib.sha1(key.encode("utf-8")).hexdigest()[:16] + ".npz")


@dataclass
class VideoInfo:
    width: int
    height: int
    fps: float
    duration: float
    has_audio: bool


def probe(video: str) -> VideoInfo:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,width,height,r_frame_rate:format=duration",
         "-of", "default=nw=1", video], capture_output=True, text=True, check=True, creationflags=NO_WINDOW).stdout
    w = h = 0
    fps = 30.0
    dur = 0.0
    audio = False
    vid_seen = False
    for line in out.splitlines():
        k, _, v = line.partition("=")
        if k == "codec_type" and v == "audio":
            audio = True
        elif k == "codec_type" and v == "video":
            vid_seen = True
        elif k == "width" and not w:
            w = int(v)
        elif k == "height" and not h:
            h = int(v)
        elif k == "r_frame_rate" and vid_seen and v != "0/0" and fps == 30.0:
            a, _, b = v.partition("/")
            fps = float(a) / float(b or 1)
        elif k == "duration":
            try:
                dur = float(v)
            except ValueError:
                pass
    return VideoInfo(w, h, fps, dur, audio)

# ---------------------------------------------------------------- 模型

USE_TRT = _TRT_DIR.exists()


def _session(name, inp=None, opt_batch=8, max_batch=64, size=None):
    """优先 TensorRT（FP16，引擎缓存在 cache/trt，第一次要花一两分钟生成），不行退回 CUDA，再不行 CPU。
    inp/size：可变批量模型的输入名和 (C,H,W)。"""
    so = ort.SessionOptions()
    so.log_severity_level = 3  # 不打印“输出形状与模型声明不同”这类无害警告
    path = str(MODELS / name)
    if USE_TRT:
        trt_dir = trt_cache_dir()
        opt = {"trt_fp16_enable": "True", "trt_engine_cache_enable": "True",
               "trt_engine_cache_path": str(trt_dir), "trt_timing_cache_enable": "True",
               "trt_timing_cache_path": str(trt_dir)}
        if inp:
            c, h, w = size
            opt.update({"trt_profile_min_shapes": f"{inp}:1x{c}x{h}x{w}",
                        "trt_profile_opt_shapes": f"{inp}:{opt_batch}x{c}x{h}x{w}",
                        "trt_profile_max_shapes": f"{inp}:{max_batch}x{c}x{h}x{w}"})
        try:
            s = ort.InferenceSession(path, so, providers=[("TensorrtExecutionProvider", opt), "CUDAExecutionProvider"])
            if s.get_providers()[0] == "TensorrtExecutionProvider":
                return s
        except Exception:
            pass
    return ort.InferenceSession(path, so, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])


def gpu_ok() -> bool:
    return "CUDAExecutionProvider" in ort.get_available_providers()


def accel_name() -> str:
    if not gpu_ok():
        return "CPU"
    return L("显卡 TensorRT", "GPU TensorRT") if USE_TRT else L("显卡 CUDA", "GPU CUDA")


def trt_cache_dir() -> Path:
    """TensorRT 不认中文路径，引擎缓存放到纯英文目录。"""
    d = Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "ZhengLian2" / "trt"
    d.mkdir(parents=True, exist_ok=True)
    return d


def trt_ready() -> bool:
    """TensorRT 引擎是否已生成过（没生成时第一次分析前要多等一会儿）。"""
    d = trt_cache_dir()
    return not USE_TRT or (d.exists() and len(list(d.glob("*.engine"))) >= 4)


class SCRFD:
    """输入固定为 640x384（横屏）或 384x640（竖屏），比 640x640 少算 40%，也能用 TensorRT。"""

    def __init__(self, portrait=False):
        self.W, self.H = (384, 640) if portrait else (640, 384)
        self.sess = _session(f"det_10g_{self.H}x{self.W}.onnx")
        self.inp = self.sess.get_inputs()[0].name
        self.anchors = {}
        for s in (8, 16, 32):
            yy, xx = np.mgrid[:self.H // s, :self.W // s]
            c = np.stack([xx, yy], -1).reshape(-1, 2).astype(np.float32) * s
            self.anchors[s] = np.repeat(c, 2, axis=0)

    def fit(self, w, h):
        """原图缩进画布的比例和缩放后尺寸。"""
        scale = min(self.W / w, self.H / h)
        return scale, int(round(h * scale)), int(round(w * scale))

    def detect(self, img, thresh=0.5, blob=None):
        """blob：显卡预处理已算好的输入（Prep），给了就跳过 CPU 缩图。"""
        h, w = img.shape[:2]
        scale, nh, nw = self.fit(w, h)
        if blob is None:
            canvas = np.zeros((self.H, self.W, 3), np.uint8)
            canvas[:nh, :nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
            blob = cv2.dnn.blobFromImage(canvas, 1 / 128, (self.W, self.H), (127.5, 127.5, 127.5), swapRB=True)
        outs = self.sess.run(None, {self.inp: blob})
        boxes, scores, kpss = [], [], []
        for i, s in enumerate((8, 16, 32)):
            sc = outs[i].reshape(-1)
            keep = sc >= thresh
            if not keep.any():
                continue
            c = self.anchors[s][keep]
            bb = outs[i + 3].reshape(-1, 4)[keep] * s
            kp = outs[i + 6].reshape(-1, 10)[keep] * s
            boxes.append(np.stack([c[:, 0] - bb[:, 0], c[:, 1] - bb[:, 1], c[:, 0] + bb[:, 2], c[:, 1] + bb[:, 3]], 1))
            scores.append(sc[keep])
            kpss.append(kp.reshape(-1, 5, 2) + c[:, None, :])
        if not boxes:
            return np.zeros((0, 4), np.float32), np.zeros(0, np.float32), np.zeros((0, 5, 2), np.float32)
        boxes = np.concatenate(boxes) / scale
        scores = np.concatenate(scores)
        kpss = np.concatenate(kpss) / scale
        idx = cv2.dnn.NMSBoxes([[float(a), float(b), float(c - a), float(d - b)] for a, b, c, d in boxes],
                               scores.tolist(), thresh, 0.4)
        idx = np.array(idx, int).reshape(-1)
        return boxes[idx], scores[idx], kpss[idx]


class ArcFace:
    def __init__(self):
        self.sess = _session("w600k_r50.onnx", "input.1", size=(3, 112, 112))
        self.inp = self.sess.get_inputs()[0].name

    def run(self, img, kpss):
        crops = []
        for k in kpss:
            M, _ = cv2.estimateAffinePartial2D(k.astype(np.float32), ARC_TMPL, method=cv2.LMEDS)
            crops.append(cv2.warpAffine(img, M, (112, 112), borderValue=0))
        blob = cv2.dnn.blobFromImages(crops, 1 / 127.5, (112, 112), (127.5, 127.5, 127.5), swapRB=True)
        e = self.sess.run(None, {self.inp: blob})[0]
        return e / np.linalg.norm(e, axis=1, keepdims=True)


def crop(img, x1, y1, x2, y2):
    h, w = img.shape[:2]
    x1, y1, x2, y2 = (int(round(v)) for v in (x1, y1, x2, y2))
    out = np.zeros((max(1, y2 - y1), max(1, x2 - x1), 3), np.uint8)
    sx, sy, ex, ey = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
    if ex > sx and ey > sy:
        out[sy - y1:ey - y1, sx - x1:ex - x1] = img[sy:ey, sx:ex]
    return out


class HeadPose:
    """3DDFA_V2 (MobileNet, 120x120)，输出 (yaw, pitch) 度。"""

    def __init__(self):
        self.sess = _session("3ddfa_mb1_120.onnx", "input", size=(3, 120, 120))
        ms = np.load(MODELS / "3ddfa_param_mean_std.npz")
        self.mean, self.std = ms["mean"], ms["std"]

    def run(self, img, boxes):
        crops = []
        for l, t, r, b in boxes:
            old = (r - l + b - t) / 2
            cx, cy = (l + r) / 2, (t + b) / 2 + old * 0.14
            s = old * 1.58
            crops.append(cv2.resize(crop(img, cx - s / 2, cy - s / 2, cx + s / 2, cy + s / 2), (120, 120)))
        x = (np.stack(crops).astype(np.float32).transpose(0, 3, 1, 2) - 127.5) / 128
        params = self.sess.run(None, {"input": x})[0] * self.std + self.mean
        out = np.zeros((len(boxes), 2), np.float32)
        for i, p in enumerate(params):
            P = p[:12].reshape(3, 4)
            r1 = P[0, :3] / np.linalg.norm(P[0, :3])
            r2 = P[1, :3] / np.linalg.norm(P[1, :3])
            r3 = np.cross(r1, r2)
            yaw = np.arcsin(np.clip(r3[0], -1, 1))
            pitch = np.arctan2(r3[1] / max(np.cos(yaw), 1e-6), r3[2] / max(np.cos(yaw), 1e-6))
            out[i] = np.degrees([yaw, pitch])
        return out

class GenderAge:
    """insightface genderage：返回每张脸的“男性”分数（>0 偏男，<0 偏女）。"""

    def __init__(self):
        self.sess = _session("genderage.onnx", "data", size=(3, 96, 96))
        self.inp = self.sess.get_inputs()[0].name

    def run(self, img, boxes):
        crops = []
        for x1, y1, x2, y2 in boxes:
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            s = 96 / (max(x2 - x1, y2 - y1) * 1.5)
            M = np.array([[s, 0, 48 - cx * s], [0, s, 48 - cy * s]], np.float32)
            crops.append(cv2.warpAffine(img, M, (96, 96), borderValue=0))
        blob = cv2.dnn.blobFromImages(crops, 1.0, (96, 96), (0, 0, 0), swapRB=True)
        out = self.sess.run(None, {self.inp: blob})[0]
        return out[:, 1] - out[:, 0]


class Prep:
    """显卡预处理（models/prep_nv12.onnx，由 tools/make_prep_onnx.py 生成）：
    NV12 原始画面 -> BGR 整图 + SCRFD 输入，代替 CPU 上的转色和缩图。"""

    def __init__(self, det: SCRFD, w, h):
        so = ort.SessionOptions()
        so.log_severity_level = 3
        self.sess = ort.InferenceSession(str(MODELS / "prep_nv12.onnx"), so, providers=["CUDAExecutionProvider"])
        _, nh, nw = det.fit(w, h)
        self.dsize = np.array([1, 3, nh, nw], np.int64)
        self.pads = np.array([0, 0, 0, 0, 0, 0, det.H - nh, det.W - nw], np.int64)

    def run(self, nv12):
        return self.sess.run(None, {"nv12": nv12, "dsize": self.dsize, "pads": self.pads})


def prep_ok(w, h) -> bool:
    return w % 2 == 0 and h % 2 == 0 and gpu_ok() and (MODELS / "prep_nv12.onnx").exists()


# ---------------------------------------------------------------- 分析（多进程：每个进程自己解码一小段、自己识别）

CHUNK_SEC = 60.0     # 每段长一点，减少启动解码器的空档（20 秒 -> 60 秒，快约 10%）
WORKERS = 4          # 识别进程数；每个进程一套模型，约占 1GB 显存
CPU_SHARE = 0.0      # 这部分片段用 CPU 解码（实测和识别抢 CPU，反而更慢，默认全用显卡解码）
CPU_DEC_THREADS = 4
_MODELS = None       # 子进程里的模型
_PREP = None         # 子进程里的显卡预处理 ((w, h), Prep)
_COUNT = None        # 子进程里：各进程共用的计数 [已看帧数, 找到的人脸数]，让进度边看边走


class Models:
    def __init__(self, portrait=False):
        self.det = SCRFD(portrait)
        self.arc = ArcFace()
        self.pose = HeadPose()
        self.gender = GenderAge()

    def frame(self, img, scale, blob=None):
        boxes, scores, kpss = self.det.detect(img, blob=blob)
        if len(boxes):
            keep = (boxes[:, 3] - boxes[:, 1]) * scale >= MIN_FACE_PX
            boxes, scores, kpss = boxes[keep], scores[keep], kpss[keep]
        if not len(boxes):
            return None
        return boxes, scores, self.arc.run(img, kpss), self.pose.run(img, boxes), self.gender.run(img, boxes)


def _blocking_sync():
    """让 CUDA 等显卡时“睡着等”而不是空转：显卡在算时 CPU 不再白白占满。必须在建模型前调用。"""
    import ctypes
    import glob
    for dll in glob.glob(str(ROOT / ".venv" / "Lib" / "site-packages" / "nvidia" / "**" / "cudart64*.dll"), recursive=True):
        try:
            ctypes.WinDLL(dll).cudaSetDeviceFlags(4)  # cudaDeviceScheduleBlockingSync
        except OSError:
            pass


def _worker_init(portrait, count):
    global _MODELS, _COUNT, cv2
    _COUNT = count
    import cv2
    import multiprocessing as mp
    import threading
    from multiprocessing.connection import wait
    parent = mp.parent_process()
    if parent is not None:
        # 主程序一旦退出（包括被强制结束），识别进程跟着退出，不留在后台占内存和显存
        threading.Thread(target=lambda: (wait([parent.sentinel]), os._exit(0)), daemon=True).start()
    if os.name == "nt":
        import ctypes
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        k32.SetPriorityClass(ctypes.c_void_p(k32.GetCurrentProcess()), BELOW_NORMAL)
    try:
        ort.preload_dlls()
    except Exception:
        pass
    _blocking_sync()
    _MODELS = Models(portrait)


def _worker_ping(_=None):
    return os.getpid()


def _read_chunk(video, w, h, start, length, gpu, nv12, sig_path):
    """一次解码出两路：每秒 SAMPLE_FPS 张整图（逐张 yield，给识别用）+ 每秒 CUT_FPS 张 32x18 小图（写到 sig_path，找镜头切换用）。
    nv12=True：整图不在 CPU 上转色，直接给 NV12 原始数据（形状 [h*3/2, w]），交给显卡预处理。"""
    cmd = ["ffmpeg", "-v", "error"]
    if gpu:
        cmd += ["-hwaccel", "cuda", "-hwaccel_output_format", "cuda", "-skip_frame", "noref"]  # 不解码用不到的非参考帧，解码快近一倍
    else:
        cmd += ["-threads", str(CPU_DEC_THREADS), "-skip_loop_filter", "all"]
    cmd += ["-ss", f"{start:.3f}", "-t", f"{length:.3f}", "-i", video]
    fmt = "nv12" if nv12 else "bgr24"
    if gpu:
        # scale_cuda=format=nv12：10bit 视频先在显卡上转成 8bit，否则下载会失败、退回很慢的 CPU 解码
        big = f"framestep={STEP},scale_cuda=format=nv12,hwdownload,format=nv12,format={fmt}"
        small = f"scale_cuda=240:136:format=nv12,hwdownload,format=nv12,scale=32:18:flags=area,format=bgr24"
    else:
        big = f"framestep={STEP},format={fmt}"
        small = "scale=32:18:flags=area,format=bgr24"
    cmd += ["-filter_complex", f"[0:v]fps={CUT_FPS},split=2[a][b];[a]{big}[big];[b]{small}[small]",
            "-map", "[big]", "-f", "rawvideo", "-pix_fmt", fmt, "pipe:1",
            "-map", "[small]", "-f", "rawvideo", "-pix_fmt", "bgr24", "-y", sig_path]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                         creationflags=NO_WINDOW | BELOW_NORMAL)
    shape = (h * 3 // 2, w) if nv12 else (h, w, 3)
    size = shape[0] * shape[1] * (1 if nv12 else 3)
    try:
        while True:
            buf = p.stdout.read(size)
            if len(buf) < size:
                return
            yield np.frombuffer(buf, np.uint8).reshape(shape)
    finally:
        p.stdout.close()
        try:
            p.wait(10)  # 正常读完：等它把小图文件写完
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()


def _worker_chunk(video, w, h, i0, count, fps, scale, gpu_first=True):
    """子进程：解码第 [i0, i0+count) 个识别帧这段并识别。
    返回 (i0, 读到的识别帧数, 画面签名[每秒 CUT_FPS 张], [(帧号, 结果)])。"""
    import tempfile
    global _PREP
    use_prep = prep_ok(w, h)
    if use_prep and (_PREP is None or _PREP[0] != (w, h)):
        _PREP = ((w, h), Prep(_MODELS.det, w, h))
    sig_path = os.path.join(tempfile.gettempdir(), f"zl2_sig_{os.getpid()}.raw")

    def run(gpu):
        n, faces = 0, []
        for k, raw in enumerate(_read_chunk(video, w, h, i0 / fps, count / fps, gpu, use_prep, sig_path)):
            if k >= count:
                break
            img, blob = _PREP[1].run(raw) if use_prep else (raw, None)
            r = _MODELS.frame(img, scale, blob)
            if r is not None:
                faces.append((i0 + k, r))
            n = k + 1
            with _COUNT.get_lock():
                _COUNT[0] += 1
                _COUNT[1] += len(r[0]) if r is not None else 0
        try:
            sigs = np.fromfile(sig_path, np.uint8)
            sigs = sigs[:len(sigs) // (18 * 32 * 3) * (18 * 32 * 3)].reshape(-1, 18, 32, 3)[:count * STEP]
        except (OSError, ValueError):
            sigs = np.zeros((0, 18, 32, 3), np.uint8)
        return n, sigs, faces

    n, sigs, faces = run(gpu_first)
    if n == 0 and gpu_first:
        n, sigs, faces = run(False)  # 显卡解不了这种编码：这段改用 CPU
    try:
        os.remove(sig_path)
    except OSError:
        pass
    return i0, n, sigs, faces


class Analyzer:
    """进程池常驻：第一次启动要加载模型（TensorRT 首次还要生成引擎），之后复用。"""

    def __init__(self):
        self.pool = None
        self.portrait = None
        self.lock = threading.Lock()

    def _load(self, portrait):
        with self.lock:  # 后台预加载和点“开始分析”可能同时进来：只建一次
            if self.pool is not None and self.portrait == portrait:
                return
            self._shutdown()
            import multiprocessing as mp
            from concurrent.futures import ProcessPoolExecutor
            ctx = mp.get_context("spawn")
            self.count = ctx.Array("q", 2)
            pool = ProcessPoolExecutor(WORKERS, mp_context=ctx,
                                       initializer=_worker_init, initargs=(portrait, self.count))
            self.pool, self.portrait = pool, portrait
            try:
                # 等所有进程把模型加载好，避免第一段计时不准
                list(pool.map(_worker_ping, range(WORKERS * 2)))
            except Exception:
                if self.pool is pool:
                    self._shutdown()
                raise

    def warm(self, portrait):
        """导入视频后在后台先把识别进程和模型加载好，点“开始分析”时就不用再等。不阻塞界面。"""
        def run():
            try:
                self._load(portrait)
            except Exception:
                pass  # 预加载失败不要紧，点“开始分析”时会再试并把错误显示出来
        threading.Thread(target=run, daemon=True).start()

    def _shutdown(self):
        pool, self.pool, self.portrait = self.pool, None, None
        if pool is not None:
            procs = list((getattr(pool, "_processes", None) or {}).values())
            pool.shutdown(wait=False, cancel_futures=True)
            for p in procs:  # 直接结束识别进程：不等正在算的那段（最长 60 秒），关软件、取消都秒退
                try:
                    p.kill()
                except Exception:
                    pass

    def close(self):
        """不等后台预加载：直接结束已有的识别进程。正在预加载的进程会被结束，预加载线程随之失败退出。"""
        self._shutdown()

    def analyze(self, video, progress=None, stop=None):
        """返回 dict，并写缓存。progress(已处理秒, 总秒, 速度倍数, 已找到的人脸数)。"""
        from concurrent.futures import FIRST_COMPLETED, wait
        cp = cache_path(video)
        if cp.exists():
            d = np.load(cp)
            return {k: d[k] for k in d.files}
        stop = stop or (lambda: False)
        info = probe(video)
        self._load(info.height > info.width)
        scale = 1080 / max(1, min(info.width, info.height))  # 竖屏/4K 统一按短边 1080 算脸大小
        fps = SAMPLE_FPS
        total = int(np.ceil(max(info.duration, 1 / fps) * fps))
        step = int(CHUNK_SEC * fps)
        count = self.count
        count[0] = count[1] = 0
        t0 = time.perf_counter()
        starts = list(range(0, total, step))
        futs = {self.pool.submit(_worker_chunk, video, info.width, info.height, i0, min(step, total - i0), fps, scale,
                                 int((k + 1) * CPU_SHARE) == int(k * CPU_SHARE))  # 按比例均匀穿插 CPU 解码段
                for k, i0 in enumerate(starts)}
        sigs = np.zeros((total * STEP, 18, 32, 3), np.uint8)
        seen = np.zeros(total, bool)          # 识别帧
        seen_c = np.zeros(total * STEP, bool)  # 找切换用的小图
        results = {}
        done_frames = 0
        nfaces = 0
        pending = futs
        while pending:
            finished, pending = wait(pending, timeout=0.25, return_when=FIRST_COMPLETED)
            for f in finished:
                i0, nb, sg, faces = f.result()
                n = min(nb, total - i0)
                seen[i0:i0 + n] = True
                m = min(len(sg), total * STEP - i0 * STEP)
                sigs[i0 * STEP:i0 * STEP + m] = sg[:m]
                seen_c[i0 * STEP:i0 * STEP + m] = True
                done_frames += min(step, total - i0)
                for idx, r in faces:
                    if idx < total:
                        results[idx] = r
                        nfaces += len(r[0])
            if progress:
                # 整段看完才有结果，但进度按各进程实时看到的帧数走（个别段帧数不足时以看完的段为准）
                live = min(max(done_frames, count[0]), total if not pending else total - 1)
                sec = live / fps
                progress(min(sec, info.duration), info.duration, sec / max(time.perf_counter() - t0, 1e-6), max(nfaces, count[1]))
            if stop():
                for f in pending:
                    f.cancel()
                raise InterruptedError("已取消")
        n = int(np.max(np.where(seen)[0])) + 1 if seen.any() else 0
        if n == 0:
            raise UserError(L("读不到视频画面，文件可能损坏或格式不支持", "No picture could be read. The file may be damaged or its format is not supported"))
        nc = n * STEP
        sig = sigs[:nc].astype(np.float32)
        diffs = np.zeros(nc, np.float32)
        diffs[1:] = np.mean(np.abs(sig[1:] - sig[:-1]), axis=(1, 2, 3)) / 255
        diffs[1:][~seen_c[1:nc] | ~seen_c[:nc - 1]] = 0
        F, B, S, E, Y, P, G = [], [], [], [], [], [], []
        for idx in sorted(results):
            if idx >= n:
                continue
            boxes, scores, emb, ang, gen = results[idx]
            for i in range(len(boxes)):
                F.append(idx); B.append(boxes[i]); S.append(scores[i]); E.append(emb[i])
                Y.append(ang[i, 0]); P.append(ang[i, 1]); G.append(gen[i])
        d = {
            "frame": np.array(F, np.int32), "box": np.array(B, np.float32).reshape(-1, 4),
            "score": np.array(S, np.float32), "emb": np.array(E, np.float32).reshape(-1, 512),
            "yaw": np.array(Y, np.float32), "pitch": np.array(P, np.float32), "male": np.array(G, np.float32),
            "diff": diffs, "cut_fps": np.float32(CUT_FPS), "nframes": np.int32(n),
            "fps": np.float32(SAMPLE_FPS), "duration": np.float32(info.duration),
            "size": np.array([info.width, info.height], np.int32),
            "elapsed": np.float32(time.perf_counter() - t0),
        }
        np.savez(cp, **d)
        return d
