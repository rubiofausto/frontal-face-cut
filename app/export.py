"""导出：画面切成小块并行用显卡编码（NVENC），声音也按片段并行切成无损小块，最后合成。

所有切点先对齐到原片的帧格，画面块按帧数截取、声音块按采样点数截取，保证多段拼接后音画不漂移。
小块存在固定的临时目录里（按原片区分），导出失败或取消后再点导出，已做完的小块直接复用，接着往下做。
"""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .engine import NO_WINDOW, VideoInfo
from .lang import L, UserError

PARALLEL = 4      # 同时编码的画面块数
AUDIO_PARALLEL = 4
PIECE_SEC = 12.0  # 长片段切成这么长的小块，让多个编码器一起干活
AR = 48000        # 声音采样率


def nvenc_ok() -> bool:
    try:
        r = subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=c=black:s=256x256:d=0.1",
                            "-c:v", "h264_nvenc", "-f", "null", "-"], capture_output=True, creationflags=NO_WINDOW)
        return r.returncode == 0
    except OSError:
        return False


def split_at(segs: list[tuple[float, float]], cuts: list[float]) -> list[list[tuple[float, float]]]:
    """分段导出：cuts 是成片上的刀口（成片秒数），切 N 刀分 N+1 份；刀口落在片段中间就把片段切开。"""
    cuts = sorted(cuts)
    parts, acc, k = [[]], 0.0, 0
    for a, b in segs:
        while k < len(cuts) and cuts[k] < acc + (b - a):
            t = a + max(0.0, cuts[k] - acc)
            if t > a:
                parts[-1].append((a, t))
            parts.append([])
            acc += t - a
            a = t
            k += 1
        parts[-1].append((a, b))
        acc += b - a
    return [p for p in parts if p]


def part_paths(out: str, n: int) -> list[str]:
    """多个文件时放进同名文件夹：1212-1.mp4 → 1212-1/1212-1-1.mp4、1212-1-2.mp4…"""
    if n <= 1:
        return [out]
    p = Path(out)
    return [str(p.parent / p.stem / f"{p.stem}-{k + 1}{p.suffix}") for k in range(n)]


def work_dir(src: str) -> Path:
    key = hashlib.sha1(os.path.abspath(src).encode("utf-8")).hexdigest()[:12]
    d = Path(tempfile.gettempdir()) / f"zl2_export_{key}"
    d.mkdir(parents=True, exist_ok=True)
    # 顺手清掉三天前留下的其他导出临时目录
    for old in Path(tempfile.gettempdir()).glob("zl2_export_*"):
        try:
            if old != d and time.time() - old.stat().st_mtime > 3 * 86400:
                shutil.rmtree(old, ignore_errors=True)
        except OSError:
            pass
    return d


def _run(cmd, procs, stop, out=None):
    """out：先写到 .part 再改名，没写完的文件不会被当成做好的块复用。"""
    if stop and stop():
        raise InterruptedError("已取消")
    tmp = None
    if out is not None:
        tmp = str(out) + ".part" + Path(out).suffix
        cmd = cmd + [tmp]
    p = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, creationflags=NO_WINDOW)
    procs.append(p)
    _, err = p.communicate()
    if stop and stop():
        raise InterruptedError("已取消")
    if p.returncode != 0:
        raise RuntimeError(err.decode("utf-8", "ignore")[-400:])
    if tmp:
        os.replace(tmp, out)


def export(src: str, segs: list[tuple[float, float]], out: str, info: VideoInfo, progress=None, stop=None,
           cuts: list[float] | None = None, pick: list[int] | None = None, merge: bool = False):
    """segs: [(开始秒, 结束秒)]，按顺序拼接。progress(0~1, 说明文字)。cuts：成片上的分割线，有分割就分成多个文件。
    pick：只导出这几段（按分割后的序号）；None=全部。merge：选中的段接成一个文件。返回 (编码器名, [输出文件])。"""
    gpu = nvenc_ok()
    fps = info.fps or 30.0
    # 先按刀口分份，再对齐帧格（刀口两边取整到同一帧，前后正好接上）
    allp = split_at(segs, cuts or [])
    parts = []
    for k, p in enumerate(allp):
        if pick is not None and k not in pick:
            continue
        fp = [(int(round(a * fps)), int(round(b * fps))) for a, b in p]
        fp = [(fa, fb) for fa, fb in fp if fb > fa]
        if fp:
            parts.append(fp)
    if merge and parts:
        parts = [[s for p in parts for s in p]]
    outs = part_paths(out, len(parts))   # 按导出顺序编号，不用原来的段号
    if not parts:
        raise UserError(L("没有可导出的片段", "Nothing to export"))
    fsegs = [s for p in parts for s in p]
    step = max(1, int(PIECE_SEC * fps))
    pieces = sorted({(fa + k, min(fb, fa + k + step)) for fa, fb in fsegs for k in range(0, fb - fa, step)})
    tmp = work_dir(src)
    vname = lambda a, b: tmp / f"v{a}_{b}_{'g' if gpu else 'c'}.mp4"
    aname = lambda a, b: tmp / f"a{a}_{b}.wav"
    procs = []
    lock = threading.Lock()
    # 进度：画面 80%，声音 12%，合成 8%（按大致耗时分配）
    total_frames = sum(b - a for a, b in pieces)
    st = {"v": 0, "a": 0}

    def report(text=None):
        if not progress:
            return
        with lock:
            p = 0.80 * st["v"] / total_frames + 0.12 * st["a"] / len(fsegs)
        if text is None:
            text = L(f"正在生成画面 {st['v'] / total_frames:.0%}", f"Encoding video {st['v'] / total_frames:.0%}") if st["v"] < total_frames else L("正在处理声音…", "Processing audio…")
        progress(min(0.92, p), text)

    def video_piece(ab):
        a, b = ab
        f = vname(a, b)
        if not f.exists():
            cmd = ["ffmpeg", "-v", "error", "-y"]
            if gpu:
                cmd += ["-hwaccel", "cuda", "-hwaccel_output_format", "cuda"]
            cmd += ["-ss", f"{a / fps:.6f}", "-i", src, "-frames:v", str(b - a), "-map", "0:v:0", "-an"]
            if gpu:
                cmd += ["-vf", "scale_cuda=format=nv12", "-c:v", "h264_nvenc", "-preset", "p2", "-tune", "hq",
                        "-rc", "vbr", "-cq", "19", "-b:v", "0"]
            else:
                cmd += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p"]
            cmd += ["-r", f"{fps:.6f}", "-video_track_timescale", "90000"]
            _run(cmd, procs, stop, f)
        with lock:
            st["v"] += b - a
        report()

    def audio_piece(ab):
        # 每段按采样点数精确截取，首尾 15 毫秒淡入淡出，接缝处不会“啪”一声
        a, b = ab
        f = aname(a, b)
        if not f.exists():
            n = round(b / fps * AR) - round(a / fps * AR)
            dur = n / AR
            af = (f"aresample={AR},afade=t=in:d=0.015,afade=t=out:st={max(0.0, dur - 0.015):.6f}:d=0.015,"
                  f"apad,atrim=end_sample={n}")
            _run(["ffmpeg", "-v", "error", "-y", "-ss", f"{a / fps:.6f}", "-t", f"{dur + 0.1:.6f}", "-i", src,
                  "-map", "0:a:0", "-vn", "-af", af, "-ac", "2", "-c:a", "pcm_s16le"], procs, stop, f)
        with lock:
            st["a"] += 1
        report()

    def audio_part(k, waits):
        # 声音块做完后马上编码成 AAC，和画面编码同时进行，最后合成只需要直接拷贝
        for f in waits:
            f.result()
        al = tmp / f"alist{k}.txt"
        al.write_text("".join(f"file '{aname(a, b).as_posix()}'\n" for a, b in parts[k]), encoding="utf-8")
        _run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(al),
              "-c:a", "aac", "-b:a", "192k"], procs, stop, tmp / f"audio{k}.m4a")

    finished = threading.Event()

    def watch():  # 一点取消（或关软件）就结束正在跑的 ffmpeg，不等它做完手上这块
        while not finished.wait(0.1):
            if stop and stop():
                for p in list(procs):  # 一直盯到导出结束：取消瞬间刚启动的 ffmpeg 也结束掉
                    if p.poll() is None:
                        p.kill()

    threading.Thread(target=watch, daemon=True).start()
    try:
        report(L("准备中…", "Preparing…"))
        with ThreadPoolExecutor(PARALLEL) as vex, ThreadPoolExecutor(AUDIO_PARALLEL) as aex:
            fa = [aex.submit(audio_piece, s) for s in fsegs] if info.has_audio else []
            fp = [aex.submit(audio_part, k, fa) for k in range(len(parts))] if info.has_audio else []
            for r in vex.map(video_piece, pieces):
                pass
            if progress and fp and not all(f.done() for f in fp):
                progress(0.92, L("正在处理声音…", "Processing audio…"))
            for f in fa + fp:
                f.result()
        for k, (part, o) in enumerate(zip(parts, outs)):
            label = L(f"正在合成文件 {k + 1}/{len(parts)}…", f"Finishing file {k + 1}/{len(parts)}…") if len(parts) > 1 else L("正在合成成片…", "Finishing…")
            if progress:
                progress(0.92 + 0.08 * k / len(parts), label)
            vl = tmp / f"vlist{k}.txt"
            vl.write_text("".join(f"file '{vname(fa_ + j, min(fb_, fa_ + j + step)).as_posix()}'\n"
                                  for fa_, fb_ in part for j in range(0, fb_ - fa_, step)), encoding="utf-8")
            cmd = ["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(vl)]
            if info.has_audio:
                cmd += ["-i", str(tmp / f"audio{k}.m4a"), "-map", "0:v:0", "-map", "1:a:0"]
            cmd += ["-c", "copy"]
            cmd += ["-movflags", "+faststart", o]
            _run(cmd, procs, stop)
        if progress:
            progress(1.0, L("完成", "Done"))
        shutil.rmtree(tmp, ignore_errors=True)  # 成功才删；失败或取消时留着，下次接着做
        return ("NVENC" if gpu else "CPU"), outs
    finally:
        finished.set()
        for p in procs:
            if p.poll() is None:
                p.kill()
