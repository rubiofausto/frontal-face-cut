"""规则：按人归类、锁定目标、生成片段、按时长挑片段。全部是纯计算，改参数后可以立刻重算。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .lang import L

SIM_RECOG = 0.40   # 单帧认出是目标
SIM_TRACK = 0.15   # 同一条连续轨迹里，侧脸也认作目标的最低相似度
SNAP = 0.6         # 片段边界离镜头切换点这么近时，贴到切换点上
CUT_DIFF = 0.22    # 相邻采样帧画面差异超过它视为镜头切换


@dataclass
class Rules:
    yaw: float = 45.0
    pitch: float = 30.0
    tolerance: float = 1.5   # 允许正脸中断的秒数（严苛度）
    min_len: float = 1.5     # 最短片段秒数
    target: float = 0.0      # 成片目标秒数，0=全部
    min_face: float = 0.0    # 远景过滤：脸高低于它（按 1080 短边算）当作不在


PRESETS = {"loose": (55, 35), "std": (45, 30), "strict": (30, 20)}   # 正脸标准：左右、抬低头上限
FAR = {"all": 0, "nofar": 80, "close": 150}                          # 远景：脸高下限


def face_h(d, i) -> float:
    """脸高，统一换算到短边 1080。"""
    w, h = (int(x) for x in d["size"])
    return float(d["box"][i][3] - d["box"][i][1]) * 1080 / max(1, min(w, h))


def face_hs(d, idx) -> np.ndarray:
    """一次算一批脸高，换算方法和 face_h 一样。"""
    w, h = (int(x) for x in d["size"])
    b = d["box"][idx]
    return (b[:, 3] - b[:, 1]).astype(np.float64) * 1080 / max(1, min(w, h))


@dataclass
class Segment:
    start: float
    end: float
    frontal: float   # 片段内正脸占比
    size: float      # 平均脸高（像素）
    score: float
    keep: bool = True

    @property
    def length(self):
        return self.end - self.start


def shot_cuts(d) -> np.ndarray:
    """镜头切换时间（秒）。画面差异按 cut_fps 记录（旧缓存没有这一项，和识别帧同频）。"""
    diff = d["diff"]
    cfps = float(d["cut_fps"]) if "cut_fps" in d else float(d["fps"])
    idx = np.where(diff >= CUT_DIFF)[0]
    out, last = [], -99
    for i in idx:
        if i - last >= 2:
            out.append(i)
            last = i
    return np.array(out, float) / cfps  # 第 i 张小图是新镜头的第一帧


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def by_frame(d):
    nf = int(d["nframes"])
    out = [[] for _ in range(nf)]
    for i, f in enumerate(d["frame"]):
        out[f].append(i)
    return out


def tracks(d, cuts=None):
    """把相邻采样帧里位置接近的脸连成轨迹（允许中间漏 1 帧，不跨镜头切换）。返回每张脸的轨迹号。"""
    if cuts is None:
        cuts = shot_cuts(d)
    fps = float(d["fps"])
    cutset = set(int(np.ceil(t * fps - 1e-6)) for t in cuts)  # 切换后的第一个识别帧
    bf = by_frame(d)
    tid = np.full(len(d["frame"]), -1, int)
    active = {}  # 轨迹号 -> (最后帧, 最后框)
    nxt = 0
    for n, idx in enumerate(bf):
        if n in cutset:
            active = {}
        active = {k: v for k, v in active.items() if n - v[0] <= 2}
        pairs = sorted(((iou(d["box"][i], v[1]), i, k) for i in idx for k, v in active.items()), reverse=True)
        used_i, used_k = set(), set()
        for v, i, k in pairs:
            if v < 0.3 or i in used_i or k in used_k:
                continue
            tid[i] = k
            used_i.add(i); used_k.add(k)
        for i in idx:
            if tid[i] < 0:
                tid[i] = nxt
                nxt += 1
            active[tid[i]] = (n, d["box"][i])
    return tid


@dataclass
class Person:
    center: np.ndarray
    rep: int          # 代表脸下标（做头像）
    count: int        # 清楚正脸的张数
    share: float      # 占所有清楚正脸的比例
    male: float       # >0 偏男，<0 偏女


MERGE_SIM = 0.45      # 两类中心相似度超过它就当成同一个人（远近、清晰度不同造成的拆分）
MAIN_SHARE = 0.03     # 占比低于 3% 的人收进“其他”


def people(d, min_count=5) -> list[Person]:
    """用清楚的正脸归类：先贪心分组，再把中心很像的组合并。按张数从多到少排列。"""
    if not len(d["frame"]):
        return []
    h = d["box"][:, 3] - d["box"][:, 1]
    good = np.where((h >= 60) & (np.abs(d["yaw"]) <= 30) & (np.abs(d["pitch"]) <= 30))[0]
    # 每组只记累加和，新脸进组时加一次就能得到新中心（原来每次重算整组平均，长视频会卡几分钟）
    emb = d["emb"]
    C = np.zeros((64, emb.shape[1]), np.float64)   # 各组中心
    S = np.zeros_like(C)                          # 各组 emb 累加和
    members = []
    for i in good:
        e = emb[i]
        k = len(members)
        if k:
            sims = C[:k] @ e
            j = int(sims.argmax())
            if sims[j] >= 0.5:
                members[j].append(i)
                S[j] += e
                C[j] = S[j] / np.linalg.norm(S[j])
                continue
        if k == len(C):
            C = np.vstack([C, np.zeros_like(C)])
            S = np.vstack([S, np.zeros_like(S)])
        C[k] = S[k] = e
        members.append([i])
    centers, sums = list(C[:len(members)]), list(S[:len(members)])
    # 合并：反复把最像的两组并起来，直到没有超过阈值的
    while len(centers) > 1:
        M = np.array(centers) @ np.array(centers).T
        np.fill_diagonal(M, -1)
        a, b = np.unravel_index(int(M.argmax()), M.shape)
        if M[a, b] < MERGE_SIM:
            break
        a, b = min(a, b), max(a, b)
        members[a] += members.pop(b)
        centers.pop(b)
        sums[a] = sums[a] + sums.pop(b)
        centers[a] = sums[a] / np.linalg.norm(sums[a])
    total = max(1, sum(len(m) for m in members))
    male = d["male"] if "male" in d else np.zeros(len(d["frame"]), np.float32)
    out = []
    for c, m in zip(centers, members):
        if len(m) >= min_count:
            rep = max(m, key=lambda i: (d["box"][i][3] - d["box"][i][1]) * (1 - abs(d["yaw"][i]) / 90))
            out.append(Person(c, int(rep), len(m), len(m) / total, float(np.median(male[m]))))
    out.sort(key=lambda p: -p.count)
    return out


def lock(d, ref, tid=None):
    """每个采样帧里找出目标的脸下标（没有则 -1）。
    先逐张算相似度；同一条轨迹里只要有一张认出是目标，整条轨迹（含侧脸）都算目标。"""
    if tid is None:
        tid = tracks(d)
    sim = d["emb"] @ ref
    ntr = int(tid.max()) + 1 if len(tid) else 0
    best = np.full(ntr, -1.0)
    np.maximum.at(best, tid, sim)
    track_ok = best >= SIM_RECOG
    bf = by_frame(d)
    target = np.full(len(bf), -1, int)
    for n, idx in enumerate(bf):
        cand = [i for i in idx if sim[i] >= SIM_RECOG or (track_ok[tid[i]] and sim[i] >= SIM_TRACK)]
        if cand:
            target[n] = max(cand, key=lambda i: (best[tid[i]], sim[i]))
    return target, sim


def frame_states(d, target, rules: Rules):
    """每个采样帧：2=目标正脸，1=目标在但不是正脸，0=目标不在。"""
    r = frame_reasons(d, target, rules)
    return np.where(r == FRONT, 2, np.where((r == SIDE) | (r == PITCH), 1, 0))


def segments(d, target, rules: Rules, cuts=None) -> list[Segment]:
    fps = float(d["fps"])
    dur = float(d["duration"]) or len(target) / fps
    if cuts is None:
        cuts = shot_cuts(d)
    cut_t = np.asarray(cuts, float)
    st = frame_states(d, target, rules)
    good = np.where(st == 2)[0]
    if not len(good):
        return []
    # 正脸帧连成段；中断不超过 tolerance 秒就接起来
    runs = []
    s = e = good[0]
    for n in good[1:]:
        if (n - e - 1) / fps <= rules.tolerance:
            e = n
        else:
            runs.append((s, e)); s = e = n
    runs.append((s, e))
    segs = []
    for s, e in runs:
        a, b = s / fps, min(dur, (e + 1) / fps)
        # 边界贴到附近的镜头切换点
        near = cut_t[np.abs(cut_t - a) <= SNAP]
        if len(near):
            a = float(near[np.argmin(np.abs(near - a))])
        near = cut_t[np.abs(cut_t - b) <= SNAP]
        if len(near):
            b = float(near[np.argmin(np.abs(near - b))])
        if b - a < rules.min_len:
            continue
        idx = [target[n] for n in range(s, e + 1) if st[n] == 2]
        frontal = float(np.mean(st[s:e + 1] == 2))
        size = float(np.mean([d["box"][i][3] - d["box"][i][1] for i in idx])) if idx else 0.0
        score = frontal * np.sqrt(max(size, 1.0))
        segs.append(Segment(a, b, frontal, size, score))
    return pick(segs, rules.target)


def pick(segs: list[Segment], target: float) -> list[Segment]:
    """目标时长：按质量从高到低挑，不超过目标时长；结果按原片时间排列。0=全部保留。"""
    for s in segs:
        s.keep = True
    if target <= 0 or sum(s.length for s in segs) <= target:
        return segs
    for s in segs:
        s.keep = False
    total = 0.0
    for s in sorted(segs, key=lambda s: -s.score):
        if total + s.length <= target:
            s.keep = True
            total += s.length
    return segs


# ---------------------------------------------------------------- 剪掉原因（原片检查用）

ABSENT, SIDE, PITCH, FRONT, FAR_CODE = 0, 1, 2, 3, 4


def frame_reasons(d, target, rules: Rules) -> np.ndarray:
    """每个采样帧的原因码：ABSENT 不在，SIDE 侧脸，PITCH 抬低头，FRONT 正脸，FAR_CODE 远景（脸太小）。"""
    out = np.full(len(target), ABSENT, int)
    n = np.where(target >= 0)[0]
    i = target[n]
    out[n] = np.where(face_hs(d, i) < rules.min_face, FAR_CODE,
                      np.where(np.abs(d["yaw"][i]) > rules.yaw, SIDE,
                               np.where(np.abs(d["pitch"][i]) > rules.pitch, PITCH, FRONT)))
    return out


KEEP, UNSEL, CUT = "keep", "unsel", "cut"


def explain(d, target, reasons, segs: list[Segment], rules: Rules, t: float) -> tuple[str, str]:
    """原片时间 t 为什么在/不在成片里。返回 (一句话, 类别 KEEP/UNSEL/CUT)。"""
    fps = float(d["fps"])
    n = min(len(target) - 1, max(0, int(t * fps)))
    for s in segs:
        if s.start <= t < s.end:
            return (L("✓ 成片", "✓ in result"), KEEP) if s.keep else (L("○ 未选", "○ not selected"), UNSEL)
    r = int(reasons[n])
    i = int(target[n])
    if r == ABSENT:
        return L("✂ 不在画面", "✂ not in frame"), CUT
    if r == FAR_CODE:
        return L("✂ 远景", "✂ distant shot"), CUT
    yaw, pitch = float(d["yaw"][i]), float(d["pitch"][i])
    if r == SIDE:
        return L(f"✂ 侧脸 {abs(yaw):.0f}°（限 {rules.yaw:.0f}°）", f"✂ side {abs(yaw):.0f}° (max {rules.yaw:.0f}°)"), CUT
    if r == PITCH:
        return L(f"✂ {'低头' if pitch > 0 else '抬头'} {abs(pitch):.0f}°（限 {rules.pitch:.0f}°）", f"✂ {'down' if pitch > 0 else 'up'} {abs(pitch):.0f}° (max {rules.pitch:.0f}°)"), CUT
    return L("✂ 正脸太短", "✂ too short"), CUT
