"""正脸标准：可拖动的卡通人头。左右拖改侧脸上限，上下拖改低头/抬头上限。"""
from __future__ import annotations

import math

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen, QPolygonF, QRadialGradient
from PySide6.QtWidgets import QWidget

from .lang import L

NU, NV = 48, 28
LIGHT = np.array([-0.25, -0.35, 1.0]) / np.linalg.norm([-0.25, -0.35, 1.0])
SKIN, HAIR = np.array([250, 212, 182.0]), np.array([96, 66, 48.0])
GREEN, ORANGE = QColor("#3DDC97"), QColor("#F2A33A")


def _g(x, s):
    return np.exp(-(x * x) / (2 * s * s))


def surf(u, v):
    """卡通头表面：圆脑袋 + 小圆鼻子 + 耳朵。u=0 正前方，v>0 往上；返回 (..., 3)，y 朝下，z 朝向观众。"""
    u, v = np.asarray(u, float), np.asarray(v, float)
    sv, cv = np.sin(v), np.cos(v)
    low = np.maximum(0, -sv)
    rx = 1.0 * (1 - 0.12 * low * low)
    x, y, z = rx * cv * np.sin(u), -1.02 * sv, 0.96 * cv * np.cos(u)
    du = np.arctan2(np.sin(u), np.cos(u))
    bump = 0.07 * _g(du, 0.10) * _g(v + 0.10, 0.09)
    bump = bump + 0.16 * (_g(du - math.pi / 2, 0.11) + _g(du + math.pi / 2, 0.11)) * _g(v + 0.02, 0.13)
    n = np.sqrt(x * x + y * y + z * z)
    k = 1 + bump / n
    return np.stack([x * k, y * k, z * k], -1)


def rot(p, a, b):
    """先左右（a，鼻尖往画面右为正）再上下（b，低头为正），角度单位度。"""
    ca, sa = math.cos(math.radians(a)), math.sin(math.radians(a))
    cb, sb = math.cos(math.radians(b)), math.sin(math.radians(b))
    x, y, z = p[..., 0], p[..., 1], p[..., 2]
    x1, z1 = x * ca + z * sa, -x * sa + z * ca
    return np.stack([x1, y * cb + z1 * sb, -y * sb + z1 * cb], -1)


def direction(a, b):
    return math.sin(math.radians(a)), math.cos(math.radians(a)) * math.sin(math.radians(b))


def _mesh():
    u = np.linspace(-math.pi, math.pi, NU + 1)
    v = np.linspace(-math.pi / 2, math.pi / 2, NV + 1)
    uu, vv = np.meshgrid(u, v, indexing="ij")
    P = surf(uu, vv)                                    # (NU+1, NV+1, 3)
    quads = np.stack([P[:-1, :-1], P[1:, :-1], P[1:, 1:], P[:-1, 1:]], 2).reshape(-1, 4, 3)
    def hair_f(uu, vv):
        """>0 是头发，<0 是皮肤；0 就是发际线。"""
        du = math.atan2(math.sin(uu), math.cos(uu))
        t = min(1.0, max(0.0, (math.cos(uu) + 0.2) / 1.1))
        ss = t * t * (3 - 2 * t)
        line = vv - (-0.5 + 0.92 * ss + 0.05 * math.cos(du * 14) * ss)   # 前额刘海（波浪边），往后脑盖下来
        ear = ((abs(du) - math.pi / 2) / 0.2) ** 2 + ((vv + 0.02) / 0.26) ** 2 - 1   # 耳朵露出来
        return min(line, ear * 0.1)
    # 每个格子沿发际线切开：一块皮肤一块头发，边缘是平滑曲线，不出锯齿
    pts, parts = [], []
    for i in range(NU):
        for j in range(NV):
            corners = [(u[i], v[j]), (u[i + 1], v[j]), (u[i + 1], v[j + 1]), (u[i], v[j + 1])]
            fs = [hair_f(*c) for c in corners]
            hair_poly, skin_poly = [], []
            for k in range(4):
                (pu, pv), fp = corners[k], fs[k]
                (qu, qv), fq = corners[(k + 1) % 4], fs[(k + 1) % 4]
                (hair_poly if fp >= 0 else skin_poly).append((pu, pv))
                if (fp >= 0) != (fq >= 0):
                    t = fp / (fp - fq)
                    x = (pu + (qu - pu) * t, pv + (qv - pv) * t)
                    hair_poly.append(x); skin_poly.append(x)
            cell = []
            for poly, is_hair in ((skin_poly, False), (hair_poly, True)):
                if len(poly) >= 3:
                    cell.append((len(pts), len(pts) + len(poly), is_hair))
                    pts += poly
            parts.append(cell)
    pts = np.array(pts)
    return quads, surf(pts[:, 0], pts[:, 1]), parts


def _ring(cu, cv, ru, rv, n=18):
    t = np.arange(n) / n * 2 * math.pi
    return np.stack([cu + ru * np.cos(t), cv + rv * np.sin(t)], -1)


def _arc(u0, u1, f, n=12):
    t = np.linspace(0, 1, n + 1)
    return np.stack([u0 + (u1 - u0) * t, f(t)], -1)


# 五官：(参数坐标点, 颜色, 线宽；0 = 填充)
FEATURES = []
for _s in (-1, 1):
    FEATURES += [
        (_ring(_s * 0.42, -0.20, 0.11, 0.06), QColor(255, 128, 128, 90), 0),                       # 腮红
        (_ring(_s * 0.30, 0.02, 0.085, 0.13, 24), QColor("#2b1d16"), 0),                           # 眼睛
        (_ring(_s * 0.30 - 0.03, 0.08, 0.03, 0.04, 12), QColor("#ffffff"), 0),                      # 高光
        (_arc(_s * 0.20, _s * 0.40, lambda t: 0.24 + 0.03 * np.sin(t * math.pi)), QColor("#5a3d2c"), 2.4),  # 眉
    ]
FEATURES.append((_arc(-0.16, 0.16, lambda t: -0.30 - 0.07 * np.sin(t * math.pi), 14), QColor("#9a3f3f"), 2.6))  # 笑嘴
FEATURES = [(surf(pts[:, 0], pts[:, 1]), c, w) for pts, c, w in FEATURES]


class HeadPose(QWidget):
    """limitsChanged(侧脸上限, 低头抬头上限)：松手时发出。poseChanged(a, b)：人头角度变了（换照片用）。"""
    limitsChanged = Signal(int, int)
    liveChanged = Signal(int, int)
    poseChanged = Signal(float, float)

    def __init__(self, yaw=45, pitch=30, parent=None):
        super().__init__(parent)
        self.lim_y, self.lim_p = int(yaw), int(pitch)
        self.cur = [float(self.lim_y), 0.0]
        self.tgt = [float(self.lim_y), 0.0]
        self.drag = None
        self.hover = False
        self.quads, self.pts, self.parts = _mesh()
        self.timer = QTimer(self)
        self.timer.setInterval(16)
        self.timer.timeout.connect(self._tick)
        self.demo_id = 0
        self.setFixedHeight(150)
        self.setCursor(Qt.OpenHandCursor)
        self.setToolTip(L("按住人头拖：左右拖改侧脸，上下拖改低头/抬头", "Drag the head: left/right sets the side turn, up/down sets the tilt"))

    # ---------------------------------------------------------------- 对外
    def set_limits(self, yaw, pitch, show=None):
        """外部改了数值（输入框/预设）。show='y' 转去看侧脸上限，'p' 看低头上限，'demo' 依次演示。"""
        self.lim_y, self.lim_p = int(yaw), int(pitch)
        self.demo_id += 1
        if show == "y":
            self._go(self.lim_y, 0)
        elif show == "p":
            self._go(0, self.lim_p)
        elif show == "demo":
            k = self.demo_id
            self._go(self.lim_y, 0)
            QTimer.singleShot(900, lambda: k == self.demo_id and not self.drag and self._go(0, self.lim_p))
            QTimer.singleShot(1800, lambda: k == self.demo_id and not self.drag and self._go(self.lim_y, 0))
        self.update()

    def _go(self, a, b):
        self.tgt = [float(a), float(b)]
        self.timer.start()

    # ---------------------------------------------------------------- 动画
    def _tick(self):
        a0, b0 = self.cur
        if not self.drag:
            self.cur[0] += (self.tgt[0] - self.cur[0]) * 0.18
            self.cur[1] += (self.tgt[1] - self.cur[1]) * 0.18
            if abs(self.tgt[0] - self.cur[0]) < 0.05 and abs(self.tgt[1] - self.cur[1]) < 0.05:
                self.cur = list(self.tgt)
                self.timer.stop()
        elif self.drag.get("axis") == "y":
            self.cur[1] *= 0.75
        elif self.drag.get("axis") == "p":
            self.cur[0] *= 0.75
        if (a0, b0) != tuple(self.cur):
            self.poseChanged.emit(*self.cur)
        self.update()

    # ---------------------------------------------------------------- 鼠标
    def enterEvent(self, e):
        self.hover = True
        self.update()

    def leaveEvent(self, e):
        self.hover = False
        self.update()

    def mousePressEvent(self, e):
        if e.button() != Qt.LeftButton:
            return
        self.demo_id += 1
        self.drag = {"pos": e.position(), "axis": None}
        self.setCursor(Qt.ClosedHandCursor)
        self.timer.start()

    def mouseMoveEvent(self, e):
        if not self.drag:
            return
        d = e.position() - self.drag["pos"]
        if not self.drag["axis"]:
            if math.hypot(d.x(), d.y()) < 4:
                return
            # 每次只改一个方向；从当前上限接着拖，不从正面重算
            if abs(d.x()) >= abs(d.y()):
                self.drag.update(axis="y", start=(-1 if self.cur[0] < -1 else 1) * self.lim_y)
            else:
                self.drag.update(axis="p", start=(-1 if self.cur[1] < -1 else 1) * self.lim_p)
        snap = lambda v: int(min(80, max(10, round(abs(v) / 5) * 5)))
        if self.drag["axis"] == "y":
            self.cur[0] = max(-80.0, min(80.0, self.drag["start"] + d.x() * 0.5))
            self.lim_y = snap(self.cur[0])
        else:
            self.cur[1] = max(-80.0, min(80.0, self.drag["start"] + d.y() * 0.5))
            self.lim_p = snap(self.cur[1])
        self.liveChanged.emit(self.lim_y, self.lim_p)
        self.poseChanged.emit(*self.cur)
        self.update()

    def mouseReleaseEvent(self, e):
        if not self.drag:
            return
        axis = self.drag["axis"]
        self.drag = None
        self.setCursor(Qt.OpenHandCursor)
        if axis == "y":       # 松手：停到吸附后的这一档，另一个方向回正
            self._go((-1 if self.cur[0] < 0 else 1) * self.lim_y, 0)
        elif axis == "p":
            self._go(0, (-1 if self.cur[1] < 0 else 1) * self.lim_p)
        if axis:
            self.limitsChanged.emit(self.lim_y, self.lim_p)

    # ---------------------------------------------------------------- 画
    def _zone(self, cx, cy, zr):
        ly, lp = self.lim_y, self.lim_p
        edge = [(t, -lp) for t in range(-ly, ly + 1, 2)] + [(ly, t) for t in range(-lp, lp + 1, 2)]
        edge += [(t, lp) for t in range(ly, -ly - 1, -2)] + [(-ly, t) for t in range(lp, -lp - 1, -2)]
        path = QPainterPath()
        for i, (a, b) in enumerate(edge):
            dx, dy = direction(a, b)
            pt = QPointF(cx + dx * zr, cy + dy * zr)
            path.lineTo(pt) if i else path.moveTo(pt)
        path.closeSubpath()
        return path

    def _arrow(self, p, x, y, ang):
        p.save()
        p.translate(x, y)
        p.rotate(ang)
        p.setPen(QPen(QColor(238, 241, 245, 140), 2, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        p.drawPolyline(QPolygonF([QPointF(-4, -6), QPointF(3, 0), QPointF(-4, 6)]))
        p.restore()

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        box = QRectF(0.5, 0.5, w - 1, h - 1)
        bg = QRadialGradient(w / 2, h * 0.45, max(w, h) * 0.6)
        bg.setColorAt(0, QColor("#1a2029"))
        bg.setColorAt(1, QColor("#13161b"))
        p.setPen(QPen(QColor("#3D8BFD" if self.drag else "#2E3642"), 1))
        p.setBrush(bg)
        p.drawRoundedRect(box, 8, 8)

        cx, cy = w / 2, h / 2 + 2
        zr = min(h / 2 - 8, w / 2 - 18)
        r = zr * 0.52
        a, b = self.cur
        zone = self._zone(cx, cy, zr)
        p.setPen(QPen(QColor(61, 220, 151, 200), 1.5))
        p.setBrush(QColor(61, 220, 151, 26))
        p.drawPath(zone)

        # 头：实心，按朝光程度上明暗；背面不画，由远到近画
        q = rot(self.quads, a, b)
        e1, e2 = q[:, 2] - q[:, 0], q[:, 3] - q[:, 1]
        n = np.cross(e1, e2)
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9
        ctr = q.mean(1)
        n[(n * ctr).sum(1) < 0] *= -1
        vis = np.where(n[:, 2] > -0.05)[0]
        vis = vis[np.argsort(ctr[vis, 2])]
        lam = np.clip(n[vis] @ LIGHT, 0, 1)
        rim = (1 - n[vis, 2]) ** 3 * 0.25
        k = (0.62 + 0.38 * lam)[:, None]
        skin = np.clip(SKIN * k + 255 * (rim * 0.1)[:, None], 0, 255).astype(int).tolist()
        hair = np.clip(HAIR * k + 255 * (rim * 0.15)[:, None], 0, 255).astype(int).tolist()
        xy = (rot(self.pts, a, b)[:, :2] * r + (cx, cy)).tolist()   # 转成 Python 列表再循环，快很多
        pen = QPen()
        pen.setWidthF(0.8)
        for n_, cs, ch in zip(vis.tolist(), skin, hair):
            for s0, s1, is_hair in self.parts[n_]:
                c = QColor(*(ch if is_hair else cs))
                pen.setColor(c)
                p.setPen(pen)
                p.setBrush(c)
                p.drawPolygon(QPolygonF([QPointF(x, y) for x, y in xy[s0:s1]]))

        # 五官：转到背面就不画，快到边缘时变淡
        for pts, color, lw in FEATURES:
            fq = rot(pts, a, b)
            cz = fq[:, 2].mean()
            if cz < 0.25:
                continue
            p.setOpacity(min(1.0, (cz - 0.25) / 0.25))
            poly = QPolygonF([QPointF(x, y) for x, y in (fq[:, :2] * r + (cx, cy)).tolist()])
            if lw:
                p.setPen(QPen(color, lw, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
                p.setBrush(Qt.NoBrush)
                p.drawPolyline(poly)
            else:
                p.setPen(Qt.NoPen)
                p.setBrush(color)
                p.drawPolygon(poly)
        p.setOpacity(1)

        # 绿框被头挡住的部分用虚线补上
        p.setPen(QPen(QColor(61, 220, 151, 115), 1, Qt.DashLine))
        p.setBrush(Qt.NoBrush)
        p.drawPath(zone)

        # 鼻尖朝向点（在脸上时不画）
        dx, dy = direction(a, b)
        if math.hypot(dx, dy) * zr > r * 1.05:
            ok = abs(a) <= self.lim_y + 0.5 and abs(b) <= self.lim_p + 0.5
            p.setPen(QPen(QColor("#101216"), 1.5))
            p.setBrush(GREEN if ok else ORANGE)
            p.drawEllipse(QPointF(cx + dx * zr, cy + dy * zr), 5, 5)

        if self.hover and not self.drag:
            self._arrow(p, 12, cy, 180)
            self._arrow(p, w - 12, cy, 0)
            self._arrow(p, cx, 11, -90)
            self._arrow(p, cx, h - 11, 90)
        if self.drag and self.drag.get("axis"):
            txt = L(f"侧脸 {self.lim_y}°", f"side {self.lim_y}°") if self.drag["axis"] == "y" else L(f"{'低头' if b >= 0 else '抬头'} {self.lim_p}°", f"{'down' if b >= 0 else 'up'} {self.lim_p}°")
            f = QFont(self.font())
            f.setPixelSize(13)
            f.setBold(True)
            p.setFont(f)
            rr = QRectF(cx - 44, 6, 88, 22)
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(16, 18, 22, 220))
            p.drawRoundedRect(rr, 6, 6)
            p.setPen(QColor("#EEF1F5"))
            p.drawText(rr, Qt.AlignCenter, txt)
        p.end()
