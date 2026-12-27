"""Turns out/track.npz and out/events.json into the finished video, the highlight reel, the clips and the report.

Everything is drawn on the full 1920x1080 frame, there is no side panel. Frames go straight into ffmpeg,
so the file is encoded once.
"""
import argparse
import json
import shutil
import subprocess
from functools import lru_cache
from pathlib import Path

import cv2
import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .common import (ALERT_M, AMBER, ANGLE_IDX, ANGLES, BGR, CLINCH_M, CLOSE_M, FAR_M, MAT_M, MINT, SKELETON, TEAMS,
                     mat_h, octagon, warp)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

INTRO_S, OUTRO_S = 2.5, 4.0
FONTS = {
    True: ["C:/Windows/Fonts/bahnschrift.ttf", "C:/Windows/Fonts/segoeuib.ttf",
           "/usr/share/fonts/opentype/inter/Inter-Bold.otf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"],
    False: ["C:/Windows/Fonts/segoeui.ttf", "/usr/share/fonts/opentype/inter/Inter-Regular.otf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"],
}
INK, MUTED, PANEL = (245, 245, 245), (170, 165, 160), (30, 22, 18)
ZONES = ((CLINCH_M, "CLINCH", (150, 150, 255)), (CLOSE_M, "CLOSE", AMBER), (FAR_M, "KICK RANGE", MINT),
         (99.0, "FAR", (200, 185, 170)))


def ease(x):
    return 1 - (1 - min(max(x, 0.0), 1.0)) ** 3


def zone(d):
    return next((name, col) for lim, name, col in ZONES if d < lim)


# text and shapes -------------------------------------------------------------------------------------------

@lru_cache(maxsize=None)
def font(size, bold=True):
    for p in FONTS[bold]:
        try:
            return ImageFont.truetype(p, size)
        except OSError:
            continue
    return ImageFont.load_default()


@lru_cache(maxsize=2048)
def mask_of(s, size, bold):
    f = font(size, bold)
    l, t, r, b = f.getbbox(s)
    im = Image.new("L", (r + 4, b + 4), 0)
    ImageDraw.Draw(im).text((2, 2), s, font=f, fill=255)
    return np.asarray(im, np.float32)[..., None] / 255.0


def text(img, s, x, y, size=24, col=INK, bold=True, anchor="l", alpha=1.0):
    """Antialiased text. y is the top of the line, anchor l, c or r decides what x means."""
    m = mask_of(s, size, bold)
    h, w = m.shape[:2]
    x = int(x - (w / 2 if anchor == "c" else w if anchor == "r" else 0))
    y = int(y)
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, img.shape[1]), min(y + h, img.shape[0])
    if x1 <= x0 or y1 <= y0:
        return w
    a = m[y0 - y:y1 - y, x0 - x:x1 - x] * alpha
    roi = img[y0:y1, x0:x1]
    roi[:] = (roi * (1 - a) + np.float32(col) * a).astype(np.uint8)
    return w


@lru_cache(maxsize=128)
def round_mask(w, h, r):
    big = np.zeros((h * 4, w * 4), np.uint8)
    cv2.rectangle(big, (r * 4, 0), (w * 4 - r * 4 - 1, h * 4 - 1), 255, -1)
    cv2.rectangle(big, (0, r * 4), (w * 4 - 1, h * 4 - r * 4 - 1), 255, -1)
    for cx in (r * 4, w * 4 - r * 4 - 1):
        for cy in (r * 4, h * 4 - r * 4 - 1):
            cv2.circle(big, (cx, cy), r * 4, 255, -1)
    m = cv2.resize(big, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    inner = cv2.erode(m, np.ones((3, 3), np.uint8))
    return m[..., None], (m - inner)[..., None]


def glass(img, x, y, w, h, r=16, dark=0.62):
    """Frosted card: blurred copy of what is behind it, darkened, with a thin light edge."""
    x, y = int(x), int(y)
    if x < 0 or y < 0 or x + w > img.shape[1] or y + h > img.shape[0]:
        return
    roi = img[y:y + h, x:x + w]
    small = cv2.GaussianBlur(cv2.resize(roi, (max(w // 5, 2), max(h // 5, 2)), interpolation=cv2.INTER_AREA), (0, 0), 1.5)
    card = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32) * (1 - dark) + np.float32(PANEL) * dark
    m, ring = round_mask(w, h, r)
    out = roi * (1 - m) + card * m
    out = out + ring * 40
    roi[:] = np.clip(out, 0, 255).astype(np.uint8)


def pill(img, x, y, s, col, size=20, dot=True):
    """Small dark label centered on x. Returns nothing, the width follows the text."""
    w = mask_of(s, size, True).shape[1] + (34 if dot else 22)
    h = size + 16
    glass(img, x - w // 2, y, w, h, r=h // 2, dark=0.7)
    if dot:
        cv2.circle(img, (int(x - w // 2 + 16), int(y + h // 2)), 5, col, -1, cv2.LINE_AA)
    text(img, s, x - w // 2 + (28 if dot else 11), y + 6, size, INK)


def lerp(a, b, t):
    return tuple(int(a[i] + (b[i] - a[i]) * t) for i in range(3))


def bright(col, k=0.55):
    return lerp(col, (255, 255, 255), k)


# the renderer ----------------------------------------------------------------------------------------------

class Hud:
    def __init__(self, d, ev, cfg, size, names, title, subtitle):
        self.d, self.ev, self.names = d, ev, names
        self.title, self.subtitle = title, subtitle
        self.w, self.h = size
        self.fps = float(ev["fps"])
        self.t = d["t"]
        self.hm = mat_h(cfg)
        self.inv = np.linalg.inv(self.hm)
        self.kps = d["kps"]
        self.ang = d["ang"]
        self.kicks = ev["kicks"]
        self.scores = ev["scores"]
        self.ov = np.zeros((self.h, self.w, 3), np.uint8)    # translucent shapes are drawn here, then blended once
        self.edge = self.proj(octagon(MAT_M))
        self.ring = np.stack([np.cos(np.linspace(0, 2 * np.pi, 48, endpoint=False)),
                              np.sin(np.linspace(0, 2 * np.pi, 48, endpoint=False))], 1).astype(np.float32)
        self.events = sorted([{"t": e["t_peak"], "kind": "kick", **e} for e in self.kicks] +
                             [{"t": e["t"], "kind": "score", **e} for e in self.scores], key=lambda e: e["t"])

    def proj(self, mat_pts):
        return warp(self.inv, mat_pts)

    def angle_at(self, i, k, name):
        """Joint angle averaged over three frames so the number does not flicker."""
        a = self.ang[max(i - 1, 0):i + 2, k, ANGLE_IDX[name]]
        return float(np.nanmean(a)) if (~np.isnan(a)).any() else np.nan

    # layers --------------------------------------------------------------------------------------------

    def floor(self, frame, i):
        d = self.d
        pts = self.edge.astype(np.int32).reshape(-1, 1, 2)
        near = np.nanmin(d["edge"][i]) if not np.all(np.isnan(d["edge"][i])) else 9.0
        k = 0.0 if near > ALERT_M else 1 - near / ALERT_M
        cv2.polylines(frame, [pts], True, lerp((120, 105, 90), AMBER, k), 2 + int(2 * k), cv2.LINE_AA)
        for k in range(2):
            if np.isnan(d["pos"][i, k, 0]):
                continue
            r = 0.5 if d["present"][i, k] else 0.5 + float(min(np.nan_to_num(d["pos_sd"][i, k]), 1.0))   # wider when unsure
            ring = self.proj(d["pos"][i, k] + self.ring * r).astype(np.int32)
            col = BGR[TEAMS[k]]
            if d["present"][i, k]:
                cv2.polylines(frame, [ring], True, col, 2, cv2.LINE_AA)
            else:      # hidden behind the other athlete, the ring is dotted and means "about here"
                for s in range(0, len(ring), 2):
                    cv2.line(frame, tuple(ring[s]), tuple(ring[(s + 1) % len(ring)]), col, 2, cv2.LINE_AA)
        if self.d["present"][i].all() and not np.isnan(d["dist"][i]):
            a, b = self.proj(d["pos"][i]).astype(int)
            name, col = zone(d["dist"][i])
            cv2.line(frame, tuple(a), tuple(b), col, 1, cv2.LINE_AA)

    def arc(self, frame, kp, a, b, c, col, label=None, size=15, strong=False, push=0):
        """Angle wedge at joint b between the limbs b-a and b-c, with the number next to it."""
        if min(kp[a, 2], kp[b, 2], kp[c, 2]) < 0.3:
            return
        pb = kp[b, :2]
        v1, v2 = kp[a, :2] - pb, kp[c, :2] - pb
        l1, l2 = np.linalg.norm(v1), np.linalg.norm(v2)
        if min(l1, l2) < 14:
            return
        r = float(np.clip(0.3 * min(l1, l2), 11, 30))
        a1, a2 = np.degrees(np.arctan2(v1[1], v1[0])), np.degrees(np.arctan2(v2[1], v2[0]))
        diff = (a2 - a1 + 180) % 360 - 180
        s, e = (a1, a1 + diff) if diff >= 0 else (a1 + diff, a1)
        ctr = (int(pb[0]), int(pb[1]))
        cv2.ellipse(self.ov, ctr, (int(r), int(r)), 0, s, e, col, -1, cv2.LINE_AA)
        cv2.ellipse(frame, ctr, (int(r), int(r)), 0, s, e, (255, 255, 255) if strong else col, 2, cv2.LINE_AA)
        if label:
            mid = np.radians(a1 + diff / 2)
            tx, ty = pb[0] + (r + 16) * np.cos(mid) + push, pb[1] + (r + 16) * np.sin(mid)
            text(frame, label, tx + 1, ty - size // 2 + 1, size, (0, 0, 0), anchor="c")
            text(frame, label, tx, ty - size // 2, size, AMBER if strong else INK, anchor="c")

    def people(self, frame, i, now):
        active = {e["team"]: e for e in self.kicks if e["t"] - 0.1 <= now <= e["t_end"] + 0.15}
        self.ov[:] = 0
        for k, team in enumerate(TEAMS):
            if not self.d["present"][i, k]:
                continue
            col, kp = BGR[team], self.kps[i, k]
            e = active.get(team)
            hot = set() if not e else ({11, 13, 15} if e["side"] == "L" else {12, 14, 16})
            for a, b in SKELETON:
                if kp[a, 2] > 0.3 and kp[b, 2] > 0.3:
                    pa, pb = tuple(int(v) for v in kp[a, :2]), tuple(int(v) for v in kp[b, :2])
                    on = a in hot and b in hot
                    cv2.line(frame, pa, pb, (20, 20, 20), 5, cv2.LINE_AA)
                    cv2.line(frame, pa, pb, AMBER if on else col, 3, cv2.LINE_AA)
            for j in range(5, 17):
                if kp[j, 2] > 0.3:
                    cv2.circle(frame, (int(kp[j, 0]), int(kp[j, 1])), 5, (20, 20, 20), -1, cv2.LINE_AA)
                    cv2.circle(frame, (int(kp[j, 0]), int(kp[j, 1])), 3, (255, 255, 255), -1, cv2.LINE_AA)
            side = {}      # when both knees are close, their numbers go to opposite sides so they do not overlap
            kl, kr = kp[13], kp[14]
            if min(kl[2], kr[2]) > 0.3 and abs(kl[0] - kr[0]) < 90:
                side = {"knee_l": -26 if kl[0] < kr[0] else 26, "knee_r": -26 if kr[0] < kl[0] else 26}
            for name, _, (a, b, c) in ANGLES:
                v = self.angle_at(i, k, name)
                if np.isnan(v):
                    continue
                kind = name.split("_")[0]
                if kind == "shoulder":
                    continue
                strong = bool(e) and b in hot and kind in ("knee", "hip")
                shown = kind == "knee" or strong
                self.arc(frame, kp, a, b, c, bright(col, 0.1), f"{v:.0f}\u00b0" if shown else None, 15 if not strong else 18, strong, side.get(name, 0))
        m = self.ov.any(axis=2)
        if m.any():
            frame[m] = (frame[m] * 0.6 + self.ov[m] * 0.4).astype(np.uint8)

    def tags(self, frame, i):
        for k, team in enumerate(TEAMS):
            d = self.d
            if d["present"][i, k]:
                kp = self.kps[i, k]
                ys = kp[[0, 1, 2], 1][kp[[0, 1, 2], 2] > 0.3]
                top = ys.min() if len(ys) else d["box"][i, k, 1]
                cx = np.clip((kp[5, 0] + kp[6, 0]) / 2 if kp[5, 2] > 0.3 and kp[6, 2] > 0.3 else
                             (d["box"][i, k, 0] + d["box"][i, k, 2]) / 2, 120, self.w - 120)
                spd = d["spd"][i, k]
                label = self.names[k] if np.isnan(spd) else f"{self.names[k]}  {spd:.1f} m/s"
                pill(frame, int(cx), int(np.clip(top - 62, 126, self.h - 200)), label, BGR[team], 20)
            elif d["est"][i, k] or d["hint"][i, k]:
                p = self.proj(d["pos"][i, k])[0]
                pill(frame, int(np.clip(p[0], 120, self.w - 120)), int(np.clip(p[1] + 14, 126, self.h - 200)),
                     f"{self.names[k]}  {'partly hidden' if d['hint'][i, k] else 'hidden'}", BGR[team], 17)

    def impacts(self, frame, now):
        for e in self.kicks:
            age = now - e["t_peak"]
            if not 0 <= age < 1.3:
                continue
            i = min(e["i_peak"], len(self.t) - 1)
            k = TEAMS.index(e["team"])
            j = 16 if e["side"] == "R" else 15
            if self.kps[i, k, j, 2] < 0.3:
                continue
            x, y = (int(v) for v in self.kps[i, k, j, :2])
            if age < 0.5:
                c = tuple(int(v * (1 - age / 0.5)) for v in AMBER)
                cv2.circle(frame, (x, y), int(14 + 70 * ease(age / 0.5)), AMBER if age < 0.15 else c, 2, cv2.LINE_AA)
            fade = 1 - max(0.0, (age - 0.9) / 0.4)
            if fade > 0 and e["foot_speed"] > 0:
                y0 = max(y - 90, 130)
                before = frame[y0:y0 + 60].copy()
                pill(frame, x, y0, f"{e['foot_speed']:.1f} m/s", AMBER, 20)
                if fade < 1:
                    roi = frame[y0:y0 + 60]
                    roi[:] = (before * (1 - fade) + roi * fade).astype(np.uint8)

    def foot_path(self, frame, i, now):
        """Short thin path of the kicking foot while a kick is on, so the swing can be followed."""
        for e in self.kicks:
            if not e["t"] - 0.05 <= now <= e["t_end"] + 0.3:
                continue
            k, j = TEAMS.index(e["team"]), 16 if e["side"] == "R" else 15
            lo, hi = max(0, int(e["i_peak"] - 0.2 * self.fps)), min(i, e["i_peak"] + 3)
            pts = [self.kps[s, k, j, :2] for s in range(lo, hi + 1) if self.kps[s, k, j, 2] > 0.3]
            if len(pts) > 1:
                cv2.polylines(frame, [np.int32(pts).reshape(-1, 1, 2)], False, AMBER, 1, cv2.LINE_AA)

    def minimap(self, frame, i):
        w = h = 300
        x0, y0 = self.w - w - 28, 28
        glass(frame, x0, y0, w, h, r=20)
        s, cx, cy = 31.0, x0 + w / 2, y0 + h / 2 + 8
        text(frame, "MAT", x0 + 18, y0 + 12, 15, MUTED)
        f = lambda m: np.int32([[cx + p[0] * s, cy + p[1] * s] for p in m]).reshape(-1, 1, 2)  # noqa: E731
        cv2.fillPoly(frame, [f(octagon(MAT_M))], (62, 40, 30), cv2.LINE_AA)
        cv2.polylines(frame, [f(octagon(MAT_M))], True, AMBER, 2, cv2.LINE_AA)
        cv2.polylines(frame, [f(octagon(MAT_M - 1.2))], True, (110, 80, 60), 1, cv2.LINE_AA)
        cv2.line(frame, (int(cx - 4 * s), int(cy)), (int(cx + 4 * s), int(cy)), (90, 66, 52), 1, cv2.LINE_AA)
        cv2.line(frame, (int(cx), int(cy - 4 * s)), (int(cx), int(cy + 4 * s)), (90, 66, 52), 1, cv2.LINE_AA)
        lo = max(0, i - round(4 * self.fps))
        for k in range(2):
            col = BGR[TEAMS[k]]
            tr = self.d["pos"][lo:i + 1, k]
            ok = ~np.isnan(tr[:, 0])
            for a in range(1, len(tr)):
                if ok[a] and ok[a - 1]:
                    fade = a / len(tr)
                    cv2.line(frame, (int(cx + tr[a - 1, 0] * s), int(cy + tr[a - 1, 1] * s)),
                             (int(cx + tr[a, 0] * s), int(cy + tr[a, 1] * s)), lerp((60, 40, 30), col, fade), 2, cv2.LINE_AA)
        p2 = self.d["pos"][i]
        if not np.isnan(p2).any():
            a, b = (np.array([cx, cy]) + p2[k] * s for k in range(2))
            cv2.line(frame, tuple(int(v) for v in a), tuple(int(v) for v in b), (200, 190, 180), 1, cv2.LINE_AA)
        for k in range(2):
            if not np.isnan(self.d["pos"][i, k, 0]):
                p = (int(cx + self.d["pos"][i, k, 0] * s), int(cy + self.d["pos"][i, k, 1] * s))
                col = BGR[TEAMS[k]]
                if self.d["present"][i, k]:
                    cv2.circle(frame, p, 11, tuple(int(c * 0.45) for c in col), -1, cv2.LINE_AA)
                    cv2.circle(frame, p, 7, col, -1, cv2.LINE_AA)
                    cv2.circle(frame, p, 7, (255, 255, 255), 1, cv2.LINE_AA)
                else:
                    cv2.circle(frame, p, 8, col, 2, cv2.LINE_AA)

    def card(self, frame, i, k, x, y):
        """Live joint angles of one athlete: a bar per joint, left and right side by side, plus the last kick."""
        team, col = TEAMS[k], BGR[TEAMS[k]]
        w, h = 262, 292
        glass(frame, x, y, w, h, r=18)
        cv2.rectangle(frame, (x + 14, y + 16), (x + 17, y + 38), col, -1)
        text(frame, self.names[k], x + 26, y + 11, 20, bright(col, 0.45))
        text(frame, "JOINT ANGLES", x + w - 14, y + 17, 12, MUTED, anchor="r")
        here = self.d["present"][i, k]
        rows = (("Knee", "knee"), ("Hip", "hip"), ("Elbow", "elbow"), ("Shoulder", "shoulder"))
        for n, (label, key) in enumerate(rows):
            yy = y + 52 + n * 38
            text(frame, label, x + 16, yy + 4, 15, MUTED, bold=False)
            for s, side in enumerate("lr"):
                v = self.angle_at(i, k, f"{key}_{side}") if here else np.nan
                bx = x + 100 + s * 78
                cv2.rectangle(frame, (bx, yy + 25), (bx + 66, yy + 28), (70, 60, 55), -1)
                if not np.isnan(v):
                    cv2.rectangle(frame, (bx, yy + 25), (bx + int(66 * v / 180), yy + 28), col, -1)
                    text(frame, f"{v:.0f}\u00b0", bx, yy + 2, 20, INK)
                else:
                    text(frame, "-", bx, yy + 2, 20, MUTED)
                text(frame, side.upper(), bx + 66, yy + 6, 12, MUTED, anchor="r")
        cv2.line(frame, (x + 14, y + 208), (x + w - 14, y + 208), (80, 70, 64), 1)
        last = [e for e in self.kicks if e["team"] == team and e["t_peak"] <= self.t[i]]
        if last:
            e = last[-1]
            text(frame, f"LAST KICK  {e['t_peak']:.1f}s", x + 16, y + 216, 13, AMBER)
            hip = f"  hip {e['hip_min']}\u00b0" if e.get("hip_min") else ""
            text(frame, f"knee {e['knee_max']}\u00b0{hip}", x + 16, y + 236, 19, INK)
            text(frame, f"{e['foot_speed']:.1f} m/s est   rise {e['rise']:.1f}", x + 16, y + 257, 14, MUTED, bold=False)
        else:
            text(frame, "no kick yet", x + 16, y + 226, 15, MUTED, bold=False)

    def feed(self, frame, now):
        live = [e for e in self.events if 0 <= now - e["t"] < 4.5][-3:][::-1]
        for n, e in enumerate(live):
            age = now - e["t"]
            col = BGR[e["team"]]
            x, y = 28, 150 + n * 72
            before = frame[y:y + 62, 0:400].copy()
            glass(frame, x, y, 360, 62, r=14)
            cv2.rectangle(frame, (x + 6, y + 14), (x + 9, y + 48), col, -1)
            if e["kind"] == "kick":
                head = "HIGH KICK" if e["level"] == "high" else "KICK"
                sub = f"{self.names[TEAMS.index(e['team'])]}  |  knee {e['knee_max']}°  |  {e['foot_speed']:.1f} m/s est."
            else:
                head = f"+{e['points']} POINT" + ("S" if e["points"] != 1 else "")
                sub = f"{self.names[TEAMS.index(e['team'])]}  |  {e.get('label', '')}  (scoreboard)"
            text(frame, head, x + 22, y + 8, 22, bright(col, 0.5))
            text(frame, sub, x + 22, y + 35, 16, MUTED, bold=False)
            vis = min(age / 0.25, 1.0) * (1 - max(0.0, (age - 3.9) / 0.6))
            if vis < 1:
                roi = frame[y:y + 62, 0:400]
                roi[:] = (before * (1 - vis) + roi * vis).astype(np.uint8)

    def dock(self, frame, i, now):
        w, h = 860, 98
        x0, y0 = (self.w - w) // 2, self.h - h - 44
        glass(frame, x0, y0, w, h, r=22)
        score = self.d["score"][i]
        for k, team in enumerate(TEAMS):
            col = BGR[team]
            mine = [e for e in self.kicks if e["team"] == team and e["t_peak"] <= now]
            hi = sum(e["level"] == "high" for e in mine)
            top = max([e["foot_speed"] for e in mine], default=0.0)
            left = k == 0
            bx = x0 + 26 if left else x0 + w - 26
            anc = "l" if left else "r"
            text(frame, self.names[k], bx, y0 + 12, 22, bright(col, 0.45), anchor=anc)
            pts = "-" if np.isnan(score[k]) else str(int(score[k]))
            sx = x0 + 250 if left else x0 + w - 250
            text(frame, pts, sx, y0 + 18, 56, INK, anchor="c")
            line = f"{len(mine)} kicks   {hi} high   top {top:.0f} m/s" if top else f"{len(mine)} kicks   {hi} high"
            text(frame, line, bx, y0 + 62, 16, MUTED, bold=False, anchor=anc)
        text(frame, "INITIATIVE", self.w // 2, y0 + 10, 14, MUTED, anchor="c")
        share = float(self.d["initiative"][i])
        bw, bx, by = 220, self.w // 2 - 110, y0 + 34
        cv2.rectangle(frame, (bx, by), (bx + bw, by + 8), (60, 50, 44), -1, cv2.LINE_AA)
        cut = int(bw * np.clip(share, 0.05, 0.95))
        cv2.rectangle(frame, (bx, by), (bx + cut, by + 8), BGR["blue"], -1, cv2.LINE_AA)
        cv2.rectangle(frame, (bx + cut, by), (bx + bw, by + 8), BGR["red"], -1, cv2.LINE_AA)
        cv2.rectangle(frame, (bx + cut - 1, by - 3), (bx + cut + 1, by + 11), (255, 255, 255), -1)
        dist = self.d["dist"][i]
        if not np.isnan(dist):
            name, col = zone(dist)
            text(frame, f"{dist:.1f} m", self.w // 2 - 6, y0 + 54, 28, INK, anchor="r")
            text(frame, name, self.w // 2 + 4, y0 + 62, 16, col, anchor="l")
        text(frame, "points: broadcast scoreboard   kicks and angles: pose", self.w // 2, y0 + h - 18, 11, MUTED,
             bold=False, anchor="c")

    def timeline(self, frame, i):
        y, n = self.h - 14, len(self.t)
        cv2.rectangle(frame, (0, y), (self.w, y + 4), (50, 42, 38), -1)
        done = int(self.w * i / max(n - 1, 1))
        cv2.rectangle(frame, (0, y), (done, y + 4), (210, 205, 200), -1)
        for e in self.events:
            x = int(self.w * (np.searchsorted(self.t, e["t"])) / max(n - 1, 1))
            cv2.rectangle(frame, (x - 1, y - 6 if e["kind"] == "score" else y - 3), (x + 1, y + 4),
                          BGR[e["team"]] if e["kind"] == "kick" else MINT, -1)

    # whole frames --------------------------------------------------------------------------------------

    def frame(self, src, i):
        now = float(self.t[i])
        frame = src.copy()
        self.floor(frame, i)
        self.foot_path(frame, i, now)
        self.people(frame, i, now)
        self.impacts(frame, now)
        self.tags(frame, i)
        self.minimap(frame, i)
        self.card(frame, i, 0, 28, 470)
        self.card(frame, i, 1, self.w - 262 - 28, 350)
        self.feed(frame, now)
        self.dock(frame, i, now)
        self.timeline(frame, i)
        return frame

    def backdrop(self, src, dark):
        b = cv2.GaussianBlur(cv2.resize(src, (self.w // 4, self.h // 4)), (0, 0), 3)
        b = cv2.resize(b, (self.w, self.h), interpolation=cv2.INTER_LINEAR)
        return (b.astype(np.float32) * dark).astype(np.uint8)

    def intro(self, src, n):
        bg, k = self.backdrop(src, 0.38), n / (INTRO_S * self.fps)
        text(bg, "AI MATCH ANALYTICS", self.w // 2, 360 + int(20 * (1 - ease(k * 3))), 26, MUTED, anchor="c", alpha=ease(k * 3))
        text(bg, self.names[0], self.w // 2 - 70, 430, 92, bright(BGR["blue"], 0.45), anchor="r", alpha=ease(k * 2.5))
        text(bg, "vs", self.w // 2, 462, 40, MUTED, bold=False, anchor="c", alpha=ease(k * 2.5 - 0.2))
        text(bg, self.names[1], self.w // 2 + 70, 430, 92, bright(BGR["red"], 0.45), anchor="l", alpha=ease(k * 2.5 - 0.3))
        half = int(300 * ease(k * 2))
        cv2.line(bg, (self.w // 2 - half, 580), (self.w // 2, 580), BGR["blue"], 4, cv2.LINE_AA)
        cv2.line(bg, (self.w // 2, 580), (self.w // 2 + half, 580), BGR["red"], 4, cv2.LINE_AA)
        if self.subtitle:
            text(bg, self.subtitle, self.w // 2, 620, 28, INK, bold=False, anchor="c", alpha=ease(k * 2 - 0.5))
        out = (bg.astype(np.float32) * min(1.0, (INTRO_S * self.fps - n) / (0.4 * self.fps))).astype(np.uint8) if n > INTRO_S * self.fps - 0.4 * self.fps else bg
        return out

    def outro(self, src, n):
        bg, k = self.backdrop(src, 0.32), n / (OUTRO_S * self.fps)
        st = self.ev["stats"]
        w, h = 1000, 620
        x0, y0 = (self.w - w) // 2, (self.h - h) // 2
        a = ease(k * 4)
        before = bg.copy()
        glass(bg, x0, y0, w, h, r=28, dark=0.55)
        text(bg, "MATCH SUMMARY", self.w // 2, y0 + 30, 22, MUTED, anchor="c")
        rows = [("Points", lambda s, k: f"{s['points']}"),
                ("Kicks", lambda s, k: f"{s['kicks_trunk'] + s['kicks_high']}   ({s['kicks_high']} high)"),
                ("Top foot speed", lambda s, k: f"{s['foot_speed_top']:.1f} m/s"),
                ("Distance covered", lambda s, k: f"{s['distance_m']:.0f} m"),
                ("Top floor speed", lambda s, k: f"{s['top_speed']:.1f} m/s"),
                ("Advancing", lambda s, k: f"{s['advance_pct']:.0f} %"),
                ("Near the edge", lambda s, k: f"{s['alert_zone_pct']:.0f} %"),
                ("Knee angle avg / min", lambda s, k: f"{s['knee_bend_avg']:.0f}\u00b0 / {s['knee_bend_min']:.0f}\u00b0")]
        for k, team in enumerate(TEAMS):
            text(bg, self.names[k], x0 + (150 if k == 0 else w - 150), y0 + 80, 34, bright(BGR[team], 0.45), anchor="c")
        for n_row, (label, fn) in enumerate(rows):
            y = y0 + 150 + n_row * 52
            text(bg, label, self.w // 2, y, 22, MUTED, bold=False, anchor="c")
            for k, team in enumerate(TEAMS):
                text(bg, fn(st[team], k), x0 + (150 if k == 0 else w - 150), y - 4, 30, INK, anchor="c")
        text(bg, f"average gap {st['gap_avg_m']:.1f} m   |   clinch {st['clinch_pct']:.0f} %", self.w // 2, y0 + h - 44, 20, MUTED,
             bold=False, anchor="c")
        return (before * (1 - a) + bg * a).astype(np.uint8)


# report image ------------------------------------------------------------------------------------------------

def report(d, ev, path, names, cfg):
    st = ev["stats"]
    plt.rcParams.update({"figure.facecolor": "#12100e", "axes.facecolor": "#1b1714", "text.color": "#e8e6e3",
                         "axes.labelcolor": "#a9a39e", "xtick.color": "#a9a39e", "ytick.color": "#a9a39e",
                         "axes.edgecolor": "#3a342f", "font.size": 11})
    hexc = {"blue": "#2f8cff", "red": "#ff4d5a"}
    fig = plt.figure(figsize=(16, 9))
    gs = fig.add_gridspec(3, 3, height_ratios=[1.0, 0.8, 1], hspace=0.38, wspace=0.22)
    t = d["t"] - d["t"][0]
    ax = fig.add_subplot(gs[0, :])
    ax.axhspan(0, CLOSE_M, color="#ffffff", alpha=0.04)
    ax.plot(t, d["dist"], color="#c8bfb5", lw=1.4)
    for e in ev["kicks"]:
        ax.axvline(e["t_peak"] - d["t"][0], color=hexc[e["team"]], alpha=0.55, lw=1.5)
    for e in ev["scores"]:
        ax.axvline(e["t"] - d["t"][0], color="#3df2c0", lw=2.5)
        ax.text(e["t"] - d["t"][0], ax.get_ylim()[1] * 0.92, f"+{e['points']}", color=hexc[e["team"]], ha="center", weight="bold")
    ax.set_ylabel("gap between athletes (m)")
    ax.set_title("Distance and events   |   thin lines are kicks, green lines are scores", loc="left", color="#a9a39e")
    for k, team in enumerate(TEAMS):
        ax = fig.add_subplot(gs[1, k])
        for side, a in (("l", 0.9), ("r", 0.45)):
            ax.plot(t, d["ang"][:, k, ANGLE_IDX["knee_" + side]], color=hexc[team], alpha=a, lw=1.1, label=f"{side.upper()} knee")
        for e in ev["kicks"]:
            if e["team"] == team:
                ax.axvline(e["t_peak"] - d["t"][0], color="#ffb547", alpha=0.7, lw=1.2)
        ax.set_ylim(40, 185)
        ax.set_ylabel("knee angle (deg)")
        ax.set_title(f"{names[k]} knee angles   |   amber lines are kicks", loc="left", color=hexc[team], fontsize=10)
        ax.legend(loc="lower right", fontsize=8, frameon=False)
    ax = fig.add_subplot(gs[1, 2])
    labels = ["knee avg", "knee min"]
    for k, team in enumerate(TEAMS):
        ax.barh(np.arange(2) + (k - 0.5) * 0.36, [st[team]["knee_bend_avg"], st[team]["knee_bend_min"]], 0.34, color=hexc[team])
        for yy, v in enumerate([st[team]["knee_bend_avg"], st[team]["knee_bend_min"]]):
            ax.text(v, yy + (k - 0.5) * 0.36, f" {v:.0f}", va="center", fontsize=9)
    ax.set_yticks(np.arange(2), labels)
    ax.invert_yaxis()
    ax.set_title("Knee angle, degrees", loc="left", color="#a9a39e", fontsize=10)
    for k, team in enumerate(TEAMS):
        ax = fig.add_subplot(gs[2, k])
        p = d["pos"][:, k]
        p = p[~np.isnan(p[:, 0])]
        ax.hist2d(p[:, 0], p[:, 1], bins=36, range=[[-4.4, 4.4], [-4.4, 4.4]], cmap="magma" if k else "viridis", cmin=1)
        o = np.vstack([octagon(MAT_M), octagon(MAT_M)[:1]])
        ax.plot(o[:, 0], o[:, 1], color="#ffb547", lw=1.6)
        ax.set_aspect("equal")
        ax.set_title(f"{names[k]} on the mat", color=hexc[team], loc="left")
        ax.set_xticks([])
        ax.set_yticks([])
    ax = fig.add_subplot(gs[2, 2])
    labels = ["points", "kicks", "high kicks", "alert zone %", "advance %"]
    vals = [[st[tm]["points"], st[tm]["kicks_trunk"] + st[tm]["kicks_high"], st[tm]["kicks_high"],
             st[tm]["alert_zone_pct"], st[tm]["advance_pct"]] for tm in TEAMS]
    y = np.arange(len(labels))
    for k, team in enumerate(TEAMS):
        ax.barh(y + (k - 0.5) * 0.36, vals[k], 0.34, color=hexc[team])
        for yy, v in zip(y, vals[k]):
            ax.text(v, yy + (k - 0.5) * 0.36, f" {v:.0f}", va="center", fontsize=9)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_title("Side by side", loc="left", color="#a9a39e")
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


# video, clips, reel ------------------------------------------------------------------------------------------

def ffmpeg_bin():
    exe = shutil.which("ffmpeg")
    if not exe:
        raise SystemExit("ffmpeg is not on PATH")
    return exe


def run(args):
    subprocess.run([ffmpeg_bin(), "-y", "-loglevel", "error", *args], check=True)


def clips_and_reel(out, ev, shift):
    """Cuts the rendered video around each score and the fastest kicks, then joins them into highlights.mp4."""
    start = ev["start"]
    spans = [(e["t"] - 2.0, e["t"] + 2.0) for e in ev["scores"]]
    spans += [(e["t"] - 0.8, e["t_end"] + 1.2) for e in sorted(ev["kicks"], key=lambda e: -e["foot_speed"])[:8]]
    spans.sort()
    merged = []
    for a, b in spans:
        if merged and a <= merged[-1][1] + 0.3:
            merged[-1] = (merged[-1][0], max(b, merged[-1][1]))
        else:
            merged.append((a, b))
    clips = out / "clips"
    clips.mkdir(exist_ok=True)
    names = []
    for n, (a, b) in enumerate(merged):
        a0 = max(a - start, 0.0)
        path = clips / f"clip_{n + 1:02d}.mp4"
        run(["-ss", f"{a0 + shift:.2f}", "-i", str(out / "annotated.mp4"), "-t", f"{b - start - a0:.2f}",
             "-c:v", "libx264", "-crf", "17", "-preset", "veryfast", "-pix_fmt", "yuv420p", "-c:a", "aac", str(path)])
        names.append(path)
    if names:
        lst = out / "clips.txt"
        lst.write_text("".join(f"file '{p.resolve().as_posix()}'\n" for p in names))
        run(["-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy", str(out / "highlights.mp4")])
        lst.unlink()
    return len(names)


def render(video, out, config="calibration/config.json", names=("BLUE", "RED"), title="", subtitle=""):
    out = Path(out)
    cfg = json.loads(Path(config).read_text())
    ev = json.loads((out / "events.json").read_text())
    d = dict(np.load(out / "track.npz"))
    fps, n = float(ev["fps"]), len(d["t"])
    w, h = cfg["frame_size"]
    hud = Hud(d, ev, cfg, (w, h), names, title, subtitle)
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(ev["start"] * fps)))
    ok, first = cap.read()
    if not ok:
        raise SystemExit("could not read the video at the analysed start time")
    intro_n, outro_n = round(INTRO_S * fps), round(OUTRO_S * fps)
    dst = out / "annotated.mp4"
    cmd = [ffmpeg_bin(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", f"{fps}",
           "-i", "-", "-itsoffset", f"{INTRO_S}", "-ss", f"{ev['start']}", "-t", f"{n / fps}", "-i", str(video),
           "-map", "0:v", "-map", "1:a?", "-c:v", "libx264", "-crf", "16", "-preset", "medium", "-profile:v", "high",
           "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-c:a", "aac", "-b:a", "160k", str(dst)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    last = first
    try:
        for k in range(intro_n):
            proc.stdin.write(hud.intro(first, k).tobytes())
        for i in range(n):
            if i:
                ok, src = cap.read()
                if not ok:
                    break
                last = src
            else:
                src = first
            proc.stdin.write(hud.frame(src, i).tobytes())
            if i % 100 == 0:
                print(f"render {i}/{n}", flush=True)
        for k in range(outro_n):
            proc.stdin.write(hud.outro(last, k).tobytes())
    finally:
        proc.stdin.close()
        proc.wait()
    cap.release()
    report(d, ev, out / "report.png", names, cfg)
    print(f"{clips_and_reel(out, ev, INTRO_S)} clips and highlights.mp4 written to {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--config", default="calibration/config.json")
    ap.add_argument("--out", default="out")
    ap.add_argument("--blue-name", help="default: read from the scoreboard")
    ap.add_argument("--red-name", help="default: read from the scoreboard")
    ap.add_argument("--title", default="")
    ap.add_argument("--subtitle", default="")
    a = ap.parse_args()
    render(a.video, a.out, a.config, tuple(given or read or fallback for given, read, fallback in
                 zip((a.blue_name, a.red_name), json.loads(Path(a.config).read_text()).get("names") or (None, None), ("BLUE", "RED"))), a.title, a.subtitle)


if __name__ == "__main__":
    main()
