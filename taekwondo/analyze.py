"""Analysis stage. detect.py finds everybody on the mat, tracking.py decides who is the blue and who is the red
athlete, and this file turns that into clean skeletons, joint angles, positions, kicks, scores and tactics.
It writes out/detections.npz (GPU work, kept), out/track.npz and out/events.json and then calls render.py.
I run calibrate.py once for the camera angle before this."""
import argparse
import json
import warnings
from pathlib import Path

import cv2
import numpy as np

from . import motion, tracking
from .common import (ALERT_M, ANGLES, CLINCH_M, CLOSE_M, FAR_M, HIGH_KICK, MAX_FOOT, MAX_SPEED,
                     ATHLETE_H_M, TEAMS, mat_h, octagon, warp)

warnings.filterwarnings("ignore", category=RuntimeWarning)   # nanmean on empty rows is expected here

KICK_RISE_ON, KICK_RISE = 0.30, 0.35   # an ankle rising this many torso lengths above its resting level starts a kick, it has to reach the second one
MIN_REACH, MIN_KNEE = 0.5, 90.0        # a kick travels toward the opponent; the pose often misses the knee straightening, so it only has to open past a right angle
ADV_MS = 0.35         # moving toward the opponent faster than this counts as advancing
WINDOW_S = 10.0       # window for the initiative bar
LIMBS = (9, 10, 15, 16)
RAW_KEYS = ("t", "view", "d_conf", "d_box", "d_kp", "d_col", "ocr_score", "ocr_clock", "fps", "start")
VIS = 0.3             # a keypoint above this confidence counts as seen
SIDES = ((5, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16))   # left and right keypoints that can swap
# points follow the WT scoring table, the detected kick is added on top as a second opinion
SCORE_LABEL = {1: "punch or penalty", 2: "trunk kick", 3: "head kick",
               4: "spinning trunk kick", 5: "spinning head kick"}


# ---------------------------------------------------------------- scoreboard

class Stable:
    """A score only counts after OCR reads the same new value twice in a row."""

    def __init__(self):
        self.val, self.pend = None, None

    def feed(self, v, t):
        if self.val is None:
            if self.pend and self.pend[0] == v:
                self.val, self.pend = v, None
            else:
                self.pend = (v, t)
            return None
        if v == self.val:
            self.pend = None
            return None
        if not 0 < v - self.val <= 8:   # drops and wild jumps are almost always misreads
            return None
        if self.pend and self.pend[0] == v:
            gained, t_event = v - self.val, self.pend[1]
            self.val, self.pend = v, None
            return gained, t_event
        self.pend = (v, t)
        return None


def scoreboard(raw):
    t, n = raw["t"], len(raw["t"])
    st = [Stable(), Stable()]
    series, events = np.full((n, 2), np.nan), []
    for i in range(n):
        for k in range(2):
            v = raw["ocr_score"][i, k]
            if not np.isnan(v):
                hit = st[k].feed(int(v), t[i])
                if hit:
                    events.append({"t": round(hit[1], 2), "team": TEAMS[k], "points": hit[0]})
            series[i, k] = np.nan if st[k].val is None else st[k].val
    return series, sorted(events, key=lambda e: e["t"])


def clock_running(raw):
    """The clock counts as stopped once its value has not changed for a while, that is dead time."""
    t = raw["t"]
    run, secs, changed = np.ones(len(t), bool), None, t[0]
    for i in range(len(t)):
        s = raw["ocr_clock"][i]
        if not np.isnan(s) and s != secs:
            secs, changed = s, t[i]
        run[i] = t[i] - changed < 1.6
    return run


# ---------------------------------------------------------------- skeleton cleaning

def roll(a, w):
    """Rolling mean that skips NaN."""
    w = max(1, min(w, len(a)))
    ok = ~np.isnan(a)
    s = np.convolve(np.where(ok, a, 0.0), np.ones(w), "same")
    c = np.convolve(ok.astype(float), np.ones(w), "same")
    return np.where(c > 0, s / np.maximum(c, 1), np.nan)


def ffill(a, limit):
    """Carries the last value forward for at most `limit` frames."""
    out, last, age = a.copy(), np.nan, limit + 1
    for i in range(len(a)):
        if np.isnan(a[i]):
            age += 1
            if age <= limit:
                out[i] = last
        else:
            last, age = a[i], 0
    return out


def angle(a, b, c):
    """Angle at b in degrees."""
    u, v = a - b, c - b
    cos = np.sum(u * v, axis=-1) / np.maximum(np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1), 1e-6)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def fix_sides(kp, present):
    """The pose model sometimes calls the left arm the right one for a frame or two when an athlete turns. For each
    frame I compare with the one before, and if swapping every left/right pair fits it much better, I swap."""
    out, swaps = kp.copy(), 0
    for k in range(kp.shape[1]):
        prev = None
        for i in range(len(kp)):
            if not present[i, k]:
                prev = None
                continue
            cur = out[i, k]
            if prev is not None:
                same = swap = 0.0
                for a, b in SIDES:
                    if min(cur[a, 2], cur[b, 2], prev[a, 2], prev[b, 2]) > VIS:
                        same += np.linalg.norm(cur[a, :2] - prev[a, :2]) + np.linalg.norm(cur[b, :2] - prev[b, :2])
                        swap += np.linalg.norm(cur[a, :2] - prev[b, :2]) + np.linalg.norm(cur[b, :2] - prev[a, :2])
                if same > 0 and swap < 0.55 * same:
                    for a, b in SIDES:
                        cur[[a, b]] = cur[[b, a]]
                    swaps += 1
            prev = cur
    return out, swaps


def drop_spikes(kp, present, box, fps):
    """A keypoint that jumps away from where it was a frame before and after is a glitch. A real kick moves in one
    direction, so the median of five frames follows it, a glitch does not."""
    out, dropped = kp.copy(), 0
    n = len(kp)
    for k in range(kp.shape[1]):
        h = np.where(present[:, k], box[:, k, 3] - box[:, k, 1], np.nan)
        scale = 0.30 * roll(h, round(fps)) * 0.5   # half a torso length
        for j in range(17):
            xy = np.where((kp[:, k, j, 2] > VIS)[:, None] & present[:, k, None], kp[:, k, j, :2], np.nan)
            for i in range(n):
                if np.isnan(xy[i, 0]):
                    continue
                w = xy[max(0, i - 2):i + 3]
                w = w[~np.isnan(w[:, 0])]
                if len(w) >= 4 and np.linalg.norm(xy[i] - np.median(w, axis=0)) > scale[i]:
                    out[i, k, j, 2] = 0.0
                    dropped += 1
    return out, dropped


def fill_short(kp, present, limit=4):
    """A joint that is missing for a few frames between two good ones is interpolated. Longer gaps stay empty."""
    out = kp.copy()
    n = len(kp)
    for k in range(kp.shape[1]):
        for j in range(17):
            good = (kp[:, k, j, 2] > VIS) & present[:, k]
            idx = np.flatnonzero(good)
            for a, b in zip(idx[:-1], idx[1:]):
                if 1 < b - a <= limit + 1 and present[a:b + 1, k].all():
                    f = (np.arange(a + 1, b) - a) / (b - a)
                    out[a + 1:b, k, j, :2] = kp[a, k, j, :2] + f[:, None] * (kp[b, k, j, :2] - kp[a, k, j, :2])
                    out[a + 1:b, k, j, 2] = VIS + 0.01
    return out


def smooth_kp(kp, present, t):
    """One Euro filter on every keypoint. It calms the jitter of a standing athlete and lets a kick through."""
    out = kp.copy()
    alpha = lambda cut, dt: 1.0 / (1.0 + 1.0 / (2 * np.pi * cut) / dt)
    for k in range(kp.shape[1]):
        prev = dprev = tprev = None
        for i in range(len(kp)):
            if not present[i, k]:
                prev = None
                continue
            xy, ok = kp[i, k, :, :2], kp[i, k, :, 2] > VIS
            if prev is None or t[i] - tprev > 0.5:
                prev, dprev = np.where(ok[:, None], xy, 0.0), np.zeros_like(xy)
                seen = ok.copy()
            else:
                dt = max(t[i] - tprev, 1e-3)
                dhat = alpha(1.0, dt) * (xy - prev) / dt + (1 - alpha(1.0, dt)) * dprev
                a = alpha(1.2 + 0.015 * np.linalg.norm(dhat, axis=1, keepdims=True), dt)
                sm = np.where((ok & seen)[:, None], a * xy + (1 - a) * prev, np.where(ok[:, None], xy, prev))
                prev, dprev = sm, np.where(ok[:, None], dhat, dprev)
                seen = seen | ok
            tprev = t[i]
            out[i, k, :, :2] = prev
    return out


def joint_angles(kps, present):
    """All the angles from common.ANGLES, per frame and athlete. NaN where one of the three points is not seen."""
    n = len(kps)
    out = np.full((n, 2, len(ANGLES)), np.nan, np.float32)
    for m, (_, _, (a, b, c)) in enumerate(ANGLES):
        seen = (kps[:, :, [a, b, c], 2].min(axis=2) > VIS) & present
        ang = angle(kps[:, :, a, :2], kps[:, :, b, :2], kps[:, :, c, :2])
        out[..., m] = np.where(seen, ang, np.nan)
    for k in range(2):   # a median of 3 takes out one frame spikes without delaying a kick
        for m in range(out.shape[2]):
            x = out[:, k, m]
            pad = np.pad(x, 1, constant_values=np.nan)
            stack = np.stack([pad[:-2], pad[1:-1], pad[2:]])
            ok = ~np.isnan(stack[1])
            out[ok, k, m] = np.nanmedian(stack[:, ok], axis=0)
    return out


# ---------------------------------------------------------------- positions and motion

HELMET_MIN = 0.88     # fallback: helmet centre height above the floor point, in body heights, when it can not be measured
BLOB_REACH = 0.55     # a helmet blob counts only within this many body heights of where the filter expects the head
BLOB_MAX = 0.14       # a helmet is at most this many body heights wide, bigger blobs are chest protectors
BLOB_SIGMA = (8.0, 16.0)   # a helmet says less about the feet than an ankle does, pixels across and down


def helmet_ratio(blobs, box, present, pix, height, k):
    """How high the helmet centre sits above the floor point, in body heights, measured on frames where the athlete
    was detected and a blob of their color sits in the top of the box."""
    r = []
    for i in np.flatnonzero(present[:, k] & ~np.isnan(pix[:, 0])):
        for bl in blobs[i, k]:
            if np.isnan(bl[0]):
                continue
            x1, y1, x2, y2 = box[i, k]
            if x1 <= bl[0] <= x2 and y1 - 5 <= bl[1] <= y1 + 0.3 * (y2 - y1):
                r.append((pix[i, 1] - bl[1]) / height[i, k])
                break
    return float(np.median(r)) if len(r) > 30 else HELMET_MIN


def positions(raw, box, kps, present, h, blobs=None):
    """Floor position, velocity and flags per athlete, in mat meters. See motion.py for how. Where the pose model
    lost an athlete but the helmet blob is where the filter expects the head, the blob becomes a weaker measurement."""
    t, n = raw["t"], len(raw["t"])
    pos, vel = np.full((n, 2, 2), np.nan), np.full((n, 2, 2), np.nan)
    est, sd, hint = np.zeros((n, 2), bool), np.full((n, 2), np.nan), np.zeros((n, 2), bool)
    height = np.full((n, 2), np.nan)
    inv = np.linalg.inv(h)
    for k in range(2):
        height[:, k] = motion.rolling_height(box[:, k], present[:, k], t)
        pix, noise = motion.contact_points(kps[:, k], box[:, k], present[:, k], height[:, k])
        pos[:, k], vel[:, k], est[:, k], sd[:, k] = motion.smooth_track(t, pix, noise, h)
        if blobs is None:
            continue
        ratio = helmet_ratio(blobs, box, present, pix, height, k)
        for i in np.flatnonzero(~present[:, k] & ~np.isnan(pos[:, k, 0])):
            head = warp(inv, pos[i, k])[0] - [0.0, ratio * height[i, k]]
            best = None
            for bl in blobs[i, k]:     # the helmet is the highest team colored blob near where the head should be
                if np.isnan(bl[0]) or not 0.04 <= max(bl[3], bl[4]) / height[i, k] <= BLOB_MAX:
                    continue
                if np.hypot(bl[0] - head[0], bl[1] - head[1]) / height[i, k] < BLOB_REACH and (best is None or bl[1] < best[1]):
                    best = bl
            if best is not None:
                pix[i] = (best[0], best[1] + ratio * height[i, k])
                noise[i] = BLOB_SIGMA
                hint[i, k] = True
        if hint[:, k].any():
            pos[:, k], vel[:, k], est[:, k], sd[:, k] = motion.smooth_track(t, pix, noise, h)
            est[hint[:, k], k] = False
    return pos, vel, est, sd, height, hint


def floor_motion(sm, vel, t, fps):
    """Speed and distance covered on the mat, plus how fast each athlete moves toward the other. The velocity
    comes from the smoother, so a noisy point does not turn into a fake sprint."""
    n = len(t)
    dt = np.diff(t, prepend=t[0] - 1 / fps)
    v = np.linalg.norm(vel, axis=2)
    cover = np.nansum(np.where(v <= MAX_SPEED, v * dt[:, None], np.nan), axis=0)
    spd = np.stack([roll(np.where(v[:, k] <= MAX_SPEED, v[:, k], np.nan), round(fps * 0.25)) for k in range(2)], 1)
    u = sm[:, ::-1] - sm
    u = u / np.maximum(np.linalg.norm(u, axis=2, keepdims=True), 1e-6)
    adv = np.sum(vel * u, axis=2)
    return spd, cover, adv


def pose_metrics(kps, present, t, fps, ang, height, clean):
    """Torso length, ankle lift, reach toward the opponent, foot speed, knee angle and a limb intensity."""
    n = len(t)
    xy, c = kps[..., :2], kps[..., 2]
    hip, sho = (xy[:, :, 11] + xy[:, :, 12]) / 2, (xy[:, :, 5] + xy[:, :, 6]) / 2
    tl = np.linalg.norm(sho - hip, axis=2)
    good = (np.min(c[:, :, [5, 6, 11, 12]], axis=2) > VIS) & (tl > 8) & present
    torso = np.stack([roll(np.where(good[:, k], tl[:, k], np.nan), round(fps)) for k in range(2)], 1)
    toward = np.sign(hip[:, ::-1, 0] - hip[:, :, 0])
    toward = np.stack([ffill(toward[:, k], round(fps)) for k in range(2)], 1)
    lift, reach, foot, knee = (np.full((n, 2, 2), np.nan) for _ in range(4))
    inten = np.full((n, 2), np.nan)
    kidx = {s: [i for i, (nm, _, _) in enumerate(ANGLES) if nm == f"knee_{'lr'[s]}"][0] for s in range(2)}

    def speed(k, j):
        # speeds come from the cleaned but unsmoothed keypoints: the display filter flattens the peak of a kick
        v = np.linalg.norm(np.gradient(clean[:, k, j, :2], axis=0), axis=1) * fps
        v = np.where((clean[:, k, j, 2] > VIS) & present[:, k], v / (height[:, k] / ATHLETE_H_M), np.nan)
        return roll(np.where(v <= MAX_FOOT, v, np.nan), 3)

    for k in range(2):
        for s, ank in enumerate((15, 16)):
            ok = (c[:, k, ank] > 0.4) & present[:, k]
            lift[:, k, s] = np.where(ok, (hip[:, k, 1] - xy[:, k, ank, 1]) / torso[:, k], np.nan)
            reach[:, k, s] = np.where(ok, toward[:, k] * (xy[:, k, ank, 0] - hip[:, k, 0]) / torso[:, k], np.nan)
            foot[:, k, s] = speed(k, ank)
            knee[:, k, s] = ang[:, k, kidx[s]]
        inten[:, k] = roll(np.nanmean(np.stack([speed(k, j) for j in LIMBS], 1), axis=1), round(fps))
    return torso, lift, reach, foot, knee, inten


# ---------------------------------------------------------------- kicks and tactics

def resting_level(x, fps, half=1.5):
    """Where an ankle sits when it is on the floor, per frame: the 30th percentile of the last and next 1.5 s.
    Stepping and bouncing happen around this level, a kick goes well above it."""
    w, out = round(half * fps), np.full(len(x), np.nan)
    for i in range(len(x)):
        seg = x[max(0, i - w):i + w + 1]
        seg = seg[~np.isnan(seg)]
        if len(seg) > 10:
            out[i] = np.percentile(seg, 30)
    return out


def find_kicks(t, lift, reach, foot, skip, ang, fps):
    """A kick is one leg that rises well above its resting level, is stretched out and travels toward the opponent.
    No training, so the thresholds below are the whole model. Stepping, bouncing and knee lifts stay under them."""
    kicks = []
    ik = {nm: i for i, (nm, _, _) in enumerate(ANGLES)}
    for k, team in enumerate(TEAMS):
        found = []
        for s in range(2):
            x = lift[:, k, s]
            rise = np.nan_to_num(x - resting_level(x, fps), nan=0.0)
            rise[skip] = 0.0
            i = 0
            while i < len(t):
                if rise[i] < KICK_RISE_ON:
                    i += 1
                    continue
                j = i
                while j < len(t) and rise[j] >= KICK_RISE_ON:
                    j += 1
                seg = slice(i, j)
                pk = i + int(np.argmax(rise[seg]))
                kn = ang[seg, k, ik["knee_" + "lr"[s]]]
                hp = ang[seg, k, ik["hip_" + "lr"[s]]]
                knee_max = float(np.nanmax(kn)) if (~np.isnan(kn)).any() else np.nan
                if (rise[pk] >= KICK_RISE and 0.1 <= t[j - 1] - t[i] <= 1.4 and knee_max >= MIN_KNEE
                        and reach[pk, k, s] >= MIN_REACH):
                    sp = foot[seg, k, s]
                    found.append({"team": team, "i_peak": int(pk), "t": round(float(t[i]), 2), "t_peak": round(float(t[pk]), 2),
                                  "t_end": round(float(t[j - 1]), 2), "peak": round(float(x[pk]), 2),
                                  "rise": round(float(rise[pk]), 2),
                                  "level": "high" if x[pk] >= HIGH_KICK else "trunk",
                                  "foot_speed": round(float(np.nanmax(sp)), 1) if (~np.isnan(sp)).any() else 0.0,
                                  "knee_max": int(round(knee_max)),
                                  "hip_min": int(round(float(np.nanmin(hp)))) if (~np.isnan(hp)).any() else None,
                                  "reach": round(float(reach[pk, k, s]), 2), "side": "LR"[s]})
                i = j
        found.sort(key=lambda e: e["t_peak"])
        for e in found:   # both legs inside 0.4 s are one technique, the stronger one stays
            if kicks and kicks[-1]["team"] == team and e["t_peak"] - kicks[-1]["t_peak"] < 0.4:
                if e["rise"] > kicks[-1]["rise"]:
                    kicks[-1] = e
            else:
                kicks.append(e)
    return sorted(kicks, key=lambda e: e["t_peak"])


def clinch_flags(t, dist, present):
    """Both athletes within CLINCH_M for at least 0.8 s, or one went missing right after they were that close.
    A single quick exchange is a kick, not a hold, so short runs are dropped."""
    n = len(t)
    raw, last_d, last_t = np.zeros(n, bool), np.inf, -9.0
    for i in range(n):
        if not np.isnan(dist[i]):
            last_d, last_t = dist[i], t[i]
            raw[i] = dist[i] < CLINCH_M
        elif present[i].any() and t[i] - last_t < 1.5 and last_d < 1.3:
            raw[i] = True
    flag, i = np.zeros(n, bool), 0
    while i < n:
        if not raw[i]:
            i += 1
            continue
        j = i
        while j < n and raw[j]:
            j += 1
        if t[j - 1] - t[i] >= 0.8:
            flag[i:j] = True
        i = j
    return flag


def initiative(t, adv, kicks):
    """Share of the last 10 s that each athlete spent pushing forward, with kicks weighted in."""
    n = len(t)
    dt = np.diff(t, prepend=t[0])
    cum = np.cumsum(np.where(adv > ADV_MS, dt[:, None], 0.0), axis=0)
    kc = np.zeros((n, 2))
    for e in kicks:
        kc[np.searchsorted(t, e["t_peak"]):, TEAMS.index(e["team"])] += 1
    j = np.minimum(np.searchsorted(t, t - WINDOW_S), np.arange(n))
    score = (cum - cum[j]) + 1.5 * (kc - kc[j])
    total = score.sum(axis=1)
    return np.where(total > 0, score[:, 0] / np.maximum(total, 1e-6), 0.5)


def tag_scores(scores, kicks):
    """Gives each score the official label for its points and the closest kick I detected before it."""
    for e in scores:
        near = [k for k in kicks if k["team"] == e["team"] and -0.4 <= e["t"] - k["t_peak"] <= 2.0]
        k = min(near, key=lambda k: abs(e["t"] - 0.3 - k["t_peak"])) if near else None
        e["label"] = SCORE_LABEL.get(e["points"], "combo")
        e["detected"] = None if k is None else {"level": k["level"], "foot_speed": k["foot_speed"], "t_peak": k["t_peak"]}


def pct(mask, ok):
    return round(100 * float(mask[ok].mean()), 1) if ok.any() else 0.0


# ---------------------------------------------------------------- everything together

def merge_kicks(first, second):
    """The same kick seen by both detection passes counts once, the clearer sighting is kept."""
    out = list(first)
    for k in second:
        same = [i for i, o in enumerate(out) if o["team"] == k["team"] and abs(o["t_peak"] - k["t_peak"]) < 0.4]
        if not same:
            out.append(k)
        elif k["rise"] > out[same[0]]["rise"]:
            out[same[0]] = k
    return sorted(out, key=lambda e: e["t_peak"])


def derive(raw, cfg, blobs=None, ids=None, extra_kicks=()):
    fps = float(raw["fps"])
    t, n = raw["t"], len(raw["t"])
    h = mat_h(cfg)
    ids = tracking.identify(raw, cfg) if ids is None else ids
    kp, box, present = tracking.gather(raw, ids)
    kp, swaps = fix_sides(kp, present)
    kp, dropped = drop_spikes(kp, present, box, fps)
    kp = fill_short(kp, present)
    kps = smooth_kp(kp, present, t)
    sm, vel, est, pos_sd, height, hint = positions(raw, box, kps, present, h, blobs)
    spd, cover, adv = floor_motion(sm, vel, t, fps)
    dist = np.linalg.norm(sm[:, 0] - sm[:, 1], axis=1)
    clinch = clinch_flags(t, dist, present)
    ang = joint_angles(kps, present)
    torso, lift, reach, foot, knee, inten = pose_metrics(kps, present, t, fps, ang, height, kp)
    kicks = merge_kicks(find_kicks(t, lift, reach, foot, clinch, ang, fps), extra_kicks)
    score_series, scores = scoreboard(raw)
    tag_scores(scores, kicks)
    run = clock_running(raw)
    contour = octagon().reshape(-1, 1, 2)
    edge = np.full((n, 2), np.nan)
    for i, k in zip(*np.nonzero(~np.isnan(sm[..., 0]))):
        edge[i, k] = cv2.pointPolygonTest(contour, (float(sm[i, k, 0]), float(sm[i, k, 1])), True)
    both = ~np.isnan(dist)
    d = {"pos": sm, "vel": vel, "pos_sd": pos_sd, "height": height, "est": est, "hint": hint, "present": present, "box": box, "spd": spd, "adv": adv, "torso": torso,
         "intensity": inten, "dist": dist, "edge": edge, "run": run, "score": score_series,
         "initiative": initiative(t, adv, kicks), "kps": kps, "clinch": clinch, "ang": ang, "ids": ids}

    view = raw["view"]
    stats = {"clip_seconds": round(float(t[-1] - t[0] + 1 / fps), 1),
             "in_view_pct": pct(view, np.ones(n, bool)), "both_tracked_pct": pct(present.all(axis=1), view),
             "seen_pct": {team: pct(present[:, k], view) for k, team in enumerate(TEAMS)},
             "helmet_anchored_pct": {team: pct(hint[:, k], view) for k, team in enumerate(TEAMS)},
             "side_swaps_fixed": int(swaps), "spikes_removed": int(dropped),
             "clock_running_pct": pct(run, view), "clinch_pct": pct(clinch, view),
             "gap_avg_m": round(float(np.nanmean(dist)), 2) if both.any() else 0.0,
             "gap_close_pct": pct(dist < CLOSE_M, both), "gap_far_pct": pct(dist >= FAR_M, both)}
    stats["gap_kicking_pct"] = round(100 - stats["gap_close_pct"] - stats["gap_far_pct"], 1) if both.any() else 0.0
    center = np.linalg.norm(sm, axis=2)
    stats["center_control_blue_pct"] = pct(center[:, 0] < center[:, 1], both)
    for k, team in enumerate(TEAMS):
        mine = [e for e in kicks if e["team"] == team]
        speeds = [e["foot_speed"] for e in mine if e["foot_speed"] > 0]
        a_ok = ~np.isnan(adv[:, k])
        ak = ang[:, k]
        stats[team] = {
            "distance_m": round(float(cover[k]), 1),
            "avg_speed": round(float(np.nanmean(spd[:, k])), 2) if (~np.isnan(spd[:, k])).any() else 0.0,
            "top_speed": round(float(np.nanmax(spd[:, k])), 2) if (~np.isnan(spd[:, k])).any() else 0.0,
            "alert_zone_pct": pct(edge[:, k] < ALERT_M, ~np.isnan(edge[:, k])),
            "advance_pct": pct(adv[:, k] > ADV_MS, a_ok), "retreat_pct": pct(adv[:, k] < -ADV_MS, a_ok),
            "intensity_avg": round(float(np.nanmean(inten[:, k])), 2) if (~np.isnan(inten[:, k])).any() else 0.0,
            "kicks_trunk": sum(e["level"] == "trunk" for e in mine), "kicks_high": sum(e["level"] == "high" for e in mine),
            "foot_speed_avg": round(float(np.mean(speeds)), 1) if speeds else 0.0,
            "foot_speed_top": round(float(np.max(speeds)), 1) if speeds else 0.0,
            "knee_bend_avg": round(float(np.nanmean(ak[:, :2])), 0) if (~np.isnan(ak[:, :2])).any() else 0.0,
            "knee_bend_min": round(float(np.nanmin(ak[:, :2])), 0) if (~np.isnan(ak[:, :2])).any() else 0.0,
            "points": int(score_series[~np.isnan(score_series[:, k]), k][-1]) if (~np.isnan(score_series[:, k])).any() else 0}
        stats[team]["hold_pct"] = round(max(0.0, 100 - stats[team]["advance_pct"] - stats[team]["retreat_pct"]), 1) if a_ok.any() else 0.0
    return d, {"fps": fps, "start": float(raw["start"]), "stats": stats, "scores": scores, "kicks": kicks}


def reusable(path, a, cfg):
    """Saved detections can be reused when they were made from this video, after the last change of the video
    or the calibration, for the same slice, with the same model."""
    if not path.exists():
        return False
    try:
        saved = np.load(path)
        if "meta" not in saved.files:
            return False
        meta = json.loads(str(saved["meta"]))
    except Exception:
        return False
    video = Path(a.video)
    newest = max(video.stat().st_mtime, Path(a.config).stat().st_mtime)
    return (meta == signature(a) and path.stat().st_mtime >= newest)


def load_blobs(path, a, cfg, n, f0):
    """Helmet blobs from the video, cached like the detections. Without the video file they are skipped."""
    from . import blobs as bl
    sig = json.dumps({**signature(a, model=False), "n": n, "f0": f0})
    if path.exists() and not a.redetect:
        saved = np.load(path)
        if "meta" in saved.files and str(saved["meta"]) == sig:
            return saved["blobs"]
    if not Path(a.video).exists():
        return None
    out = bl.extract(a.video, cfg, f0, f0 + n)
    np.savez_compressed(path, blobs=out, meta=np.array(sig))
    return out


def signature(a, model=True):
    sig = {"video": Path(a.video).name, "size": Path(a.video).stat().st_size, "start": a.start, "end": a.end}
    return {**sig, "model": Path(a.model).name, "imgsz": a.imgsz} if model else sig


def mirror_pass(a, cfg, cfg_path, path, first):
    """A second detection over the same frames with the picture mirrored. The pose model loses different limbs in a
    mirror image, so kicks it missed the first time often show up. Cached like the first pass."""
    sig = json.dumps({**signature(a), "mirror": True, "n": len(first["t"])})
    if path.exists() and not a.redetect:
        saved = np.load(path)
        if "meta" in saved.files and str(saved["meta"]) == sig:
            return {k: saved[k] for k in RAW_KEYS}
    if a.derive_only and not Path(a.video).exists():
        return None
    from .detect import detect
    cap = cv2.VideoCapture(a.video)
    fps = float(first["fps"])
    f0 = int(round(float(first["start"]) * fps))
    cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
    ref = cv2.imread(str(cfg_path.with_name(cfg["ref"])))
    a.mirror = True
    raw = detect(a, cfg, ref, cap, fps, f0, f0 + len(first["t"]))
    a.mirror = False
    cap.release()
    raw["fps"], raw["start"] = np.float64(fps), np.float64(first["start"])
    np.savez_compressed(path, **raw, meta=np.array(sig))
    return raw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--config", default="calibration/config.json")
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--end", type=float, default=0.0, help="0 means until the end")
    ap.add_argument("--model", default="models/yolo26x-pose.pt", help="any ultralytics pose model, models/yolo11m-pose.pt is faster")
    ap.add_argument("--imgsz", type=int, default=1920, help="detector input size, the mat crop is about this wide")
    ap.add_argument("--out", default="out")
    ap.add_argument("--blue-name", help="default: read from the scoreboard")
    ap.add_argument("--red-name", help="default: read from the scoreboard")
    ap.add_argument("--redetect", action="store_true", help="run the detector again even if out/detections.npz fits this video")
    ap.add_argument("--derive-only", action="store_true", help="always reuse out/detections.npz, fail if it is missing")
    ap.add_argument("--one-pass", action="store_true", help="skip the mirrored second detection pass (faster, finds fewer kicks)")
    ap.add_argument("--subtitle", default="", help="line under the names on the intro card")
    ap.add_argument("--no-render", action="store_true")
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg_path = Path(a.config)
    cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else None
    if cfg is None or (cfg.get("auto") and cfg.get("video") != Path(a.video).name):   # a hand calibration is always kept
        from .autocal import calibrate
        cfg = calibrate(a.video, a.config, a.model)
    names = [given or read or fallback for given, read, fallback in
             zip((a.blue_name, a.red_name), cfg.get("names") or (None, None), ("BLUE", "RED"))]

    if not a.derive_only and not a.redetect and reusable(out / "detections.npz", a, cfg):
        a.derive_only = True
        print("reusing out/detections.npz (same video and range), add --redetect to run the detector again")
    if a.derive_only:
        saved = np.load(out / "detections.npz")
        raw = {k: saved[k] for k in RAW_KEYS}
    else:
        from .detect import detect
        cap = cv2.VideoCapture(a.video)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        size = [int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))]
        if size != cfg["frame_size"]:
            raise SystemExit(f"video is {size} but I calibrated on {cfg['frame_size']}, recalibrate on this file")
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        f0 = int(a.start * fps)
        f1 = min(total, int(a.end * fps)) if a.end else total
        cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
        ref = cv2.imread(str(cfg_path.with_name(cfg["ref"])))
        raw = detect(a, cfg, ref, cap, fps, f0, f1)
        raw["fps"], raw["start"] = np.float64(fps), np.float64(f0 / fps)
        cap.release()
        np.savez_compressed(out / "detections.npz", **raw, meta=np.array(json.dumps(signature(a))))

    f0 = int(round(float(raw["start"]) * float(raw["fps"])))
    blobs = load_blobs(out / "blobs.npz", a, cfg, len(raw["t"]), f0)
    ids = tracking.identify(raw, cfg)
    extra = ()
    if not a.one_pass:
        mirrored = mirror_pass(a, cfg, cfg_path, out / "detections_mirror.npz", raw)
        if mirrored is not None:
            extra = derive(mirrored, cfg, blobs, tracking.identify(mirrored, cfg))[1]["kicks"]
    d, ev = derive(raw, cfg, blobs, ids, extra)
    np.savez_compressed(out / "track.npz", **{k: raw[k] for k in ("t", "view", "ocr_score", "ocr_clock")}, **d)
    (out / "events.json").write_text(json.dumps(ev, indent=2))
    print(f"seen {ev['stats']['seen_pct']}  found {len(ev['kicks'])} kicks and {len(ev['scores'])} scores")
    if not a.no_render:
        from . import render
        render.render(a.video, out, a.config, tuple(names), subtitle=a.subtitle)


if __name__ == "__main__":
    main()
