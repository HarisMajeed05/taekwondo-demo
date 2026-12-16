"""Identity and tracking. detect.py gives me every person near the mat in every frame, with a color fingerprint.
Here I decide which one is the blue athlete and which one is the red athlete.

I do not match frame by frame. For each athlete I look for the best path through the whole clip: a person
whose helmet and chest protector carry the team color, who moves like one body between frames, and who is
allowed to disappear behind the other athlete for a while. A single bad frame cannot flip an identity because
the path has to stay consistent before and after it. All of it runs on the CPU from the saved detections."""
import numpy as np

from .common import TEAMS

MAX_GAP = 45          # frames an athlete may stay hidden (behind the opponent) before the path restarts
DUP_IOU = 0.75        # two boxes this similar are one person detected twice
WIN = 0.45            # how much of the own-color reward the other team's color takes away
START_COST = 1.5      # a jump or a restart costs this, so short noisy paths do not appear
REWARD, CAP, BIAS = 5.0, 0.5, 1.0   # how strongly the team color pays, where it saturates, what a colorless person costs


def hue_bins(hue, tol, bins):
    """Bins whose centre is within tol (OpenCV hue units) of a hue, wrapping around red."""
    centre = (np.arange(bins) + 0.5) * 180.0 / bins
    d = np.abs(centre - hue)
    return np.flatnonzero(np.minimum(d, 180 - d) <= tol)


def color_evidence(col, cfg, tol=9):
    """For every candidate how much blue and how much red it carries. Shape (n, m, 2) with blue first.
    The head counts as much as the body: the helmet is the color that stays visible when the chest is hidden."""
    bins = col.shape[-1]
    ev = np.zeros(col.shape[:2] + (2,), np.float32)
    for k, team in enumerate(TEAMS):
        b = hue_bins(cfg["hue_" + team], tol, bins)
        ev[..., k] = col[:, :, 0][..., b].sum(-1) + col[:, :, 1][..., b].sum(-1)
    return ev


def iou(a, b):
    x1, y1 = np.maximum(a[:2], b[:2])
    x2, y2 = np.minimum(a[2:], b[2:])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def usable(raw):
    """Candidates that count: a real detection, and not the second copy of the same person."""
    ok = raw["d_conf"] > 0
    for i in range(len(ok)):
        idx = np.flatnonzero(ok[i])
        for a in idx:
            if not ok[i, a]:
                continue
            for b in idx:
                if b > a and ok[i, b] and iou(raw["d_box"][i, a], raw["d_box"][i, b]) > DUP_IOU:
                    ok[i, b] = False   # the list is sorted by confidence, the first one stays
    return ok


def anchors(raw):
    """Where each candidate stands in the image: horizontal centre of the box and its bottom edge,
    plus its height, which says how far away it is."""
    b = raw["d_box"]
    return np.nan_to_num(np.stack([(b[..., 0] + b[..., 2]) / 2, b[..., 3], b[..., 3] - b[..., 1]], axis=-1))


def best_path(reward, anc, ok, banned=None):
    """Best path for one athlete through the whole clip. reward[i, c] says how much candidate c in frame i looks
    like this athlete (negative for people who do not). The path may skip frames when the athlete is hidden.
    Moving between two candidates costs more the further apart they are compared with how far a body can
    travel in that time, but never more than START_COST, so a long hidden stretch can always be bridged."""
    n, m = reward.shape
    okm = ok if banned is None else ok & ~banned
    score = np.full((n, m), -np.inf)
    prev = np.full((n, m, 2), -1, np.int32)
    upto = np.full(n, 0.0)                    # best total of any path that ends at or before frame i
    upto_at = np.full((n, 2), -1, np.int32)
    for i in range(n):
        cs = np.flatnonzero(okm[i])
        if len(cs):
            lo = max(0, i - MAX_GAP)
            j = np.arange(lo, i)
            if len(j):
                gap = i - j                                                     # (g,)
                a_i, a_j = anc[i, cs][:, None, None, :], anc[lo:i][None]          # (c,1,1,3) and (1,g,m,3)
                hh = 0.5 * (a_i[..., 2] + a_j[..., 2])                          # (c,g,m)
                dist = np.hypot(a_i[..., 0] - a_j[..., 0], a_i[..., 1] - a_j[..., 1]) / np.maximum(hh, 1.0)
                allow = (0.09 * gap ** 0.8 + 0.10)[None, :, None]
                cost = 9.0 * np.maximum(dist - allow, 0.0) ** 1.3 + 0.05 * (gap - 1)[None, :, None]
                cost = np.minimum(cost, START_COST)
                tot = score[lo:i][None, :, :] - cost                            # (c,g,m)
                flat = tot.reshape(len(cs), -1)
                arg = flat.argmax(axis=1)
                val = flat[np.arange(len(cs)), arg]
                gj, gm = np.unravel_index(arg, (len(j), m))
            else:
                val, gj, gm = np.full(len(cs), -np.inf), np.zeros(len(cs), int), np.zeros(len(cs), int)
            old = i - MAX_GAP - 1                                               # a path that ended long ago
            base = upto[old] if old >= 0 else 0.0
            for q, c in enumerate(cs):
                fresh = base - START_COST
                if val[q] >= fresh and np.isfinite(val[q]):
                    score[i, c] = val[q] + reward[i, c]
                    prev[i, c] = (lo + gj[q], gm[q])
                else:
                    score[i, c] = fresh + reward[i, c]
                    prev[i, c] = tuple(upto_at[old]) if old >= 0 else (-1, -1)
        upto[i], upto_at[i] = (upto[i - 1], upto_at[i - 1]) if i else (0.0, (-1, -1))
        if len(cs):
            c = int(np.argmax(score[i]))
            if score[i, c] > upto[i]:
                upto[i], upto_at[i] = score[i, c], (i, c)
    path = np.full(n, -1, np.int32)
    i, c = upto_at[n - 1]
    while i >= 0 and c >= 0:
        path[i] = c
        i, c = prev[i, c]
    return path


def identify(raw, cfg):
    """For every frame and team the index of its candidate, or -1. Blue and red are searched separately. If both
    claim the same person in a frame, the team whose color fits better keeps it and the other searches again
    without it."""
    n, m = raw["d_conf"].shape
    ok = usable(raw)
    anc = anchors(raw)
    ev = color_evidence(raw["d_col"], cfg)
    reward = np.zeros((2, n, m), np.float32)
    for k in range(2):
        own, other = ev[..., k], ev[..., 1 - k]
        reward[k] = REWARD * (np.minimum(own, CAP) - WIN * np.minimum(other, CAP)) - BIAS + 0.5 * raw["d_conf"]
    banned = [np.zeros((n, m), bool), np.zeros((n, m), bool)]
    for _ in range(3):
        ids = np.stack([best_path(reward[k], anc, ok, banned[k]) for k in range(2)], axis=1)
        clash = np.flatnonzero((ids[:, 0] == ids[:, 1]) & (ids[:, 0] >= 0))
        if not len(clash):
            break
        for i in clash:
            c = ids[i, 0]
            loser = 0 if (ev[i, c, 0] - ev[i, c, 1]) < (ev[i, c, 1] - ev[i, c, 0]) else 1
            banned[loser][i, c] = True
    ids[(ids[:, 0] == ids[:, 1]) & (ids[:, 0] >= 0), 1] = -1
    return ids


def gather(raw, ids):
    """Pulls the chosen candidates out into per athlete arrays: keypoints (n, 2, 17, 3), boxes and a present flag."""
    n = len(ids)
    kp = np.full((n, 2, 17, 3), np.nan, np.float32)
    box = np.full((n, 2, 4), np.nan, np.float32)
    present = ids >= 0
    for k in range(2):
        rows = np.flatnonzero(present[:, k])
        kp[rows, k] = raw["d_kp"][rows, ids[rows, k]]
        box[rows, k] = raw["d_box"][rows, ids[rows, k]]
    return kp, box, present
