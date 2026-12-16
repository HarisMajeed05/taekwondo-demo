"""Helmet blobs. When the pose model loses an athlete behind the other one, the helmet is often still visible.
This stage finds team colored, helmet shaped blobs in every frame so tracking can use them as a weaker clue.
It is CPU only, about a minute for a two minute clip, and it is cached in out/blobs.npz.

Things that are red or blue but are not helmets are removed in three ways: static ones (the scoreboard in the
background, banners) are masked because they stay in the same place for the whole clip, thin shapes
(a tie, a stripe) fail the shape test, and the search only happens above the mat."""
import cv2
import numpy as np

from .common import TEAMS

K = 4                 # blobs kept per team and frame, the largest first
SAT, VAL = 110, 60
TOL = 9               # hue tolerance around the team color
Y_MIN, Y_MAX = 200, 930   # the broadcast scoreboard is above and the lower third graphics below
STATIC_SHARE = 0.35   # a pixel that carries the team color in this share of the sampled frames is part of the set


def team_mask(hsv, hue):
    d = np.abs(hsv[..., 0].astype(int) - hue)
    d = np.minimum(d, 180 - d)
    return ((d <= TOL) & (hsv[..., 1] >= SAT) & (hsv[..., 2] >= VAL)).astype(np.uint8)


def static_masks(cap, cfg, f0, f1, step=15):
    hits = [np.zeros((Y_MAX - Y_MIN, cfg["frame_size"][0]), np.float32) for _ in TEAMS]
    seen = 0
    for f in range(f0, f1, step):
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, fr = cap.read()
        if not ok:
            break
        hsv = cv2.cvtColor(fr[Y_MIN:Y_MAX], cv2.COLOR_BGR2HSV)
        for k, team in enumerate(TEAMS):
            hits[k] += team_mask(hsv, cfg["hue_" + team])
        seen += 1
    out = []
    for k in range(2):
        m = (hits[k] / max(seen, 1) >= STATIC_SHARE).astype(np.uint8)
        out.append(cv2.dilate(m, np.ones((9, 9), np.uint8)))
    return out


def extract(video, cfg, f0, f1):
    """Returns blobs (n, 2, K, 5): centre x, centre y, area, width, height, NaN where there is none."""
    cap = cv2.VideoCapture(str(video))
    static = static_masks(cap, cfg, f0, f1)
    cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
    n = f1 - f0
    out = np.full((n, 2, K, 5), np.nan, np.float32)
    kern = np.ones((3, 3), np.uint8)
    for j in range(n):
        ok, fr = cap.read()
        if not ok:
            break
        hsv = cv2.cvtColor(fr[Y_MIN:Y_MAX], cv2.COLOR_BGR2HSV)
        for k, team in enumerate(TEAMS):
            m = team_mask(hsv, cfg["hue_" + team]) * (1 - static[k])
            m = cv2.morphologyEx(m, cv2.MORPH_OPEN, kern)
            cnt, _, st, cen = cv2.connectedComponentsWithStats(m)
            found = []
            for c in range(1, cnt):
                x, y, w, h, a = st[c]
                if a < 120 or a > 9000 or not 0.5 <= w / max(h, 1) <= 2.0 or a / (w * h) < 0.45:
                    continue          # too small, too big, thin, or not filled like a round helmet
                found.append((a, cen[c][0], cen[c][1] + Y_MIN, w, h))
            found.sort(reverse=True)
            for q, (a, cx, cy, w, h) in enumerate(found[:K]):
                out[j, k, q] = (cx, cy, a, w, h)
        if j % 300 == 0:
            print(f"blobs {j}/{n}", flush=True)
    cap.release()
    return out
