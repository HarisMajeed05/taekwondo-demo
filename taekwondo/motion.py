"""Where the athletes stand on the mat and how fast they move.

Two things make this accurate:
1. The floor point is taken from the foot that is really on the floor, with the measured offset between the ankle
   keypoint and the sole of the shoe. A raised ankle projected through the floor homography lands meters away,
   and a planted ankle lands about half a meter too deep, because the camera looks across the mat at a low angle.
2. The points go through a Kalman filter and a backward smoother in mat meters. Every point carries its own noise,
   taken from the camera geometry, so a pixel of error in depth counts for more than one sideways. Outliers are
   rejected, hidden stretches are bridged, and the speed comes from the filter, not from differences of noisy points."""
import numpy as np

from .common import ATHLETE_H_M, warp

SOLE = 0.08          # ankle keypoint to sole, in body heights, measured on this footage (median 0.08)
GROUNDED = 0.05      # a foot within this many body heights of the lowest one is on the floor
SIGMA_PX = (3.0, 4.5)   # keypoint noise across and up/down in the image, pixels
ACCEL = 7.0          # how hard an athlete can change velocity, m/s^2, sets how quickly the filter follows
GATE = 25.0          # squared Mahalanobis distance above which a point is an outlier (5 sigma)
MAX_HIDE_S = 5.0     # an athlete hidden longer than this is not interpolated
VIS = 0.3


def rolling_height(box, present, t, half=1.5):
    """Body height in pixels per frame: the median box height of the surrounding 3 s, so a kick that stretches
    the box does not change it."""
    n = len(t)
    h = np.where(present, box[..., 3] - box[..., 1], np.nan)
    out = np.full(n, np.nan)
    idx = np.flatnonzero(~np.isnan(h))
    if not len(idx):
        return out
    lo = np.searchsorted(t, t - half)
    hi = np.searchsorted(t, t + half)
    for i in range(n):
        seg = h[lo[i]:hi[i]]
        seg = seg[~np.isnan(seg)]
        if len(seg) >= 5:
            out[i] = np.median(seg)
    # frames with no neighbours borrow the nearest value
    ok = ~np.isnan(out)
    if ok.any() and not ok.all():
        out[~ok] = np.interp(np.flatnonzero(~ok), np.flatnonzero(ok), out[ok])
    return out


def contact_points(kps, box, present, height):
    """Floor point in the image for every frame, and its noise in pixels (across, down).
    Grounded ankles give the best point. The bottom of the box confirms it and replaces it when the ankles are hidden."""
    n = len(kps)
    pt = np.full((n, 2), np.nan)
    sd = np.full((n, 2), np.nan)
    for i in range(n):
        if not present[i] or np.isnan(box[i, 0]):
            continue
        H = height[i]
        bx, by = (box[i, 0] + box[i, 2]) / 2, box[i, 3]
        a = kps[i, [15, 16]]
        seen = a[:, 2] > VIS
        if seen.any():
            low = a[seen, 1].max()
            ground = seen & (a[:, 1] >= low - GROUNDED * H)
            x = a[ground, 0].mean()
            y = 0.5 * (a[ground, 1].max() + SOLE * H) + 0.5 * by      # ankle based sole row and box bottom, averaged
            pt[i] = (x, y)
            sd[i] = (SIGMA_PX[0], SIGMA_PX[1])
        else:
            pt[i] = (bx, by)
            sd[i] = (SIGMA_PX[0] * 3, SIGMA_PX[1] * 2)
    return pt, sd


def jacobian(h, p):
    """How a pixel error at image point p turns into meters on the mat (2x2), by finite differences."""
    e = 1.0
    base = warp(h, p)[0]
    jx = (warp(h, p + [e, 0])[0] - base) / e
    jy = (warp(h, p + [0, e])[0] - base) / e
    return np.stack([jx, jy], axis=1)


def smooth_track(t, pix, sd_px, h):
    """Kalman filter plus backward smoother for one athlete. pix is (n, 2) image points with NaN where nothing was
    seen. Returns mat position (n, 2), velocity (n, 2), a flag for frames that were interpolated, and the
    position standard deviation in meters."""
    n = len(t)
    pos = np.full((n, 2), np.nan)
    vel = np.full((n, 2), np.nan)
    sd = np.full(n, np.nan)
    est = np.zeros(n, bool)
    seen = np.flatnonzero(~np.isnan(pix[:, 0]))
    if not len(seen):
        return pos, vel, est, sd
    meas = np.full((n, 2), np.nan)
    meas[seen] = warp(h, pix[seen])
    # split into segments where the athlete was out of sight longer than MAX_HIDE_S
    cuts = np.flatnonzero(np.diff(t[seen]) > MAX_HIDE_S)
    for seg in np.split(seen, cuts + 1):
        lo, hi = seg[0], seg[-1]
        m = hi - lo + 1
        x = np.zeros((m, 4))
        P = np.zeros((m, 4, 4))
        xp = np.zeros((m, 4))
        Pp = np.zeros((m, 4, 4))
        F = np.zeros((m, 4, 4))
        s = np.array([*meas[lo], 0.0, 0.0])
        C = np.diag([0.3 ** 2, 0.3 ** 2, 4.0 ** 2, 4.0 ** 2])
        used = np.zeros(m, bool)
        for j in range(m):
            i = lo + j
            if j:
                dt = float(t[i] - t[i - 1])
                Fm = np.eye(4)
                Fm[0, 2] = Fm[1, 3] = dt
                g = ACCEL ** 2
                q = np.array([[dt ** 4 / 4, 0, dt ** 3 / 2, 0], [0, dt ** 4 / 4, 0, dt ** 3 / 2],
                              [dt ** 3 / 2, 0, dt ** 2, 0], [0, dt ** 3 / 2, 0, dt ** 2]]) * g
                s, C = Fm @ s, Fm @ C @ Fm.T + q
                F[j] = Fm
            xp[j], Pp[j] = s, C
            if not np.isnan(meas[i, 0]):
                J = jacobian(h, pix[i])
                R = J @ np.diag(sd_px[i] ** 2) @ J.T
                S = C[:2, :2] + R
                innov = meas[i] - s[:2]
                if j == 0 or innov @ np.linalg.solve(S, innov) < GATE:
                    K = C[:, :2] @ np.linalg.inv(S)
                    s = s + K @ innov
                    C = (np.eye(4) - K @ np.eye(4)[:2]) @ C
                    used[j] = True
            x[j], P[j] = s, C
        xs, Ps = x.copy(), P.copy()           # backward pass (Rauch Tung Striebel)
        for j in range(m - 2, -1, -1):
            G = P[j] @ F[j + 1].T @ np.linalg.inv(Pp[j + 1])
            xs[j] = x[j] + G @ (xs[j + 1] - xp[j + 1])
            Ps[j] = P[j] + G @ (Ps[j + 1] - Pp[j + 1]) @ G.T
        sl = slice(lo, hi + 1)
        pos[sl], vel[sl] = xs[:, :2], xs[:, 2:]
        sd[sl] = np.sqrt(np.maximum(Ps[:, 0, 0] + Ps[:, 1, 1], 0))
        est[sl] = ~used
    return pos, vel, est, sd
