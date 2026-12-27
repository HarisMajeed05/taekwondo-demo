"""One time setup for a camera angle.
I click the visible corners of the yellow band, the script works out which mat corner each click is and
tightens the fit against the band itself. It finds the scoreboard by its blue and red tabs and I only
click on both chest protectors. The result goes to calibration/config.json for analyze.py and render.py."""
import argparse
import itertools
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import minimize

from .common import ALERT_M, MAT_M, mat_in_image, octagon

WIN = "calibrate"
GOOD_FIT, BAD_FIT = 7.0, 9.0      # fit cost limits, I tuned them on a broadcast frame so --force exists


def grab(video, t):
    cap = cv2.VideoCapture(video)
    cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise SystemExit(f"could not read a frame at {t}s")
    return frame


# ---------------------------------------------------------------- mat fit

def proj(h, pts):
    p = np.c_[pts, np.ones(len(pts))] @ h.T
    return p[:, :2] / p[:, 2:3], p[:, 2]


def valid(h):
    """A usable mat plane is in front of the camera, convex and wound the same way as the model."""
    p, z = proj(h, octagon())
    if z.min() <= 0 or np.abs(p).max() > 5e4:
        return False
    p = p.astype(np.float32)
    return cv2.isContourConvex(p.reshape(-1, 1, 2)) and cv2.contourArea(p, True) > 0


class Ring:
    """Scores how well a mat model sits on the yellow band. The floor is strongly blue and the band is not,
    so I use how far each pixel is from blue and look only in a strip around the clicked outline."""

    def __init__(self, frame, clicks, sc=0.25, sig=3.0):
        self.sc, self.sig = sc, sig
        im = frame.astype(np.float32)
        d = np.minimum(im[..., 2], im[..., 1]) - im[..., 0]
        lum = 0.114 * im[..., 0] + 0.587 * im[..., 1] + 0.299 * im[..., 2]
        s = cv2.resize((np.clip((d + 35) / 45.0, 0, 1) * (lum > 105)).astype(np.float32), None,
                       fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
        hull = cv2.convexHull((np.float32(clicks) * sc).astype(np.int32))
        solid = np.zeros(s.shape, np.uint8)
        cv2.fillConvexPoly(solid, hull, 1)
        k = lambda r: np.ones((int(r * sc) * 2 + 1,) * 2, np.uint8)
        strip = np.clip(cv2.dilate(solid, k(60)).astype(int) - cv2.erode(solid, k(170)), 0, 1)
        self.target = cv2.GaussianBlur(s * strip, (0, 0), sig)
        self.outer, self.inner = octagon(MAT_M), octagon(MAT_M - 2 * ALERT_M)

    def cost(self, h):
        hs = np.diag([self.sc, self.sc, 1.0]) @ h
        po, zo = proj(hs, self.outer)
        pi, zi = proj(hs, self.inner)
        if zo.min() <= 0 or zi.min() <= 0 or np.abs(po).max() > 2e4:
            return 1e3
        img = np.zeros(self.target.shape, np.float32)
        cv2.fillPoly(img, [po.astype(np.int32)], 1.0)
        cv2.fillPoly(img, [pi.astype(np.int32)], 0.0)
        return float(np.mean((cv2.GaussianBlur(img, (0, 0), self.sig) - self.target) ** 2) * 1e3)


def refine(ring, h):
    """Moves four anchor points of the model a few pixels until it sits best on the band."""
    anchors = octagon()[[0, 1, 4, 5]].astype(np.float32)
    start, _ = proj(h, anchors)

    def to_h(v):
        return cv2.getPerspectiveTransform(anchors, v.reshape(4, 2).astype(np.float32))

    def f(v):
        hh = to_h(v)
        return ring.cost(hh) if valid(hh) else 1e3

    res = minimize(f, start.ravel(), method="Nelder-Mead",
                   options={"xatol": 0.05, "fatol": 1e-7, "maxiter": 2500, "adaptive": True})
    return to_h(res.x), float(res.fun)


def upright(h):
    """The band looks the same after a 45 degree turn, so I turn the model until its top is the far side."""
    best = None
    for k in range(8):
        a = k * np.pi / 4
        turn = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
        hk = h @ turn
        p, _ = proj(hk, np.float32([[0, 0], [0, -1]]))
        v = p[1] - p[0]
        off = abs(np.arctan2(v[0], -v[1]))
        if best is None or off < best[0]:
            best = (off, hk)
    return best[1]


def fit_mat(frame, clicks, around=None):
    """Clicks go clockwise around the band. I try every way they could map onto the 8 mat corners,
    keep the best few and let each one settle on the band. Returns image to mat and the fit cost.
    around: outline that fixes where the band is looked for; give the same one to compare fits from different corners."""
    clicks = np.float32(clicks)
    k = len(clicks)
    ring, model = Ring(frame, clicks if around is None else around), octagon()
    tries = []
    for subset in itertools.combinations(range(8), k):
        for r in range(k):
            idx = [subset[(i + r) % k] for i in range(k)]
            h, _ = cv2.findHomography(model[idx], clicks, 0)
            if h is not None and valid(h):
                tries.append((ring.cost(h), h))
    if not tries:
        raise SystemExit("those clicks do not make a mat, check that they go clockwise around the band")
    tries.sort(key=lambda c: c[0])
    best = min((refine(ring, h)[::-1] for _, h in tries[:10]), key=lambda c: c[0])
    h = upright(best[1])
    return np.linalg.inv(h / h[2, 2]), best[0]


# ---------------------------------------------------------------- scoreboard

def find_scoreboard(frame):
    """The WT graphic has a blue tab and a red tab with the clock between them. I look for the tabs."""
    h, w = frame.shape[:2]
    x0, x1 = int(w * 0.3), int(w * 0.7)
    hsv = cv2.cvtColor(frame[: int(h * 0.25), x0:x1], cv2.COLOR_BGR2HSV)
    hue, sat, val = hsv[..., 0].astype(int), hsv[..., 1], hsv[..., 2]
    masks = {"blue": (hue >= 100) & (hue <= 125) & (sat > 140) & (val > 90),
             "red": ((hue <= 8) | (hue >= 172)) & (sat > 140) & (val > 90)}
    box = {}
    for name, m in masks.items():
        m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        n, _, st, _ = cv2.connectedComponentsWithStats(m)
        if n < 2:
            return None
        i = 1 + int(np.argmax(st[1:, 4]))
        if st[i, 4] < 600:
            return None
        box[name] = st[i, :4] + np.array([x0, 0, 0, 0])
    (bx, by, bw, bh), (rx, ry, rw, rh) = box["blue"], box["red"]
    if abs((by + bh / 2) - (ry + rh / 2)) > 0.5 * bh or rx <= bx + bw:
        return None

    def inner(x, y, ww, hh):      # the digit sits in the middle of the tab, I leave out the slanted edges
        return [int(x + 0.2 * ww), int(y + 0.05 * hh), int(0.6 * ww), int(0.9 * hh)]

    return {"roi_blue": inner(bx, by, bw, bh), "roi_red": inner(rx, ry, rw, rh),
            "roi_clock": [int(bx + bw + 8), int(by), int(rx - bx - bw - 16), int(bh)]}


def pick_box(img, scale, msg):
    view = cv2.resize(img, None, fx=scale, fy=scale)
    cv2.putText(view, msg, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    x, y, w, h = cv2.selectROI(WIN, view, showCrosshair=False)
    if w == 0 or h == 0:
        raise SystemExit("no box drawn")
    return [int(v / scale) for v in (x, y, w, h)]


# ---------------------------------------------------------------- clicking

def click_points(img, scale, title, prompts=None, count=None):
    """Collects clicks in full resolution coordinates. u undoes, enter finishes."""
    pts = []

    def draw():
        view = cv2.resize(img, None, fx=scale, fy=scale)
        for i, (x, y) in enumerate(pts):
            c = (int(x * scale), int(y * scale))
            cv2.circle(view, c, 5, (0, 255, 255), -1)
            cv2.putText(view, str(i + 1), (c[0] + 8, c[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        if prompts:
            msg = f"{title} {len(pts) + 1}/{len(prompts)}: {prompts[len(pts)]}" if len(pts) < len(prompts) else "done, press enter"
        else:
            msg = f"{title}: {len(pts)} clicked   (u undo, enter when done)"
        cv2.rectangle(view, (0, 0), (view.shape[1], 36), (0, 0, 0), -1)
        cv2.putText(view, msg, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.imshow(WIN, view)

    def on_mouse(event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN and (not prompts or len(pts) < len(prompts)):
            pts.append((x / scale, y / scale))
            draw()

    cv2.setMouseCallback(WIN, on_mouse)
    draw()
    while True:
        k = cv2.waitKey(30) & 0xFF
        if k in (10, 13):
            return pts
        if k == 27:
            raise SystemExit("cancelled")
        if k == ord("u") and pts:
            pts.pop()
            draw()


def hue_at(frame, x, y):
    """Median hue of a small patch, which is what I match the chest protectors against."""
    x, y = int(x), int(y)
    patch = frame[max(0, y - 4):y + 5, max(0, x - 4):x + 5]
    return int(np.median(cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)[..., 0]))


def parse(txt):
    return [tuple(float(v) for v in p.split(",")) for p in txt.split()] if txt else []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--t", type=float, default=0.0, help="second to grab the frame from")
    ap.add_argument("--out", default="calibration/config.json")
    ap.add_argument("--clicks", help='band corners as "x,y x,y ..." in pixels, skips the clicking')
    ap.add_argument("--hogu", help='blue then red chest protector as "x,y x,y", skips the clicking')
    ap.add_argument("--force", action="store_true", help="save even when the fit looks poor")
    a = ap.parse_args()

    frame = grab(a.video, a.t)
    h, w = frame.shape[:2]
    scale = min(1.0, 1500 / w, 850 / h)
    clicks, hogu = parse(a.clicks), parse(a.hogu)
    if not (clicks and hogu):
        cv2.namedWindow(WIN)

    if not clicks:
        clicks = click_points(frame, scale, "yellow band corner")
    if not 6 <= len(clicks) <= 8:
        raise SystemExit("click 6 to 8 corners of the outer edge of the yellow band, clockwise, "
                         "starting at the far left corner of the far edge. Include every visible bend.")
    mat, cost = fit_mat(frame, clicks)
    quality = "good" if cost <= GOOD_FIT else "check it" if cost <= BAD_FIT else "poor"
    print(f"mat fit cost {cost:.1f} ({quality})")
    if cost > BAD_FIT and not a.force:
        raise SystemExit("the fit is poor, click the corners again (every visible bend, clockwise) or use --force")

    boxes = find_scoreboard(frame)
    if boxes is None:
        print("I could not find the scoreboard tabs, draw the boxes myself")
        boxes = {f"roi_{n}": pick_box(frame, scale, f"drag a box around the {n}, then press enter")
                 for n in ("blue", "red", "clock")}

    if not hogu:
        hogu = click_points(frame, scale, "chest protector", ["blue athlete", "red athlete"])
    if len(hogu) < 2:
        raise SystemExit("I need both chest protectors")

    check = frame.copy()
    for width, col in ((MAT_M, (0, 255, 255)), (MAT_M - 2 * ALERT_M, (0, 220, 0))):
        cv2.polylines(check, [mat_in_image(mat, width).astype(np.int32)], True, col, 3, cv2.LINE_AA)
    for roi in boxes.values():
        x, y, bw, bh = roi
        cv2.rectangle(check, (x, y), (x + bw, y + bh), (255, 255, 0), 2)
    cv2.putText(check, f"mat fit {quality}: enter saves, esc cancels", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 255), 3)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out.with_name("calibration_check.png")), check)
    if not (a.clicks and a.hogu):
        cv2.imshow(WIN, cv2.resize(check, None, fx=scale, fy=scale))
        if cv2.waitKey(0) & 0xFF == 27:
            raise SystemExit("cancelled")
        cv2.destroyAllWindows()

    ring = mat_in_image(mat, MAT_M + 2.0)       # a little room around the mat, athletes step out sometimes
    crop = [max(0, int(ring[:, 0].min()) - 40), max(0, int(ring[:, 1].min()) - 470),
            min(w, int(ring[:, 0].max()) + 40), min(h, int(ring[:, 1].max()) + 40)]
    cv2.imwrite(str(out.with_name("ref.png")), frame)
    out.write_text(json.dumps({
        "frame_size": [w, h], "mat_h": mat.tolist(), "fit_cost": round(cost, 2), "crop": crop, **boxes,
        "hue_blue": hue_at(frame, *hogu[0]), "hue_red": hue_at(frame, *hogu[1]), "ref": "ref.png",
    }, indent=2))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
