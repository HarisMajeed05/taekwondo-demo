"""Calibration without clicking. The camera is locked off, so the median of a few frames is the empty mat. The yellow
band gives rough corners for the same fit calibrate.py uses, the scoreboard is found by its two tabs and the
athletes' names are read from it.

usage: python -m taekwondo.autocal video [--out calibration/config.json]"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from .calibrate import BAD_FIT, GOOD_FIT, find_scoreboard, fit_mat
from .common import ALERT_M, MAT_M, mat_in_image, warp


def sample(video, samples=15):
    """Frames spread over the clip."""
    cap = cv2.VideoCapture(video)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = []
    for i in np.linspace(0, max(n - 2, 0), samples).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, frame = cap.read()
        if ok:
            frames.append(frame)
    cap.release()
    if len(frames) < 3:
        raise SystemExit(f"could not read enough frames from {video}")
    return frames


def band_corners(frame):
    """The band's outline, and candidate corner lists (6 to 8 points, clockwise) taken from it."""
    h, w = frame.shape[:2]
    im = frame.astype(np.float32)
    yellow = np.minimum(im[..., 2], im[..., 1]) - im[..., 0]              # far from blue, as the fit itself measures it
    lum = 0.114 * im[..., 0] + 0.587 * im[..., 1] + 0.299 * im[..., 2]
    mask = ((yellow > -20) & (lum > 105)).astype(np.uint8)              # the shaded side of the band is pale
    mask[: int(0.45 * h)] = 0                                             # banners and crowd are above the floor
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if n < 2:
        return None, []
    # the contest mat's band is the yellow piece that spans the most width and crosses the middle of the picture
    spans = [(stats[i, cv2.CC_STAT_WIDTH] * stats[i, cv2.CC_STAT_HEIGHT], i) for i in range(1, n)
             if stats[i, cv2.CC_STAT_LEFT] < w / 2 < stats[i, cv2.CC_STAT_LEFT] + stats[i, cv2.CC_STAT_WIDTH]]
    if not spans:
        return None, []
    ys, xs = np.nonzero(labels == max(spans)[1])
    hull = cv2.convexHull(np.float32(np.c_[xs, ys]))
    perimeter = cv2.arcLength(hull, True)
    found, seen = [], set()
    for eps in np.linspace(0.004, 0.03, 27):
        poly = cv2.approxPolyDP(hull, eps * perimeter, True)[:, 0]
        inside = [p for p in poly if 8 < p[0] < w - 8 and 8 < p[1] < h - 8]     # a point on the picture edge is no corner
        if not 6 <= len(inside) <= 8 or len(inside) in seen:
            continue
        pts = np.float32(inside)
        if cv2.contourArea(pts, True) < 0:
            pts = pts[::-1]
        seen.add(len(inside))
        found.append(pts)
    return hull[:, 0], found


def read_names(frame, boxes):
    """Athlete names printed outward of the two score tabs; None where nothing readable is there."""
    import easyocr

    reader = easyocr.Reader(["en"], verbose=False)
    out = []
    for key, side in (("roi_blue", -1), ("roi_red", 1)):
        x, y, w, h = boxes[key]
        reach = int(5.0 * w)
        x0, x1 = (max(0, x - reach - w // 2), x - w // 3) if side < 0 else (x + w + w // 3, min(frame.shape[1], x + w + w // 2 + reach))
        strip = cv2.resize(frame[max(0, y - 4): y + h + 4, x0:x1], None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        words = [t for _, t, c in reader.readtext(strip, allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ .-'")
                 if c > 0.4 and sum(ch.isalpha() for ch in t) >= 2]
        out.append(" ".join(words).strip(" -'") or None)
    return out


def protector_hues(frames, mat, model):
    """The colour of the blue and the red chest protector, measured on the torsos of the people standing on the mat."""
    from ultralytics import YOLO

    pose, pixels = YOLO(model), []
    for frame in frames:
        r = pose.predict(frame, imgsz=1920, conf=0.3, verbose=False)[0]
        if r.keypoints is None or len(r.boxes) == 0:
            continue
        for kp, conf in zip(r.keypoints.xy.cpu().numpy(), r.keypoints.conf.cpu().numpy()):
            ankles = kp[[15, 16]][conf[[15, 16]] > 0.3]
            if not len(ankles) or conf[[5, 6, 11, 12]].min() < 0.5 or np.abs(warp(mat, ankles.mean(0))[0]).max() > MAT_M / 2 + 0.5:
                continue
            torso = np.zeros(frame.shape[:2], np.uint8)
            cv2.fillConvexPoly(torso, kp[[5, 6, 12, 11]].astype(np.int32), 1)
            pixels.append(cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)[torso > 0])
    if not pixels:
        raise SystemExit("nobody found on the mat to measure the protector colours from, run calibrate.py")
    hsv = np.concatenate(pixels).astype(int)
    hue = hsv[(hsv[:, 1] >= 110) & (hsv[:, 2] >= 60), 0]
    blue = hue[(hue >= 80) & (hue <= 135)]
    red = np.where(hue >= 165, hue - 180, hue)                     # red sits on both ends of the hue circle
    red = red[(red >= -15) & (red <= 12)]
    if min(len(blue), len(red)) < 500:
        raise SystemExit("could not see both a blue and a red protector, run calibrate.py")
    return int(np.median(blue)), int(np.median(red)) % 180


def calibrate(video, out="calibration/config.json", model="models/yolo26x-pose.pt"):
    frames = sample(video)
    frame = np.median(np.stack(frames), axis=0).astype(np.uint8)        # people move, the floor and the graphics stay
    h, w = frame.shape[:2]
    best = None
    outline, candidates = band_corners(frame)
    for corners in candidates:                          # all graded on the same target, so the costs compare
        mat, cost = fit_mat(frame, corners, around=outline)
        if best is None or cost < best[1]:
            best = (mat, cost)
    if best is None or best[1] > BAD_FIT:
        raise SystemExit("could not find the mat by itself" + (f" (fit cost {best[1]:.1f})" if best else "")
                         + ", run calibrate.py and click the corners")
    mat, cost = best
    boxes = find_scoreboard(frame)
    names = read_names(frame, boxes) if boxes else [None, None]
    if boxes is None:                                   # no scoreboard: points show a dash, everything else still works
        boxes = {"roi_blue": None, "roi_red": None, "roi_clock": None}
        print("no scoreboard found, the score will not be read")

    hue_blue, hue_red = protector_hues(frames, mat, model)

    ring = mat_in_image(mat, MAT_M + 2.0)               # a little room around the mat, athletes step out sometimes
    crop = [max(0, int(ring[:, 0].min()) - 40), max(0, int(ring[:, 1].min()) - 470),
            min(w, int(ring[:, 0].max()) + 40), min(h, int(ring[:, 1].max()) + 40)]
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out.with_name("ref.png")), frame)
    check = frame.copy()
    for width, col in ((MAT_M, (0, 255, 255)), (MAT_M - 2 * ALERT_M, (0, 220, 0))):
        cv2.polylines(check, [mat_in_image(mat, width).astype(np.int32)], True, col, 3, cv2.LINE_AA)
    for roi in boxes.values():
        if roi:
            x, y, bw, bh = roi
            cv2.rectangle(check, (x, y), (x + bw, y + bh), (255, 255, 0), 2)
    cv2.imwrite(str(out.with_name("calibration_check.png")), check)
    cfg = {"frame_size": [w, h], "mat_h": mat.tolist(), "fit_cost": round(cost, 2), "crop": crop, **boxes,
           "hue_blue": hue_blue, "hue_red": hue_red, "names": names, "ref": "ref.png", "auto": True, "video": Path(video).name}
    out.write_text(json.dumps(cfg, indent=2))
    print(f"calibrated by itself: mat fit cost {cost:.1f}, protector hues {hue_blue} and {hue_red}, names {names[0]} / {names[1]}, saved {out}")
    return cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--out", default="calibration/config.json")
    ap.add_argument("--model", default="models/yolo26x-pose.pt")
    a = ap.parse_args()
    calibrate(a.video, a.out, a.model)


if __name__ == "__main__":
    main()
