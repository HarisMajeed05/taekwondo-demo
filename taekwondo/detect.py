"""Detection stage. It reads the clip once and keeps every person standing near the mat, with the pose, the box
and a color fingerprint. It does NOT decide who is who here. That happens later in tracking.py, on the CPU,
so I can change the identity rules without waiting for the GPU again. It also samples the scoreboard."""
import cv2
import numpy as np

from .common import mat_h, octagon, warp

MAT_MARGIN_M = 10.0   # a person whose feet are outside an octagon this wide is not on the mat
VIEW_MIN = 0.55       # how close a frame has to look to the calibration frame
OCR_EVERY_S = 0.25
MAXDET = 8            # people kept per frame, the highest confidence first
HBINS = 36            # hue histogram bins of 5 degrees
SAT_MIN, VAL_MIN = 80, 50


def digits(txt):
    return "".join(c for c in txt if c.isdigit())


def clock_seconds(txt):
    d = digits(txt)
    if len(d) in (3, 4) and int(d[-2:]) < 60:
        return int(d[:-2]) * 60 + int(d[-2:])
    return None


def small_gray(img):
    return cv2.GaussianBlur(cv2.cvtColor(cv2.resize(img, (160, 90)), cv2.COLOR_BGR2GRAY), (5, 5), 0)


def hue_hist(hsv, x0, y0, x1, y1):
    """Share of a region that is strongly colored, split by hue. Pale pixels (the white uniform) are left out
    on purpose, so a referee in white has an almost empty histogram and an athlete does not."""
    h, w = hsv.shape[:2]
    x0, y0, x1, y1 = max(int(x0), 0), max(int(y0), 0), min(int(x1), w), min(int(y1), h)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return np.zeros(HBINS, np.float16)
    p = hsv[y0:y1, x0:x1].reshape(-1, 3)
    keep = (p[:, 1] >= SAT_MIN) & (p[:, 2] >= VAL_MIN)
    hist = np.bincount((p[keep, 0].astype(int) * HBINS) // 180, minlength=HBINS)[:HBINS]
    return (hist / len(p)).astype(np.float16)


def fingerprint(hsv, box, k, c):
    """Two histograms: the upper body (helmet and chest protector) and the head alone."""
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    body = hue_hist(hsv, x1 + 0.15 * w, y1, x2 - 0.15 * w, y1 + 0.5 * h)
    face = k[:5][c[:5] > 0.3]
    if len(face):
        cx, cy = face.mean(axis=0)
        r = 0.09 * h
        head = hue_hist(hsv, cx - r, cy - r, cx + r, cy + r)
    else:
        head = hue_hist(hsv, x1 + 0.3 * w, y1, x2 - 0.3 * w, y1 + 0.15 * h)
    return np.stack([body, head])


def read(reader, frame, roi, allow):
    x, y, w, h = roi
    g = cv2.cvtColor(frame[y:y + h, x:x + w], cv2.COLOR_BGR2GRAY)
    g = cv2.resize(g, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
    return "".join(reader.readtext(g, allowlist=allow, detail=0))


MIRROR = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]   # left and right keypoints change places in a mirror


def people(r, hsv, hm, off, room, mirrored=0):
    """Every person on or near the mat in one frame, as plain arrays. `mirrored` is the crop width when the model saw
    the crop flipped, so boxes and keypoints are flipped back."""
    if r.boxes is None or len(r.boxes) == 0 or r.keypoints is None:
        return []
    boxes = r.boxes.xyxy.cpu().numpy().copy()
    conf = r.boxes.conf.cpu().numpy()
    kp = r.keypoints.xy.cpu().numpy().copy()
    kc = r.keypoints.conf.cpu().numpy()
    if mirrored:
        boxes[:, [0, 2]] = mirrored - boxes[:, [2, 0]]
        kp[..., 0] = np.where(kc > 0, mirrored - kp[..., 0], kp[..., 0])
        kp, kc = kp[:, MIRROR], kc[:, MIRROR]
    boxes, kp = boxes + np.float32([*off, *off]), kp + np.float32(off)
    out = []
    for b, s, k, c in zip(boxes, conf, kp, kc):
        ank = k[[15, 16]][c[[15, 16]] > 0.3]
        foot = ank.mean(axis=0) if len(ank) else np.float32([(b[0] + b[2]) / 2, b[3]])
        m = warp(hm, foot)[0]
        if cv2.pointPolygonTest(room, (float(m[0]), float(m[1])), False) < 0:
            continue
        out.append((float(s), b, np.concatenate([k, c[:, None]], axis=1), fingerprint(hsv, b, k, c)))
    out.sort(key=lambda p: -p[0])
    return out[:MAXDET]


def detect(a, cfg, ref, cap, fps, f0, f1):
    """One pass over the clip. Keypoints, boxes and color fingerprints of everybody on the mat, plus raw scoreboard reads."""
    import easyocr
    import torch
    from ultralytics import YOLO

    gpu = torch.cuda.is_available()
    model = YOLO(a.model)
    reader = easyocr.Reader(["en"], gpu=gpu, verbose=False)
    hm = mat_h(cfg)
    room = octagon(MAT_MARGIN_M).reshape(-1, 1, 2)
    x0, y0, x1, y1 = cfg["crop"]
    imgsz = int(min(a.imgsz, np.ceil(max(x1 - x0, y1 - y0) / 32) * 32))
    ref_small = small_gray(ref)
    n = f1 - f0
    raw = {"t": np.zeros(n), "view": np.zeros(n, bool),
           "d_conf": np.zeros((n, MAXDET), np.float32), "d_box": np.full((n, MAXDET, 4), np.nan, np.float32),
           "d_kp": np.full((n, MAXDET, 17, 3), np.nan, np.float32), "d_col": np.zeros((n, MAXDET, 2, HBINS), np.float16),
           "ocr_score": np.full((n, 2), np.nan), "ocr_clock": np.full(n, np.nan)}
    every = max(1, round(fps * OCR_EVERY_S))
    mirror = getattr(a, "mirror", False)
    batch, done = 4, 0
    j = 0
    while j < n:
        frames = []
        for _ in range(min(batch, n - j)):
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(frame)
        if not frames:
            break
        views = []
        for q, frame in enumerate(frames):
            jj = j + q
            raw["t"][jj] = (f0 + jj) / fps
            if jj % every == 0:
                for k, team in enumerate(("blue", "red")):
                    d = digits(read(reader, frame, cfg["roi_" + team], "0123456789")) if cfg["roi_" + team] else ""
                    raw["ocr_score"][jj, k] = int(d) if 0 < len(d) <= 2 else np.nan
                secs = clock_seconds(read(reader, frame, cfg["roi_clock"], "0123456789:")) if cfg["roi_clock"] else None
                raw["ocr_clock"][jj] = np.nan if secs is None else secs
            raw["view"][jj] = cv2.matchTemplate(small_gray(frame), ref_small, cv2.TM_CCOEFF_NORMED)[0, 0] > VIEW_MIN
            views.append(raw["view"][jj])
        good = [q for q, v in enumerate(views) if v]
        if good:
            res = model.predict([frames[q][y0:y1, x0:x1][:, ::-1].copy() if mirror else frames[q][y0:y1, x0:x1] for q in good], imgsz=imgsz, conf=0.08, iou=0.65, max_det=30,
                                device=0 if gpu else "cpu", verbose=False, half=gpu)
            for q, r in zip(good, res):
                jj = j + q
                found = people(r, cv2.cvtColor(frames[q], cv2.COLOR_BGR2HSV), hm, (x0, y0), room, frames[q][y0:y1, x0:x1].shape[1] if mirror else 0)
                for m, (s, b, k, col) in enumerate(found):
                    raw["d_conf"][jj, m], raw["d_box"][jj, m], raw["d_kp"][jj, m], raw["d_col"][jj, m] = s, b, k, col
        j += len(frames)
        done = j
        if (j // batch) % 25 == 0:
            print(f"frame {j}/{n}", flush=True)
    return {k: v[:done] for k, v in raw.items()}
