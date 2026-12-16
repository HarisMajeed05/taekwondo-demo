"""Constants and mat geometry that calibrate.py, analyze.py and render.py all share."""
import math

import cv2
import numpy as np

TEAMS = ("blue", "red")
BGR = {"blue": (255, 140, 47), "red": (90, 77, 255)}
MINT, AMBER = (192, 242, 61), (71, 181, 255)           # accent colors, BGR
SKELETON = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12), (11, 12),
            (11, 13), (13, 15), (12, 14), (14, 16)]

# Joint angles shown in the video and the report. Each one is the angle at the middle keypoint, in degrees,
# measured in the camera image, so a leg pointing at the camera looks more bent than it is.
# name, label, (a, vertex, b) as COCO keypoint ids. 180 means a straight limb.
ANGLES = [("knee_l", "L knee", (11, 13, 15)), ("knee_r", "R knee", (12, 14, 16)),
          ("hip_l", "L hip", (5, 11, 13)), ("hip_r", "R hip", (6, 12, 14)),
          ("elbow_l", "L elbow", (5, 7, 9)), ("elbow_r", "R elbow", (6, 8, 10)),
          ("shoulder_l", "L shoulder", (11, 5, 7)), ("shoulder_r", "R shoulder", (12, 6, 8))]
ANGLE_IDX = {name: i for i, (name, _, _) in enumerate(ANGLES)}

MAT_M = 8.0         # the contest area is about 8 m across, flat to flat (WT competition rules)
ALERT_M = 0.6        # the yellow alert band is 60 cm wide
CLOSE_M, FAR_M = 1.2, 2.2   # my own range zones for the gap between the athletes
CLINCH_M = 0.9       # closer than this the pose model usually merges both athletes, I call it a clinch
ATHLETE_H_M = 1.75   # I assume this body height when I turn pixel speed into m/s, set it to the real height if known
MAX_SPEED = 9.0      # floor speed above this between two frames is a tracking jump
MAX_FOOT = 16.0      # no foot moves faster than this, anything above is a keypoint jump
HIGH_KICK = 1.15     # a kick whose ankle goes this far above the hip, in torso lengths, counts as a high kick


def octagon(width=MAT_M):
    """Octagon corners in meters, clockwise from the left end of the top edge."""
    a, b = width / (1 + math.sqrt(2)) / 2, width / 2
    return np.float32([[-a, -b], [a, -b], [b, -a], [b, a], [a, b], [-a, b], [-b, a], [-b, -a]])


def warp(h, pts):
    """Applies a homography to a list of 2D points."""
    pts = np.float32(pts).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(pts, h).reshape(-1, 2)


def mat_h(cfg):
    """Homography from image pixels to mat meters, saved by calibrate.py."""
    return np.array(cfg["mat_h"], dtype=np.float64)


def mat_in_image(h, width=MAT_M):
    """An octagon of the given width drawn back onto the image."""
    return warp(np.linalg.inv(h), octagon(width))
