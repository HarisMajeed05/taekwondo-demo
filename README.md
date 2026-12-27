# Taekwondo match analytics demo

I built this as a demo for a client who wants video analytics on taekwondo footage. I give it a match clip and it gives me back a finished 1080p video I can post, a highlight reel, a one page report and a clip for every score.

## What the video shows

- Thin, flat skeletons in the team color, the kicking leg in amber, and a short thin path of the kicking foot
- Joint angles on the body: a small wedge and the degrees at both knees (and the kicking hip), and a card per athlete with knee, hip, elbow and shoulder angles live, plus the last kick's peak knee and hip angle
- A dotted ring and a "hidden" tag when an athlete is behind the other one, so nobody disappears from the analysis
- A spotlight ring under each athlete and a link line with the gap in meters, colored by range (clinch, close, kick range, far)
- A thin impact ring and a speed chip on every detected kick
- Name tags over the heads with the live floor speed
- A mat map in the corner with the last 4 seconds of movement
- A feed on the left that pops up for every kick (with its knee angle) and every score
- A dock at the bottom with the score, kick counters, top foot speed, who has the initiative and the current range
- A thin timeline with every kick and score, an intro card and a summary card at the end

Everything is drawn on the full frame, there is no side panel.

## Project layout

```
analyze.py      the one command: video in, annotated video out
calibrate.py    mark the mat once per camera angle
render.py       redo only the visuals
taekwondo/      the code
  detect.py     pose model and scoreboard reading (the GPU step)
  tracking.py   which person is blue and which is red
  blobs.py      helmet colored blobs
  motion.py     mat positions and floor speed
  analyze.py    skeletons, angles, kicks, stats
  render.py     video, report and clips
  calibrate.py  the calibration window
  common.py     shared constants and geometry
footage/        match videos            (not in git)
models/         pose weights            (not in git)
calibration/    mat and scoreboard setup (not in git)
out/            results                 (not in git)
```

## Setup on Windows with an NVIDIA GPU

I run these once in PowerShell, from the project folder.

```powershell
conda create -n tkd python=3.11 -y
conda activate tkd

pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
pip uninstall -y opencv-python-headless
pip install --force-reinstall --no-deps opencv-python

winget install Gyan.FFmpeg
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

The last line has to print `True` and my GPU name. I use the WinGet ffmpeg on purpose, the conda one crashed on my machine with a missing DLL. If `conda list ffmpeg` shows it, I run `conda remove ffmpeg`. The headless OpenCV is removed because EasyOCR pulls it in and it breaks the click windows. The first run downloads the YOLO weights and the EasyOCR models.

## From the video to the demo

1. Download the footage and cut a clean 60 to 120 second stretch with a locked off wide shot and no replays.

   ```powershell
   yt-dlp -f "bv*+ba/b" --merge-output-format mkv -o "footage/match.%(ext)s" "https://www.youtube.com/watch?v=05axqS_BlB0"
   ffmpeg -ss 00:01:00 -i footage\match.mkv -t 120 -c:v libx264 -crf 18 footage\clip.mp4
   ```

   I keep the audio so the demo has the crowd.

2. Calibration runs by itself. If `calibration/config.json` is missing, or was made automatically for another video, `analyze.py` finds the yellow band of the mat, the score boxes and the athlete names, and measures the two chest protector colours. It saves `calibration_check.png` so I can look at the fit. A hand calibration is always kept as it is.

   If the automatic fit fails (a mat without a yellow band, or a fit cost above 9) it says so and I do it by hand:

   ```powershell
   python calibrate.py footage/clip.mp4 --t 50
   ```

   - I click 6 to 8 outer corners of the yellow band, clockwise, starting at the far left corner of the far edge. 7 is what I use. Every visible bend counts, a corner that is off screen is just left out. `u` undoes and enter finishes.
   - The scoreboard boxes are found by themselves. If not, I drag them myself.
   - I click the blue chest protector, then the red one.
   - The window then shows the yellow outer outline and the green inner outline. They have to sit on the band. The fit cost is printed too, 7 or lower is good, above 9 it refuses unless I pass `--force`.

3. Run everything.

   ```powershell
   python analyze.py footage/clip.mp4 --subtitle "Wuxi 2026 World Taekwondo Grand Slam"
   ```

   The names are read off the scoreboard, `--blue-name` and `--red-name` override them. Useful options: `--start 10 --end 70` for a slice, `--model models/yolo11m-pose.pt` for a faster, rougher pose model (default `models/yolo26x-pose.pt`), `--imgsz 1280` if the GPU runs out of memory.

Everything lands in `out/`:

| file | what it is |
| --- | --- |
| `annotated.mp4` | the finished video, H.264, with the original audio |
| `highlights.mp4` | every score and the fastest kicks, joined |
| `report.png` | gap timeline with events, position heatmaps, side by side stats |
| `clips/` | one clip per highlight |
| `events.json` | stats, scores and kicks |
| `detections.npz` | everybody on the mat in every frame (pose, box, color fingerprint) plus the scoreboard reads. The only GPU output |
| `blobs.npz` | helmet colored blobs per frame, cached |
| `track.npz` | per athlete data (skeletons, angles, positions, speeds), so I can redo the render without anything else |

## How it works

1. `detect.py` runs the pose model on the mat crop and keeps every person near the mat with a color fingerprint (hue histograms of the upper body and the head). It does not decide who is who. It also reads the scoreboard with EasyOCR.
2. `tracking.py` picks the blue and the red athlete. For each one it searches the best path through the whole clip: a person whose helmet and chest protector carry the team color, who moves like one body from frame to frame, and who may disappear behind the opponent for up to 1.5 s (longer breaks restart the path at a fixed cost). The referee has no team color so he never qualifies, and one person can not be both athletes. This is why red is found when the chest protector is in shadow and why an identity can not flip for one frame.
3. `blobs.py` finds helmet colored blobs in every frame (CPU, cached in `out/blobs.npz`). Static red and blue things such as the side scoreboard are masked out. When the pose model loses an athlete behind the other one but the helmet is still visible where the filter expects the head, the blob is used as a weaker measurement.
4. `analyze.py` cleans the skeletons (left/right swaps, one frame glitches, short holes), computes the joint angles, speeds, kicks and tactics.
5. `motion.py` makes the map positions. The floor point comes from the foot that is really on the floor, plus the measured offset between the ankle keypoint and the sole (8 % of body height, which is about 0.6 m of depth at this camera angle), averaged with the bottom of the box. A raised ankle projected through the floor homography lands meters away, which is why a kick used to throw the athlete across the map. The points then go through a Kalman filter and a backward smoother in mat meters, each point with its own noise taken from the camera geometry. Outliers are rejected, hidden stretches are bridged, and the floor speed is the filter's velocity.

Speeds: floor speed is in true mat meters per second. Foot and hand speeds are pixel speeds scaled by the athlete's measured body height (`ATHLETE_H_M` in `common.py`, 1.75 m), from the unsmoothed keypoints. They are lower bounds, motion toward the camera is shortened and a 30 fps video blurs the fastest part of a kick.

What I tried and left out: running the pose model a second time on an enlarged crop of each athlete, with a mirrored copy. It fixed a few occluded frames but pulled extended kicking legs back to the floor, and kept only 3 of 18 verified kicks at 960 px. The first pass at the native scale is better for kicks.

### Where the score comes from

The points are read from the broadcast scoreboard, not worked out from the pose. EasyOCR reads the two score boxes every 0.25 s, a new value only counts after two matching reads, and drops or jumps above 8 are ignored. I checked it against the scoreboard frames, the changes land at the right time. The pose only adds a second opinion, the closest kick before the score. If the footage has no scoreboard the points show a dash.

### Joint angles

The angle at each joint is the angle between the two limb segments (180 degrees is a straight limb), measured in the camera image. A leg pointing at the camera looks more bent than it is, so compare an athlete with themselves, not with a textbook value. The list is `ANGLES` in `common.py`.

### How a kick is found

A leg counts as a kick when its ankle rises at least 0.35 torso lengths above where that ankle usually rests (30th percentile of the surrounding 3 s), the foot ends up at least 0.5 torso lengths toward the opponent and the knee opens past 90 degrees. Both legs inside 0.4 s count once.

Detection runs twice, the second time on a mirrored picture, and a kick either pass sees is kept once. The pose model loses different limbs in a mirror image. `--one-pass` skips the second run.

The earlier rule (rise 0.75, knee 135, one pass) reported only real kicks but found fewer than half of them: the pose often misses the knee straightening.

| against 34 clear kicks judged by eye | precision | recall |
| --- | --- | --- |
| earlier rule | 100% | 41% |
| now | 93% | 79% |

The thresholds were chosen on the first 60 s; on the second 60 s they give 91% and 77%. The list of real kicks came from the moments either detector version flagged, so a kick none of them saw is not in it.

## Iterating without the GPU wait

Detection is the slow part and `detections.npz` keeps it. To change tracking, angles or kick thresholds I edit them and run

```powershell
python analyze.py footage/clip.mp4 --derive-only
```

To change only the visuals I edit `render.py` and run

```powershell
python render.py footage/clip.mp4 --blue-name "ZANDI A." --red-name "BAE J.S."
```

## Knobs

| what | where |
| --- | --- |
| what counts as a kick | `KICK_RISE_ON`, `KICK_RISE`, `MIN_REACH`, `MIN_KNEE` in `taekwondo/analyze.py`, `HIGH_KICK` in `taekwondo/common.py` |
| how strict the team color match is | `REWARD`, `CAP`, `BIAS`, `WIN`, `START_COST`, `MAX_GAP` in `taekwondo/tracking.py` |
| which angles are tracked | `ANGLES` in `taekwondo/common.py` |
| clinch distance, range zones, athlete height for m/s | `CLINCH_M`, `CLOSE_M`, `FAR_M`, `ATHLETE_H_M` in `taekwondo/common.py` |
| colors | `BGR`, `MINT`, `AMBER` in `taekwondo/common.py` |
| intro and summary length | `INTRO_S`, `OUTRO_S` in `taekwondo/render.py` |

## Limits I know about

- The mat mapping is fixed, so it needs a locked off camera. When the view changes or the broadcast cuts away, those frames are skipped.
- When the athletes clinch, the pose model merges them for a moment. I mark those stretches as clinch and I do not count kicks inside a hold. When the camera is behind one athlete the other can be fully hidden, those stretches show as estimated, not detected.
- Pose models lose a kicking leg when the opponent's body overlaps it, so some kicks are missed.
- Kicks come from a rule on ankle rise, reach and knee angle, no training. Fast kicks blur, so some will be missed.
- Foot speeds are estimates. I assume a 1.75 m athlete and the camera angle shrinks the motion, so the real numbers are usually higher.
- Distances assume the 8 m octagon from the WT rules. The camera has to stay locked off, I checked this clip and it never moves.
- The automatic calibration is tested on one match. Against my hand calibration the mat positions differ by 5 cm (median, 17 cm worst), the score boxes and all four score changes are identical.
- About one kick in five is still missed, mostly in exchanges where both athletes kick at once, and a few reports are wrong (a knee in a clinch, or the other athlete's leg). Treat counts as approximate and check the clips.
- This is for analysis and coaching, not official scoring.
