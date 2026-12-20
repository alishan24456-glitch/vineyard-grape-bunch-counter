# Vineyard Grape Bunch Counter

Visible dark grape bunches counted per vine-row zone from
one camera view, with bunch coverage, mean bunch size and
a coverage-based yield-proxy index, plus a board, a
timestamped event log and an end-of-run summary. Pure
OpenCV/NumPy pixels, no model file.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![OpenCV](https://img.shields.io/badge/OpenCV-4.8%2B-green)

## What it does

- **Dark blue-purple bunch mask** in HSV: hue 68–135,
  saturation ≥ 25, value ≤ 115, then morphological close
  (11×11, joins the berries of one bunch) and open (5×5,
  drops speckle). The band was probed on the demo footage:
  ripe bunches read hue ~85–110 and dark (V < 115), while
  the leaves read hue ~35–50 and mostly bright, so the two
  separate cleanly.
- **Connected components** on the mask, filtered by area
  (≥ `--min-area`, default 2000 px in the 1280×720 working
  frame), minimum box size and shape (not a wide flat
  smear), become bunch candidates with bounding boxes.
  IDs are kept stable-ish between analysis rounds by
  nearest-centroid matching.
- **Three vertical row zones** (A left / B centre / C
  right, by candidate centroid) with per-zone counts, the
  total bunch count (raw per round plus a smoothed median
  over the last ~3 s), **bunch coverage %** (share of the
  frame inside the bunch mask), **mean bunch size** (px)
  and a **yield-proxy index**: coverage scaled so 30%
  coverage = 100. It is a relative index for comparing
  views of the same row over time — it is **not**
  kilograms, **not** tonnes per hectare, and **not** a
  harvest weight.
- Board with per-zone counts, a coverage bar and a count
  sparkline; a timestamped event log (confirmed new
  candidates, lost candidates, smoothed-count changes,
  video loops) and an end-of-run summary are written next
  to the output video.

Typical use: walking or driving a row with a camera and
comparing zones or dates — "zone C is carrying visibly
less fruit than zone A this week" — as a prompt for where
to sample and weigh bunches by hand, not as a replacement
for that sampling.

## Demo (honest note)

The demo video is this code running in **real mode** on
fresh free-licence stock footage (Mixkit 6968, "Grape
clusters hanging in the vineyard" — dark purple bunches
among green leaves, 23.1 s looped to 30 s, downloaded for
this build and never used by any earlier project).
Result: 900 frames, 300 analysis rounds, 1 video loop;
**bunch count mean 10.96, median 12, peak 12, final
smoothed 12**, with per-zone medians **A 4 / B 4 / C 4**
(final also A 4 / B 4 / C 4); **bunch coverage mean
23.0%, median 23.2%, peak 24.1%**; mean bunch size median
17,799 px; **yield-proxy index 75/100**; 14 confirmed
bunch candidates (unique IDs) over the run.

What the demo honestly shows, including the limits: as
the camera drifts and focus shifts mid-clip, neighbouring
bunches merge into single components and the smoothed
count dips from 12 to 9 (around 12–16 s) while coverage
stays ~23–24% — exactly the merge behaviour described
below, visible in the largest box, which is several
touching bunches counted once. After the loop restart the
count returns to 12. So the count is best read as a
**lower bound on visible bunches**, with coverage as the
steadier companion signal.

The `--simulate` mode (a rendered vine row where bunches
ripen from green and one grows in) is an internal logic
check only, never the demo: over 60 s it counted 9 ripe
bunches at the start and 12 at the end (2 ripened in, 1
grew in), coverage rising to 16.0%, through the same
HSV/component pipeline judged only from rendered pixels.

## Honest limits

- This counts **visible bunch candidates in one view**.
  Bunches hidden behind leaves are missed, and bunches
  touching each other merge into one component and are
  counted once — in dense fruiting zones the count is a
  lower bound, while coverage % keeps rising, which is
  why both are reported.
- Deep shadow with a blue cast can join the mask and
  inflate coverage or bridge two bunches into one. Pale,
  green or red varieties do not match this dark
  blue-purple mask at all; re-probe the HSV band for the
  variety and light before use.
- Camera distance changes bunch pixel area, so counts,
  mean size and the yield-proxy index only compare fairly
  between views taken the same way (same row, same
  distance, similar light). A real yield estimate still
  needs sampled bunch weights from the field.

## Run it

```bat
pip install -r requirements.txt
python vineyard_grape_bunch_counter.py --source pick
python vineyard_grape_bunch_counter.py
python vineyard_grape_bunch_counter.py --source 0
python vineyard_grape_bunch_counter.py --source vine.mp4 --loop --out demo.mp4
python vineyard_grape_bunch_counter.py --simulate --out sim.mp4
```

Running with no arguments (or `--source pick`) opens a
file-picker dialog. `--source` also accepts a webcam
index. `--duration` sets the run length in seconds
(default 30 real, 60 simulate), `--loop` restarts a video
source, `--min-area` sets the minimum bunch mask area in
pixels, and `--out` sets the output video (default
`output.mp4`, with `output_events.log` and
`output_summary.txt` written beside it). Press **Q** to
quit the live view.

## Author

Abdul Hanan — Computer Vision developer (Python, OpenCV,
PyTorch, YOLO).
