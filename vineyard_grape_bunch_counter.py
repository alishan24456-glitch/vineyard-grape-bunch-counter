#!/usr/bin/env python3
"""
Vineyard grape bunch counter -- visible dark grape bunches
counted per vine-row zone from one camera view, with bunch
coverage, mean bunch size and a coverage-based yield-proxy
index, plus a board, a timestamped event log and an
end-of-run summary.

What it does (pure OpenCV/NumPy pixels, no model file):
    * Dark blue-purple bunch mask in HSV: hue 68-135,
      saturation >= 25, value <= 115, then morphological
      close (11x11, joins the berries of one bunch) and
      open (5x5, drops speckle). Thresholds were probed on
      the demo footage: ripe bunches read hue ~85-110 and
      dark (V < 115), while the leaves read hue ~35-50 and
      mostly bright, so the two separate cleanly.
    * Connected components on the mask, filtered by area
      (>= --min-area, default 2000 px in the 1280x720
      working frame), minimum box size and shape (not a
      wide flat smear), become bunch candidates with a
      bounding box. IDs are kept stable-ish between
      analysis rounds by nearest-centroid matching.
    * Per-zone counts for three vertical row zones
      (A left / B centre / C right, by candidate centroid),
      the total bunch count (raw per round plus a smoothed
      median over the last ~3 s), bunch coverage % (share
      of the frame inside the bunch mask), mean bunch size
      (px) and a yield-proxy index: coverage scaled so
      30% coverage = 100. It is a relative index for
      comparing views of the same row over time -- it is
      NOT kilograms, NOT tonnes per hectare, and NOT a
      harvest weight.
    * Board with per-zone counts, coverage bar and a count
      sparkline; timestamped event log (confirmed new
      candidates, lost candidates, smoothed-count changes,
      video loops) and an end-of-run summary are written
      next to the output video.

Honest limits -- read before trusting a count:
    * This counts VISIBLE bunch candidates in ONE view.
      Bunches hidden behind leaves are missed, and bunches
      touching each other merge into one component and are
      counted once -- in dense fruiting zones the count is
      a lower bound, while coverage % keeps rising, which
      is why both are reported.
    * Deep shadow with a blue cast can join the mask and
      inflate coverage or bridge two bunches into one.
      Pale, green or red varieties do not match this dark
      blue-purple mask at all; re-probe the HSV band for
      the variety and light before use.
    * Camera distance changes bunch pixel area, so counts,
      mean size and the yield-proxy index only compare
      fairly between views taken the same way (same row,
      same distance, similar light). A real yield estimate
      still needs sampled bunch weights from the field.

Modes (one pipeline for all of them):
    Real mode   --source <video file | webcam index | pick>
    Simulation  --simulate (a rendered vine row: dark
                bunches among leaves, some ripening from
                green and some growing in -- fed through
                the SAME HSV/component logic, judged only
                from rendered pixels; it never reads the
                simulation's ground truth. Internal logic
                check only, never a demo.)

Usage (Windows CMD):
    pip install -r requirements.txt
    python vineyard_grape_bunch_counter.py --source pick
    python vineyard_grape_bunch_counter.py
    python vineyard_grape_bunch_counter.py --source 0
    python vineyard_grape_bunch_counter.py --source vine.mp4 --loop --out demo.mp4
    python vineyard_grape_bunch_counter.py --simulate --out sim.mp4

Notes:
    - Running with no arguments (or --source pick) opens a
      file-picker dialog to choose a video. Press Q to quit.

Author: Abdul Hanan
"""

import argparse
import os
import sys
from collections import deque

import cv2
import numpy as np

WORK_W, WORK_H = 1280, 720
FPS = 30.0
VIDEO_W, VIDEO_H = 960, 540
STRIP_H = 180
CANVAS_H = VIDEO_H + STRIP_H
# dark blue-purple bunch band, probed on the demo footage
HSV_LO = (68, 25, 0)
HSV_HI = (135, 255, 115)
CLOSE_K = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
OPEN_K = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
ZONES = ("A", "B", "C")          # vertical thirds of the row
ZONE_COLOURS = {"A": (80, 220, 120), "B": (60, 200, 240),
                "C": (200, 140, 255)}
YIELD_REF_COVERAGE = 30.0        # % coverage that reads as 100


def zone_of(cx):
    return ZONES[min(2, int(cx * 3 // WORK_W))]


def detect_bunches(frame, min_area):
    """Bunch candidates from pixels only.

    Returns (candidates, coverage %) where each candidate is
    a dict with bbox (x, y, w, h), centroid (cx, cy) and
    mask area in px. Coverage is the share of the whole
    frame inside the cleaned bunch mask."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, HSV_LO, HSV_HI)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, CLOSE_K)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, OPEN_K)
    coverage = 100.0 * float((mask > 0).mean())
    num, _lab, stats, cents = cv2.connectedComponentsWithStats(
        mask, 8)
    out = []
    for i in range(1, num):
        x, y, w, h, area = (int(stats[i, k]) for k in range(5))
        if area < min_area or w < 25 or h < 35:
            continue
        if w > 2.6 * h:            # wide flat smear, not a bunch
            continue
        if area < 0.22 * w * h:    # too sparse inside its box
            continue
        out.append({"bbox": (x, y, w, h),
                    "centroid": (float(cents[i][0]),
                                 float(cents[i][1])),
                    "area": area})
    out.sort(key=lambda c: c["centroid"][0])
    return out, coverage


class Tracker:
    """Nearest-centroid ID matching between analysis rounds."""

    def __init__(self, max_dist=110.0, max_missed=30):
        self.tracks = {}           # id -> dict
        self.next_id = 1
        self.max_dist = max_dist
        self.max_missed = max_missed   # rounds (~3 s at 10/s)
        self.confirmed_total = 0

    def update(self, candidates, t, events):
        pairs = []
        for tid, tr in self.tracks.items():
            for ci, cand in enumerate(candidates):
                dx = tr["centroid"][0] - cand["centroid"][0]
                dy = tr["centroid"][1] - cand["centroid"][1]
                d = (dx * dx + dy * dy) ** 0.5
                if d <= self.max_dist:
                    pairs.append((d, tid, ci))
        pairs.sort()
        used_t, used_c, matched = set(), set(), {}
        for _d, tid, ci in pairs:
            if tid in used_t or ci in used_c:
                continue
            used_t.add(tid)
            used_c.add(ci)
            matched[ci] = tid
        seen = []
        for ci, cand in enumerate(candidates):
            if ci in matched:
                tid = matched[ci]
                tr = self.tracks[tid]
                tr.update(cand)
                tr["missed"] = 0
                tr["hits"] += 1
            else:
                tid = self.next_id
                self.next_id += 1
                tr = dict(cand, missed=0, hits=1, confirmed=False)
                self.tracks[tid] = tr
            if not tr["confirmed"] and tr["hits"] >= 3:
                tr["confirmed"] = True
                self.confirmed_total += 1
                events.append(
                    (t, f"bunch candidate #{tid} confirmed in "
                        f"zone {zone_of(cand['centroid'][0])} "
                        f"(area {cand['area']} px)"))
            seen.append(dict(cand, id=tid))
        for tid in list(self.tracks):
            if tid not in used_t and all(
                    s["id"] != tid for s in seen):
                tr = self.tracks[tid]
                tr["missed"] += 1
                if tr["missed"] > self.max_missed:
                    if tr["confirmed"]:
                        events.append(
                            (t, f"bunch candidate #{tid} lost "
                                f"(not seen for "
                                f"{self.max_missed} rounds)"))
                    del self.tracks[tid]
        return seen


class Counter:
    """Per-round statistics and the smoothed total."""

    def __init__(self):
        self.history = deque(maxlen=900)   # (t, count, coverage)
        self.counts = []
        self.coverages = []
        self.zone_counts = {z: [] for z in ZONES}
        self.mean_areas = []
        self.smoothed = 0
        self._last_smoothed = None

    def update(self, seen, coverage, t, events):
        zones = {z: 0 for z in ZONES}
        for cand in seen:
            zones[zone_of(cand["centroid"][0])] += 1
        count = len(seen)
        mean_area = (float(np.mean([c["area"] for c in seen]))
                     if seen else 0.0)
        self.counts.append(count)
        self.coverages.append(coverage)
        self.mean_areas.append(mean_area)
        for z in ZONES:
            self.zone_counts[z].append(zones[z])
        self.history.append((t, count, coverage))
        recent = self.counts[-30:]         # ~3 s of rounds
        self.smoothed = int(np.median(recent))
        if (self._last_smoothed is not None
                and self.smoothed != self._last_smoothed
                and len(self.counts) >= 30):
            events.append(
                (t, f"smoothed bunch count "
                    f"{self._last_smoothed} -> {self.smoothed} "
                    f"(coverage {coverage:.1f}%, zones "
                    f"A{zones['A']} B{zones['B']} C{zones['C']})"))
        self._last_smoothed = self.smoothed
        return zones, mean_area

    @property
    def yield_index(self):
        if not self.coverages:
            return 0.0
        cov = float(np.median(self.coverages[-30:]))
        return min(100.0, 100.0 * cov / YIELD_REF_COVERAGE)


# ---------------- simulation (internal logic check only) ---
_rng = np.random.default_rng(11)
_SIM_LEAVES = [(_rng.integers(0, WORK_W), _rng.integers(0, WORK_H),
                _rng.integers(45, 110), _rng.integers(0, 3))
               for _ in range(150)]
# (cx, top_y, kind): ripe from the start, ripening green ->
# dark, or growing in late. Positions are spaced so bunches
# do not touch each other in the render.
_SIM_BUNCHES = [
    (150, 150, "ripe"), (330, 210, "ripe"), (520, 140, "ripe"),
    (700, 220, "ripe"), (890, 150, "ripe"), (1080, 210, "ripe"),
    (240, 400, "ripe"), (610, 420, "ripe"), (990, 430, "ripe"),
    (430, 400, "ripen"), (800, 410, "ripen"),
    (1180, 420, "grow"),
]
_GRAPE_SHADES = [(95, 55, 60), (85, 50, 55), (100, 60, 70),
                 (90, 60, 55)]     # BGR, hue ~116-128, dark
_UNRIPE = np.array((60, 150, 70), float)


def _berry_offsets(seed, rows=9):
    rng = np.random.default_rng(seed)
    pts = []
    for r in range(rows):
        width = 46 * (1.0 - 0.55 * r / rows)   # teardrop taper
        n = max(2, int(width / 13))
        for j in range(n):
            x = -width + 2 * width * (j + 0.5) / n
            pts.append((x + rng.integers(-5, 6),
                        r * 21 + rng.integers(-4, 5),
                        int(rng.integers(13, 19)),
                        int(rng.integers(0, len(_GRAPE_SHADES)))))
    return pts


_SIM_BERRIES = [_berry_offsets(100 + i)
                for i in range(len(_SIM_BUNCHES))]


def render_sim(t):
    """Rendered vine row; some bunches ripen, one grows in.
    Pixels only -- judged from the same image."""
    img = np.full((WORK_H, WORK_W, 3), (70, 130, 80), np.uint8)
    greens = [(45, 150, 60), (55, 175, 85), (35, 120, 50)]
    for x, y, r, shade in _SIM_LEAVES:
        cv2.ellipse(img, (int(x), int(y)), (int(r), int(r * 0.6)),
                    float((x + y) % 180), 0, 360, greens[shade], -1)
    # posts and trellis wires
    for x in (60, 450, 840, 1220):
        cv2.rectangle(img, (x - 7, 40), (x + 7, WORK_H), (60, 80, 110), -1)
    for y in (120, 330):
        cv2.line(img, (0, y), (WORK_W, y), (90, 90, 90), 3)

    def ramp(t, t0, t1):
        return min(1.0, max(0.0, (t - t0) / (t1 - t0)))

    for i, (cx, top, kind) in enumerate(_SIM_BUNCHES):
        if kind == "ripe":
            k, scale = 1.0, 1.0
        elif kind == "ripen":
            k, scale = ramp(t, 12, 38), 1.0
        else:                                   # grow
            k, scale = 1.0, ramp(t, 25, 48)
        if scale <= 0.05:
            continue
        cv2.line(img, (cx, top - 46), (cx, top + 6), (50, 90, 60), 5)
        for ox, oy, r, shade in _SIM_BERRIES[i]:
            ripe = np.array(_GRAPE_SHADES[shade], float)
            col = tuple(int(c) for c in _UNRIPE * (1 - k) + ripe * k)
            cv2.circle(img,
                       (int(cx + ox * scale), int(top + oy * scale)),
                       max(2, int(r * scale)), col, -1)
    # a few foreground leaves partly over the fruit
    for x, y, r, shade in _SIM_LEAVES[::17]:
        cv2.ellipse(img, (int(x), int(y)), (int(r * 0.7),
                    int(r * 0.42)), float((x * 3 + y) % 180),
                    0, 360, greens[shade], -1)
    cv2.putText(img, "SIMULATION - internal logic check only",
                (30, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                (30, 30, 30), 2)
    cv2.putText(img, "9 ripe bunches, 2 ripening, 1 growing in",
                (30, 88), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                (40, 40, 40), 1)
    return img


# ---------------- drawing ---------------------------------
def draw_canvas(frame, seen, zones, coverage, mean_area,
                counter, t, title):
    canvas = np.full((CANVAS_H, WORK_W, 3), (28, 28, 28), np.uint8)
    small = cv2.resize(frame, (VIDEO_W, VIDEO_H))
    sx, sy = VIDEO_W / WORK_W, VIDEO_H / WORK_H
    for zi, z in enumerate(ZONES):            # zone dividers
        x = int(zi * VIDEO_W / 3)
        if zi:
            for dy in range(0, VIDEO_H, 26):
                cv2.line(small, (x, dy), (x, dy + 14),
                         (230, 230, 230), 1)
        cv2.rectangle(small, (x + 6, 6), (x + 118, 34), (20, 20, 20), -1)
        cv2.putText(small, f"{z}: {zones[z]} bunches", (x + 12, 27),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    ZONE_COLOURS[z], 2)
    for cand in seen:
        x, y, w, h = cand["bbox"]
        z = zone_of(cand["centroid"][0])
        col = ZONE_COLOURS[z]
        cv2.rectangle(small, (int(x * sx), int(y * sy)),
                      (int((x + w) * sx), int((y + h) * sy)), col, 2)
        label = f"#{cand['id']} {cand['area'] // 1000}k"
        lx = int(min(max(x * sx, 2), VIDEO_W - 90))
        ly = int(max(y * sy - 6, 48))
        cv2.rectangle(small, (lx, ly - 18), (lx + 84, ly + 4),
                      (20, 20, 20), -1)
        cv2.putText(small, label, (lx + 4, ly), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, col, 1)
    canvas[:VIDEO_H, :VIDEO_W] = small
    px = VIDEO_W + 14
    cv2.putText(canvas, "GRAPE BUNCH COUNT", (px, 34),
                cv2.FONT_HERSHEY_SIMPLEX, 0.66, (255, 255, 255), 2)
    cv2.putText(canvas, f"t = {t:5.1f} s", (px, 58),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 180, 180), 1)
    cv2.putText(canvas, f"bunches {counter.smoothed}",
                (px, 104), cv2.FONT_HERSHEY_SIMPLEX, 1.05,
                (255, 255, 255), 2)
    cv2.putText(canvas, f"(raw this round {len(seen)}, "
                        f"smoothed median)",
                (px, 128), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (170, 170, 170), 1)
    y = 164
    for z in ZONES:
        cv2.putText(canvas, f"zone {z}   {zones[z]} bunches",
                    (px, y), cv2.FONT_HERSHEY_SIMPLEX, 0.62,
                    ZONE_COLOURS[z], 2)
        y += 34
    cv2.putText(canvas, f"coverage {coverage:.1f}%",
                (px, y + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.62,
                (220, 220, 220), 2)
    w = int(260 * min(coverage, 40.0) / 40.0)
    cv2.rectangle(canvas, (px, y + 18), (px + 260, y + 30),
                  (70, 70, 70), -1)
    if w > 0:
        cv2.rectangle(canvas, (px, y + 18), (px + w, y + 30),
                      (190, 120, 230), -1)
    cv2.putText(canvas, f"mean bunch {mean_area:,.0f} px",
                (px, y + 62), cv2.FONT_HERSHEY_SIMPLEX, 0.58,
                (220, 220, 220), 1)
    cv2.putText(canvas, f"yield proxy {counter.yield_index:.0f}/100",
                (px, y + 94), cv2.FONT_HERSHEY_SIMPLEX, 0.66,
                (255, 255, 255), 2)
    cv2.putText(canvas, "(coverage index, not kg)",
                (px, y + 118), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (170, 170, 170), 1)
    hist = list(counter.history)
    if len(hist) > 1:
        peak = max(12, max(h[1] for h in hist))
        t0, t1 = hist[0][0], max(hist[-1][0], hist[0][0] + 1)
        pts = [(int(px + 260 * (ht - t0) / (t1 - t0)),
                int(VIDEO_H - 14 - 44 * hc / peak))
               for ht, hc, _cov in hist[::max(1, len(hist) // 120)]]
        for p1, p2 in zip(pts, pts[1:]):
            cv2.line(canvas, p1, p2, (190, 160, 240), 1)
    cv2.rectangle(canvas, (px, VIDEO_H - 62), (px + 260, VIDEO_H - 12),
                  (80, 80, 80), 1)
    cv2.putText(canvas, "count over time", (px + 6, VIDEO_H - 66),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (150, 150, 150), 1)
    by = VIDEO_H + 34
    cv2.putText(canvas, title[:95], (16, by),
                cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2)
    cv2.putText(canvas, "Visible bunch candidates in one view - "
                        "hidden bunches missed, touching bunches "
                        "merge into one.",
                (16, by + 32), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (170, 170, 170), 1)
    cv2.putText(canvas, "Dark blue-purple HSV mask + connected "
                        "components. Yield proxy is a coverage "
                        "index, not a harvest weight.",
                (16, by + 62), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (170, 170, 170), 1)
    cv2.putText(canvas, "Zones A/B/C are vertical thirds of the "
                        "row. Compare only views taken the same "
                        "way (distance, light).",
                (16, by + 92), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (170, 170, 170), 1)
    return canvas


def pick_file():
    import tkinter as tk
    from tkinter import filedialog
    root = tk.Tk(); root.withdraw()
    path = filedialog.askopenfilename(
        title="Choose a video",
        filetypes=[("Video", "*.mp4 *.avi *.mov *.mkv"),
                   ("All", "*.*")])
    root.destroy()
    return path or None


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--source", default=None,
                    help="video path, webcam index, or 'pick'")
    ap.add_argument("--simulate", action="store_true")
    ap.add_argument("--duration", type=float, default=None,
                    help="seconds (default 30 real, 60 simulate)")
    ap.add_argument("--loop", action="store_true")
    ap.add_argument("--out", default="output.mp4")
    ap.add_argument("--min-area", type=int, default=2000,
                    help="minimum bunch mask area in px "
                         "(1280x720 frame)")
    ap.add_argument("--no-display", action="store_true")
    args = ap.parse_args()
    duration = args.duration or (60.0 if args.simulate else 30.0)

    cap = None
    title = "Simulation (internal logic check only)"
    if not args.simulate:
        src = args.source
        if src is None or src == "pick":
            src = pick_file()
            if not src:
                print("No file chosen."); return 1
        cap = cv2.VideoCapture(int(src) if str(src).isdigit() else src)
        if not cap.isOpened():
            print(f"Cannot open source: {src}"); return 1
        title = ("Vineyard grape bunch counter - "
                 f"{os.path.basename(str(src))}")

    tracker = Tracker()
    counter = Counter()
    events = []
    seen, zones = [], {z: 0 for z in ZONES}
    coverage, mean_area = 0.0, 0.0
    writer = cv2.VideoWriter(args.out,
                             cv2.VideoWriter_fourcc(*"mp4v"),
                             FPS, (WORK_W, CANVAS_H))
    total_frames = int(duration * FPS)
    rounds = loops = 0
    i = -1
    for i in range(total_frames):
        t = i / FPS
        if args.simulate:
            frame = render_sim(t)
        else:
            ok, frame = cap.read()
            if not ok:
                if args.loop:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    loops += 1
                    events.append((t, f"video loop {loops} "
                                      f"(source restarted)"))
                    ok, frame = cap.read()
                if not ok:
                    break
            frame = cv2.resize(frame, (WORK_W, WORK_H))
        if i % 3 == 0:
            rounds += 1
            candidates, coverage = detect_bunches(frame,
                                                  args.min_area)
            seen = tracker.update(candidates, t, events)
            zones, mean_area = counter.update(seen, coverage,
                                              t, events)
        canvas = draw_canvas(frame, seen, zones, coverage,
                             mean_area, counter, t, title)
        writer.write(canvas)
        if not args.no_display:
            cv2.imshow("Vineyard Grape Bunch Counter", canvas)
            if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q")):
                break
    writer.release()
    if cap:
        cap.release()
    if not args.no_display:
        cv2.destroyAllWindows()

    counts = np.array(counter.counts, float)
    covs = np.array(counter.coverages, float)
    base = os.path.splitext(args.out)[0]
    with open(base + "_events.log", "w") as f:
        for t, msg in events:
            f.write(f"[{t:7.2f}s] {msg}\n")
    lines = [f"frames written: {i + 1}",
             f"analysis rounds: {rounds}",
             f"video loops: {loops}"]
    if len(counts):
        lines += [
            f"bunch count: mean {counts.mean():.2f} median "
            f"{np.median(counts):.0f} peak {int(counts.max())} "
            f"final raw {int(counts[-1])} final smoothed "
            f"{counter.smoothed}",
            "per-zone count median: " + " ".join(
                f"{z} {np.median(counter.zone_counts[z]):.0f}"
                for z in ZONES) + " | final: " + " ".join(
                f"{z} {counter.zone_counts[z][-1]}" for z in ZONES),
            f"bunch coverage: mean {covs.mean():.1f}% median "
            f"{np.median(covs):.1f}% peak {covs.max():.1f}% "
            f"final {covs[-1]:.1f}%",
            f"mean bunch size: median "
            f"{np.median(counter.mean_areas):,.0f} px final "
            f"{counter.mean_areas[-1]:,.0f} px",
            f"yield-proxy index (coverage-based, not kg): "
            f"{counter.yield_index:.0f}/100",
            f"confirmed bunch candidates (unique IDs): "
            f"{tracker.confirmed_total}",
        ]
    summary = "\n".join(lines) + "\n"
    with open(base + "_summary.txt", "w") as f:
        f.write(summary)
    print(summary)
    print(f"events: {len(events)} -> {base}_events.log")
    return 0


if __name__ == "__main__":
    sys.exit(main())
