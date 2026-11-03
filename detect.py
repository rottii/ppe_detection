"""PPE compliance detection on a video file, RTSP stream, or webcam.

The model runs ONCE per analyzed frame:
  YOLO finds people, helmets and vests -> only the person boxes go to a ByteTrack tracker
  (so the ID counter counts people only) -> helmets/vests are matched to people by position ->
  an alert fires only if an item stays missing for several seconds, with a cooldown per person.

By default only ~8 frames per second are analyzed (--process-fps), which is plenty for PPE checks
and makes it several times cheaper than analyzing every frame.

Usage:
    python detect.py --weights best.pt --source site.mp4 --show
    python detect.py --weights best.pt --source rtsp://user:pass@cam/stream --save-video
    python detect.py --weights best.pt --source 0 --require helmet
"""
import argparse
import csv
import sys
import time
from collections import defaultdict, deque
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO
from ultralytics.trackers.byte_tracker import BYTETracker
from ultralytics.utils import IterableSimpleNamespace

# ---- Edit these to match the class names of YOUR trained model (lowercase) ----
PERSON_NAMES = {"person", "worker"}
PPE_ALIASES = {
    "helmet": {"helmet", "hardhat", "hard-hat", "hard_hat"},
    "vest": {"safety-vest", "safety_vest", "vest", "hi-vis-vest"},
}
# Where on the person box (fraction of box height; 0 = top, 1 = bottom) each item should sit.
PPE_REGION = {"helmet": (-0.20, 0.30), "vest": (0.15, 0.75)}
# -------------------------------------------------------------------------------

GREEN, RED, ORANGE, BLUE = (0, 200, 0), (0, 0, 255), (0, 165, 255), (255, 120, 0)


def build_role_map(names):
    """Map model class ids to roles: 'person', 'helmet', 'vest', ..."""
    roles = {}
    for cls_id, name in names.items():
        name = name.lower()
        if name in PERSON_NAMES:
            roles[cls_id] = "person"
        for role, aliases in PPE_ALIASES.items():
            if name in aliases:
                roles[cls_id] = role
    return roles


def assign_ppe(persons, items):
    """persons: {track_id: box}; items: [(role, box)] -> {track_id: set of roles worn}."""
    worn = {tid: set() for tid in persons}
    for role, (x1, y1, x2, y2) in items:
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        top_f, bot_f = PPE_REGION[role]
        best, best_d = None, float("inf")
        for tid, (px1, py1, px2, py2) in persons.items():
            h, w = py2 - py1, px2 - px1
            ry1, ry2 = py1 + top_f * h, py1 + bot_f * h
            if px1 - 0.1 * w <= cx <= px2 + 0.1 * w and ry1 <= cy <= ry2:
                d = abs(cy - (ry1 + ry2) / 2) + abs(cx - (px1 + px2) / 2)
                if d < best_d:  # item goes to the closest matching person
                    best, best_d = tid, d
        if best is not None:
            worn[best].add(role)
    return worn


def draw_box(frame, box, color, label=None, thickness=2):
    x1, y1, x2, y2 = map(int, box)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
    if label:
        cv2.putText(frame, label, (x1, max(15, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)


def body_hist(frame, box):
    """A color 'fingerprint' of the person: a histogram of hue and saturation inside their box."""
    x1, y1, x2, y2 = map(int, box)
    x1, y1 = max(x1, 0), max(y1, 0)
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    h = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256])
    cv2.normalize(h, h, 0, 1, cv2.NORM_MINMAX)
    return h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--source", required=True, help="video file, RTSP URL, or webcam index")
    ap.add_argument("--require", nargs="+", default=["helmet", "vest"], help="PPE every person must wear")
    ap.add_argument("--conf", type=float, default=0.3, help="min confidence for helmets/vests")
    ap.add_argument("--person-conf", type=float, default=0.4, help="min confidence to treat a detection as a person")
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--process-fps", type=float, default=8.0, help="frames analyzed per second (0 = every frame)")
    ap.add_argument("--seconds", type=float, default=3.0, help="how long an item must be missing before alerting")
    ap.add_argument("--cooldown", type=float, default=60.0, help="min seconds between alerts for the same person")
    ap.add_argument("--track-seconds", type=float, default=3.0, help="how long a person is remembered after vanishing")
    ap.add_argument("--fps", type=float, default=0, help="override stream FPS (useful for RTSP)")
    ap.add_argument("--out", default="output")
    ap.add_argument("--save-video", action="store_true")
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--view-width", type=int, default=1920, help="max width of the preview window")
    ap.add_argument("--stitch-seconds", type=float, default=10.0, help="how long a vanished person can be re-linked")
    ap.add_argument("--no-appearance", action="store_true", help="don't compare clothing colors when re-linking")
    args = ap.parse_args()

    model = YOLO(args.weights)
    roles = build_role_map(model.names)
    if "person" not in roles.values():
        sys.exit(f"No person class found in model classes {list(model.names.values())}. Edit PERSON_NAMES.")
    for r in args.require:
        if r not in PPE_ALIASES or r not in roles.values():
            sys.exit(f"Required item '{r}' not found in model classes {list(model.names.values())}. Edit PPE_ALIASES.")
    person_ids = [i for i, r in roles.items() if r == "person"]
    used_classes = list(roles)  # only person/helmet/vest classes are reported by the model

    source = int(args.source) if args.source.isdigit() else args.source
    if isinstance(source, int):
        cap = cv2.VideoCapture(source, cv2.CAP_DSHOW)  # DSHOW is more reliable on Windows
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    else:
        cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        sys.exit(f"Could not open source: {args.source}")
    fps = args.fps or cap.get(cv2.CAP_PROP_FPS) or 25.0
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Analyze only every `step`-th frame; the frames in between are skipped cheaply.
    step = max(1, round(fps / args.process_fps)) if args.process_fps > 0 else 1
    proc_fps = fps / step
    window = max(1, int(proc_fps * args.seconds))   # window length in ANALYZED frames
    person_low = args.person_conf * 0.5
    print(f"Source {fps:.1f} FPS -> analyzing every {step} frame(s) ({proc_fps:.1f}/s); "
          f"decision window = {window} analyzed frames ({args.seconds}s)")

    # One tracker, fed only with person boxes, so its ID counter counts people only.
    tracker = BYTETracker(IterableSimpleNamespace(
        tracker_type="bytetrack",
        track_high_thresh=args.person_conf,
        track_low_thresh=person_low,
        new_track_thresh=args.person_conf,
        track_buffer=max(5, int(proc_fps * args.track_seconds)),  # measured in analyzed frames
        match_thresh=0.8,
        fuse_score=True,
    ))

    out_dir = Path(args.out)
    (out_dir / "events").mkdir(parents=True, exist_ok=True)
    writer = None
    if args.save_video:
        writer = cv2.VideoWriter(str(out_dir / "annotated.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                 proc_fps, (width, height))
    log_path = out_dir / "events.csv"
    is_new_log = not log_path.exists()
    log_file = open(log_path, "a", newline="")
    log = csv.writer(log_file)
    if is_new_log:
        log.writerow(["video_time_s", "track_id", "missing", "snapshot"])

    history = defaultdict(lambda: deque(maxlen=window))  # per-person: missing items per analyzed frame
    last_seen, last_alert = {}, {}
    alias = {}        # tracker's raw ID -> stable ID we show and use everywhere
    last_info = {}    # stable ID -> (last box, analyzed-frame number, color fingerprint)
    max_gap = int(proc_fps * args.stitch_seconds)
    frame_idx, n_done, infer_time = -1, 0, 0.0

    while True:
        if not cap.grab():                 # cheap: reads the next frame without decoding it fully
            break
        frame_idx += 1
        if frame_idx % step:
            continue
        ok, frame = cap.retrieve()
        if not ok:
            continue
        t = frame_idx / fps
        n_done += 1

        # ---- ONE model pass: people, helmets and vests together ----
        t0 = time.perf_counter()
        res = model.predict(frame, conf=min(args.conf, person_low), imgsz=args.imgsz,
                            classes=used_classes, verbose=False)[0]
        dets = res.boxes.cpu().numpy()
        cls = dets.cls.astype(int)
        # ---- only person boxes go to the tracker ----
        person_mask = np.isin(cls, person_ids) & (dets.conf >= person_low)
        tracks = tracker.update(dets[person_mask], frame)
        infer_time += time.perf_counter() - t0

        raw = {}
        for tr in tracks:                  # rows: x1, y1, x2, y2, track_id, score, cls, idx
            raw[int(tr[4])] = tr[:4].tolist()

        persons = {}
        claimed = set()                    # stable IDs in use on this frame
        new_ones = []
        for raw_id, box in raw.items():    # first: people the tracker already knows
            if raw_id in alias:
                persons[alias[raw_id]] = box
                claimed.add(alias[raw_id])
            else:
                new_ones.append((raw_id, box))

        for raw_id, box in new_ones:       # then: brand-new IDs, try to re-link them to someone who vanished
            hist = None if args.no_appearance else body_hist(frame, box)
            bh = box[3] - box[1]
            cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
            best, best_score = None, float("inf")
            for sid, (lbox, lframe, lhist) in last_info.items():
                gap = n_done - lframe
                if sid in claimed or gap < 1 or gap > max_gap:
                    continue
                lh = lbox[3] - lbox[1]
                lcx, lcy = (lbox[0] + lbox[2]) / 2, (lbox[1] + lbox[3]) / 2
                dist = ((cx - lcx) ** 2 + (cy - lcy) ** 2) ** 0.5 / max(lh, 1)
                if dist > 0.5 + 0.1 * gap:             # allowed distance grows the longer they were gone
                    continue
                if not 0.6 <= bh / max(lh, 1) <= 1.6:  # similar size
                    continue
                score = dist
                if hist is not None and lhist is not None:
                    corr = cv2.compareHist(hist, lhist, cv2.HISTCMP_CORREL)
                    if corr < 0.5:                     # clothing looks too different
                        continue
                    score -= corr
                if score < best_score:
                    best, best_score = sid, score
            sid = best if best is not None else raw_id
            alias[raw_id] = sid
            persons[sid] = box
            claimed.add(sid)

        for sid, box in persons.items():   # remember where/when/what each person looked like
            last_info[sid] = (box, n_done, None if args.no_appearance else body_hist(frame, box))

        items = []
        for box, c, score in zip(dets.xyxy, cls, dets.conf):
            role = roles.get(int(c))
            if role in PPE_ALIASES and score >= args.conf:
                items.append((role, box.tolist()))

        worn = assign_ppe(persons, items)
        new_events = []

        for tid, box in persons.items():
            missing = [r for r in args.require if r not in worn[tid]]
            history[tid].append(frozenset(missing))
            last_seen[tid] = n_done

            color = GREEN if not missing else ORANGE
            if len(history[tid]) == window:
                # an item counts as missing only if absent in >= 80% of the window
                persistent = [r for r in args.require
                              if sum(r in m for m in history[tid]) / window >= 0.8]
                if persistent:
                    color = RED
                    if t - last_alert.get(tid, -1e9) >= args.cooldown:
                        last_alert[tid] = t
                        new_events.append((tid, persistent))

            status = " ".join(f"{r}:{'Y' if r in worn[tid] else 'N'}" for r in args.require)
            draw_box(frame, box, color, f"ID {tid} {status}", thickness=3 if color == RED else 2)

        for role, box in items:
            draw_box(frame, box, BLUE, role, thickness=1)

        for tid, persistent in new_events:
            snap = out_dir / "events" / f"t{t:08.1f}_id{tid}.jpg"
            cv2.imwrite(str(snap), frame)
            log.writerow([f"{t:.1f}", tid, "+".join(persistent), snap.name])
            log_file.flush()
            print(f"[ALERT] t={t:.1f}s person {tid} missing: {', '.join(persistent)}")
            # TODO: send to Slack / email / dashboard here

        if writer:
            writer.write(frame)
        if args.show:
            view = frame
            if width > args.view_width:
                scale = args.view_width / width
                view = cv2.resize(frame, None, fx=scale, fy=scale)
            cv2.imshow("PPE detection (q to quit)", view)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        if n_done % 300 == 0:              # drop state of people no longer in view
            for tid in [k for k, v in last_seen.items() if n_done - v > 300]:
                history.pop(tid, None)
                last_seen.pop(tid, None)
                last_info.pop(tid, None)

    cap.release()
    if writer:
        writer.release()
    log_file.close()
    cv2.destroyAllWindows()
    if n_done:
        print(f"Analyzed {n_done} frames, {1000 * infer_time / n_done:.1f} ms per analyzed frame (model + tracking)")


if __name__ == "__main__":
    main()