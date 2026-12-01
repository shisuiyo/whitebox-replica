"""Collect local image evidence for a provisional spatial draft and review."""

from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass
from itertools import combinations
import math
from pathlib import Path
from statistics import median
from typing import Callable

import av
import cv2
import numpy as np


@dataclass(frozen=True)
class Sight:
    box: tuple[float, float, float, float]
    foot_y: float | None
    wrists: dict[str, tuple[float, float]]

    @property
    def height(self) -> float:
        return self.box[3] - self.box[1]


def _point(value) -> tuple[float, float] | None:
    if value is None or len(value) != 2:
        return None
    u, v = map(float, value)
    return (u, v) if 0 <= u <= 1 and 0 <= v <= 1 else None


def _track_sights(person: dict, shot: dict) -> dict[int, Sight]:
    sightings = {}
    for observation in person.get("observations", []):
        frame = int(observation["frame"])
        if not shot["start"] <= frame <= shot["end"]:
            continue
        if float(observation.get("confidence", 1.0)) < 0.5:
            continue
        bounds = tuple(float(value) for value in observation.get("bbox", ()))
        if len(bounds) != 4 or not all(math.isfinite(value) for value in bounds):
            continue
        box = tuple(max(0.0, min(1.0, value)) for value in bounds)
        if box[2] - box[0] < 0.015 or box[3] - box[1] < 0.035:
            continue
        pose = observation.get("pose", person.get("pose", "standing"))
        foot = _point(observation.get("base_uv"))
        reliable_foot = (foot is not None and pose == "standing" and box[3] < 0.988
                         and observation.get("base_source") == "feet"
                         and float(observation.get("foot_visibility", 0)) >= 0.60)
        wrists = {}
        for key, value in (observation.get("wrists") or {}).items():
            point = _point(value)
            if key in ("left", "right") and point is not None:
                wrists[key] = point
        sightings[frame] = Sight(box, foot[1] if reliable_foot else None, wrists)
    return sightings


def _overlap(first: Sight, second: Sight) -> float:
    a, b = first.box, second.box
    width = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    return width * height / min((a[2] - a[0]) * first.height, (b[2] - b[0]) * second.height)


def _foot_depth_vote(first: Sight, second: Sight) -> int:
    if first.foot_y is None or second.foot_y is None or min(first.box[1], second.box[1]) < 0.025:
        return 0
    delta = first.foot_y - second.foot_y
    # Same-floor and comparable stature are assumptions, so these cues only rank an option.
    if delta > 0.038 and first.height > second.height * 1.18:
        return 1
    if delta < -0.038 and second.height > first.height * 1.18:
        return -1
    return 0


def _wrist_gap(first: Sight, second: Sight, aspect: float) -> tuple[float, str, str] | None:
    max_distance = min(0.040, max(0.008, 0.085 * min(first.height, second.height)))
    pairs = [(math.hypot((a[0] - b[0]) * aspect, a[1] - b[1]), hand_a, hand_b)
             for hand_a, a in first.wrists.items() for hand_b, b in second.wrists.items()]
    best = min(pairs, default=None)
    return best if best is not None and best[0] <= max_distance else None


def _sustained(observed: list[tuple], fps: float) -> list[list[tuple]]:
    runs: list[list[tuple]] = []
    gap_limit = max(2, math.ceil(fps * 0.23))
    for record in observed:
        if not runs or record[0] - runs[-1][-1][0] > gap_limit:
            runs.append([])
        runs[-1].append(record)
    return [run for run in runs if len(run) >= 3 and run[-1][0] - run[0][0] >= max(2, fps * 0.18)]


def _new_candidate(shot: dict, people: tuple[dict, dict], kind: str, run: list[tuple],
                   evidence: dict, message: str, choices: list[dict]) -> tuple[dict, dict]:
    a, b = people
    start, end = run[0][0], run[-1][0]
    relation_id = f"auto-{kind}-{shot['id']}-{a['id']}-{b['id']}-{start}"
    relation = {"id": relation_id, "kind": kind, "a": a["id"], "b": b["id"], "start": start,
                "end": end, "status": "pending", "source": "automatic", "evidence": evidence}
    review = {"id": f"review-{relation_id}", "kind": "relation", "frame": start, "end_frame": end,
              "message": message, "relation_id": relation_id, "choices": choices}
    return relation, review


def _pair_candidates(shot: dict, a: dict, b: dict, left: dict[int, Sight], right: dict[int, Sight],
                     fps: float, aspect: float) -> list[tuple[dict, dict]]:
    overlaps, near = [], []
    for frame in sorted(left.keys() & right.keys()):
        first, second = left[frame], right[frame]
        area = _overlap(first, second)
        if area >= 0.26:
            overlaps.append((frame, area, _foot_depth_vote(first, second)))
        wrists = _wrist_gap(first, second, aspect)
        if wrists is not None:
            near.append((frame, *wrists))

    candidates = []
    for run in _sustained(overlaps, fps):
        vote = sum(item[2] for item in run)
        direction_suggested = abs(vote) >= 3 and abs(vote) >= 0.7 * len(run)
        front, back = (b, a) if direction_suggested and vote < 0 else (a, b)

        message = "哪一个人挡住了另一个？看得清就选图上的蓝框或黄框。"
        evidence = {"cue": "projected_overlap", "samples": len(run),
                    "median_overlap": round(median(item[1] for item in run), 3),
                    "direction_hint": direction_suggested}
        choices = [{"id": "confirm", "label": f"{front['name']}在前"},
                   {"id": "reverse", "label": f"{back['name']}在前"},
                   {"id": "dismiss", "label": "看不清，跳过"}]
        candidates.append(_new_candidate(shot, (front, back), "front", run, evidence, message, choices))
    for run in _sustained(near, fps):
        distances = [item[1] for item in run]
        message = "画面里这两个人的手碰到了吗？"
        evidence = {"cue": "projected_wrist_proximity", "samples": len(run),
                    "median_distance_over_image_height": round(median(distances), 4)}
        choices = [{"id": "confirm", "label": "确认有接触"}, {"id": "dismiss", "label": "看不清，跳过"}]
        relation, review = _new_candidate(shot, (a, b), "contact", run, evidence, message, choices)
        for name, index in (("hand", 2), ("target_hand", 3)):
            hands = [item[index] for item in run]
            common_hand = max(("left", "right"), key=hands.count)
            if hands.count(common_hand) >= 0.75 * len(run):
                relation[name] = common_hand
        candidates.append((relation, review))
    return candidates


def _sample_frames(shot: dict, fps: float) -> list[int]:
    first, last = shot["start"], shot["end"]
    if last - first < max(5, fps * 0.26):
        return []
    return sorted({round(first + (last - first) * fraction) for fraction in (0, 0.22, 0.45, 0.68, 0.87, 1)})


def _load_frames(project: dict, selected: set[int], report: Callable[[str], None]) -> dict[int, np.ndarray]:
    source = project.get("source")
    if not selected or not source or not Path(source).is_file():
        return {}
    result = {}
    last = max(selected)
    try:
        with av.open(str(source)) as media:
            for index, frame in enumerate(media.decode(video=0)):
                if index in selected:
                    pixels = frame.to_ndarray(format="gray")
                    if project.get("crop_top"):
                        pixels = pixels[:pixels.shape[0] // 2]
                    height, width = pixels.shape
                    small_width = min(384, width)
                    resolution = (small_width, max(1, round(height * small_width / width)))
                    result[index] = cv2.resize(pixels, resolution, interpolation=cv2.INTER_AREA)
                if index == last:
                    break
    except (OSError, ValueError, av.error.FFmpegError):
        report("部分镜头背景无法读取。继续保留初始透视和人物画面线索。")
    return result


def _background_features(image: np.ndarray, frame: int, tracks: list[dict[int, Sight]],
                         sorted_frames: list[list[int]], fps: float, detector):
    height, width = image.shape
    mask = np.full(image.shape, 255, dtype=np.uint8)
    for track, times in zip(tracks, sorted_frames):
        at = bisect_left(times, frame)
        near = times[max(0, at - 1):at + 1]
        if not near:
            continue
        closest = min(near, key=lambda value: abs(value - frame))
        if abs(closest - frame) <= max(2, fps * 0.2):
            left, top, right, bottom = track[closest].box
            x1, x2 = max(0, round((left - 0.036) * width)), min(width, round((right + 0.036) * width))
            y1, y2 = max(0, round((top - 0.040) * height)), min(height, round((bottom + 0.040) * height))
            mask[y1:y2, x1:x2] = 0
    return detector.detectAndCompute(image, mask)


def _mutual_matches(matcher, descriptors_a, descriptors_b) -> list:
    def ratio_matches(before, after):
        return [pair[0] for pair in matcher.knnMatch(before, after, k=2)
                if len(pair) == 2 and pair[0].distance < 0.74 * pair[1].distance]

    inverse = {(item.trainIdx, item.queryIdx) for item in ratio_matches(descriptors_b, descriptors_a)}
    return [item for item in ratio_matches(descriptors_a, descriptors_b) if (item.queryIdx, item.trainIdx) in inverse]


def _relative_projection(reference, target, image_shape, matcher) -> tuple[float, float, float, int] | None:
    points_a, desc_a = reference
    points_b, desc_b = target
    if desc_a is None or desc_b is None or min(len(desc_a), len(desc_b)) < 24:
        return None
    matches = _mutual_matches(matcher, desc_a, desc_b)
    if len(matches) < 24:
        return None
    a = np.float32([points_a[item.queryIdx].pt for item in matches])
    b = np.float32([points_b[item.trainIdx].pt for item in matches])
    transform, inliers = cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC, ransacReprojThreshold=1.8)
    if transform is None or inliers is None:
        return None
    mask = inliers.ravel().astype(bool)
    count = int(mask.sum())
    height, width = image_shape
    cells = {(int(x / width * 4), int(y / height * 3)) for x, y in a[mask]}
    if (count < 24 or count < 0.62 * len(matches) or len(cells) < 5
            or np.ptp(a[mask, 0]) < width * 0.37 or np.ptp(a[mask, 1]) < height * 0.28):
        return None
    scale = math.hypot(transform[0, 0], transform[1, 0])
    angle = abs(math.degrees(math.atan2(transform[1, 0], transform[0, 0])))
    center = (np.asarray([width, height], dtype=float) - 1) / 2
    dx, dy = (transform[:, :2] @ center + transform[:, 2] - center) / [width, height]
    if not 0.76 <= scale <= 1.32 or angle > 2.5 or max(abs(dx), abs(dy)) > 0.32:
        return None
    return float(dx), float(dy), scale, count


def _draft_motion(images: dict[int, np.ndarray], frames: list[int], tracks: list[dict[int, Sight]],
                  fps: float) -> tuple[list[dict], int]:
    detector = cv2.SIFT_create(nfeatures=700, contrastThreshold=0.018)
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    sorted_frames = [sorted(track) for track in tracks]
    samples = [(frame, _background_features(images[frame], frame, tracks, sorted_frames, fps, detector))
               for frame in frames if frame in images]
    samples = [(frame, features) for frame, features in samples if features[1] is not None and len(features[1]) >= 42]
    if len(samples) < 3:
        return [], 0
    first, reference = samples[0]
    motion = [{"frame": first, "dx": 0.0, "dy": 0.0, "scale": 1.0}]
    accepted = []
    for frame, features in samples[1:]:
        result = _relative_projection(reference, features, images[first].shape, matcher)
        if result is None:
            continue
        dx, dy, scale, matches = result
        accepted.append(matches)
        motion.append({"frame": frame, "dx": dx, "dy": dy, "scale": scale})
    changes = [abs(state["dx"]) >= 0.028 or abs(state["dy"]) >= 0.041 or abs(state["scale"] - 1.0) >= 0.055
               for state in motion]
    if len(motion) < 3 or sum(changes) < 2:
        return [], 0
    return motion, min(accepted)


def _notice(shot: dict, topic: str, message: str, frame: int | None = None) -> dict:
    return {"id": f"auto-notice-{shot['id']}-{topic}", "kind": "notice",
            "frame": shot["start"] if frame is None else frame, "end_frame": shot["end"], "message": message}


def infer_scene(project: dict, people: list[dict], report: Callable[[str], None]) -> tuple[list[dict], list[dict], list[dict]]:
    """Return provisional relationships and review items and record reliable background motion cues.

    Feet, bounding boxes, wrists and background features only supply image evidence.
    Metric floor calibration, object shapes, and physical contacts require additional evidence.
    """
    fps = project["fps_numerator"] / project["fps_denominator"]
    aspect = project["width"] / project["height"]
    report("正在核对镜头背景、人物前后与手部接近线索…")
    wanted = {shot["id"]: _sample_frames(shot, fps) for shot in project["shots"] if not shot.get("calibrations")}
    images = _load_frames(project, {frame for samples in wanted.values() for frame in samples}, report)
    relations, reviews = [], []
    for shot in project["shots"]:
        relevant = [(person, _track_sights(person, shot)) for person in people
                    if not person.get("shot_id") or person["shot_id"] == shot["id"]]
        relevant = [(person, track) for person, track in relevant if track]
        tracks = [track for _, track in relevant]
        shot.pop("draft_motion", None)
        if wanted.get(shot["id"]) and images:
            motion, inliers = _draft_motion(images, wanted[shot["id"]], tracks, fps)
            if motion:
                shot["draft_motion"] = motion
                reviews.append(_notice(shot, "motion", "软件估算了这个镜头的移动。若画面偏差明显，可以在高级编辑里修改。", motion[0]["frame"]))
                reviews[-1]["evidence"] = {"cue": "background_image_transform", "minimum_inliers": inliers}

        if not shot.get("calibrations"):
            observations = [sight for track in tracks for sight in track.values()]
            reliable = sum(sight.foot_y is not None for sight in observations)
            if not observations:
                message = "这里没有足够清楚的人物。能看见人就点「补一个人」，也可以跳过。"
            elif reliable * 3 < len(observations):
                message = "这里看不见完整身体，初稿按画面里看得到的部位摆放。"
            else:
                message = "已根据画面里能看到的人物位置生成初稿。"
            reviews.append(_notice(shot, "placement", message))

        for (a, left), (b, right) in combinations(relevant, 2):
            for relation, review in _pair_candidates(shot, a, b, left, right, fps, aspect):
                relations.append(relation)
                reviews.append(review)
    reviews.sort(key=lambda item: (item["frame"], item["kind"], item["id"]))
    return [], relations, reviews
