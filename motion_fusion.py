"""Fuse matching upper-source observations without creating new actor tracks."""

from __future__ import annotations

from bisect import bisect_left
from copy import deepcopy
from math import dist
from statistics import median


_TORSO = (11, 12, 23, 24)


def _iou(first, second):
    ax, ay, bx, by = first
    cx, cy, dx, dy = second
    intersection = max(0, min(bx, dx) - max(ax, cx)) * max(0, min(by, dy) - max(ay, cy))
    union = (bx - ax) * (by - ay) + (dx - cx) * (dy - cy) - intersection
    return intersection / union if union > 0 else 0


def _pose_match(first, second):
    box_overlap = _iou(first["bbox"], second["bbox"])
    if box_overlap < .27:
        return None
    a, b = first.get("joint_landmarks", []), second.get("joint_landmarks", [])
    if len(a) != 33 or len(b) != 33:
        return None
    distances = [
        dist(a[joint][:2], b[joint][:2]) for joint in _TORSO
        if a[joint] and b[joint] and min(a[joint][3], b[joint][3]) >= .54
    ]
    if len(distances) < 3 or median(distances) > .039 or max(distances) > .085:
        return None
    return box_overlap - 3 * median(distances)


def _matches(primary, secondary):
    matches = []
    for first in primary:
        a = {item["frame"]: item for item in first.get("observations", [])}
        for second in secondary:
            if first["shot_id"] != second["shot_id"]:
                continue
            b = {item["frame"]: item for item in second.get("observations", [])}
            common = set(a) & set(b)
            support = [_pose_match(a[frame], b[frame]) for frame in common]
            scores = [score for score in support if score is not None]
            if len(scores) >= 2 and len(scores) >= len(common) * .45:
                matches.append((first["id"], second["id"], (len(scores), median(scores))))
    # Mutual best matches with no similarly strong competitor.
    for a, b, score in matches:
        competing = [other for left, right, other in matches if (left, right) != (a, b) and (left == a or right == b)]
        if not any(other >= score or other[0] >= score[0] * .82 and other[1] >= score[1] - .10
                   for other in competing):
            yield a, b


def _add_joints(primary, secondary):
    a, b = primary["joint_landmarks"], secondary["joint_landmarks"]
    a_depth = primary.get("joint_world_depth")
    b_depth = secondary.get("joint_world_depth")
    image_offsets = [a[j][2] - b[j][2] for j in _TORSO if a[j] and b[j]]
    world_offsets = [
        a_depth[j] - b_depth[j] for j in _TORSO
        if a_depth and b_depth and a_depth[j] is not None and b_depth[j] is not None
    ]
    for index, candidate in enumerate(b):
        prior = a[index]
        if not candidate or candidate[3] < .57:
            continue
        if prior and prior[3] >= .54 and (candidate[3] < prior[3] + .15 or dist(prior[:2], candidate[:2]) > .052):
            continue
        a[index] = [candidate[0], candidate[1], candidate[2] + median(image_offsets), candidate[3]]
        if a_depth:
            a_depth[index] = b_depth[index] + median(world_offsets) if world_offsets and b_depth[index] is not None else None
        if index in (15, 16) and candidate[3] >= .60:
            primary.setdefault("wrists", {})["left" if index == 15 else "right"] = candidate[:2]
        primary["motion_source"] = "heavy_full"


def merge_people(primary: list[dict], secondary: list[dict]) -> list[dict]:
    """Copy primary tracks and add only independently matched Full evidence."""
    result = deepcopy(primary)
    target = {item["id"]: item for item in result}
    spare = {item["id"]: item for item in secondary}
    for first, second in _matches(result, secondary):
        entity = target[first]
        observations = {item["frame"]: item for item in entity.get("observations", [])}
        frames = sorted(observations)
        for candidate in spare[second].get("observations", []):
            frame = candidate["frame"]
            if frame in observations:
                if _pose_match(observations[frame], candidate) is not None:
                    _add_joints(observations[frame], candidate)
                continue
            index = bisect_left(frames, frame)
            if index == 0 or index == len(frames) or frames[index] - frames[index - 1] > 5:
                continue
            if not any(start <= frame <= end for start, end in entity.get("visible_ranges", [])):
                continue
            if all(_pose_match(observations[endpoint], candidate) is not None
                   for endpoint in (frames[index - 1], frames[index])):
                observations[frame] = {**deepcopy(candidate), "motion_source": "full"}
        entity["observations"] = [observations[frame] for frame in sorted(observations)]
    return result
