"""Propose editable person tracks from locally sampled source frames."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass, field
from fractions import Fraction
from functools import lru_cache
import hashlib
from math import atan2, degrees
import os
from pathlib import Path

import av
import cv2
import mediapipe as mp
import numpy as np

from tracking import _confidence
from workflow import resolve_model
from motion_fusion import merge_people


_PERSON_COLORS = ("#D44755", "#439A68", "#486BB5", "#B68F30", "#8856AF", "#388C8F")
_TORSO = [11, 12, 23, 24]
_FOOT_POINTS = ([27, 29, 31], [28, 30, 32])
_KEYPOINT_MIN = 0.53
_WRIST_MIN = 0.60
_HEAVY_NAME = "pose_landmarker_heavy_v1.task"
_HEAVY_SIZE = 30_664_242
_HEAVY_SHA256 = "64437af838a65d18e5ba7a0d39b465540069bc8aae8308de3e318aad31fcbc7b"
_BODY_POINTS = [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]


@dataclass
class _Observation:
    frame: int
    bbox: np.ndarray
    base: np.ndarray
    hips: np.ndarray | None
    wrists: dict
    confidence: float
    foot_visibility: float
    base_source: str
    pose: str
    yaw: float
    color: np.ndarray | None
    screen_anchor: dict | None = None
    source: str = "pose_landmarks"
    joint_landmarks: list | None = None
    joint_world_depth: list | None = None

    @property
    def identity_point(self):
        return self.hips if self.hips is not None else _center(self.bbox)

    def record(self, shot_id):
        record = {
            "frame": self.frame,
            "shot_id": shot_id,
            "bbox": self.bbox.tolist(),
            "base_uv": self.base.tolist(),
            "wrists": self.wrists,
            "confidence": self.confidence,
            "foot_visibility": self.foot_visibility,
            "base_source": self.base_source,
            "pose": self.pose,
            "joint_landmarks": self.joint_landmarks if self.joint_landmarks is not None else [None] * 33,
        }
        if self.joint_world_depth is not None:
            record["joint_world_depth"] = self.joint_world_depth
        if self.hips is not None:
            record["hips"] = self.hips.tolist()
        if self.screen_anchor is not None:
            record["screen_anchor"] = self.screen_anchor
            record["anchor_evidence"] = self.source
        return record


@dataclass
class _Track:
    number: int
    observations: list[_Observation] = field(default_factory=list)

    def id(self, shot_id):
        return f"AUTO-{shot_id}-{self.number:02d}"


def _center(box):
    return (box[:2] + box[2:]) / 2


def _iou(first, second):
    overlap = np.maximum(0, np.minimum(first[2:], second[2:]) - np.maximum(first[:2], second[:2]))
    area = np.prod(overlap)
    return float(area / (np.prod(first[2:] - first[:2]) + np.prod(second[2:] - second[:2]) - area))


def _torso_color(rgb, shoulders, hips):
    height, width = rgb.shape[:2]
    point = (0.6 * shoulders + 0.4 * hips) * [width, height]
    radius = int(np.clip(np.linalg.norm((hips - shoulders) * [width, height]) * .18, 3, 22))
    x, y = (int(part) for part in point)
    crop = rgb[max(y - radius, 0):y + radius + 1, max(x - radius, 0):x + radius + 1]
    if crop.size < 25:
        return None
    return np.median(crop.reshape(-1, 3), axis=0) / 255


def _person_yaw(world, points):
    if world is not None and len(world) == 33:
        lateral = np.mean([
            [world[left].x - world[right].x, world[left].z - world[right].z]
            for left, right in ((11, 12), (23, 24))
        ], axis=0)
        if np.isfinite(lateral).all() and np.linalg.norm(lateral) > 0.04:
            return degrees(atan2(float(lateral[1]), float(lateral[0])))
    return 0.0 if points[11, 0] >= points[12, 0] else 180.0


def _screen_anchor(part, center, pair, size, *, allow_span):
    delta = np.abs(pair[0] - pair[1])
    pixels = delta * size
    axis_index = int(np.argmax(pixels))
    anchor = {"part": part, "uv": center.tolist(), "axis": "xy"[axis_index]}
    if allow_span and pixels[axis_index] >= 9:
        anchor["span"] = float(delta[axis_index])
    return anchor


def _head_anchor(points, confidence, size):
    # Require both eyes and independent face landmarks before using a head
    # center. Eye or mouth distance alone is not a reliable full head width.
    if np.any(confidence[[0, 2, 5]] < .68) or max(confidence[9], confidence[10]) < .63:
        return None
    eyes = points[[2, 5]]
    eye_distance = np.linalg.norm((eyes[0] - eyes[1]) * size)
    if eye_distance < 9:
        return None
    mouth = points[9 if confidence[9] >= confidence[10] else 10]
    center = eyes.mean(axis=0) * .68 + points[0] * .22 + mouth * .10
    ears = points[[7, 8]]
    ear_distance = np.linalg.norm((ears[0] - ears[1]) * size)
    span_reliable = bool(
        np.all(confidence[[7, 8]] >= .73)
        and np.isfinite(ear_distance) and .28 * ear_distance <= eye_distance <= .78 * ear_distance
    )
    return _screen_anchor("head", center, ears if span_reliable else eyes, size, allow_span=span_reliable)


def _wrists(points, confidence):
    return {
        side: points[joint].tolist()
        for side, joint in (("left", 15), ("right", 16))
        if confidence[joint] >= _WRIST_MIN
    }


def _store_joint_evidence(observation, points, confidence, landmarks, world, x_scale):
    if observation is None:
        return None
    image_depth = np.array([point.z for point in landmarks], dtype=np.float64) * x_scale
    level = (confidence >= .32) & np.isfinite(image_depth)
    observation.joint_landmarks = [
        [*points[joint].tolist(), float(image_depth[joint]), float(confidence[joint])] if level[joint] else None
        for joint in range(33)
    ]
    if world is not None and len(world) == 33:
        world_depth = np.array([point.z for point in world], dtype=np.float64)
        observation.joint_world_depth = [
            float(world_depth[joint]) if level[joint] and np.isfinite(world_depth[joint]) else None
            for joint in range(33)
        ]
    return observation


def _partial_observation(index, points, confidence, visible, rgb, shoulder_anchor, head_anchor, world):
    if head_anchor is None:
        return None
    height, width = rgb.shape[:2]
    evidence = points[np.flatnonzero(visible[:13])]
    low, high = evidence.min(axis=0), evidence.max(axis=0)
    if (high[0] - low[0]) * width < 20 or (high[1] - low[1]) * height < 15:
        return None
    # A visible shoulder midpoint is useful for a wider upper-body crop.
    face_points = points[np.flatnonzero(visible[:11])]
    face_height = float(np.ptp(face_points[:, 1]))
    anchor = head_anchor if shoulder_anchor is None or face_height > .20 else shoulder_anchor
    center = np.asarray(anchor["uv"])
    base = np.array([center[0], min(.98, float(high[1] + max(.12, (high[1] - low[1]) * .5)))])
    box = np.concatenate((np.maximum(low - .04, 0), np.minimum(high + .04, 1)))
    color = _torso_color(rgb, points[[2, 5]].mean(axis=0), np.asarray(head_anchor["uv"]))
    return _Observation(
        index, box, base, None, _wrists(points, confidence), float(np.mean(confidence[[0, 2, 5]])), 0.0,
        anchor["part"], "standing", _person_yaw(world, points), color, anchor,
    )


def _observation(index, landmarks, world, rgb, x_scale, x_offset, y_scale, y_offset):
    if len(landmarks) != 33:
        return None
    points = np.array([[point.x, point.y] for point in landmarks], dtype=np.float64)
    confidence = np.array([_confidence(point) for point in landmarks])
    inside = np.isfinite(points).all(axis=1) & np.all((points >= 0) & (points <= 1), axis=1)
    confidence[~inside] = 0
    points[:, 0] = points[:, 0] * x_scale + x_offset
    points[:, 1] = points[:, 1] * y_scale + y_offset
    visible = confidence >= _KEYPOINT_MIN
    shoulder_ids = [joint for joint in (11, 12) if visible[joint]]
    hip_ids = [joint for joint in (23, 24) if visible[joint]]
    height, width = rgb.shape[:2]
    size = np.array([width, height])
    head = _head_anchor(points, confidence, size)
    shoulders_anchor = None
    if len(shoulder_ids) == 2:
        shoulder_pair = points[shoulder_ids]
        shoulders_anchor = _screen_anchor(
            "shoulders", shoulder_pair.mean(axis=0), shoulder_pair, size,
            allow_span=bool(np.all(confidence[shoulder_ids] >= .69)),
        )
    if min(len(shoulder_ids), len(hip_ids)) < 1 or visible[_TORSO].sum() < 3:
        partial = _partial_observation(index, points, confidence, visible, rgb, shoulders_anchor, head, world)
        return _store_joint_evidence(partial, points, confidence, landmarks, world, x_scale)
    shoulders, hips = np.mean(points[shoulder_ids], axis=0), np.mean(points[hip_ids], axis=0)
    torso = (hips - shoulders) * size
    if np.linalg.norm(torso) < max(9, height * .025):
        return None
    observed = points[visible]
    low, high = observed.min(axis=0), observed.max(axis=0)
    if high[1] - low[1] < .055 or high[0] - low[0] < .025:
        return None
    box = np.concatenate((np.maximum(low - .025, 0.0), np.minimum(high + .025, 1.0)))
    feet = []
    for foot in _FOOT_POINTS:
        reliable = [joint for joint in foot if visible[joint]]
        if reliable:
            feet.append(points[max(reliable, key=lambda joint: points[joint, 1])])
    foot_visibility = float(max(confidence[joint] for foot in _FOOT_POINTS for joint in foot))
    lower_body = visible[[25, 26, 27, 28]].sum()
    lying = lower_body >= 2 and abs(torso[0]) > 1.75 * abs(torso[1])
    if lying:
        base = (shoulders + hips) * 0.5
        base[1] = high[1]
        base_source = "body_support"
    elif feet and max(point[1] for point in feet) > hips[1] + .035:
        base = np.array([float(np.mean([point[0] for point in feet])), max(point[1] for point in feet)])
        base_source = "feet"
    elif torso[1] > 0:
        # A bounded estimate gives an editable initial base. It is reviewed
        # because these lower-body points were outside the crop or occluded.
        base = np.array([hips[0], min(.98, float(hips[1] + (hips[1] - shoulders[1]) * 1.65))])
        base_source = "estimated"
    else:
        return None
    screen_anchor = None if base_source == "feet" else shoulders_anchor or head
    if base_source != "feet" and screen_anchor is None:
        return None
    observation = _Observation(
        index, box, base, hips, _wrists(points, confidence), float(np.mean(confidence[_TORSO])), foot_visibility,
        base_source, "lying" if lying else "standing", _person_yaw(world, points),
        _torso_color(rgb, shoulders, hips), screen_anchor,
    )
    return _store_joint_evidence(observation, points, confidence, landmarks, world, x_scale)


def _closeup_observation(index, rgb, detector):
    height, width = rgb.shape[:2]
    gray = cv2.equalizeHist(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))
    min_face = max(24, round(height * .35))
    candidates = sorted(
        detector.detectMultiScale(gray, scaleFactor=1.06, minNeighbors=8, minSize=(min_face, min_face)),
        key=lambda box: -box[2] * box[3],
    )
    if not candidates or (len(candidates) > 1 and candidates[1][2] > candidates[0][2] * .65):
        return None
    x, y, face_width, face_height = candidates[0]
    if x <= 2 or y <= 2 or x + face_width >= width - 2 or y + face_height >= height - 2:
        return None
    box = np.array([x / width, y / height, (x + face_width) / width, (y + face_height) / height])
    center = _center(box)
    base = np.array([center[0], min(.98, float(box[3] + .12))])
    anchor = {"part": "head", "uv": center.tolist(), "span": float(face_width / width), "axis": "x"}
    # A large, fully contained frontal face needs repeated observations.
    return _Observation(
        index, box, base, None, {}, .73, 0.0, "head", "standing", 0.0,
        _torso_color(rgb, center, center), anchor, "frontal_face",
    )


def _detections(index, result, rgb, x_scale=1.0, x_offset=0.0, y_scale=1.0, y_offset=0.0):
    observations = []
    for person, landmarks in enumerate(result.pose_landmarks):
        world = result.pose_world_landmarks[person] if person < len(result.pose_world_landmarks) else None
        detection = _observation(index, landmarks, world, rgb, x_scale, x_offset, y_scale, y_offset)
        if detection is not None:
            observations.append(detection)
    return observations


def _unique_detections(observations):
    unique = []
    for detection in sorted(observations, key=lambda item: (item.base_source != "feet", -item.confidence)):
        if not any((_iou(detection.bbox, other.bbox) >= .45 and
                    np.linalg.norm(detection.identity_point - other.identity_point) < .067) or
                   (_iou(detection.bbox, other.bbox) >= .72 and
                    np.linalg.norm(detection.identity_point - other.identity_point) < .10)
                   for other in unique):
            unique.append(detection)
    return sorted(unique[:4], key=lambda observation: (_center(observation.bbox)[0], observation.bbox[1]))


def _roi_detection(index, rgb, enhanced, detector, bounds):
    height, width = rgb.shape[:2]
    x1, y1, x2, y2 = bounds
    crop = np.ascontiguousarray(enhanced[y1:y2, x1:x2])
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=crop)
    return _detections(index, detector.detect(image), rgb, (x2 - x1) / width, x1 / width,
                       (y2 - y1) / height, y1 / height)


def _tile_detections(index, rgb, enhanced, detector):
    height, width = rgb.shape[:2]
    tile_width = round(height * 1.23)
    stride = max(1, round(tile_width * .74))
    origins = sorted(set(range(0, width - tile_width, stride)) | {width - tile_width})
    if len(origins) > 6:
        origins = sorted(set(round(part) for part in np.linspace(0, width - tile_width, 6)))
    for x in origins:
        yield from _roi_detection(index, rgb, enhanced, detector, (x, 0, x + tile_width, height))


def _pose_quality(observation):
    joints = observation.joint_landmarks
    return sum(joints[index][3] for index in _BODY_POINTS if joints and joints[index] and joints[index][3] >= .54)


def _bbox_region(box, size):
    width, height = size
    center = _center(box) * size
    spread = (box[2:] - box[:2]) * size
    reach = np.maximum(spread * .76, np.max(spread) * .46)
    reach = np.maximum(reach, [58, 56])
    left, top = np.maximum(center - reach, 0).astype(int)
    right, bottom = np.minimum(center + reach, size).astype(int)
    if (right - left) * (bottom - top) >= .90 * width * height:
        return None
    return int(left), int(top), int(right), int(bottom)


def _retry_boxes(detections, tracks, index, max_gap, size):
    recent = [track for track in tracks if index - track.observations[-1].frame <= max_gap]
    predictions = []
    for track in recent:
        last = track.observations[-1]
        if _pose_quality(last) < 2.1:
            continue
        best = min(((_track_cost(track, candidate), candidate) for candidate in detections),
                   key=lambda item: item[0] if item[0] is not None else 10, default=(None, None))
        if best[0] is None or best[0] > .37:
            predictions.append(last.bbox)
    for detection in sorted(detections, key=_pose_quality):
        if detection.hips is not None and _pose_quality(detection) < 7.9:
            predictions.append(detection.bbox)
    selected, distinct = [], []
    for box in predictions:
        if any(_iou(box, other) > .46 for other in distinct):
            continue
        region = _bbox_region(box, size)
        if region is not None:
            selected.append(region)
            distinct.append(box)
        if len(selected) >= 2:
            break
    return selected


def _same_torso(first, second):
    if first.joint_landmarks is None or second.joint_landmarks is None:
        return False
    distances = [
        np.linalg.norm(np.asarray(first.joint_landmarks[index][:2]) - second.joint_landmarks[index][:2])
        for index in _TORSO
        if first.joint_landmarks[index] is not None and second.joint_landmarks[index] is not None
        and min(first.joint_landmarks[index][3], second.joint_landmarks[index][3]) >= .55
    ]
    return len(distances) >= 3 and max(distances) <= .067 and np.median(distances) <= .037


def _merge_retry_joints(primary, retry):
    if not _same_torso(primary, retry):
        return
    for index, candidate in enumerate(retry.joint_landmarks):
        existing = primary.joint_landmarks[index]
        current_confidence = existing[3] if existing is not None else 0
        if candidate is None or candidate[3] < max(.62, current_confidence + .12):
            continue
        if existing is not None and current_confidence >= .54 and (
            np.linalg.norm(np.asarray(existing[:2]) - candidate[:2]) > .055
        ):
            continue
        primary.joint_landmarks[index] = candidate
        if primary.joint_world_depth is not None:
            primary.joint_world_depth[index] = (
                retry.joint_world_depth[index] if retry.joint_world_depth is not None else None
            )
        if index in (15, 16):
            primary.wrists["left" if index == 15 else "right"] = candidate[:2]


def _combine_retries(detections, candidates):
    for candidate in candidates:
        overlapping = [
            (index, _iou(item.bbox, candidate.bbox))
            for index, item in enumerate(detections)
            if (_same_torso(item, candidate) or
                np.linalg.norm(item.identity_point - candidate.identity_point) <= .055
                and _iou(item.bbox, candidate.bbox) >= .62)
        ]
        index, overlap = max(overlapping, key=lambda item: item[1], default=(-1, 0))
        if overlap < .27:
            detections.append(candidate)
            continue
        existing = detections[index]
        if _pose_quality(candidate) >= _pose_quality(existing) + 1.25:
            _merge_retry_joints(candidate, existing)
            detections[index] = candidate
        else:
            _merge_retry_joints(existing, candidate)
    return _unique_detections(detections)


def _enhance_light(rgb, clahe):
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    light = lab[:, :, 0]
    if np.median(light[::8, ::8]) > 160:
        return rgb
    lab[:, :, 0] = clahe.apply(light)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def _track_cost(track, observation):
    history = track.observations
    last = history[-1]
    last_center = _center(last.bbox)
    predicted = last_center.copy()
    if len(history) >= 2:
        earlier = history[-2]
        velocity = (last_center - _center(earlier.bbox)) / (last.frame - earlier.frame)
        predicted += np.clip(velocity * (observation.frame - last.frame), -.10, .10)
    size = last.bbox[2:] - last.bbox[:2]
    distance = np.linalg.norm(_center(observation.bbox) - predicted)
    scale = max(.16, float(np.linalg.norm(size)))
    box_overlap = _iou(last.bbox, observation.bbox)
    if (distance > min(.30, scale * .80) and box_overlap < .08) or distance > .42:
        return None
    appearance = 0.0
    if last.color is not None and observation.color is not None:
        appearance = float(np.mean(np.abs(last.color - observation.color)))
    relative_size = (observation.bbox[2:] - observation.bbox[:2]) / np.maximum(size, .04)
    size_difference = float(np.minimum(1.0, np.mean(np.abs(np.log(relative_size)))))
    cost = .60 * distance / scale + .20 * (1 - box_overlap) + .11 * size_difference + .22 * appearance
    return cost if cost < .69 else None


def _associate(detections, tracks, index, max_gap):
    active = [track for track in tracks if index - track.observations[-1].frame <= max_gap]
    costs = [[_track_cost(track, observation) for track in active] for observation in detections]

    @lru_cache(maxsize=None)
    def best(detection, used):
        if detection == len(detections):
            return 0.0, ()
        tail_cost, tail = best(detection + 1, used)
        answer = (.70 + tail_cost, (-1, *tail))
        for candidate, cost in enumerate(costs[detection]):
            if cost is None or used & (1 << candidate):
                continue
            next_cost, tail = best(detection + 1, used | (1 << candidate))
            if cost + next_cost < answer[0]:
                answer = (cost + next_cost, (candidate, *tail))
        return answer

    ambiguous = []
    for detection, assigned in enumerate(best(0, 0)[1]):
        if assigned < 0:
            track = _Track(len(tracks) + 1)
            tracks.append(track)
        else:
            track = active[assigned]
            score = costs[detection][assigned]
            for alternative, alternative_score in enumerate(costs[detection]):
                if alternative != assigned and alternative_score is not None and abs(alternative_score - score) < .11:
                    ambiguous.append(tuple(sorted((track.number, active[alternative].number))))
        track.observations.append(detections[detection])
    return set(ambiguous)


def _review(kind, frame, end_frame, message, **details):
    labels = "-".join(str(part) for part in details.values())
    return {
        "id": f"people-{kind}-{frame}-{end_frame}-{labels}",
        "kind": kind,
        "frame": frame,
        "end_frame": end_frame,
        "message": message,
        **details,
    }


def _intervals(frames, step, first, last):
    ranges = []
    padding = step // 2
    for frame in frames:
        start, end = max(first, frame - padding), min(last, frame + padding)
        if ranges and frame - previous <= step * 2:
            ranges[-1][1] = end
        else:
            ranges.append([start, end])
        previous = frame
    return ranges


def _build_entities(shot, tracks, sample_count, sample_step, ambiguity):
    shot_id, first, last = shot["id"], shot["start"], shot["end"]
    entities, reviews = [], []
    for track in tracks:
        observations = track.observations
        frames = [observation.frame for observation in observations]
        face_only = all(observation.base_source == "head" for observation in observations)
        if face_only and (
            len(frames) < min(3, sample_count)
            or len(frames) > 2 and not any(
                end - start <= 3 * sample_step for start, end in zip(frames, frames[2:])
            )
        ):
            continue
        if len(observations) == 1:
            evidence = observations[0]
            if evidence.confidence < .76 or (sample_count >= 4 and evidence.base_source != "feet"):
                continue
        entity_id = track.id(shot_id)
        lying = sum(observation.pose == "lying" for observation in observations) > len(observations) / 2
        keys = [
            {
                "frame": observation.frame, "uv": observation.base.tolist(), "z": 0.0, "yaw": observation.yaw,
                **({"screen_anchor": observation.screen_anchor} if observation.screen_anchor is not None else {}),
            }
            for observation in observations
        ]
        entity = {
            "id": entity_id,
            "name": f"{shot_id} · 人物 {track.number}",
            "kind": "person",
            "color": _PERSON_COLORS[(track.number - 1) % len(_PERSON_COLORS)],
            "size": [.58, 1.65, .46] if lying else [.62, .42, 1.70],
            "pose": "lying" if lying else "standing",
            "keys": keys,
            "visible_ranges": _intervals(frames, sample_step, first, last),
            "shot_id": shot_id,
            "observations": [item.record(shot_id) for item in observations],
        }
        entities.append(entity)
        estimated = [item.frame for item in observations if item.screen_anchor is not None]
        if estimated:
            for start, end in _intervals(estimated, sample_step, first, last):
                reviews.append(_review(
                    "notice", start, end, f"{entity['name']} 按画面里的肩部或头部定位。"
                    "请核对位置和大小。",
                    a=entity_id, reason="screen_anchor",
                ))
        if len(observations) == 1:
            reviews.append(_review(
                "notice", frames[0], frames[0], f"{entity['name']} 只在一张采样帧中清楚出现，请核对身份与时段。",
                a=entity_id, reason="single",
            ))
        if len(entity["visible_ranges"]) > 1:
            for before, after in zip(entity["visible_ranges"], entity["visible_ranges"][1:]):
                reviews.append(_review(
                    "notice", before[1] + 1, after[0] - 1, f"{entity['name']} 在这段缺少可关联的人体证据。",
                    a=entity_id, reason="gap",
                ))
    kept = {entity["id"] for entity in entities}
    for (left, right), frames in ambiguity.items():
        a = f"AUTO-{shot_id}-{left:02d}"
        b = f"AUTO-{shot_id}-{right:02d}"
        if a in kept and b in kept:
            for start, end in _intervals(frames, sample_step, first, last):
                reviews.append(_review("notice", start, end, "两个人物交错或遮挡，轨迹可能交换。请查看这段，必要时在高级编辑校正身份。", a=a, b=b))
    if not entities:
        reviews.append(_review(
            "notice", first, last, "这个镜头里没有找到清楚的人物。能看清脸、手或轮廓时，"
            "可点「补一个人」在画面上补标；看不清就跳过。",
            code="person_missing",
        ))
    return entities, reviews


def _cut_questions(before, after, step):
    if not before or not after:
        return []
    candidates = []
    for first, track in before:
        for second, following in after:
            left, right = track.observations[-1], following.observations[0]
            if right.frame - left.frame > step * 2 or left.color is None or right.color is None:
                continue
            overlap = _iou(left.bbox, right.bbox)
            color_distance = float(np.mean(np.abs(left.color - right.color)))
            if overlap > .67 and color_distance < .075 and left.pose == right.pose:
                candidates.append((first, second, left.frame, right.frame))
    return [
        _review("identity", frame, frame,
                "这两个画面里标出的是同一个人吗？", a=a, b=b, other_frame=other)
        for a, b, frame, other in candidates
        if sum(left == a or right == b for left, right, _, _ in candidates) == 1
    ]


def _compact_rgb(frame, crop_top):
    rgb = frame.to_ndarray(format="rgb24")
    if crop_top:
        rgb = rgb[:len(rgb) // 2]
    scale = min(1.0, 1080 / max(rgb.shape[:2]))
    if scale < 1:
        rgb = cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(rgb)


def _model_buffer(report):
    cache = Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "WhiteboxVideo"
    heavy = cache / _HEAVY_NAME
    if heavy.is_file():
        buffer = heavy.read_bytes() if heavy.stat().st_size == _HEAVY_SIZE else b""
        if hashlib.sha256(buffer).hexdigest() == _HEAVY_SHA256:
            report("使用高精度 MediaPipe Heavy 模型，逐帧识别并补测较难看清的部位。")
            return buffer
        report("缓存中的高精度姿态模型未通过完整性校验，使用标准模型继续。")
    else:
        report("未找到已校验的 Heavy 模型，使用标准模型逐帧识别并补测局部。")
    return resolve_model(report).read_bytes()


def _retry_detector(base, lifetime):
    options = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=base,
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        num_poses=3,
        min_pose_detection_confidence=.45,
        min_pose_presence_confidence=.47,
    )
    return lifetime.enter_context(mp.tasks.vision.PoseLandmarker.create_from_options(options))


def _detect_people(project, report, model_buffer):
    rate = Fraction(project["fps_numerator"], project["fps_denominator"])
    sample_step = max(1, round(rate / 30))
    retry_stride = max(1, round(rate / (12 * sample_step)))
    tile_stride = max(1, round(rate / (6 * sample_step)))
    max_gap = max(sample_step * 2, round(rate * Fraction(3, 5)))
    source = Path(project["source"])
    crop_top = project.get("crop_top", False)
    base_options = mp.tasks.BaseOptions(model_asset_buffer=model_buffer)
    options = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=base_options,
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_poses=4,
        min_pose_detection_confidence=.48,
        min_pose_presence_confidence=.50,
        min_tracking_confidence=.50,
    )
    people, reviews = [], []
    previous_tracks = []
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 6))
    face_model = Path(cv2.data.haarcascades) / "haarcascade_frontalface_alt2.xml"
    face_detector = cv2.CascadeClassifier(str(face_model)) if face_model.is_file() else None
    if face_detector is not None and face_detector.empty():
        face_detector = None
    try:
        with source.open("rb") as source_file, av.open(source_file) as container, ExitStack() as extra:
            if not container.streams.video:
                raise ValueError("视频中没有可分析的画面。")
            video = container.streams.video[0]
            decoded = iter(enumerate(container.decode(video)))
            retry_detector = None
            for shot in project["shots"]:
                start, end = shot["start"], shot["end"]
                report(f"正在识别人物 · {shot['id']} · 第 {start + 1}–{end + 1} 帧")
                samples = set(range(start, end + 1, sample_step)) | {end}
                sample_count = 0
                tracks, ambiguity = [], {}
                with mp.tasks.vision.PoseLandmarker.create_from_options(options) as detector:
                    for index, frame in decoded:
                        if index < start:
                            continue
                        if index > end:
                            raise ValueError("镜头范围与视频帧顺序不一致。")
                        if index in samples:
                            height = frame.height // 2 if crop_top else frame.height
                            if (frame.is_corrupt or frame.width != project["width"] or
                                height != project["height"] or getattr(frame, "rotation", 0)):
                                raise ValueError(f"第 {index + 1} 帧与工程画幅不符，请重新导入素材。")
                            expected_pts = project.get("frame_pts")
                            if expected_pts is not None and expected_pts[index] != frame.pts:
                                raise ValueError(f"第 {index + 1} 帧时间戳与工程不符，请重新导入素材。")
                            rgb = _compact_rgb(frame, crop_top)
                            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                            result = detector.detect_for_video(image, round((index - start) * 1000 / rate))
                            detections = _unique_detections(_detections(index, result, rgb))
                            roi = []
                            if sample_count % retry_stride == 0 or index == end:
                                roi = _retry_boxes(detections, tracks, index, max(2, round(rate * .35)),
                                                   np.array([rgb.shape[1], rgb.shape[0]]))
                            trial = (sample_count % tile_stride == 0 or index == end) and len(detections) < 2
                            if roi or trial:
                                if retry_detector is None:
                                    retry_detector = _retry_detector(base_options, extra)
                                enhanced = _enhance_light(rgb, clahe)
                                recovered = [
                                    observation for bounds in roi for observation in
                                    _roi_detection(index, rgb, enhanced, retry_detector, bounds)
                                ]
                                detections = _combine_retries(detections, recovered)
                                if trial and not roi:
                                    if rgb.shape[1] / rgb.shape[0] >= 1.75:
                                        candidate = _tile_detections(index, rgb, enhanced, retry_detector)
                                    else:
                                        candidate = _roi_detection(
                                            index, rgb, enhanced, retry_detector,
                                            (0, 0, rgb.shape[1], rgb.shape[0]),
                                        )
                                    detections = _combine_retries(detections, candidate)
                            if not detections and face_detector is not None:
                                closeup = _closeup_observation(index, rgb, face_detector)
                                if closeup is not None:
                                    detections = [closeup]
                            for pair in _associate(detections, tracks, index, max_gap):
                                ambiguity.setdefault(pair, []).append(index)
                            sample_count += 1
                            if index > start and (index - start) % max(1, round(rate * 2)) == 0:
                                report(f"逐帧识别 · {shot['id']} · 已检查第 {index + 1} 帧")
                        if index == end:
                            break
                if sample_count != len(samples):
                    raise ValueError(f"{shot['id']} 的可读帧数少于工程记录，请重新导入素材。")
                entities, shot_reviews = _build_entities(shot, tracks, sample_count, sample_step, ambiguity)
                kept = {entity["id"] for entity in entities}
                current = [(track.id(shot["id"]), track) for track in tracks if track.id(shot["id"]) in kept]
                reviews.extend(_cut_questions(previous_tracks, current, sample_step))
                previous_tracks = current
                people.extend(entities)
                reviews.extend(shot_reviews)
            if next(decoded, None) is not None:
                raise ValueError("素材帧数多于工程记录，请重新导入素材。")
    except av.error.FFmpegError as error:
        raise ValueError(f"人物分析无法解码素材：{error}") from error
    evidence_frames = set()
    evidence_count = 0
    for person in people:
        for observation in person["observations"]:
            count = sum(point is not None and point[3] >= _KEYPOINT_MIN
                        for point in observation["joint_landmarks"])
            if count:
                evidence_frames.add(observation["frame"])
                evidence_count += count
    report(f"人物识别完成 · {len(people)} 条镜头内轨迹 · "
           f"{len(evidence_frames)} 帧有可靠关节 · 共 {evidence_count} 个关节观测")
    return people, sorted(reviews, key=lambda review: (review["frame"], review["id"]))


def detect_people(project: dict, report: Callable[[str], None]) -> tuple[list[dict], list[dict]]:
    """Detect actors on the source image and supplement verified pose evidence."""
    primary = _model_buffer(report)
    people, reviews = _detect_people(project, report, primary)
    if len(primary) != _HEAVY_SIZE or not people:
        return people, reviews
    report("主识别完成。正在用标准模型复核可见关节，合并同一人物的可靠结果。")
    try:
        secondary = resolve_model(report).read_bytes()
    except (OSError, RuntimeError):
        report("标准模型暂不可用，已保留高精度模型的识别结果。")
        return people, reviews
    extra, _ = _detect_people(project, report, secondary)
    people = merge_people(people, extra)
    supplemented = sum(
        bool(item.get("motion_source")) for person in people for item in person.get("observations", [])
    )
    report(f"双模型复核完成 · {supplemented} 条动作观测得到补充")
    return people, reviews
