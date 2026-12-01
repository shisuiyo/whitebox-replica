"""Lift observed image joint tracks into the calibrated Blender scene."""

from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass

import numpy as np


_JOINT_COUNT = 33
_MIN_CONFIDENCE = .54
_TORSO_REFERENCE = {
    "head": [0, 2, 5, 7, 8],
    "shoulders": [11, 12],
    "hips": [23, 24],
    "feet": [29, 30, 31, 32, 27, 28],
}
# Generous proportional ceilings. Depth is adjusted along the joint's image
# ray, so these checks never move the recorded joint sideways in the image.
_LIMB_CEILINGS = (
    (11, 13, .255), (13, 15, .230), (12, 14, .255), (14, 16, .230),
    (23, 25, .330), (25, 27, .315), (24, 26, .330), (26, 28, .315),
    (27, 31, .195), (28, 32, .195),
)


@dataclass
class _Measurement:
    frame: int
    shot: str | None
    part: str
    joints: np.ndarray
    world_depth: np.ndarray


def _measurement(observation, shot):
    data = observation.get("joint_landmarks")
    if not isinstance(data, list) or len(data) != _JOINT_COUNT:
        return None
    joints = np.full((_JOINT_COUNT, 4), np.nan)
    for index, item in enumerate(data):
        if item is None:
            continue
        try:
            point = np.asarray(item, dtype=np.float64)
        except (ValueError, TypeError):
            continue
        if (point.shape == (4,) and np.isfinite(point).all() and
            np.all((0 <= point[:2]) & (point[:2] <= 1)) and .32 <= point[3] <= 1):
            joints[index] = point
    world_depth = np.full(_JOINT_COUNT, np.nan)
    values = observation.get("joint_world_depth")
    if isinstance(values, list) and len(values) == _JOINT_COUNT:
        for index, value in enumerate(values):
            if isinstance(value, (int, float)) and np.isfinite(value):
                world_depth[index] = value
    anchor = observation.get("screen_anchor", {})
    part = anchor.get("part")
    if part not in ("head", "shoulders"):
        part = "feet" if observation.get("base_source") == "feet" else "hips"
    return _Measurement(observation["frame"], shot, part, joints, world_depth)


def _at_frame(index, shot, frames, measured, max_gap):
    right = bisect_left(frames, index)
    if right < len(frames) and frames[right] == index:
        current = measured[right]
        if 0 < right < len(frames) - 1:
            before, after = measured[right - 1], measured[right + 1]
            if before.shot == current.shot == after.shot and after.frame - before.frame <= max_gap:
                return _repair_weak_spikes(before, current, after)
        return current
    if right == 0 or right == len(frames):
        return None
    before, after = measured[right - 1], measured[right]
    gap = after.frame - before.frame
    if gap > max_gap or before.shot != shot or after.shot != shot:
        return None
    t = (index - before.frame) / gap
    joints = (1 - t) * before.joints + t * after.joints
    joints[:, 3] = np.minimum(before.joints[:, 3], after.joints[:, 3]) * .97
    world_depth = (1 - t) * before.world_depth + t * after.world_depth
    closest = before if t <= .5 else after
    return _Measurement(index, shot, closest.part, joints, world_depth)


def _repair_weak_spikes(before, current, after):
    # Only override a weak, visible observation when two strong nearby
    # observations agree. A genuinely hidden joint remains missing.
    t = (current.frame - before.frame) / (after.frame - before.frame)
    nearby = (1 - t) * before.joints + t * after.joints
    drift = np.linalg.norm(after.joints[:, :2] - before.joints[:, :2], axis=1)
    residual = np.linalg.norm(current.joints[:, :2] - nearby[:, :2], axis=1)
    strong = np.minimum(before.joints[:, 3], after.joints[:, 3])
    correct = (
        (current.joints[:, 3] >= _MIN_CONFIDENCE) & (current.joints[:, 3] < .68)
        & (strong >= .80) & (drift < .045) & (residual > np.maximum(.077, drift * 2.8))
    )
    if not np.any(correct):
        return current
    joints, world_depth = current.joints.copy(), current.world_depth.copy()
    joints[correct] = nearby[correct]
    joints[correct, 3] = strong[correct] * .85
    depth = (1 - t) * before.world_depth + t * after.world_depth
    world_depth[correct] = depth[correct]
    return _Measurement(current.frame, current.shot, current.part, joints, world_depth)


def _anchor_position(state, entity, part):
    from space_solver import _rotate_xy

    _, y, z = entity["size"]
    lying = entity.get("pose") == "lying"
    if part == "feet":
        offset = [0.0, 0.0, 0.0]
    elif part == "head":
        offset = [0.0, .381 * y, .50 * z] if lying else [0.0, 0.0, .881 * z]
    elif part == "shoulders":
        offset = [0.0, .22 * y, .50 * z] if lying else [0.0, 0.0, .72 * z]
    else:
        offset = [0.0, -.03 * y, .46 * z] if lying else [0.0, 0.0, .51 * z]
    return np.asarray(state["position"], dtype=np.float64) + _rotate_xy(offset, state["yaw"])


def _reference_joints(measurement, reliable):
    preferred = [index for index in _TORSO_REFERENCE[measurement.part] if reliable[index]]
    if preferred:
        return measurement.part, preferred
    # A tracked body's hands may be visible on their own. Avoid assuming
    # their depth reference is the pelvis when no torso/face anchor survived.
    for part in ("shoulders", "hips", "head", "feet"):
        indices = [index for index in _TORSO_REFERENCE[part] if reliable[index]]
        if len(indices) >= 2:
            return part, indices
    return None, []


def _constrain_limb_depths(points, rays, distances, valid, origin, confidence, body_length):
    for parent, child, proportion in _LIMB_CEILINGS:
        if not (valid[parent] and valid[child]):
            continue
        limit = body_length * proportion + .04
        if np.linalg.norm(points[parent] - points[child]) <= limit:
            continue
        parent_vector = points[parent] - origin
        ray = rays[child]
        ray_length_squared = float(np.dot(ray, ray))
        nearest_depth = float(np.dot(parent_vector, ray) / ray_length_squared)
        miss = float(np.linalg.norm(parent_vector - ray * nearest_depth))
        if miss > limit or nearest_depth < .10:
            # Keep unambiguous 2D evidence. Weak outlying joints that cannot
            # fit this visible segment are left out for manual cleanup.
            if miss > limit * 1.35 and confidence[child] < .70 <= confidence[parent]:
                valid[child] = False
            continue
        depth_radius = np.sqrt((limit**2 - miss**2) / ray_length_squared)
        distances[child] = np.clip(distances[child], max(.10, nearest_depth - depth_radius),
                                   nearest_depth + depth_radius)
        points[child] = origin + ray * distances[child]


def _lift(measurement, entity, state, camera, size):
    from space_solver import _rotation

    reliable = np.isfinite(measurement.joints).all(axis=1) & (measurement.joints[:, 3] >= _MIN_CONFIDENCE)
    if reliable.sum() < 2:
        return {}, {}
    part, reference = _reference_joints(measurement, reliable)
    if not reference:
        return {}, {}
    origin = np.asarray(camera["position"], dtype=np.float64)
    rotation = _rotation(camera["rotation"])
    focal = float(camera["focal_px"])
    if not np.isfinite(focal) or focal <= 0:
        return {}, {}
    anchor_position = _anchor_position(state, entity, part)
    anchor_depth = float(np.dot(anchor_position - origin, -rotation[:, 2]))
    if anchor_depth <= .15:
        return {}, {}
    lengths = entity["size"]
    body_length = float(lengths[1] if entity.get("pose") == "lying" else lengths[2])
    x, y, z, confidence = measurement.joints.T
    # Reprojection holds each visible joint's recorded u/v fixed. Relative
    # depth is a monocular estimate and its magnitude is bounded by anatomy.
    reference_image_z = float(np.median(z[reference]))
    image_depth = (z - reference_image_z) * (size[0] * anchor_depth / focal)
    model_depth = measurement.world_depth
    metric_reference = [joint for joint in reference if np.isfinite(model_depth[joint])]
    if metric_reference:
        metric = (model_depth - np.median(model_depth[metric_reference])) * body_length / 1.70
        relative_depth = np.where(np.isfinite(metric), metric, image_depth)
    else:
        relative_depth = image_depth
    bound = min(body_length * .54, anchor_depth * .66)
    distances = anchor_depth + np.clip(relative_depth, -bound, bound)
    local_rays = np.column_stack(((x - .5) * size[0] / focal, (.5 - y) * size[1] / focal,
                                  np.full(_JOINT_COUNT, -1.0)))
    rays = local_rays @ rotation.T
    points = origin + rays * distances[:, None]
    _constrain_limb_depths(points, rays, distances, reliable, origin, confidence, body_length)
    return ({str(index): points[index].tolist() for index in np.flatnonzero(reliable)},
            {str(index): float(confidence[index]) for index in np.flatnonzero(reliable)})


def apply_motion(project: dict, solution: dict, dirty: tuple[int, int] | None = None) -> None:
    """Add sparse world-space joints to person poses without changing confirmed hands."""
    cameras = solution["cameras"]
    if not cameras:
        return
    first, last = dirty if dirty is not None else (0, len(cameras) - 1)
    if not 0 <= first <= last < len(cameras):
        raise ValueError("动作重算区间超出项目帧范围")
    size = project["width"], project["height"]
    fps = project.get("fps_numerator", 24) / project.get("fps_denominator", 1)
    max_gap = max(2, round(fps / 6) + 1)
    shots = [None] * len(cameras)
    for shot in project.get("shots", []):
        shots[shot["start"]:shot["end"] + 1] = [shot["id"]] * (shot["end"] - shot["start"] + 1)
    for entity in project.get("entities", []):
        if entity.get("kind") != "person" or entity["id"] not in solution["entities"]:
            continue
        states = solution["entities"][entity["id"]]
        measured = {}
        for observation in entity.get("observations", []):
            frame = observation["frame"]
            if not 0 <= frame < len(cameras):
                continue
            record = _measurement(observation, shots[frame])
            if record is not None:
                measured[frame] = record
        frames = sorted(measured)
        samples = [measured[frame] for frame in frames]
        for frame in range(first, last + 1):
            state = states[frame]
            if state is None:
                continue
            record = _at_frame(frame, shots[frame], frames, samples, max_gap)
            joints, confidence = _lift(record, entity, state, cameras[frame], size) if record is not None else ({}, {})
            if joints:
                states[frame] = {**state, "joints": joints, "joint_confidence": confidence}
            elif "joints" in state:
                states[frame] = {key: value for key, value in state.items()
                                 if key not in ("joints", "joint_confidence")}
