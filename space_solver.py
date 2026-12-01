"""Perspective camera and shared-world constraints for the whitebox editor."""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
from math import acos, atan, cos, radians, sin, sqrt

import cv2
import numpy as np


_BLENDER_TO_CV = np.diag([1.0, -1.0, -1.0])
_FRONT_MARGIN = 0.12
_MAX_DEPTH_CORRECTION = 1.25
_RELATION_TYPES = {"front", "support", "follow", "contact"}


@dataclass(frozen=True)
class _ScreenAnchor:
    uv: np.ndarray
    offset: np.ndarray
    depth: float | None


def _vector(value, length):
    vector = np.asarray(value, dtype=np.float64)
    if vector.shape != (length,) or not np.isfinite(vector).all():
        raise ValueError(f"需要 {length} 个有限坐标")
    return vector


def _unit(vector):
    return vector / np.linalg.norm(vector)


def _quaternion(matrix):
    # Choose the largest quaternion component before dividing for stability
    # when the corresponding matrix trace is nearly zero.
    xx, yy, zz = np.diag(matrix)
    candidates = [1 + xx + yy + zz, 1 + xx - yy - zz,
                  1 - xx + yy - zz, 1 - xx - yy + zz]
    index = int(np.argmax(candidates))
    q = np.zeros(4)
    q[index] = sqrt(candidates[index]) / 2
    scale = 4 * q[index]
    if index == 0:
        q[1:] = [matrix[2, 1] - matrix[1, 2], matrix[0, 2] - matrix[2, 0],
                 matrix[1, 0] - matrix[0, 1]]
        q[1:] /= scale
    else:
        axis = index - 1
        second, third = (axis + 1) % 3, (axis + 2) % 3
        q[0] = (matrix[third, second] - matrix[second, third]) / scale
        q[second + 1] = (matrix[second, axis] + matrix[axis, second]) / scale
        q[third + 1] = (matrix[third, axis] + matrix[axis, third]) / scale
    return _unit(q)


def _rotation(quaternion):
    w, x, y, z = _unit(_vector(quaternion, 4))
    return np.array([
        [1 - 2 * (y*y + z*z), 2 * (x*y - w*z), 2 * (x*z + w*y)],
        [2 * (x*y + w*z), 1 - 2 * (x*x + z*z), 2 * (y*z - w*x)],
        [2 * (x*z - w*y), 2 * (y*z + w*x), 1 - 2 * (x*x + y*y)],
    ])


def _camera(position, orientation, focal):
    return {"position": position.tolist(), "rotation": _quaternion(orientation).tolist(),
            "focal_px": float(focal)}


def _default_camera(width, height, ground_depth, *, floorless=False):
    position = np.array([0.0, -max(ground_depth * 0.68, 2.8), max(ground_depth * 0.50, 2.1)])
    if floorless:
        position[2] = 1.55
        tilt = radians(4)
        backward = np.array([0.0, -cos(tilt), sin(tilt)])
    else:
        backward = _unit(position - [0.0, ground_depth * 0.42, 0.0])
    right = _unit(np.cross([0.0, 0.0, 1.0], backward))
    up = np.cross(backward, right)
    return _camera(position, np.column_stack((right, up, backward)), max(width, height) * 0.9)


def _image_vector(uv, camera, width, height):
    u, v = _vector(uv, 2)
    focal = camera["focal_px"]
    return np.array([(u - 0.5) * width / focal, (0.5 - v) * height / focal, -1.0])


def _image_plane_point(uv, z, camera, width, height):
    origin = np.asarray(camera["position"])
    ray = _rotation(camera["rotation"]) @ _image_vector(uv, camera, width, height)
    if abs(ray[2]) < 1e-7:
        raise ValueError("画面锚点的视线与目标高度平面平行")
    distance = (z - origin[2]) / ray[2]
    if not 0.01 < distance < 1_000:
        raise ValueError("画面锚点的目标高度位于相机后方或过远")
    return origin + distance * ray


def project_point(point, camera, width, height):
    """Project a world point to normalized image coordinates (v increases down)."""
    local = _rotation(camera["rotation"]).T @ (
        _vector(point, 3) - np.asarray(camera["position"])
    )
    depth = -local[2]
    if depth <= 1e-6:
        raise ValueError("三维点位于相机后方")
    focal = camera["focal_px"]
    return [float(0.5 + local[0] * focal / (width * depth)),
            float(0.5 - local[1] * focal / (height * depth))]


def _focal_from_rectangle(world, pixels, width, height):
    # The first two world axes are orthogonal and have equal metric units.
    # Recover focal length under a centered principal point and square pixels.
    image_scale = max(width, height)
    centered = (pixels - [width / 2, height / 2]) / image_scale
    homography = cv2.getPerspectiveTransform(world[:, :2].astype("float32"),
                                             centered.astype("float32"))
    a, b = homography[:, 0], homography[:, 1]
    numerators = [-np.dot(a[:2], b[:2]), np.dot(b[:2], b[:2]) - np.dot(a[:2], a[:2])]
    denominators = [a[2] * b[2], a[2]**2 - b[2]**2]
    denominator = np.dot(denominators, denominators)
    if denominator < 1e-12:
        return None
    focal_squared = np.dot(numerators, denominators) / denominator
    if 0.45**2 <= focal_squared <= 3.5**2:
        return sqrt(focal_squared) * image_scale
    return None


def _calibrate(points, width, height, ground_width, ground_depth):
    points = np.array([_vector(point, 2) for point in points], dtype=np.float64)
    if (points.shape != (4, 2) or np.any(points < 0) or np.any(points > 1)
        or not cv2.isContourConvex(points.astype("float32"))
        or cv2.contourArea(points.astype("float32"), oriented=True) >= -0.0001):
        raise ValueError("请依次标定地面近左、近右、远右、远左，四点须构成有效四边形")
    half = ground_width / 2
    world = np.array([[-half, 0, 0], [half, 0, 0], [half, ground_depth, 0],
                      [-half, ground_depth, 0]], dtype=np.float64)
    pixels = points * [width, height]
    inferred = _focal_from_rectangle(world, pixels, width, height)
    focal_candidates = [float(max(width, height))]
    if inferred is not None:
        focal_candidates.insert(0, inferred)
    best = None
    for focal in focal_candidates:
        intrinsics = np.array([[focal, 0, width / 2], [0, focal, height / 2], [0, 0, 1]])
        success, angles, translation = cv2.solvePnP(world, pixels, intrinsics, None)
        if not success or not np.isfinite(angles).all() or not np.isfinite(translation).all():
            continue
        cv_orientation, _ = cv2.Rodrigues(angles)
        position = -cv_orientation.T @ translation.ravel()
        pose_depth = (world @ cv_orientation.T + translation.ravel())[:, 2]
        if position[2] <= 0.02 or np.any(pose_depth <= 0.02):
            continue
        projected, _ = cv2.projectPoints(world, angles, translation, intrinsics, None)
        error = np.sqrt(np.mean(np.sum((projected[:, 0, :] - pixels) ** 2, axis=1)))
        if best is None or error < best[1]:
            best = _camera(position, cv_orientation.T @ _BLENDER_TO_CV, focal), float(error)
    if best is None:
        raise ValueError("四个地面锚点无法求出位于地面上方的透视相机")
    return best


def _quaternion_between(first, second, fraction):
    first, second = np.asarray(first), np.asarray(second)
    dot = float(np.dot(first, second))
    if dot < 0:
        dot, second = -dot, -second
    if dot > 0.9995:
        return _unit(first + fraction * (second - first)).tolist()
    theta = acos(np.clip(dot, -1.0, 1.0))
    return ((sin((1 - fraction) * theta) * first + sin(fraction * theta) * second) / sin(theta)).tolist()


def _camera_between(first, second, fraction):
    return {
        "position": ((1 - fraction) * np.asarray(first["position"])
                     + fraction * np.asarray(second["position"])).tolist(),
        "rotation": _quaternion_between(first["rotation"], second["rotation"], fraction),
        "focal_px": (1 - fraction) * first["focal_px"] + fraction * second["focal_px"],
    }


def _between(keys, frames, frame, interpolate):
    if not keys:
        return None
    right = bisect_right(frames, frame)
    if right == 0:
        return keys[0]
    left = right - 1
    if right == len(keys) or frames[left] == frame:
        return keys[left]
    fraction = (frame - frames[left]) / (frames[right] - frames[left])
    return interpolate(keys[left], keys[right], fraction)


def _angle_delta(first, second):
    return (second - first + 180) % 360 - 180


def _pose_between(first, second, fraction):
    pose = {
        "position": ((1 - fraction) * np.asarray(first["position"])
                     + fraction * np.asarray(second["position"])).tolist(),
        "yaw": first["yaw"] + fraction * _angle_delta(first["yaw"], second["yaw"]),
    }
    start = first.get("wrist_offsets", {})
    end = second.get("wrist_offsets", {})
    offsets = start if fraction == 0 else {
        side: ((1 - fraction) * np.asarray(start[side]) + fraction * np.asarray(end[side])).tolist()
        for side in start.keys() & end.keys()
    }
    if offsets:
        pose["wrist_offsets"] = offsets
    a, b = first.get("screen_offset"), second.get("screen_offset")
    screen_offset = (
        ((1 - fraction) * np.asarray(a) + fraction * np.asarray(b)).tolist()
        if a is not None and b is not None else (a if fraction < 0.5 else b)
    )
    if screen_offset is not None:
        pose["screen_offset"] = screen_offset
    return pose


def _rotate_xy(vector, yaw):
    angle = radians(yaw)
    x, y, z = vector
    return np.array([x * cos(angle) - y * sin(angle), x * sin(angle) + y * cos(angle), z])


def _review(reviews, frame, message, *, end=None, entity=None, relation=None, shot=None):
    issue = {"frame": frame, "message": message}
    if end is not None and end != frame:
        issue["end_frame"] = end
    for field, value in (("entity", entity), ("relation", relation), ("shot", shot)):
        if value is not None:
            issue[field] = value
    reviews.append(issue)


def _review_intervals(reviews):
    grouped = {}
    for item in reviews:
        key = tuple(sorted((k, v) for k, v in item.items() if k not in ("frame", "end_frame")))
        grouped.setdefault(key, []).append((item["frame"], item.get("end_frame", item["frame"])))
    ordered = []
    for key, ranges in grouped.items():
        merged = []
        for start, end in sorted(ranges):
            if merged and start <= merged[-1][1] + 1:
                merged[-1][1] = max(end, merged[-1][1])
            else:
                merged.append([start, end])
        for start, end in merged:
            issue = {"frame": start, **dict(key)}
            if end > start:
                issue["end_frame"] = end
            ordered.append(issue)
    return sorted(ordered, key=lambda item: (item["frame"], item["message"]))


def _shot_camera_keys(shot, width, height, ground_width, ground_depth, reviews):
    keys = {}
    for calibration in shot.get("calibrations", []):
        frame = calibration["frame"]
        if not shot["start"] <= frame <= shot["end"]:
            continue
        try:
            camera, error = _calibrate(calibration["points"], width, height, ground_width, ground_depth)
        except (ValueError, cv2.error) as error:
            _review(reviews, frame, f"相机标定无效：{error}", shot=shot["id"])
            continue
        keys[frame] = camera
        if error > max(width, height) * 0.012:
            _review(reviews, frame, f"地面锚点平均重投影误差约 {error:.1f} 像素", shot=shot["id"])
    return sorted(keys), keys


def _draft_camera_keys(shot, fallback, width, height):
    """Map image-space motion to a provisional pan, tilt and zoom."""
    orientation = _rotation(fallback["rotation"])
    position = np.asarray(fallback["position"])
    keys = {}
    for key in shot.get("draft_motion", []):
        frame = key["frame"]
        dx, dy, scale = float(key["dx"]), float(key["dy"]), float(key["scale"])
        if not (shot["start"] <= frame <= shot["end"] and 0.67 <= scale <= 1.5
                and abs(dx) <= 0.34 and abs(dy) <= 0.34):
            continue
        focal = fallback["focal_px"] * scale
        yaw, pitch = atan(dx * width / focal), atan(dy * height / focal)
        pan = np.array([[cos(yaw), 0, sin(yaw)], [0, 1, 0], [-sin(yaw), 0, cos(yaw)]])
        tilt = np.array([[1, 0, 0], [0, cos(pitch), -sin(pitch)], [0, sin(pitch), cos(pitch)]])
        keys[frame] = _camera(position, orientation @ pan @ tilt, focal)
    return sorted(keys), keys


def _build_cameras(project, size, first, last, cameras, reviews):
    width, height = size
    ground_width, ground_depth = float(project["ground_width"]), float(project["ground_depth"])
    if not all(np.isfinite(value) and value > 0 for value in (ground_width, ground_depth)):
        raise ValueError("地面宽度和进深必须是正数")
    fallback = _default_camera(width, height, ground_depth)
    shots = sorted(project.get("shots", []), key=lambda shot: shot["start"])
    covered_until = -1
    covered = set()
    for shot in shots:
        shot_first, shot_last = shot["start"], shot["end"]
        if not 0 <= shot_first <= shot_last < len(cameras) or shot_first <= covered_until:
            raise ValueError("镜头必须在项目帧范围内且相互独立")
        covered_until = shot_last
        start, end = max(first, shot_first), min(last, shot_last)
        if start > end:
            continue
        key_frames, mapping = _shot_camera_keys(
            shot, width, height, ground_width, ground_depth, reviews,
        )
        shot_fallback = fallback
        if not key_frames:
            floorless = shot.get("reference_floor") is False
            if floorless:
                shot_fallback = _default_camera(width, height, ground_depth, floorless=True)
            key_frames, mapping = _draft_camera_keys(shot, shot_fallback, width, height)
            if floorless:
                message = ("已从背景估计机位变化。此镜头以头部或肩部定位，纵深为近似值" if key_frames
                           else "此镜头用近似平视机位保留头部或肩部构图，纵深可在俯视图复核")
            else:
                message = ("已根据背景估计摇移与画面缩放，深度和真实机位仍待复核" if key_frames
                           else "镜头使用临时透视相机，需标定地面或校正构图")
            _review(reviews, start, message, end=end, shot=shot["id"])
        keys = [mapping[frame] for frame in key_frames]
        for frame in range(start, end + 1):
            covered.add(frame)
            solved = _between(keys, key_frames, frame, _camera_between) or shot_fallback
            if cameras[frame] != solved:
                cameras[frame] = solved
    for frame in range(first, last + 1):
        if frame not in covered:
            _review(reviews, frame, "此帧没有镜头定义，使用临时透视相机")
            cameras[frame] = fallback


def _shoulder(person, person_size, hand, lying):
    side = 1 if hand == "left" else -1
    y, z = ((0.22, 0.50) if lying else (0.0, 0.72))
    return np.asarray(person["position"]) + _rotate_xy(
        [side * person_size[0] * 0.30, y * person_size[1], z * person_size[2]], person["yaw"],
    )


def _wrist_offsets(entity, pose, observation, camera, size):
    """Lift visible wrists near the figure's depth to provide an editable pose seed."""
    if observation.get("confidence", 0) < 0.62:
        return {}
    rotation = _rotation(camera["rotation"])
    origin, forward = np.asarray(camera["position"]), -rotation[:, 2]
    extents = entity["size"]
    lying = entity.get("pose") == "lying"
    reach = extents[1 if lying else 2] * 0.45
    results = {}
    for side, uv in observation.get("wrists", {}).items():
        if side not in {"left", "right"}:
            continue
        shoulder = _shoulder(pose, extents, side, lying)
        depth = float(np.dot(shoulder - origin, forward))
        if depth <= 0.1:
            continue
        hand = origin + rotation @ _image_vector(uv, camera, *size) * depth
        if np.linalg.norm(shoulder - hand) <= reach and hand[2] > pose["position"][2] - 0.10:
            results[side] = _rotate_xy(hand - pose["position"], -pose["yaw"]).tolist()
    return results


def _screen_anchor(key, entity, yaw, camera, image_size):
    data = key["screen_anchor"]
    part, axis = data["part"], data.get("axis", "x")
    if entity["kind"] != "person" or part not in {"shoulders", "head"} or axis not in {"x", "y"}:
        raise ValueError("画面锚点需要有效的头部或双肩位置及测量方向")
    uv = _vector(data["uv"], 2)
    if np.any(uv < 0) or np.any(uv > 1):
        raise ValueError("头部或双肩锚点必须位于画面中")
    extents = _vector(entity["size"], 3)
    lying = entity.get("pose") == "lying"
    if lying:
        y, z = ((0.22, 0.50) if part == "shoulders" else (0.381, 0.50))
    else:
        y, z = ((0.0, 0.72) if part == "shoulders" else (0.0, 0.881))
    offset = np.array([0.0, y * extents[1], z * extents[2]])
    try:
        span = float(data.get("span"))
    except (TypeError, ValueError):
        return _ScreenAnchor(uv, offset, None)
    index = 0 if axis == "x" else 1
    pixels = span * image_size[index]
    if not max(3.0, image_size[index] * 0.008) <= pixels <= image_size[index] * 1.25:
        return _ScreenAnchor(uv, offset, None)
    view_axis = _rotate_xy(_rotation(camera["rotation"])[:, index], -yaw)
    if part == "shoulders":
        # A near-edge-on shoulder pair is a poor depth ruler.
        if abs(view_axis[0]) < 0.25:
            return _ScreenAnchor(uv, offset, None)
        reference_span = 0.60 * extents[0] * abs(view_axis[0])
    else:
        head_size = np.array([0.50, 0.238, 1.0]) if lying else np.array([0.50, 1.0, 0.238])
        reference_span = float(np.linalg.norm(view_axis * head_size * extents))
    depth = camera["focal_px"] * reference_span / pixels
    return _ScreenAnchor(uv, offset, depth if 0.15 <= depth <= 35.0 else None)


def _screen_depths(samples, default, neighbor_limit):
    observed = sorted((frame, anchor.depth) for frame, anchor in samples.items() if anchor.depth is not None)
    if not observed:
        return dict.fromkeys(samples, default)
    frames, values = (list(items) for items in zip(*observed))
    stable = values[:]
    for index in range(1, len(values) - 1):
        before, after = values[index - 1], values[index + 1]
        if (max(frames[index] - frames[index - 1], frames[index + 1] - frames[index]) <= neighbor_limit
                and max(before, after) <= 1.25 * min(before, after)):
            typical = (before + after) / 2
            if not typical / 1.65 <= values[index] <= typical * 1.65:
                stable[index] = typical
    depths = {}
    for frame in samples:
        after = bisect_right(frames, frame)
        closest = min(range(max(0, after - 1), min(len(frames), after + 1)),
                      key=lambda index: abs(frame - frames[index]))
        depths[frame] = stable[closest]
    return depths


def _make_tracks(entities, cameras, size, shots, fps, reviews):
    shot_groups = [None] * len(cameras)
    for shot in shots:
        shot_groups[shot["start"]:shot["end"] + 1] = [shot["id"]] * (shot["end"] - shot["start"] + 1)
    tracks = {}
    for entity_id, entity in entities.items():
        records = {}
        observations = {item["frame"]: item for item in entity.get("observations", [])}
        for key in entity.get("keys", []):
            frame = key["frame"]
            if not 0 <= frame < len(cameras):
                continue
            try:
                yaw = float(key.get("yaw", 0))
                if not np.isfinite(yaw):
                    raise ValueError("朝向角必须是有限数值")
                anchor = None
                if "screen_anchor" in key:
                    point = None
                    anchor = _screen_anchor(key, entity, yaw, cameras[frame], size)
                elif "position" in key:
                    point = _vector(key["position"], 3)
                else:
                    z = float(key.get("z", 0))
                    if not np.isfinite(z):
                        raise ValueError("高度必须是有限数值")
                    point = _image_plane_point(key["uv"], z, cameras[frame], *size)
            except (TypeError, ValueError, KeyError) as error:
                _review(reviews, frame, f"{entity['name']} 的位置锚点无效：{error}", entity=entity_id)
                continue
            records[frame] = (point, yaw, anchor, key.get("source"))

        samples_by_shot = {}
        for frame, (_, _, anchor, _) in records.items():
            if anchor is not None:
                samples_by_shot.setdefault(shot_groups[frame], {})[frame] = anchor
        depths = {}
        for shot_id, samples in samples_by_shot.items():
            body_size = entity["size"][1 if entity.get("pose") == "lying" else 2]
            depths.update(_screen_depths(samples, max(1.7, min(8.0, 2.4 * body_size)), max(2, round(fps * 0.6))))
            message = ("用可见的头部或肩部对齐画面，纵深按人物参考尺寸估计"
                       if any(anchor.depth is not None for anchor in samples.values())
                       else "头部或肩部位置已对齐画面，缺少可靠尺寸，纵深使用初始估计")
            _review(reviews, min(samples), f"{entity['name']} {message}", end=max(samples), entity=entity_id, shot=shot_id)

        keys = {}
        for frame, (point, yaw, anchor, source) in records.items():
            if anchor is not None:
                camera = cameras[frame]
                world_ray = _rotation(camera["rotation"]) @ _image_vector(anchor.uv, camera, *size)
                point = np.asarray(camera["position"]) + depths[frame] * world_ray - _rotate_xy(anchor.offset, yaw)
            pose = {"position": point.tolist(), "yaw": yaw}
            if anchor is not None:
                pose["screen_offset"] = anchor.offset.tolist()
            if frame in observations and source != "operator":
                offsets = _wrist_offsets(entity, pose, observations[frame], cameras[frame], size)
                if offsets:
                    pose["wrist_offsets"] = offsets
            keys[frame] = pose
        frames = sorted(keys)
        tracks[entity_id] = ([keys[frame] for frame in frames], frames)
    return tracks


def _base_pose(tracks, entity_id, frame):
    keys, frames = tracks[entity_id]
    pose = _between(keys, frames, frame, _pose_between)
    return dict(pose) if pose is not None else None


def _visible(entity, frame):
    ranges = entity.get("visible_ranges")
    return ranges is None or any(start <= frame <= end for start, end in ranges)


def _outside_support(point, support, support_size):
    delta = _rotate_xy(np.asarray(point) - support["position"], -support["yaw"])
    return bool(np.any(np.abs(delta[:2]) > support_size[:2] / 2 + 0.05))


def _relation_order(relations):
    """Visit reference entities before dependent entities when possible."""
    unsettled = relations[:]
    ordered = []
    while unsettled:
        dependent_ids = {item["a"] for item in unsettled}
        ready = [item for item in unsettled if item["b"] not in dependent_ids]
        if not ready:
            break
        ordered.extend(ready)
        unsettled = [item for item in unsettled if item not in ready]
    return ordered, unsettled


def _follow_offset(relation, tracks, count):
    a, b = relation["a"], relation["b"]
    at = min(max(relation["start"], 0), count - 1)
    attached, parent = _base_pose(tracks, a, at), _base_pose(tracks, b, at)
    if attached is None or parent is None:
        return None
    offset = _rotate_xy(np.asarray(attached["position"]) - parent["position"], -parent["yaw"])
    return offset, _angle_delta(parent["yaw"], attached["yaw"])


def _apply_attachments(relations, poses, sizes, offsets, issue):
    ordered, circular = _relation_order(relations)
    for relation in circular:
        issue(relation, "支撑或附着存在循环或依赖未解的实体")
    parents = {}
    supported = {}
    for relation in ordered:
        a, b = relation["a"], relation["b"]
        if relation["kind"] != "follow":
            continue
        offset = offsets[relation["id"]]
        if offset is None or a in parents:
            issue(relation, "附着需要有效的起始位置，并且同一对象只能有一个附着对象")
            continue
        parents[a] = relation
    # Combine support and attachment in graph order so a stacked or linked
    # object receives the final transform of its reference entity.
    for relation in ordered:
        a, b = relation["a"], relation["b"]
        if relation["kind"] == "follow":
            offset = offsets[relation["id"]]
            if parents.get(a) is relation:
                poses[a]["position"] = (np.asarray(poses[b]["position"])
                                        + _rotate_xy(offset[0], poses[b]["yaw"])).tolist()
                poses[a]["yaw"] = poses[b]["yaw"] + offset[1]
            continue
        point = poses[a]["position"]
        z = poses[b]["position"][2] + sizes[b][2]
        if a in supported and abs(supported[a] - z) > 0.03:
            issue(relation, "同一实体的支撑面高度存在冲突")
            continue
        if a in parents and abs(point[2] - z) > 0.03:
            issue(relation, "支撑高度和附着位置存在冲突")
            continue
        if _outside_support(point, poses[b], sizes[b]):
            issue(relation, "实体的支撑点超出支撑物范围")
            continue
        supported[a] = z
        poses[a]["position"] = [point[0], point[1], float(z)]
    return {child: relation["b"] for child, relation in parents.items()}


def _depth(point, origin, forward):
    return float(np.dot(np.asarray(point) - origin, forward))


def _move_depth(point, amount, origin, forward, right):
    # Keep the base on its current height plane and preserve horizontal
    # image position, allowing only the vertical image coordinate to shift.
    current = _depth(point, origin, forward)
    desired = current + amount
    if current <= 0.02 or desired <= 0.12 or abs(amount) > _MAX_DEPTH_CORRECTION:
        return None
    right_offset = float(np.dot(np.asarray(point) - origin, right))
    equations = np.stack((forward[:2], right[:2]))
    if abs(np.linalg.det(equations)) < 1e-5:
        return None
    delta_xy = np.linalg.solve(equations, np.array([amount, right_offset * amount / current]))
    if np.linalg.norm(delta_xy) > 2 * _MAX_DEPTH_CORRECTION:
        return None
    return [float(point[0] + delta_xy[0]), float(point[1] + delta_xy[1]), point[2]]


def _projected_anchor(pose):
    point = np.asarray(pose["position"])
    offset = pose.get("screen_offset")
    return point if offset is None else point + _rotate_xy(offset, pose["yaw"])


def _move_ray_depth(pose, amount, origin, forward):
    anchor = _projected_anchor(pose)
    current = _depth(anchor, origin, forward)
    if current <= 0.02 or current + amount <= 0.12 or abs(amount) > _MAX_DEPTH_CORRECTION:
        return None
    delta = (anchor - origin) * (amount / current)
    if np.linalg.norm(delta) > 2 * _MAX_DEPTH_CORRECTION:
        return None
    return (np.asarray(pose["position"]) + delta).tolist()


def _apply_front(relations, poses, entities, sizes, camera, size, parents, attachments, issue):
    origin = np.asarray(camera["position"])
    rotation = _rotation(camera["rotation"])
    forward, right = -rotation[:, 2], rotation[:, 0]
    ordered, circular = _relation_order(relations)
    for relation in circular:
        issue(relation, "前后关系互相矛盾，或依赖存在循环的实体")
    supports = {relation["a"]: relation["b"] for relation in attachments if relation["kind"] == "support"}
    for relation in ordered:
        a, b = relation["a"], relation["b"]
        front, back = _projected_anchor(poses[a]), _projected_anchor(poses[b])
        correction = _depth(front, origin, forward) - _depth(back, origin, forward) + _FRONT_MARGIN
        if correction <= 1e-6:
            continue
        candidates = [(a, -correction), (b, correction)]
        candidates.sort(key=lambda entry: entry[0] in supports or "screen_offset" not in poses[entry[0]])
        for target, amount in candidates:
            if entities[target]["kind"] not in ("person", "prop") or target in parents:
                continue
            pose = poses[target]
            point = pose["position"]
            before = _projected_anchor(pose)
            support_id = supports.get(target)
            moved = (_move_ray_depth(pose, amount, origin, forward) if support_id is None and "screen_offset" in pose
                     else _move_depth(point, amount, origin, forward, right))
            if moved is None:
                continue
            if support_id and _outside_support(moved, poses[support_id], sizes[support_id]):
                continue
            pose["position"] = moved
            # Keep child attachments with a moving parent.
            delta = np.asarray(moved) - point
            queue = [target]
            while queue:
                parent = queue.pop()
                for child, reference in parents.items():
                    if reference == parent:
                        poses[child]["position"] = (poses[child]["position"] + delta).tolist()
                        queue.append(child)
            after = _projected_anchor(pose)
            if _depth(before, origin, forward) > 0.02 and _depth(after, origin, forward) > 0.02:
                change = np.asarray(project_point(after, camera, *size)) - project_point(before, camera, *size)
                if np.max(np.abs(change)) > 0.025:
                    issue(relation, "前后关系校正移动了原画面锚点")
            break
    for relation in ordered:
        front = _projected_anchor(poses[relation["a"]])
        back = _projected_anchor(poses[relation["b"]])
        if (_depth(front, origin, forward) < 0.02 or
            _depth(back, origin, forward) - _depth(front, origin, forward) < _FRONT_MARGIN - 1e-6):
            issue(relation, "确认的前后关系与现有空间锚点冲突")
    if relations:
        for relation in attachments:
            a, b = relation["a"], relation["b"]
            if relation["kind"] == "support" and _outside_support(poses[a]["position"], poses[b], sizes[b]):
                issue(relation, "实体的支撑点超出支撑物范围")


def _nearest_box_surface(point, box, box_size):
    origin = np.asarray(box["position"])
    local = _rotate_xy(point - origin, -box["yaw"])
    low = np.array([-box_size[0] / 2, -box_size[1] / 2, 0])
    high = np.array([box_size[0] / 2, box_size[1] / 2, box_size[2]])
    nearest = np.clip(local, low, high)
    if np.all((local >= low) & (local <= high)):
        distances = np.concatenate((local - low, high - local))
        boundary = int(np.argmin(distances))
        nearest[boundary % 3] = low[boundary] if boundary < 3 else high[boundary - 3]
    return origin + _rotate_xy(nearest, box["yaw"])


def _hand_targets(person, person_size, target, target_size, *, lying):
    # Match the Blender template's standing and reclined shoulder transforms.
    for name in ("left", "right"):
        shoulder = _shoulder(person, person_size, name, lying)
        point = _nearest_box_surface(shoulder, target, target_size)
        yield name, float(np.linalg.norm(point - shoulder)), point


def _two_hand_contact(relation, poses, entities, sizes, fixed, issue):
    first, second = relation["a"], relation["b"]
    names = ("left", "right")
    choices_a = [relation["hand"]] if relation.get("hand") in names else names
    choices_b = [relation["target_hand"]] if relation.get("target_hand") in names else names
    lying_a, lying_b = (entities[entity].get("pose") == "lying" for entity in (first, second))
    candidates = []
    for hand_a in choices_a:
        for hand_b in choices_b:
            if (first, hand_a) in fixed or (second, hand_b) in fixed:
                continue
            shoulder_a = _shoulder(poses[first], sizes[first], hand_a, lying_a)
            shoulder_b = _shoulder(poses[second], sizes[second], hand_b, lying_b)
            hand_pos_a = np.asarray(poses[first].get("hands", {}).get(hand_a, shoulder_a))
            hand_pos_b = np.asarray(poses[second].get("hands", {}).get(hand_b, shoulder_b))
            target = (hand_pos_a + hand_pos_b) * 0.5
            if (np.linalg.norm(target - shoulder_a) <= sizes[first][1 if lying_a else 2] * 0.45
                and np.linalg.norm(target - shoulder_b) <= sizes[second][1 if lying_b else 2] * 0.45):
                candidates.append((float(np.linalg.norm(hand_pos_a - hand_pos_b)), hand_a, hand_b, target))
    if not candidates:
        issue(relation, "当前三维站位下双手接触点不可达，建议先校正人物前后或落点")
        return
    _, a, b, target = min(candidates, key=lambda item: item[:3])
    for person, hand in ((first, a), (second, b)):
        poses[person].setdefault("hands", {})[hand] = target.tolist()
        poses[person].setdefault("contact_hands", []).append(hand)
        fixed.add((person, hand))


def _apply_contacts(relations, poses, entities, sizes, tracks, count, issue):
    fixed = set()
    for relation in relations:
        a, b = relation["a"], relation["b"]
        if entities[a]["kind"] == entities[b]["kind"] == "person":
            _two_hand_contact(relation, poses, entities, sizes, fixed, issue)
            continue
        person, target = (a, b) if entities[a]["kind"] == "person" else (b, a)
        if entities[person]["kind"] != "person":
            issue(relation, "手部接触需要至少一个人物")
            continue
        lying = entities[person].get("pose") == "lying"
        # Select a hand once using the start of the relation to avoid switching
        # hands when the two reach distances become similar during motion.
        start = min(max(relation["start"], 0), count - 1)
        raw_person, raw_target = _base_pose(tracks, person, start), _base_pose(tracks, target, start)
        initial = list(_hand_targets(raw_person, sizes[person], raw_target, sizes[target], lying=lying))
        chosen = relation.get("hand") or min(initial, key=lambda item: item[1])[0]
        options = {hand: (distance, point) for hand, distance, point in
                   _hand_targets(poses[person], sizes[person], poses[target], sizes[target], lying=lying)}
        if chosen not in options or (person, chosen) in fixed:
            issue(relation, "接触缺少可用的手部或同一手被多个关系占用")
            continue
        distance, point = options[chosen]
        if distance > sizes[person][1 if lying else 2] * 0.44:
            issue(relation, "接触点超出人物手臂可达范围")
            continue
        poses[person].setdefault("hands", {})[chosen] = point.tolist()
        poses[person].setdefault("contact_hands", []).append(chosen)
        fixed.add((person, chosen))


def _preserve_review(item, first, last):
    start, end = item["frame"], item.get("end_frame", item["frame"])
    for a, b in ((start, min(end, first - 1)), (max(start, last + 1), end)):
        if a <= b:
            yield {**item, "frame": a, "end_frame": b}


def solve(project: dict, previous: dict | None = None, dirty: tuple[int, int] | None = None) -> dict:
    """Solve a checked shot range. Frame and review indices are zero-based."""
    count, width, height = project["frame_count"], project["width"], project["height"]
    if count < 1 or width < 1 or height < 1:
        raise ValueError("画面宽高和项目帧数必须是正数")
    size = width, height
    layout = [width, height, float(project["ground_width"]), float(project["ground_depth"])]
    entity_specs = project.get("entities", [])
    entities = {entity["id"]: entity for entity in entity_specs}
    if len(entities) != len(entity_specs):
        raise ValueError("实体 ID 必须唯一")
    sizes = {entity_id: _vector(entity["size"], 3) for entity_id, entity in entities.items()}
    if any(np.any(dimensions <= 0) for dimensions in sizes.values()):
        raise ValueError("实体尺寸必须是正数")
    compatible = (
        previous is not None and dirty is not None and len(previous.get("cameras", ())) == count
        and previous.get("_layout", layout) == layout
        and set(previous.get("entities", {})) == set(entities)
        and all(len(track) == count for track in previous["entities"].values())
    )
    if dirty is not None and not 0 <= dirty[0] <= dirty[1] < count:
        raise ValueError("重算区间必须在项目帧范围内")
    first, last = dirty if compatible else (0, count - 1)
    if compatible:
        cameras = previous["cameras"][:]
        solved = {entity_id: track[:] for entity_id, track in previous["entities"].items()}
        reviews = [part for item in previous.get("review", []) for part in _preserve_review(item, first, last)]
    else:
        cameras = [None] * count
        solved = {entity_id: [None] * count for entity_id in entities}
        reviews = []
    _build_cameras(project, size, first, last, cameras, reviews)
    fps = project.get("fps_numerator", 24) / project.get("fps_denominator", 1)
    tracks = _make_tracks(entities, cameras, size, project.get("shots", []), fps, reviews)
    relations = project.get("relations", [])
    if len({relation["id"] for relation in relations}) != len(relations):
        raise ValueError("关系 ID 必须唯一")
    offsets = {
        relation["id"]: _follow_offset(relation, tracks, count)
        for relation in relations
        if relation["kind"] == "follow" and relation["status"] == "confirmed"
        and relation["a"] in entities and relation["b"] in entities
    }
    for frame in range(first, last + 1):
        def issue(relation, message):
            _review(reviews, frame, message, relation=relation["id"])

        poses = {
            entity_id: _base_pose(tracks, entity_id, frame) if _visible(entity, frame) else None
            for entity_id, entity in entities.items()
        }
        groups = {kind: [] for kind in _RELATION_TYPES}
        for relation in relations:
            if not relation["start"] <= frame <= relation["end"]:
                continue
            a, b = relation["a"], relation["b"]
            if relation["status"] != "confirmed":
                issue(relation, "关系待确认")
            elif relation["kind"] not in groups or a == b or poses.get(a) is None or poses.get(b) is None:
                issue(relation, "关系引用的对象或位置无效")
            else:
                groups[relation["kind"]].append(relation)
        attachments = groups["follow"] + groups["support"]
        parents = _apply_attachments(attachments, poses, sizes, offsets, issue)
        _apply_front(groups["front"], poses, entities, sizes, cameras[frame], size, parents, attachments, issue)
        for pose in (item for item in poses.values() if item is not None):
            pose.pop("screen_offset", None)
            offsets = pose.pop("wrist_offsets", {})
            if offsets:
                pose["hands"] = {
                    name: (np.asarray(pose["position"]) + _rotate_xy(value, pose["yaw"])).tolist()
                    for name, value in offsets.items()
                }
        _apply_contacts(groups["contact"], poses, entities, sizes, tracks, count, issue)
        for entity_id, pose in poses.items():
            if pose != solved[entity_id][frame]:
                solved[entity_id][frame] = pose
    result = {"cameras": cameras, "entities": solved, "review": _review_intervals(reviews), "_layout": layout}
    if any(obs.get("joint_landmarks") for entity in entity_specs for obs in entity.get("observations", [])):
        from detailed_motion import apply_motion

        apply_motion(project, result, (first, last) if compatible else None)
    if any(entity.get("joint_overrides") for entity in entity_specs):
        from unified_scene import apply_joint_overrides

        apply_joint_overrides(project, result, first, last)
    return result
