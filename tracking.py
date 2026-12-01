"""Single-person pose tracking for a fixed orthographic Blender camera."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from struct import pack

import av
import mediapipe as mp
import numpy as np


PICTURE_HEIGHT = 2.8
MAX_RELATIVE_DEPTH = 0.85
LANDMARK_COUNT = 33
TORSO = [11, 12, 23, 24]
LIMBS = [13, 14, 15, 16, 25, 26, 27, 28]
FACE = [2, 5, 9, 10]
FRONT = np.array([0.0, -1.0, 0.0])
IDENTITY_DISPLAY_MATRIX = pack("=9i", 65536, 0, 0, 0, 65536, 0, 0, 0, 1073741824)


@dataclass
class _Pose:
    joints: np.ndarray
    visibility: np.ndarray
    body_forward: np.ndarray
    head_forward: np.ndarray


def _coordinates(landmarks: list) -> np.ndarray:
    return np.array(
        [[point.x, point.y, point.z] for point in landmarks],
        dtype=np.float64,
    )


def _confidence(point) -> float:
    values = [
        value
        for value in (point.visibility, point.presence)
        if value is not None and np.isfinite(value)
    ]
    return float(np.clip(min(values, default=0.0), 0.0, 1.0))


def _direction(lateral: np.ndarray, up: np.ndarray) -> np.ndarray | None:
    forward = np.cross(lateral, up)
    norm = np.linalg.norm(forward)
    return forward / norm if norm > 1e-4 else None


def _use_relative_depth(
    joints: np.ndarray, world: np.ndarray | None, picture_width: float,
) -> bool:
    """Fit pelvis-centered model depth to the apparent scale of the torso."""
    has_world_depth = world is not None and np.isfinite(world).all()
    if has_world_depth:
        # Each same-side shoulder-to-hip span avoids relying on foreshortened
        # shoulder width when the actor turns sideways.
        ratios = []
        for shoulder, hip in ((11, 23), (12, 24)):
            model_span = np.linalg.norm(world[shoulder, :2] - world[hip, :2])
            screen_span = np.linalg.norm(joints[shoulder, [0, 2]] - joints[hip, [0, 2]])
            if model_span > 0.05 and screen_span > 0.05:
                ratios.append(screen_span / model_span)
        if ratios:
            joints[:, 1] = world[:, 2] * np.clip(np.median(ratios), 0.35, 3.0)
        else:
            has_world_depth = False
    if not has_world_depth:
        # MediaPipe describes normalized landmark depth on the image x scale.
        joints[:, 1] *= picture_width

    joints[:, 1] -= (joints[23, 1] + joints[24, 1]) * 0.5
    clipped = bool(np.any(np.abs(joints[:, 1]) > MAX_RELATIVE_DEPTH))
    np.clip(joints[:, 1], -MAX_RELATIVE_DEPTH, MAX_RELATIVE_DEPTH, out=joints[:, 1])
    return has_world_depth and not clipped


def _read_pose(result, width: int, height: int, previous: _Pose | None) -> tuple[_Pose | None, list[str]]:
    if not result.pose_landmarks:
        return None, ["未检测到人物"]
    landmarks = result.pose_landmarks[0]
    if len(landmarks) != LANDMARK_COUNT:
        return None, ["检测到的人体关节点不完整"]
    image_points = _coordinates(landmarks)
    if not np.isfinite(image_points).all():
        return None, ["人体关节点坐标异常"]

    visibility = np.array([_confidence(point) for point in landmarks])
    outside = np.any((image_points[:, :2] < 0) | (image_points[:, :2] > 1), axis=1)
    visibility[outside] = 0.0

    picture_width = PICTURE_HEIGHT * width / height
    joints = np.column_stack((
        (image_points[:, 0] - 0.5) * picture_width,
        image_points[:, 2],
        (1.0 - image_points[:, 1]) * PICTURE_HEIGHT,
    ))
    world = None
    if result.pose_world_landmarks and len(result.pose_world_landmarks[0]) == LANDMARK_COUNT:
        world = _coordinates(result.pose_world_landmarks[0])
    depth_usable = _use_relative_depth(joints, world, picture_width)

    issues = []
    if not depth_usable:
        issues.append("人物相对深度不稳定")
    if np.any(visibility[LIMBS] < 0.55):
        issues.append("四肢关节点被遮挡或超出画面")

    # Anatomical right to left points along +X for a person facing the camera.
    # Cross with torso up gives a forward vector along -Y in that view.
    torso_lateral = (joints[11] - joints[12] + joints[23] - joints[24]) * 0.5
    torso_up = (joints[11] + joints[12] - joints[23] - joints[24]) * 0.5
    body_forward = _direction(torso_lateral, torso_up)
    if body_forward is None or np.any(visibility[TORSO] < 0.55):
        issues.append("肩部或髋部不清楚，复核身体朝向")
        body_forward = previous.body_forward if previous is not None else FRONT
    elif previous is not None and np.dot(body_forward, previous.body_forward) < 0.0:
        issues.append("身体朝向突变")

    face_lateral = joints[2] - joints[5]
    face_up = (joints[2] + joints[5] - joints[9] - joints[10]) * 0.5
    head_forward = _direction(face_lateral, face_up)
    if head_forward is None or np.any(visibility[FACE] < 0.55):
        issues.append("面部不清楚，复核头部朝向")
        head_forward = previous.head_forward if previous is not None else body_forward
    elif previous is not None and np.dot(head_forward, previous.head_forward) < 0.0:
        issues.append("头部朝向突变")

    return _Pose(joints, visibility, body_forward, head_forward), issues


def _smooth_direction(before: np.ndarray, current: np.ndarray, after: np.ndarray) -> np.ndarray:
    if np.dot(before, current) < 0.9 or np.dot(after, current) < 0.9:
        return current
    averaged = current * 0.76 + (before + after) * 0.12
    return averaged / np.linalg.norm(averaged)


def _serializable_frames(poses: list[_Pose | None]) -> list[dict | None]:
    frames = []
    for index, pose in enumerate(poses):
        if pose is None:
            frames.append(None)
            continue
        joints, body, head = pose.joints, pose.body_forward, pose.head_forward
        if 0 < index < len(poses) - 1:
            before, after = poses[index - 1], poses[index + 1]
            if before is not None and after is not None:
                # Keep source-frame timing and skip filtering on fast motion,
                # low-confidence points and both edges of missing spans.
                before_distance = np.linalg.norm(before.joints - joints, axis=1)
                after_distance = np.linalg.norm(after.joints - joints, axis=1)
                closest = np.minimum(before_distance, after_distance)
                greatest = np.maximum(before_distance, after_distance)
                weights = np.minimum(np.minimum(before.visibility, after.visibility), pose.visibility)
                quiet = (greatest < 0.12) & (closest * 3 + 0.015 > greatest) & (weights > 0.55)
                joints = np.where(
                    quiet[:, None], joints + 0.15 * (before.joints + after.joints - 2 * joints), joints,
                )
                joints[:, 1] -= (joints[23, 1] + joints[24, 1]) * 0.5
                np.clip(joints[:, 1], -MAX_RELATIVE_DEPTH, MAX_RELATIVE_DEPTH, out=joints[:, 1])
                body = _smooth_direction(before.body_forward, body, after.body_forward)
                head = _smooth_direction(before.head_forward, head, after.head_forward)
        frames.append({
            "joints": joints.tolist(),
            "visibility": pose.visibility.tolist(),
            "body_forward": body.tolist(),
            "head_forward": head.tolist(),
        })
    return frames


def _review_ranges(issues_by_frame: list[list[str]]) -> list[dict]:
    ranges = []
    active = {}
    for index, issues in enumerate(issues_by_frame, start=1):
        for reason in issues:
            if reason not in active or active[reason]["end_frame"] != index - 1:
                active[reason] = {"start_frame": index, "end_frame": index, "reason": reason}
                ranges.append(active[reason])
            else:
                active[reason]["end_frame"] = index
    return ranges


def _frame_timestamp(frame, index: int) -> Fraction:
    if frame.is_corrupt:
        raise ValueError(f"第 {index} 帧损坏，请重新导出源视频。")
    if frame.pts is None or not frame.time_base:
        raise ValueError(f"第 {index} 帧缺少显示时间戳，无法保持原视频的帧同步。")
    matrix = frame.side_data.get("DISPLAYMATRIX")
    if matrix is not None and bytes(matrix) != IDENTITY_DISPLAY_MATRIX:
        raise ValueError("源视频包含旋转、镜像或其他显示变换，请将方向烘焙到画面后重新导出。")
    if getattr(frame, "rotation", 0):
        raise ValueError("源视频包含旋转元数据，请将方向烘焙到画面后重新导出。")
    return frame.pts * frame.time_base


def track_video(source: Path, model_path: Path, report: Callable[[str], None]) -> dict:
    """Track every decoded frame and flag missing or low-confidence estimates."""
    if not model_path.is_file():
        raise FileNotFoundError(f"未找到人体姿态模型：{model_path}")
    options = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_buffer=model_path.read_bytes()),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_poses=1,
    )
    poses = []
    issues_by_frame = []
    try:
        # Open via Python so video filenames containing Chinese characters also work.
        with source.open("rb") as source_file, av.open(source_file) as container:
            if not container.streams.video:
                raise ValueError("文件中没有可解码的视频流。")
            stream = container.streams.video[0]
            if stream.sample_aspect_ratio not in (None, 0, 1):
                raise ValueError("源视频使用非方形像素，请以方形像素重新导出。")
            if stream.metadata.get("rotate", "0") not in ("0", "0.0"):
                raise ValueError("源视频包含旋转元数据，请将方向烘焙到画面后重新导出。")
            declared_rate = stream.guessed_rate or stream.average_rate
            if not declared_rate or not 0 < declared_rate <= 1000:
                raise ValueError("无法确定有效帧率，请将源视频导出为恒定帧率。")
            rate = Fraction(declared_rate)
            period = 1 / rate
            report(f"逐帧分析视频，帧率 {float(rate):.3f} fps。")
            first_timestamp = previous_timestamp = None
            width = height = 0
            with mp.tasks.vision.PoseLandmarker.create_from_options(options) as landmarker:
                for index, frame in enumerate(container.decode(stream), start=1):
                    timestamp = _frame_timestamp(frame, index)
                    if first_timestamp is None:
                        first_timestamp = timestamp
                        width, height = frame.width, frame.height
                    if (frame.width, frame.height) != (width, height):
                        raise ValueError(f"第 {index} 帧的画面分辨率发生变化，请重新导出视频。")
                    # Quantization can differ by one stream tick over the
                    # interval from the independently rounded first timestamp.
                    tolerance = min(frame.time_base, period / 4)
                    expected = first_timestamp + (index - 1) * period
                    if (
                        abs(timestamp - expected) > tolerance
                        or previous_timestamp is not None and timestamp <= previous_timestamp
                        or frame.duration and abs(frame.duration * frame.time_base - period) > tolerance
                    ):
                        raise ValueError(
                            f"第 {index} 帧的显示时间与恒定帧率不符，请将视频重新导出为恒定帧率。"
                        )
                    previous_timestamp = timestamp
                    rgb = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame.to_ndarray(format="rgb24"))
                    result = landmarker.detect_for_video(rgb, round((index - 1) * period * 1000))
                    pose, issues = _read_pose(result, width, height, poses[-1] if poses else None)
                    poses.append(pose)
                    issues_by_frame.append(issues)
                    if index % 30 == 0:
                        report(f"已分析 {index} 帧。")
            if not poses:
                raise ValueError("没有解码出视频帧。")
            if stream.frames and stream.frames != len(poses):
                raise ValueError(
                    f"视频记录有 {stream.frames} 帧，实际解码 {len(poses)} 帧，请检查源视频完整性。"
                )
            if stream.duration and stream.time_base:
                declared_duration = stream.duration * stream.time_base
                expected_duration = len(poses) * period
                if abs(declared_duration - expected_duration) > min(stream.time_base, period / 4):
                    raise ValueError("视频流时长与恒定帧率的帧数不符，请检查源文件或重新导出。")
    except av.error.FFmpegError as error:
        raise ValueError(f"无法完整解码源视频：{error}") from error

    detected = sum(pose is not None for pose in poses)
    report(f"姿态分析结束，{len(poses)} 帧中识别到 {detected} 帧。")
    return {
        "width": width,
        "height": height,
        "fps_numerator": rate.numerator,
        "fps_denominator": rate.denominator,
        "frames": _serializable_frames(poses),
        "review": _review_ranges(issues_by_frame),
    }
