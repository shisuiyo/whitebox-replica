"""Create editable scene geometry and preview the same scene used for export."""
from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy
import json
import math
from pathlib import Path
import tempfile
from uuid import uuid4

import cv2
import numpy as np
from PIL import Image

from scene_project import read_frame
from space_solver import _image_vector, _rotation, solve
from workflow import render_blender

ROOT = Path(__file__).resolve().parent
RENDER_SCRIPT = ROOT / "render_stage_preview.py"
_NAMES = {"wall": "墙面", "surface": "平台", "prop": "道具"}
_DEFAULT_SIZE = {"wall": (2.3, .14, 2.5), "surface": (1.9, .86, .45), "prop": (.26, .24, .8)}
_COLORS = {"wall": "#766C63", "surface": "#936C4F", "prop": "#83848D"}


def _world(uv, depth: float, camera: dict, size: tuple[int, int]) -> np.ndarray:
    return np.asarray(camera["position"]) + _rotation(camera["rotation"]) @ _image_vector(uv, camera, *size) * depth


def _camera_yaw(camera: dict) -> float:
    right = _rotation(camera["rotation"])[:, 0]
    return math.degrees(math.atan2(right[1], right[0]))


def _depth(camera: dict, location) -> float:
    return float(np.dot(np.asarray(location) - camera["position"], -_rotation(camera["rotation"])[:, 2]))


def add_scene_object(
    project: dict, frame: int, uv: tuple[float, float], kind: str, depth: float | None = None,
    name: str | None = None, *, solution: dict | None = None,
) -> tuple[int, int]:
    if kind not in _NAMES or not 0 <= frame < project["frame_count"] or len(uv) != 2 or not all(0 <= v <= 1 for v in uv):
        raise ValueError("请选墙面、平台或道具，并在原片画面中点一下。")
    shot = next(s for s in project["shots"] if s["start"] <= frame <= s["end"])
    solution = solution or solve(project)
    camera = solution["cameras"][frame]
    reference_depth = _actor_depth(project, solution, frame)
    distance = float(depth) if depth is not None else reference_depth * {"wall": 1.38, "surface": 1.0, "prop": .84}[kind]
    if not np.isfinite(distance) or not .2 <= distance <= 150:
        raise ValueError("请选择合适的前后距离。")
    size = list(_DEFAULT_SIZE[kind])
    center = _world(uv, distance, camera, (project["width"], project["height"]))
    base = center - np.array([0, 0, size[2] / 2])
    project["entities"].append({
        "id": "stage-" + uuid4().hex[:10], "name": name or _NAMES[kind],
        "kind": kind, "color": _COLORS[kind], "size": size, "pose": "standing",
        "keys": [{"frame": frame, "position": base.tolist(), "yaw": _camera_yaw(camera), "preview_uv": list(uv)}],
        "visible_ranges": [[shot["start"], shot["end"]]], "source": "operator",
    })
    return shot["start"], shot["end"]


def _actor_depth(project: dict, solution: dict, frame: int) -> float:
    camera = solution["cameras"][frame]
    depths = []
    for actor in project["entities"]:
        if actor["kind"] != "person":
            continue
        track = solution["entities"].get(actor["id"])
        if track is not None and track[frame] is not None:
            depth = _depth(camera, track[frame]["position"])
            if .35 <= depth < 28:
                depths.append(depth)
    return float(np.clip(np.median(depths), 1.10, 16.0)) if depths else 4.5


def _size(frame: Image.Image) -> Image.Image:
    width = min(384, frame.width)
    return frame.resize((width, max(48, round(width * frame.height / frame.width))), Image.Resampling.BILINEAR)


def _rgb_color(color) -> str:
    return "#" + "".join(f"{int(np.clip(v, 0, 255)):02X}" for v in color)


def _mask_people(mask: np.ndarray, project: dict, frame: int) -> None:
    height, width = mask.shape
    for entity in project["entities"]:
        if entity["kind"] != "person":
            continue
        observations = [ob for ob in entity.get("observations", []) if abs(ob["frame"] - frame) <= 2 and ob.get("bbox")]
        if not observations:
            continue
        x0, y0, x1, y1 = min(observations, key=lambda o: abs(o["frame"] - frame))["bbox"]
        mask[max(0, int(y0 * height) - 3):min(height, int(y1 * height) + 3),
             max(0, int(x0 * width) - 3):min(width, int(x1 * width) + 3)] = 0


def _buildings(rgb: np.ndarray, valid: np.ndarray) -> list[tuple]:
    """Group wall panels and wide platforms by stable image regions."""
    height, width = valid.shape
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    hue, sat, value = (hsv[..., i] for i in range(3))
    masks = (
        ((hue >= 8) & (hue <= 32) & (sat >= 21) & (value >= 52)),
        ((sat <= 57) & (value >= 22) & (value <= 132)),
        ((sat <= 40) & (value > 132) & (value < 226)),
    )
    occupied = []
    assets = []
    for color_mask in masks:
        field = (color_mask & (valid > 0)).astype(np.uint8)
        field = cv2.morphologyEx(field, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        count, labels, stats, _ = cv2.connectedComponentsWithStats(field)
        for index in sorted(range(1, count), key=lambda i: int(stats[i, 4]), reverse=True)[:4]:
            x, y, w, h, area = stats[index]
            if area < width * height * .027 or area > width * height * .81:
                continue
            if w < width * .10 or h < height * .11 or area < w * h * .51:
                continue
            box = (x / width, y / height, (x + w) / width, (y + h) / height)
            if any(_overlap(box, placed) > .70 for placed in occupied):
                continue
            platform = (w / width > .26 and .11 <= h / height < .30 and (y + h) / height > .61)
            shade = _rgb_color(np.clip(np.median(rgb[labels == index], axis=0) * 1.12 + 9, 31, 210))
            assets.append(("surface" if platform else "wall", box, shade,
                           "承托面" if platform else "墙体块面"))
            occupied.append(box)
    return assets[:5]


def _overlap(a, b) -> float:
    amount = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return amount / max(1e-6, min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1])))


def _lines(rgb: np.ndarray, valid: np.ndarray):
    height, width = valid.shape
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    softened = cv2.GaussianBlur(gray, (3, 3), 0.7)
    edges = cv2.Canny(softened, 25, 66)
    edges[valid == 0] = 0
    found = cv2.HoughLinesP(edges, 1, np.pi / 180, 22, minLineLength=max(16, int(height * .29)), maxLineGap=10)
    vertical, diagonal = [], []
    if found is None:
        return vertical, diagonal
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    for row in np.asarray(found).reshape(-1, 4):
        x0, y0, x1, y1 = map(int, row)
        dx, dy = x1 - x0, y1 - y0
        if abs(dx) < 5 and abs(dy) > height * .36 and width * .08 < (x0 + x1) / 2 < width * .92:
            x = (x0 + x1) / (2 * width)
            if all(abs(x - prev[0]) > .034 for prev in vertical):
                vertical.append((x, min(y0, y1) / height, max(y0, y1) / height))
        angle = math.degrees(math.atan2(abs(dy), abs(dx)))
        length = math.hypot(dx, dy)
        if not 27 < angle < 73 or length < height * .46:
            continue
        other = np.array([-dy, dx], dtype=float) / length
        mid = np.array([(x0 + x1) / 2, (y0 + y1) / 2])
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        checks = []
        for offset in (-4, 4):
            x, y = np.clip(np.round(mid + other * offset).astype(int), (0, 0), (width - 1, height - 1))
            checks.append(int(hsv[y, x, 1]) < 112)
        if any(checks) and width * .12 < mid[0] < width * .87:
            diagonal.append((length, (x0 / width, y0 / height), (x1 / width, y1 / height)))
    best_diagonal = []
    for value in sorted(diagonal, reverse=True):
        _, first, last = value
        angle = math.atan2((last[1] - first[1]) * height, (last[0] - first[0]) * width)
        center = (np.asarray(first) + last) * .5
        parallels = [
            candidate for candidate in diagonal if candidate != value
            and abs(math.sin(angle - math.atan2((candidate[2][1] - candidate[1][1]) * height,
                                                (candidate[2][0] - candidate[1][0]) * width))) < .09
            and np.linalg.norm(center - (np.asarray(candidate[1]) + candidate[2]) * .5) < .16
        ]
        if parallels:
            best_diagonal = [value]
            break
    return sorted(vertical)[:4], best_diagonal


def _project_box(kind, box, color, name, distance, camera, size, shot, frame, serial):
    left, top, right, bottom = box
    center_uv = ((left + right) * .5, (top + bottom) * .5)
    focus = _world(center_uv, distance, camera, size)
    meter = distance / camera["focal_px"]
    width, height = max(.045, (right - left) * size[0] * meter), max(.05, (bottom - top) * size[1] * meter)
    thickness = max(.35, width * .34) if kind == "surface" else .12
    return _stage_entity(shot, frame, serial, kind, name, color, [width, thickness, height],
                         focus - [0, 0, height / 2], _camera_yaw(camera), center_uv)


def _stage_entity(shot, frame, serial, kind, name, color, size, base, yaw, uv, **kwargs):
    return {
        "id": f"SET-{shot['id']}-{serial:02d}", "name": f"{shot['id']} · {name}", "kind": kind, "color": color,
        "size": list(size), "pose": "standing", "visible_ranges": [[shot["start"], shot["end"]]],
        "keys": [{"frame": frame, "position": np.asarray(base).tolist(), "yaw": float(yaw), "preview_uv": list(uv)}],
        "shot_id": shot["id"], "source": "scene_estimate", **kwargs,
    }


def _diagonal_prop(points, camera, distance, size, shot, frame, serial):
    _, uv_a, uv_b = points
    a, b = (_world(uv, distance, camera, size) for uv in (uv_a, uv_b))
    if a[2] > b[2]:
        a, b = b, a
    delta = b - a
    length = float(np.linalg.norm(delta))
    if length < .28:
        return None
    yaw = math.degrees(math.atan2(delta[1], delta[0]))
    tilt = math.degrees(math.atan2(math.hypot(delta[0], delta[1]), delta[2]))
    return _stage_entity(shot, frame, serial, "prop", "斜向长形物", "#777880",
                         [max(.045, length * .036), max(.055, length * .043), length],
                         a, yaw, (np.asarray(uv_a) + uv_b) / 2, tilt=tilt)


def populate_scene(project: dict, report: Callable[[str], None]) -> None:
    """Seed editable set geometry from the original image, even for paired sources."""
    if not project["shots"] or any(entity["kind"] != "person" for entity in project["entities"]):
        return
    report("正在搭建布景、承托面和画面中的遮挡物…")
    solution = solve(project)
    result = []
    use_guide = bool(project.get("crop_top"))
    size = project["width"], project["height"]
    for index, shot in enumerate(project["shots"], 1):
        first, end = shot["start"], shot["end"]
        frame = (first + end) // 2
        camera = solution["cameras"][frame]
        depth = _actor_depth(project, solution, frame)
        rgb = np.asarray(_size(read_frame(project, frame)))
        valid = np.ones(rgb.shape[:2], dtype=np.uint8) * 255
        _mask_people(valid, project, frame)

        assets = []
        scene_pixels = rgb[valid > 0]
        back_color = _rgb_color(np.clip(np.median(scene_pixels, axis=0) * 1.25 + 22, 44, 126)) if len(scene_pixels) else "#514842"
        assets.append(_project_box("wall", (-.30, -.40, 1.30, 1.55), back_color, "背景",
                                   max(2.7, depth * 1.6), camera, size, shot, frame, 1))
        for kind, box, color, label in _buildings(rgb, valid):
            distance = depth * (1.06 if kind == "surface" else 1.40)
            assets.append(_project_box(kind, box, color, label, max(1.0, distance),
                                       camera, size, shot, frame, len(assets) + 1))
        vertical, diagonal = _lines(rgb, valid)
        for x, start, last in vertical:
            pillar = _project_box("wall", (x - .015, start, x + .015, last), "#62574D", "立柱",
                                  max(1.3, depth * 1.25), camera, size, shot, frame, len(assets) + 1)
            pillar["size"][1] = pillar["size"][0]
            assets.append(pillar)
        for candidate in diagonal:
            prop = _diagonal_prop(candidate, camera, max(1.0, depth * .76), size, shot, frame, len(assets) + 1)
            if prop:
                assets.append(prop)
        result.extend(assets)
        if index == len(project["shots"]) or index % 3 == 0:
            report(f"正在搭建布景 · {index}/{len(project['shots'])} 个镜头")
    project["entities"].extend(result)
    status = project.setdefault("guided_status", {})
    status["scene_objects"] = len(result)
    status["scene_reference"] = "original"
    status["object_tracks"] = len([o for o in project["entities"] if o["kind"] != "person"])


def render_preview(project: dict, solution: dict, frame: int, blender: Path,
                   report: Callable[[str], None]) -> Image.Image:
    """Render the current scene and actors through Blender in the current application."""
    if not 0 <= frame < project["frame_count"]:
        raise ValueError("预览帧超出影片范围。")
    if not solution or len(solution.get("cameras", [])) != project["frame_count"]:
        solution = solve(project)
    shot = next(shot for shot in project["shots"] if shot["start"] <= frame <= shot["end"])
    visible = [entity for entity in project["entities"] if solution["entities"][entity["id"]][frame] is not None]
    if not visible:
        raise ValueError("这一帧还没有可预览的场景或人物。")
    small_project = {
        **project, "entry_frame": 0, "frame_count": 1, "relations": [],
        "entities": [{**entity, "keys": [], "observations": []} for entity in visible],
        "shots": [{**shot, "start": 0, "end": 0}],
    }
    state = {"review": [], "cameras": [solution["cameras"][frame]], "entities": {
        entity["id"]: [solution["entities"][entity["id"]][frame]] for entity in visible
    }}
    with tempfile.TemporaryDirectory(prefix="whitebox-preview-") as directory:
        root = Path(directory)
        target = root / "preview.png"
        request = root / "preview.json"
        request.write_text(json.dumps({
            "output_blend": str(root / "preview.blend"), "render_video": None,
            "preview": str(target), "project": small_project, "solution": state,
        }, ensure_ascii=False, allow_nan=False), encoding="utf-8")
        report("正在渲染这一帧的布景和人物…")
        render_blender(Path(blender), request, 1, report, script=RENDER_SCRIPT)
        if not target.is_file():
            raise RuntimeError("没有生成预览帧。")
        with Image.open(target) as image:
            return image.convert("RGB")



def set_joint_anchor(project: dict, solution: dict, entity_id: str, frame: int,
                     part: int, uv: tuple[float, float]) -> tuple[int, int]:
    if part not in {0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28, 31, 32}:
        raise ValueError("请选择一个可编辑的身体关节。")
    if not 0 <= frame < project["frame_count"] or len(uv) != 2 or not all(0 <= v <= 1 for v in uv):
        raise ValueError("请在当前原片画面内点关节。")
    actor = next((e for e in project["entities"] if e["id"] == entity_id and e["kind"] == "person"), None)
    tracks = (solution or {}).get("entities", {})
    if actor is None or entity_id not in tracks or tracks[entity_id][frame] is None:
        raise ValueError("选中的人物在当前帧还没有位置，请先补人物。")
    hand = {15: "left", 16: "right"}.get(part)
    if hand and hand in tracks[entity_id][frame].get("contact_hands", []):
        raise ValueError("这一帧的手已锁定到已确认的接触，请先调整这条接触。")
    overrides = actor.setdefault("joint_overrides", [])
    overrides[:] = [row for row in overrides if (row["frame"], row["part"]) != (frame, part)]
    overrides.append({"frame": int(frame), "part": int(part), "uv": list(uv)})
    shot = next(s for s in project["shots"] if s["start"] <= frame <= s["end"])
    return max(shot["start"], frame - 2), min(shot["end"], frame + 2)


def apply_joint_overrides(project: dict, solution: dict, first: int, last: int) -> None:
    from space_solver import project_point

    cameras = solution["cameras"]
    width, height = project["width"], project["height"]
    for actor in project["entities"]:
        track = solution["entities"][actor["id"]]
        explicit = {(row["frame"], row["part"]) for row in actor.get("joint_overrides", [])}
        for anchor in actor.get("joint_overrides", []):
            frame, part = anchor["frame"], anchor["part"]
            if frame + 2 < first or frame - 2 > last or track[frame] is None:
                continue
            joint = str(part)
            old = track[frame].get("joints", {}).get(joint)
            difference = None
            if old is not None:
                try:
                    difference = np.asarray(anchor["uv"]) - project_point(old, cameras[frame], width, height)
                except ValueError:
                    pass
            shot = next(s for s in project["shots"] if s["start"] <= frame <= s["end"])
            for index in range(max(first, frame - 2, shot["start"]), min(last, frame + 2, shot["end"]) + 1):
                state = track[index]
                if state is None or (index != frame and (index, part) in explicit):
                    continue
                hand = {15: "left", 16: "right"}.get(part)
                if hand and hand in state.get("contact_hands", []):
                    continue
                camera = cameras[index]
                original = state.get("joints", {}).get(joint)
                if index == frame:
                    uv = anchor["uv"]
                elif difference is not None and original is not None:
                    try:
                        uv = np.asarray(project_point(original, camera, width, height)) + difference * (1 - abs(index - frame) / 3)
                    except ValueError:
                        continue
                else:
                    continue
                depth = max(.25, _depth(camera, original if original is not None else state["position"]))
                state.setdefault("joints", {})[joint] = _world(uv, depth, camera, (width, height)).tolist()
                state.setdefault("joint_confidence", {})[joint] = 1.0
