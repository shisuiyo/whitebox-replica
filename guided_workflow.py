"""Automatic first pass and the small decisions exposed in guided review."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from uuid import uuid4

import av
import numpy as np
from PIL import Image

from auto_people import detect_people
from auto_space import infer_scene
from scene_project import create_project
from unified_scene import populate_scene

PERSON_COLORS = ("#D63842", "#3964BF", "#27854B", "#C39827", "#8451B0", "#CF7135", "#399997")


def comparison_layout(source: Path) -> bool:
    """Recognize stacked comparisons conservatively; uncertain input opens full frame."""
    source = Path(source).expanduser().resolve()
    if not source.is_file() or source.suffix.lower() != ".mp4":
        raise ValueError("请选择存在的 MP4 视频。")
    with av.open(str(source)) as media:
        if not media.streams.video or media.streams.video[0].height % 4:
            return False
        frames = []
        for index, frame in enumerate(media.decode(video=0)):
            if index >= 240:
                break
            frames.append(np.asarray(frame.to_image().resize((80, 64), Image.Resampling.BILINEAR),
                                     dtype=np.float32))
    if len(frames) < 4:
        return False
    pixels = np.stack(frames)
    top, bottom = pixels[:, :32], pixels[:, 32:]
    row_change = np.abs(np.diff(pixels, axis=1)).mean(axis=(0, 2, 3))
    seam, surrounding = row_change[31], max(1.0, float(np.median(row_change[24:40])))
    if seam < max(surrounding * 2.3, 10):
        return False

    def detail_strength(patch):
        return np.abs(patch[:, :, 2:] - 2 * patch[:, :, 1:-1] + patch[:, :, :-2]).mean()

    top_changes = np.abs(np.diff(top, axis=0)).mean(axis=(1, 2, 3))
    bottom_changes = np.abs(np.diff(bottom, axis=0)).mean(axis=(1, 2, 3))
    top_cuts = top_changes > max(15, 2.8 * float(np.median(top_changes)))
    bottom_cuts = bottom_changes > max(15, 2.8 * float(np.median(bottom_changes)))
    common = int(np.count_nonzero(top_cuts & bottom_cuts))
    return (
        common >= 2
        and common >= 0.60 * min(np.count_nonzero(top_cuts), np.count_nonzero(bottom_cuts))
        and detail_strength(top) > detail_strength(bottom) * 1.30
    )


def analyze_video(source: Path, crop_top: bool | None, report: Callable[[str], None]) -> dict:
    source = Path(source)
    report("正在检查视频画幅和切镜…")
    use_upper = comparison_layout(source) if crop_top is None else crop_top
    project = create_project(source, use_upper)
    if use_upper:
        report("使用上半原片分析，下半画面留作对照。")
    report(f"找到 {len(project['shots'])} 个镜头 · 正在识别人物和位置…")
    people, person_reviews = detect_people(project, report)
    report("正在估算镜头变化，整理需要核对的空间关系…")
    objects, relations, relation_reviews = infer_scene(project, people, report)
    project["entities"] = people + objects
    project["relations"] = relations
    project["guided_reviews"] = _review_list(person_reviews + relation_reviews, project["frame_count"])
    if not people and not any(item.get("code") == "person_missing" for item in project["guided_reviews"]):
        project["guided_reviews"].append({
            "id": "no-person", "kind": "notice", "code": "person_missing",
            "frame": 0, "end_frame": project["frame_count"] - 1,
            "message": "这里有没标出的人吗？看得清就点「补一个人」，看不清可以跳过。",
        })
    project["guided_status"] = {
        "shots": len(project["shots"]),
        "person_tracks": len(people),
        "object_tracks": len(objects),
        "draft_camera_shots": sum(bool(shot.get("draft_motion")) for shot in project["shots"]),
        "layout": "upper" if use_upper else "full",
        "layout_selection": "auto" if crop_top is None else "manual",
    }
    prepare_screen_anchors(project)
    populate_scene(project, report)
    queue = priority_reviews(project)
    project["entry_frame"] = queue[0]["frame"] if queue else 0
    report(f"初稿已生成 · {len(people)} 段人物轨迹 · {len(queue)} 项待复核")
    return project


def prepare_screen_anchors(project: dict) -> None:
    """Use visible image features in guided drafts and upgrade older saved auto keys."""
    if "guided_status" not in project:
        return
    feet = {}
    for entity in project["entities"]:
        if entity["kind"] != "person":
            continue
        observations = {obs["frame"]: obs for obs in entity.get("observations", [])}
        for key in entity["keys"]:
            observation = observations.get(key["frame"])
            if not observation:
                continue
            shot_id = observation.get("shot_id") or entity.get("shot_id")
            trusted_feet = observation.get("base_source") == "feet"
            feet.setdefault(shot_id, []).append(trusted_feet)
            if trusted_feet or "screen_anchor" in key or key.get("source") == "operator" or "position" in key:
                continue
            # Older drafts saved the box and hips but used estimated feet. Use an
            # upper-body point and leave the depth as an estimate.
            anchor = observation.get("screen_anchor")
            if not anchor and observation.get("bbox"):
                x0, y0, x1, y1 = observation["bbox"]
                anchor = {"uv": [(x0 + x1) * 0.5, y0 + (y1 - y0) * 0.28], "part": "shoulders"}
            if anchor:
                key["screen_anchor"] = dict(anchor)
    for shot in project["shots"]:
        samples = feet.get(shot["id"], [])
        trustworthy_samples = sum(samples)
        shot["reference_floor"] = (
            bool(shot.get("calibrations")) or trustworthy_samples >= 2 and trustworthy_samples * 2 >= len(samples)
        )
    project["guided_status"]["screen_anchor_shots"] = sum(
        not shot["reference_floor"] for shot in project["shots"]
    )
    entities = {entity["id"]: entity for entity in project["entities"]}
    relations = {relation["id"]: relation for relation in project["relations"]}
    frames_with_boxes = {
        entity_id: {obs["frame"] for obs in entity.get("observations", []) if obs.get("bbox")}
        for entity_id, entity in entities.items()
    }
    for item in project.get("guided_reviews", []):
        relation = relations.get(item.get("relation_id"))
        focus = set()
        if relation:
            focus = frames_with_boxes.get(relation["a"], set()) & frames_with_boxes.get(relation["b"], set())
        elif item.get("reason") in {"base", "image_position"}:
            focus = frames_with_boxes.get(item.get("a"), set())
        if relation or item.get("reason") in {"base", "image_position"}:
            first, last = item["frame"], item.get("end_frame", item["frame"])
            frames = [frame for frame in focus if first <= frame <= last]
            if frames:
                item["preview_frame"] = min(frames, key=lambda frame: (abs(frame - (first + last) / 2), frame))
                item.pop("display_detail", None)
            else:
                item["display_detail"] = True
        reason = item.get("reason")
        if reason in {"base", "image_position"}:
            item.setdefault("detail", item["message"])
            item["reason"] = "image_position"
            item["message"] = "这个人摆的位置对吗？有偏差，可以用「点胸口」或「只看见脸」修正。"
            # A visual placement question needs a visible entity to highlight.
            if item.get("a") not in entities:
                item["display_detail"] = True
        if item.get("code") == "person_missing":
            item["message"] = "这里有没标出的人吗？看得清就点「补一个人」，看不清可以跳过。"


def _review_list(items: list[dict], count: int) -> list[dict]:
    seen = set()
    values = []
    for item in items:
        if item["id"] in seen:
            continue
        frame = min(max(0, int(item["frame"])), count - 1)
        end = min(max(frame, int(item.get("end_frame", frame))), count - 1)
        values.append({**item, "frame": frame, "end_frame": end})
        seen.add(item["id"])
    return values


def visible_reviews(project: dict) -> list[dict]:
    open_items = [row for row in project.get("guided_reviews", [])
                  if row.get("decision") not in {"confirm", "reject", "reverse"}]
    return sorted(open_items, key=lambda row: (
        row.get("decision") == "defer", row.get("kind") == "notice", row["frame"], row["id"],
    ))


def priority_reviews(project: dict) -> list[dict]:
    """Keep decisions in front; retain routine diagnostics in the expanded list."""
    items = [row for row in visible_reviews(project) if row.get("decision") != "defer" and not row.get("display_detail")]
    priority = {row["id"] for row in items
                if row["kind"] != "notice" or row.get("code") == "solution_conflict"}
    for field, value in (("reason", "image_position"), ("code", "person_missing")):
        # One useful correction per relevant shot before presenting extra diagnostics.
        ranked = sorted(
            (row for row in items if row.get(field) == value and not row.get("display_detail") and row["end_frame"] > row["frame"]),
            key=lambda row: (-(row["end_frame"] - row["frame"]), row["frame"]),
        )
        seen_shots = set()
        for item in ranked:
            shot = next((s["id"] for s in project["shots"] if s["start"] <= item["frame"] <= s["end"]), None)
            if shot in seen_shots:
                continue
            seen_shots.add(shot)
            priority.add(item["id"])
            if len(seen_shots) == 2:
                break
    return [row for row in items if row["id"] in priority]


def restore_pending_reviews(project: dict) -> None:
    queue = project.setdefault("guided_reviews", [])
    by_id = {row["id"]: row for row in project["relations"]}
    for item in queue:
        if item.get("kind") != "relation" or item.get("decision") in {"confirm", "reject", "reverse"}:
            continue
        relation = by_id.get(item.get("relation_id"))
        if relation is None:
            item["decision"] = "reject"
        elif relation["status"] == "confirmed":
            item["decision"] = "confirm"
    represented = {item.get("relation_id") for item in queue if item.get("decision") not in {"confirm", "reject", "reverse"}}
    names = {entity["id"]: entity["name"] for entity in project["entities"]}
    for relation in project["relations"]:
        key = relation["id"]
        if relation["status"] != "pending" or key in represented:
            continue
        a, b = (names.get(relation[side], relation[side]) for side in ("a", "b"))
        questions = {
            "front": f"从相机看，{a}和{b}谁在前？",
            "contact": f"画面中{a}与{b}有实际接触吗？",
            "support": f"{a}在{b}上面，由它承托吗？",
            "follow": f"{a}应随{b}一起移动吗？",
        }
        queue[:] = [item for item in queue if item["id"] != f"restored-{key}"]
        queue.append({
            "id": f"restored-{key}", "kind": "relation", "frame": relation["start"],
            "end_frame": relation["end"], "message": questions.get(relation["kind"], "请核对这条关系。"),
            "relation_id": key,
        })


def sync_solution_reviews(project: dict, solution: dict) -> None:
    """Show unsuccessful geometric constraints after a user makes a decision."""
    queue = project.setdefault("guided_reviews", [])
    old = {item["id"]: item for item in queue if item.get("code") == "solution_conflict"}
    queue[:] = [item for item in queue if item.get("code") != "solution_conflict"]
    confirmed = {row["id"]: row for row in project["relations"] if row["status"] == "confirmed"}
    for issue in solution.get("review", []):
        relation = confirmed.get(issue.get("relation"))
        if relation is None:
            continue
        frame = issue["frame"]
        review_id = f"solve-{relation['id']}-{frame}-{issue['message']}"
        existing = old.get(review_id, {})
        item = {
            "id": review_id, "kind": "notice", "code": "solution_conflict",
            "frame": frame, "end_frame": issue.get("end_frame", frame),
            "message": "你的选择已保存。这段草稿暂时对不上，可以先跳过。", "detail": issue["message"],
            "a": relation["a"], "b": relation["b"],
        }
        if existing.get("decision") == "defer":
            item["decision"] = "defer"
        queue.append(item)


def _ranges(entity: dict, count: int) -> list[list[int]]:
    ranges = entity.get("visible_ranges")
    return [list(bounds) for bounds in ranges] if ranges is not None else [[0, count - 1]]


def _combine_ranges(ranges: list[list[int]]) -> list[list[int]]:
    result = []
    for first, last in sorted(ranges):
        if result and first <= result[-1][1] + 1:
            result[-1][1] = max(result[-1][1], last)
        else:
            result.append([first, last])
    return result


def _merge_identities(project: dict, keep: str, remove: str) -> None:
    people = {entity["id"]: entity for entity in project["entities"]}
    if keep == remove or not (keep in people and remove in people):
        raise ValueError("这两段人物轨迹已有调整，请重新打开复核项。")
    first, second = people[keep], people[remove]
    ranges_a, ranges_b = (_ranges(entity, project["frame_count"]) for entity in (first, second))
    if any(max(a[0], b[0]) <= min(a[1], b[1]) for a in ranges_a for b in ranges_b):
        raise ValueError("同一帧已识别到两个人，请选择「不是同一人」或稍后在高级编辑检查。")
    if not all(entity["kind"] == "person" for entity in (first, second)):
        raise ValueError("只有人物轨迹支持合并身份。")
    first["keys"] = sorted(first["keys"] + second["keys"], key=lambda key: key["frame"])
    first["observations"] = sorted(first.get("observations", []) + second.get("observations", []),
                                   key=lambda key: key["frame"])
    first["visible_ranges"] = _combine_ranges(ranges_a + ranges_b)
    if first.get("shot_id") != second.get("shot_id"):
        first.pop("shot_id", None)
    project["entities"].remove(second)
    invalid_relations = set()
    for relation in project["relations"]:
        for side in ("a", "b"):
            if relation[side] == remove:
                relation[side] = keep
        if relation["a"] == relation["b"]:
            invalid_relations.add(relation["id"])
    project["relations"] = [row for row in project["relations"] if row["id"] not in invalid_relations]
    for review in project.get("guided_reviews", []):
        for side in ("a", "b"):
            if review.get(side) == remove:
                review[side] = keep
        if (review.get("kind") == "identity" and review.get("a") and review.get("a") == review.get("b")):
            review["decision"] = "confirm"
        if review.get("relation_id") in invalid_relations:
            review["decision"] = "reject"
    if "guided_status" in project:
        project["guided_status"]["person_tracks"] = sum(e["kind"] == "person" for e in project["entities"])


def apply_review(project: dict, review_id: str, decision: str) -> tuple[int, int]:
    if decision not in {"confirm", "reject", "defer", "reverse"}:
        raise ValueError("复核选项无效。")
    item = next((row for row in project.get("guided_reviews", []) if row["id"] == review_id), None)
    if item is None:
        raise ValueError("这个复核项已不存在。")
    if item.get("decision") in {"confirm", "reject", "reverse"}:
        raise ValueError("这个复核项已经处理。")
    kind = item["kind"]
    start, end = item["frame"], item.get("end_frame", item["frame"])
    if decision != "defer" and kind == "relation":
        relation = next((row for row in project["relations"] if row["id"] == item.get("relation_id")), None)
        if relation is None:
            item["decision"] = "reject"
            return start, end
        start, end = relation["start"], relation["end"]
        if decision == "reject":
            project["relations"].remove(relation)
        else:
            if decision == "reverse":
                if relation["kind"] != "front":
                    raise ValueError("只有前后关系可以对调。")
                relation["a"], relation["b"] = relation["b"], relation["a"]
            relation["status"] = "confirmed"
            relation["confirmed_by"] = "operator"
        for related in project.get("guided_reviews", []):
            if related.get("relation_id") == relation["id"]:
                related["decision"] = decision
    elif decision == "confirm" and kind == "identity":
        _merge_identities(project, item["a"], item["b"])
        # Entity IDs and any existing constraints can change in disjoint shots.
        start, end = 0, project["frame_count"] - 1
    elif decision == "reverse":
        raise ValueError("这项无法对调。")
    item["decision"] = decision
    return start, end


def place_person(project: dict, frame: int, uv: tuple[float, float],
                 entity_id: str | None = None, *, part: str = "shoulders") -> tuple[int, int]:
    if part not in {"shoulders", "head"}:
        raise ValueError("请选点胸口或点脸。")
    if len(uv) != 2 or not 0 <= frame < project["frame_count"] or not all(0 <= v <= 1 for v in uv):
        raise ValueError("请在原片画面里点击看得见的胸口或脸。")
    shot = next(item for item in project["shots"] if item["start"] <= frame <= item["end"])
    if entity_id is not None:
        entity = next((item for item in project["entities"] if item["id"] == entity_id), None)
        if entity is None or entity["kind"] != "person":
            raise ValueError("没有这个人物，可以选择补一个新人物。")
    else:
        person_count = sum(entity["kind"] == "person" for entity in project["entities"])
        entity = {
            "id": "placed-" + uuid4().hex[:10], "name": f"补标人物 {person_count + 1}",
            "kind": "person", "pose": "standing", "color": PERSON_COLORS[person_count % len(PERSON_COLORS)],
            "size": [0.56, 0.32, 1.70], "keys": [], "visible_ranges": [[shot["start"], shot["end"]]],
            "shot_id": shot["id"], "observations": [],
        }
        project["entities"].append(entity)
        if "guided_status" in project:
            project["guided_status"]["person_tracks"] = person_count + 1
    keys = entity["keys"]
    closest = min(keys, key=lambda key: abs(key["frame"] - frame), default={})
    candidates = [
        key for key in keys
        if shot["start"] <= key["frame"] <= shot["end"]
        and key.get("screen_anchor", {}).get("part") == part
        and key["screen_anchor"].get("span")
    ]
    screen_anchor = {"uv": list(uv), "part": part}
    if candidates:
        nearest = min(candidates, key=lambda key: abs(key["frame"] - frame))["screen_anchor"]
        screen_anchor.update(span=nearest["span"], axis=nearest.get("axis", "x"))
    entity["keys"] = sorted(
        [key for key in keys if key["frame"] != frame]
        + [{"frame": frame, "uv": list(uv), "screen_anchor": screen_anchor,
            "yaw": closest.get("yaw", 0), "source": "operator"}], key=lambda key: key["frame"],
    )
    for item in project.get("guided_reviews", []):
        if not item["frame"] <= frame <= item.get("end_frame", item["frame"]):
            continue
        assisted_existing = entity_id is not None and item.get("a") == entity_id and item.get("reason") in {"base", "image_position"}
        assisted_missing = entity_id is None and item.get("code") == "person_missing"
        if assisted_existing or assisted_missing:
            item["decision"] = "confirm"
            item["operator_action"] = "screen_click"
    lower = max((key["frame"] for key in keys if key["frame"] < frame), default=shot["start"])
    upper = min((key["frame"] for key in keys if key["frame"] > frame), default=shot["end"])
    return lower, upper
