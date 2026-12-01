"""Video import, shot editing, project persistence and Blender delivery."""

from __future__ import annotations

from bisect import bisect_left
from copy import deepcopy
from fractions import Fraction
from functools import lru_cache
import json
import os
from pathlib import Path
import tempfile
from typing import Callable
from uuid import uuid4
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

import av
import cv2
import numpy as np
from PIL import Image

from workflow import DEFAULT_BLENDER, mux_comparison, render_blender


VERSION = 1
ROOT = Path(__file__).resolve().parent
SOLUTION_SCRIPT = ROOT / "build_spatial_scene.py"


def image_section(frame: av.VideoFrame, crop_top: bool, comparison: bool = False) -> Image.Image:
    image = frame.to_image()
    if crop_top:
        half = image.height // 2
        return image.crop((0, half if comparison else 0, image.width, image.height if comparison else half))
    return image


def shot_boundaries(images: list[np.ndarray]) -> list[int]:
    if len(images) < 2:
        return []
    diffs = [
        float(np.abs(before.astype(np.float32) - after).mean())
        for before, after in zip(images, images[1:])
    ]
    detector = cv2.ORB_create(nfeatures=420, fastThreshold=12)
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    cuts = []
    for index, strength in enumerate(diffs):
        if strength < 17:
            continue
        context = diffs[max(0, index - 5):index] + diffs[index + 1:index + 6]
        if context and strength < 1.75 * max(4.0, float(np.median(context))):
            continue
        # An isolated jump is stronger evidence of a cut than the middle of
        # an already-moving sequence, which can be a fast foreground object.
        earlier = diffs[max(0, index - 2):index]
        later = diffs[index + 1:index + 3]
        if earlier and later and min(max(earlier), max(later)) > strength * 0.5:
            continue
        before, after = (cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) for image in images[index:index + 2])
        p0, d0 = detector.detectAndCompute(before, None)
        p1, d1 = detector.detectAndCompute(after, None)
        if d0 is not None and d1 is not None:
            matches = [a for pair in matcher.knnMatch(d0, d1, k=2) if len(pair) == 2
                       for a, b in (pair,) if a.distance < 0.74 * b.distance]
            if len(matches) >= 10:
                a = np.float32([p0[m.queryIdx].pt for m in matches])
                b = np.float32([p1[m.trainIdx].pt for m in matches])
                _, inliers = cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC, ransacReprojThreshold=2.5)
                if inliers is not None:
                    points = a[inliers.ravel().astype(bool)]
                    if len(points) >= 10 and np.ptp(points[:, 0]) > before.shape[1] * .27:
                        continue
        cuts.append(index + 1)
    return cuts


def make_shots(cuts: list[int], frame_count: int) -> list[dict]:
    bounds = [0, *sorted(set(cuts)), frame_count]
    return [
        {"id": f"S{index:02d}", "start": start, "end": end - 1, "calibrations": []}
        for index, (start, end) in enumerate(zip(bounds, bounds[1:]), 1)
    ]


def create_project(source: Path, crop_top: bool) -> dict:
    source = Path(source).expanduser().resolve()
    if not source.is_file() or source.suffix.lower() != ".mp4":
        raise ValueError("请选择存在的 MP4 视频。")
    timestamps, previews = [], []
    with av.open(str(source)) as media:
        if not media.streams.video:
            raise ValueError("文件里没有视频画面。")
        stream = media.streams.video[0]
        rate = stream.average_rate
        if not rate or stream.sample_aspect_ratio not in (None, 0, 1):
            raise ValueError("请导入帧率明确、使用方形像素的 MP4。")
        origin = None
        stream_base = stream.time_base
        width, source_height = stream.width, stream.height
        height = source_height // 2 if crop_top else source_height
        if width % 2 or height % 2 or (crop_top and source_height % 2):
            raise ValueError("分析画幅的宽高都需要是偶数。")
        down_h = max(45, round(192 * height / width))
        for index, frame in enumerate(media.decode(stream)):
            if frame.pts is None or frame.is_corrupt or getattr(frame, "rotation", 0):
                raise ValueError(f"第 {index + 1} 帧无法按原始方向和时间读取。请先重新导出片段。")
            if (frame.width, frame.height) != (width, source_height):
                raise ValueError("片内分辨率变化，请先转成统一分辨率。")
            pts = frame.pts * frame.time_base
            if origin is None:
                origin = pts
            tolerance = max(Fraction(1, 1000), stream_base)
            if timestamps and (pts <= timestamps[-1] * stream_base or abs(pts-origin-index/rate) > tolerance):
                raise ValueError("这段视频的帧间隔不固定，请转为固定帧率的 MP4。")
            timestamps.append(round(pts / stream_base))
            previews.append(np.asarray(image_section(frame, crop_top).resize((192, down_h), Image.Resampling.BILINEAR)))
    if not timestamps:
        raise ValueError("视频没有可读帧。")
    cuts = shot_boundaries(previews)
    return {
        "version": VERSION, "source": str(source), "crop_top": bool(crop_top),
        "width": width, "height": height, "frame_count": len(timestamps),
        "fps_numerator": rate.numerator, "fps_denominator": rate.denominator,
        "time_base_numerator": stream_base.numerator, "time_base_denominator": stream_base.denominator,
        "frame_pts": timestamps,
        "ground_width": 5.0, "ground_depth": 5.0,
        "shots": make_shots(cuts, len(timestamps)), "entities": [], "relations": [],
    }


def _check_project(project: dict) -> None:
    if project.get("version") != VERSION:
        raise ValueError("工程版本不受支持。")
    length = project.get("frame_count", 0)
    if length < 1 or len(project.get("frame_pts", [])) != length:
        raise ValueError("工程缺少视频帧索引。")
    position = 0
    shot_ids = set()
    for shot in project.get("shots", []):
        first, last = shot["start"], shot["end"]
        if first != position or not first <= last < length or shot["id"] in shot_ids:
            raise ValueError("镜头必须唯一、连续，并完整覆盖时间轴。")
        shot_ids.add(shot["id"])
        position = last + 1
    if position != length:
        raise ValueError("镜头列表没有覆盖视频时间轴。")
    entity_ids = [entity["id"] for entity in project.get("entities", [])]
    if len(entity_ids) != len(set(entity_ids)):
        raise ValueError("工程含重复实体 ID。")
    for relation in project.get("relations", []):
        if relation["a"] not in entity_ids or relation["b"] not in entity_ids:
            raise ValueError("关系引用了已经不存在的实体。")
        if not 0 <= relation["start"] <= relation["end"] < length:
            raise ValueError("关系区间超出视频时间轴。")


def split_shot(project: dict, frame: int) -> None:
    for index, shot in enumerate(project["shots"]):
        if shot["start"] < frame <= shot["end"]:
            keys = shot["calibrations"]
            new_shot = {
                "id": f"S-{uuid4().hex[:6]}", "start": frame, "end": shot["end"],
                "calibrations": [key for key in keys if key["frame"] >= frame],
            }
            shot["end"] = frame - 1
            shot["calibrations"] = [key for key in keys if key["frame"] < frame]
            project["shots"].insert(index + 1, new_shot)
            return
    raise ValueError("请把播放头放在镜头内部，再从这一帧拆分。")


def merge_shot(project: dict, frame: int) -> None:
    for index, shot in enumerate(project["shots"]):
        if shot["start"] <= frame <= shot["end"]:
            if index == 0:
                break
            parent = project["shots"][index - 1]
            parent["end"] = shot["end"]
            parent["calibrations"].extend(shot["calibrations"])
            del project["shots"][index]
            return
    raise ValueError("当前镜头前面没有可合并的镜头。")


def save_project(project: dict, path: Path) -> None:
    _check_project(project)
    path = Path(path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    data = deepcopy(project)
    try:
        data["source"] = os.path.relpath(Path(project["source"]).resolve(), path.parent)
    except ValueError:
        data["source"] = str(Path(project["source"]).resolve())
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def load_project(path: Path) -> dict:
    path = Path(path).resolve()
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    _check_project(data)
    data["source"] = str((path.parent / data["source"]).resolve())
    if not Path(data["source"]).is_file():
        raise FileNotFoundError(f"工程关联的原片路径不可用。\n{data['source']}")
    return data


@lru_cache(maxsize=36)
def _frame_at(source: str, version: int, target: int, crop: bool, comparison: bool) -> Image.Image:
    with av.open(source) as media:
        stream = media.streams.video[0]
        media.seek(target, stream=stream, backward=True, any_frame=False)
        for frame in media.decode(stream):
            if frame.pts == target:
                return image_section(frame, crop, comparison)
            if frame.pts is not None and frame.pts > target:
                break
    raise ValueError("找不到原片中对应的帧。请检查原片是否被更换。")


def read_frame(project: dict, frame: int, comparison: bool = False) -> Image.Image:
    if not 0 <= frame < project["frame_count"]:
        raise IndexError("帧号超出视频范围。")
    source = Path(project["source"])
    return _frame_at(str(source), source.stat().st_mtime_ns, project["frame_pts"][frame],
                     project["crop_top"], bool(comparison)).copy()


def trace_anchor(project: dict, frame: int, uv: tuple[float, float]) -> list[dict]:
    """Follow a manually identified image point until its evidence degrades or the shot ends."""
    shot = next(s for s in project["shots"] if s["start"] <= frame <= s["end"])
    width, height = project["width"], project["height"]
    previous = cv2.cvtColor(np.asarray(read_frame(project, frame)), cv2.COLOR_RGB2GRAY)
    point = np.float32([[[uv[0] * width, uv[1] * height]]])
    result = []
    for cursor in range(frame + 1, min(frame + 90, shot["end"]) + 1):
        current = cv2.cvtColor(np.asarray(read_frame(project, cursor)), cv2.COLOR_RGB2GRAY)
        new, status, error = cv2.calcOpticalFlowPyrLK(previous, current, point, None)
        if new is None or not status[0, 0] or error[0, 0] > 28:
            break
        back, reverse_status, _ = cv2.calcOpticalFlowPyrLK(current, previous, new, None)
        if back is None or not reverse_status[0, 0] or np.linalg.norm(back - point) > 1.8:
            break
        x, y = map(float, new[0, 0])
        if not 0 <= x < width or not 0 <= y < height:
            break
        result.append({"frame": cursor, "uv": [x / width, y / height]})
        previous, point = current, new
    return result


def _source_plate(project: dict, destination: Path) -> None:
    source = Path(project["source"])
    if not project["crop_top"]:
        from shutil import copyfile
        copyfile(source, destination)
        return
    rate = Fraction(project["fps_numerator"], project["fps_denominator"])
    with (
        av.open(str(source)) as movie,
        av.open(str(source)) as audio_source,
        av.open(str(destination), "w", options={"movflags": "+faststart"}) as out,
    ):
        video = out.add_stream("libx264", rate=rate, options={"preset": "fast", "crf": "17", "tune": "zerolatency"})
        video.width, video.height = project["width"], project["height"]
        video.pix_fmt = "yuv420p"
        audio_streams = tuple(audio_source.streams.audio)
        targets = {stream.index: out.add_stream_from_template(stream) for stream in audio_streams}
        packets = (p for p in audio_source.demux(*audio_streams) if p.dts is not None) if audio_streams else iter(())
        pending = next(packets, None)
        time_base = Fraction(project["time_base_numerator"], project["time_base_denominator"])
        start = project["frame_pts"][0] * time_base

        def mux_audio(packet):
            offset = round(start / packet.time_base)
            if packet.pts is not None:
                packet.pts -= offset
            packet.dts -= offset
            packet.stream = targets[packet.stream.index]
            out.mux(packet)

        count = 0
        for count, frame in enumerate(movie.decode(video=0), 1):
            picture = av.VideoFrame.from_image(image_section(frame, True))
            picture.pts, picture.time_base = count - 1, 1 / rate
            out.mux(video.encode(picture))
            while pending is not None and pending.dts * pending.time_base - start <= count / rate:
                mux_audio(pending)
                pending = next(packets, None)
        if count != project["frame_count"]:
            raise ValueError("原片帧数在创建工程后发生了变化。")
        out.mux(video.encode(None))
        while pending is not None:
            mux_audio(pending)
            pending = next(packets, None)


def export_project(
    project: dict, solution: dict, output_dir: Path, blender: Path, render: bool,
    report: Callable[[str], None],
) -> Path:
    _check_project(project)
    if len(solution.get("cameras", [])) != project["frame_count"]:
        raise ValueError("请先完整求解工程再导出。")
    if not any(any(frames) for frames in solution.get("entities", {}).values()):
        raise ValueError("尚未放置人物、道具或场景物体。请至少添加一个带位置的对象。")
    output_dir, blender = Path(output_dir).expanduser().resolve(), Path(blender).expanduser().resolve()
    if not blender.is_file():
        raise ValueError("请选择 Blender 程序文件。")
    name = Path(project["source"]).stem
    destination = output_dir / f"{name} 空间交付"
    if destination.exists():
        raise FileExistsError(f"交付目录已存在，请更换输出目录。\n{destination}")
    output_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".spatial-", dir=output_dir) as temp:
        job = Path(temp)
        deliver = job / destination.name
        deliver.mkdir()
        original, blend = deliver / f"{name}.mp4", deliver / f"{name}.blend"
        whitebox, comparison = deliver / f"{name}白模.mp4", deliver / f"{name}对比.mp4"
        archive = deliver / f"{name}.zip"
        report("正在准备原片画幅与音轨…")
        _source_plate(project, original)
        request = job / "spatial.json"
        request.write_text(json.dumps({
            "output_blend": str(blend), "render_video": str(whitebox) if render else None,
            "reference_video": str(original), "project": project, "solution": solution,
        }, ensure_ascii=False, allow_nan=False), encoding="utf-8")
        report("正在生成共享空间的 Blender 工程…")
        render_blender(blender, request, project["frame_count"], report, script=SOLUTION_SCRIPT)
        if not blend.is_file() or (render and not whitebox.is_file()):
            raise RuntimeError("Blender 没有生成要求的输出文件。")

        (deliver / "复核.json").write_text(json.dumps({
            "frame_numbering": "0-based source indices; add one for Blender timeline",
            "review": solution.get("review", []), "relations": project["relations"],
            "guided_reviews": project.get("guided_reviews", []),
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        if render:
            report("正在生成逐帧对比并保留原片音轨…")
            rate = Fraction(project["fps_numerator"], project["fps_denominator"])
            mux_comparison(original, whitebox, comparison, project["width"], project["height"],
                           rate, project["frame_count"], report)
            report("正在打包四件套…")
            with ZipFile(archive, "w", compression=ZIP_STORED) as bundle:
                for item in (original, whitebox, comparison, blend):
                    bundle.write(item, f"{name}/{item.name}",
                                 compress_type=ZIP_DEFLATED if item == blend else ZIP_STORED)
            with ZipFile(archive) as bundle:
                bad_entry = bundle.testzip()
                if bad_entry:
                    raise RuntimeError(f"发现损坏的 ZIP 文件：{bad_entry}")
        deliver.rename(destination)
    return destination / (archive.name if render else blend.name)
