from __future__ import annotations

import argparse
from dataclasses import dataclass
from fractions import Fraction
import hashlib
from itertools import zip_longest
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from typing import Callable
from urllib.error import URLError
from urllib.request import urlopen
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

import av

from tracking import track_video


ROOT = Path(__file__).resolve().parent
DEFAULT_BLENDER = Path(r"D:\App\blender\blender.exe")
MODEL_NAME = "pose_landmarker_full_v1.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_full/float16/1/pose_landmarker_full.task"
)
MODEL_SHA256 = "5134a3aad27a58b93da0088d431f366da362b44e3ccfbe3462b3827a839011b1"

PALETTE_DEFAULTS = {
    "character": "#D63842",
    "environment": "#A9A9A9",
    "foreground": "#986C43",
    "near_prop": "#E1842B",
    "far_prop": "#C95B95",
    "light": "#F5F5F5",
    "special": "#784DB7",
    "head_mark": "#FFFFFF",
    "body_mark": "#FCF2C6",
}

Reporter = Callable[[str], None]


@dataclass(frozen=True)
class ConversionResult:
    archive: Path
    blend: Path
    comparison: Path
    review_ranges: int


def luminance(color: str) -> float:
    channels = [int(color[offset:offset + 2], 16) / 255 for offset in (1, 3, 5)]
    linear = [
        value / 12.92 if value <= 0.04045 else ((value + 0.055) / 1.055) ** 2.4
        for value in channels
    ]
    return sum(value * weight for value, weight in zip(linear, (0.2126, 0.7152, 0.0722)))


def contrast(a: str, b: str) -> float:
    dark, bright = sorted((luminance(a), luminance(b)))
    return (bright + 0.05) / (dark + 0.05)


def validate_palette(palette: dict[str, str]) -> None:
    if set(palette) != set(PALETTE_DEFAULTS):
        raise ValueError("配色项目不完整，请恢复默认配色后重试。")
    if not all(isinstance(value, str) and re.fullmatch(r"#[0-9a-fA-F]{6}", value) for value in palette.values()):
        raise ValueError("配色请使用 #RRGGBB 格式。")
    character = palette["character"]
    for key, label in (("head_mark", "头部朝向标记"), ("body_mark", "身体朝向标记")):
        if contrast(character, palette[key]) < 3:
            raise ValueError(f"{label}与人物主体色的对比不足。请选择更亮或更深的标记颜色。")
    if contrast(character, palette["environment"]) < 1.35:
        raise ValueError("人物与背景的亮度过于接近，请拉开两者的明暗差异。")
    labels = {"foreground": "前景", "near_prop": "近处交互物", "far_prop": "远处交互物", "special": "特殊目标"}
    region_colors = {"character": "人物", "environment": "背景", **labels}
    seen = {}
    for key, label in region_colors.items():
        color = palette[key].upper()
        if color in seen:
            raise ValueError(f"{label}与{seen[color]}使用了同一种颜色，请选择不同颜色。")
        seen[color] = label


def resolve_model(report: Reporter) -> Path:
    cache = Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "WhiteboxVideo"
    cache.mkdir(parents=True, exist_ok=True)
    model = cache / MODEL_NAME
    if model.is_file():
        with model.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() == MODEL_SHA256:
                return model

    report("正在下载 Google MediaPipe 姿态模型（首次运行）…")
    with tempfile.TemporaryDirectory(prefix="model-", dir=cache) as work:
        download = Path(work) / MODEL_NAME
        try:
            with urlopen(MODEL_URL, timeout=30) as response, download.open("wb") as stream:
                shutil.copyfileobj(response, stream)
        except (URLError, TimeoutError) as error:
            raise RuntimeError("姿态模型下载失败。请检查网络后重试。") from error
        with download.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != MODEL_SHA256:
                raise RuntimeError("姿态模型校验失败，请重新运行以下载完整模型。")
        os.replace(download, model)
    return model


def render_blender(
    blender: Path, request: Path, frame_count: int, report: Reporter, *, script: Path | None = None,
) -> None:
    script = script if script is not None else ROOT / "build_scene.py"
    command = [
        str(blender), "--background", "--factory-startup", "--disable-autoexec",
        "--python-exit-code", "1", "--python", str(script),
        "--", str(request),
    ]
    recent = []
    last_progress = 0
    with subprocess.Popen(
        command, cwd=str(request.parent), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        encoding="utf-8", errors="replace",
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    ) as process:
        for line in process.stdout:
            line = line.strip()
            if line:
                recent = (recent + [line])[-16:]
            match = re.search(r"Video append frame\s+(\d+)", line)
            if match:
                frame = int(match[1])
                if frame == frame_count or frame - last_progress >= max(1, frame_count // 20):
                    report(f"正在渲染白模 · {frame}/{frame_count} 帧")
                    last_progress = frame
        if process.wait():
            raise RuntimeError("Blender 生成或渲染失败。\n" + "\n".join(recent[-8:]))


def video_time(frame: av.VideoFrame) -> Fraction:
    if frame.pts is None or frame.time_base is None:
        raise ValueError("视频含有缺少时间戳的帧，无法制作准确的逐帧对比。")
    return frame.pts * frame.time_base


def mux_comparison(
    source: Path, whitebox: Path, output: Path, width: int, height: int,
    rate: Fraction, frame_count: int, report: Reporter,
) -> None:
    with (
        av.open(str(source)) as reference,
        av.open(str(whitebox)) as white,
        av.open(str(source)) as reference_audio,
        av.open(str(output), mode="w", options={"movflags": "+faststart"}) as movie,
    ):
        rendered = white.streams.video[0]
        if (
            rendered.codec_context.name != "h264"
            or rendered.width != width or rendered.height != height
            or rendered.average_rate != rate
        ):
            raise RuntimeError("Blender 输出的编码、尺寸或帧率与当前项目设置不一致。")
        video = movie.add_stream(
            "libx264", rate=rate,
            options={"preset": "fast", "crf": "18", "tune": "zerolatency", "bf": "0"},
        )
        video.width, video.height = width, height * 2
        video.pix_fmt = "yuv420p"
        input_audio = tuple(reference_audio.streams.audio)
        audio_outputs = {track.index: movie.add_stream_from_template(track) for track in input_audio}
        packets = (
            (packet for packet in reference_audio.demux(*input_audio) if packet.dts is not None)
            if input_audio else iter(())
        )
        pending = next(packets, None)
        time_step = 1 / rate
        count = 0
        start = None

        def copy_audio(packet: av.Packet) -> None:
            ticks = round(start / packet.time_base)
            if packet.pts is not None:
                packet.pts -= ticks
            packet.dts -= ticks
            packet.stream = audio_outputs[packet.stream.index]
            movie.mux(packet)

        for count, (original, blank) in enumerate(
            zip_longest(reference.decode(video=0), white.decode(video=0)), 1,
        ):
            if original is None or blank is None:
                raise RuntimeError(f"原片与白模视频的帧数不同（第 {count} 帧）。")
            moment = (count - 1) * time_step
            pts = video_time(original)
            if start is None:
                start = pts
            tolerance = max(original.time_base, blank.time_base)
            if abs(pts - start - video_time(blank)) > tolerance:
                raise RuntimeError(f"原片和白模在第 {count} 帧的时间戳不一致。")

            joined = av.VideoFrame(width, height * 2, "yuv420p")
            for plane, top, bottom in zip(
                joined.planes, original.reformat(format="yuv420p").planes,
                blank.reformat(format="yuv420p").planes, strict=True,
            ):
                payload = bytearray(plane.buffer_size)
                for block, offset in ((top, 0), (bottom, top.height)):
                    data = memoryview(block)
                    for row in range(block.height):
                        destination = (row + offset) * plane.line_size
                        origin = row * block.line_size
                        payload[destination:destination + block.width] = data[origin:origin + block.width]
                plane.update(payload)
            joined.pts, joined.time_base = count - 1, time_step
            movie.mux(video.encode(joined))
            while pending is not None and pending.dts * pending.time_base - start <= moment + time_step:
                copy_audio(pending)
                pending = next(packets, None)
            if count % 120 == 0:
                report(f"正在制作上下对比 · {count}/{frame_count} 帧")
        if count != frame_count:
            raise RuntimeError(f"对比视频实际有 {count} 帧，预期 {frame_count} 帧。")
        movie.mux(video.encode(None))
        while pending is not None:
            copy_audio(pending)
            pending = next(packets, None)

    with av.open(str(output)) as media:
        compare = media.streams.video[0]
        if (
            len(media.streams.audio) != len(input_audio) or compare.codec_context.name != "h264"
            or (compare.width, compare.height) != (width, height * 2)
            or compare.average_rate != rate or compare.frames != frame_count
        ):
            raise RuntimeError("上下对比输出的帧数、音轨或编码校验失败。")


def run_conversion(
    source: Path, output_dir: Path, blender: Path, palette: dict[str, str], report: Reporter,
) -> ConversionResult:
    source, output_dir, blender = (Path(path).expanduser().resolve() for path in (source, output_dir, blender))
    palette = dict(palette)
    validate_palette(palette)
    if source.suffix.lower() != ".mp4" or not source.is_file():
        raise ValueError("请选择存在的 MP4 原视频。")
    if not blender.is_file():
        raise ValueError("请选择有效的 Blender 程序文件（blender.exe）。")
    destination = output_dir / f"{source.stem} 白模交付"
    if destination.exists():
        raise FileExistsError(f"交付目录已存在。请选择其他输出位置。\n{destination}")

    output_dir.mkdir(parents=True, exist_ok=True)
    model = resolve_model(report)
    with tempfile.TemporaryDirectory(prefix=".whitebox-", dir=output_dir) as staging:
        intermediate = Path(staging)
        delivery = intermediate / destination.name
        delivery.mkdir()
        original = delivery / f"{source.stem}.mp4"
        editable = delivery / f"{source.stem}.blend"
        whitebox = delivery / f"{source.stem}白模.mp4"
        comparison = delivery / f"{source.stem}对比.mp4"
        archive = delivery / f"{source.stem}.zip"
        report("正在读取原视频和生成单人姿态初稿…")
        shutil.copyfile(source, original)
        track = track_video(original, model, report)
        if not any(frame is not None for frame in track["frames"]):
            raise ValueError("这段视频没有识别出可用人物。请试一段单人、全身清晰可见的镜头。")
        width, height = track["width"], track["height"]
        if width % 2 or height % 2:
            raise ValueError("H.264 交付需要偶数像素宽高。请先准备分辨率为偶数的原片。")

        request = intermediate / "blender.json"
        request.write_text(
            json.dumps({
                "output_blend": str(editable),
                "render_video": str(whitebox),
                "reference_video": original.name,
                "track": track,
                "palette": palette,
            }, ensure_ascii=False, allow_nan=False),
            encoding="utf-8",
        )
        report("正在写入 Blender 工程与配色，随后开始渲染…")
        frame_count = len(track["frames"])
        render_blender(blender, request, frame_count, report)
        if not editable.is_file() or not whitebox.is_file():
            raise RuntimeError("Blender 未生成预期的工程和视频。")

        report("正在合成上下对比并保留原片音轨…")
        rate = Fraction(track["fps_numerator"], track["fps_denominator"])
        mux_comparison(original, whitebox, comparison, width, height, rate, frame_count, report)
        review_ranges = track["review"]
        (delivery / "复核.json").write_text(
            json.dumps({
                "项目": source.stem, "模式": "固定机位、单人初稿",
                "帧号": "从 1 开始，区间包含首尾帧",
                "复核项目": ["头部和身体朝向", "出入画与接触", "人物与场景的空间关系"],
                "区间": review_ranges,
            }, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        report("正在打包并校验交付文件…")
        with ZipFile(archive, "w", compression=ZIP_STORED) as package:
            for item in (original, whitebox, comparison, editable):
                compression = ZIP_DEFLATED if item == editable else ZIP_STORED
                package.write(item, f"{source.stem}/{item.name}", compress_type=compression)
        with ZipFile(archive) as package:
            bad_entry = package.testzip()
            if bad_entry:
                raise RuntimeError(f"交付包校验失败：{bad_entry}")
        delivery.rename(destination)

    return ConversionResult(
        archive=destination / archive.name,
        blend=destination / editable.name,
        comparison=destination / comparison.name,
        review_ranges=len(review_ranges),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="将固定机位、单人 MP4 生成 Blender 白模初稿")
    parser.add_argument("source", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--blender", type=Path, default=DEFAULT_BLENDER)
    args = parser.parse_args()
    result = run_conversion(args.source, args.output_dir, args.blender, PALETTE_DEFAULTS, print)
    print(result.archive)


if __name__ == "__main__":
    main()
