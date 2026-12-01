"""Blender external script for a still preview drawn by the shared exporter."""
import json
from pathlib import Path
import sys

import bpy

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_spatial_scene import main

request = json.loads(Path(sys.argv[sys.argv.index("--") + 1]).read_text(encoding="utf-8"))
main(request)
scene = bpy.context.scene
scene.frame_set(1)
scene.render.image_settings.media_type = "IMAGE"
scene.render.image_settings.file_format = "PNG"
scene.render.resolution_percentage = 75
scene.eevee.taa_render_samples = 24
scene.render.filepath = request["preview"]
bpy.ops.render.render(write_still=True)
