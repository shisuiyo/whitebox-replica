"""Export a solved shared-space scene as a native Blender project."""

import json
import math
import os
import sys
from pathlib import Path

import bpy
from mathutils import Quaternion

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_scene import (  # noqa: E402 - Blender doesn't add this script's directory.
    add_light,
    configure_render,
    create_materials,
    linear_color,
    make_collection,
)
from spatial_actor import animate_actor, create_actor  # noqa: E402


DEFAULT_PALETTE = {
    "character": "#D63842",
    "environment": "#A9A9A9",
    "foreground": "#986C43",
    "near_prop": "#E1842B",
    "far_prop": "#C95B95",
    "light": "#F5F5F5",
    "special": "#784DB7",
    "head_mark": "#111820",
    "body_mark": "#181D24",
}
RELATION_NAMES = {"front": "前后", "support": "承托", "follow": "跟随", "contact": "接触"}


def add_object(collection, name, data=None, parent=None):
    obj = bpy.data.objects.new(name, data)
    collection.objects.link(obj)
    obj.parent = parent
    return obj


def mesh_object(collection, name, vertices, faces, material, parent=None):
    mesh = bpy.data.meshes.new(f"{name} Mesh")
    mesh.from_pydata(vertices, [], faces)
    mesh.update()
    mesh.materials.append(material)
    return add_object(collection, name, mesh, parent)


def box(collection, name, size, material):
    half_x, half_y, top = size[0] / 2, size[1] / 2, size[2]
    vertices = [(-half_x, -half_y, 0), (half_x, -half_y, 0), (half_x, half_y, 0), (-half_x, half_y, 0),
                (-half_x, -half_y, top), (half_x, -half_y, top), (half_x, half_y, top), (-half_x, half_y, top)]
    faces = [(3, 2, 1, 0), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    return mesh_object(collection, name, vertices, faces, material)


def entity_material(entity, base_material):
    material = base_material.copy()
    material.name = f"{entity['name']} 材质"
    color = (*linear_color(entity["color"]), 1.0)
    material.diffuse_color = color
    material.node_tree.nodes.get("Principled BSDF").inputs["Base Color"].default_value = color
    return material


def setup_ground(scene, environment, project, material):
    half_width = project["ground_width"] / 2
    depth = project["ground_depth"]
    margin = min(half_width, depth) * 0.30
    edge_x = half_width + margin
    ground = mesh_object(environment, "Ground",
                         [(-edge_x, -margin, 0), (edge_x, -margin, 0),
                          (edge_x, depth + margin, 0), (-edge_x, depth + margin, 0)], [(0, 1, 2, 3)], material)
    ground["Spatial Entity Kind"] = "ground"
    ground["Calibration Bounds XY"] = [-half_width, half_width, 0.0, depth]
    if "guided_status" in project:
        # Keep the editing reference but do not show an invented floor in the draft.
        for shot in project["shots"]:
            hidden = not bool(shot.get("calibrations"))
            ground.hide_render = hidden
            ground.hide_viewport = hidden
            for flag in ("hide_render", "hide_viewport"):
                ground.keyframe_insert(data_path=flag, frame=shot["start"] + 1)
    world = scene.world or bpy.data.worlds.new("Spatial World")
    scene.world = world
    if world.node_tree is None:
        world.use_nodes = True
    world.node_tree.nodes.get("Background").inputs["Color"].default_value = material.diffuse_color
    world.color = material.diffuse_color[:3]


def project_relative(path, project_directory):
    try:
        return "//" + Path(os.path.relpath(path, project_directory)).as_posix()
    except ValueError:  # Windows drives without a common relative path.
        return str(path)


def load_reference(scene, path, project_directory):
    path = (project_directory / path).resolve()
    clip = bpy.data.movieclips.load(str(path))
    clip.filepath = project_relative(path, project_directory)
    scene["Reference Source"] = clip.filepath
    return clip


def setup_cameras(scene, collection, project, frames, reference):
    for shot in project["shots"]:
        name = f"Camera {shot['id']}"
        data = bpy.data.cameras.new(name)
        data.type = "PERSP"
        data.sensor_fit = "HORIZONTAL"
        data.sensor_width = 36.0
        data.clip_start = 0.015
        data.clip_end = 500.0
        camera = add_object(collection, name, data)
        camera.rotation_mode = "QUATERNION"
        camera["Shot ID"] = shot["id"]
        if reference is not None:
            image = data.background_images.new()
            image.source = "MOVIE_CLIP"
            image.clip = reference
            image.display_depth = "FRONT"
            image.frame_method = "FIT"
            image.alpha = 0.32
            data.show_background_images = False

        marker = scene.timeline_markers.new(f"镜头 {shot['id']}", frame=shot["start"] + 1)
        marker.camera = camera
        previous = None
        for frame in range(shot["start"], shot["end"] + 1):
            state = frames[frame]
            rotation = Quaternion(state["rotation"]).normalized()
            if previous is not None:
                rotation.make_compatible(previous)
            previous = rotation
            camera.location = state["position"]
            camera.rotation_quaternion = rotation
            data.lens = state["focal_px"] * data.sensor_width / project["width"]
            camera.keyframe_insert(data_path="location", frame=frame + 1)
            camera.keyframe_insert(data_path="rotation_quaternion", frame=frame + 1)
            data.keyframe_insert(data_path="lens", frame=frame + 1)
    scene.camera = min(scene.timeline_markers, key=lambda marker: marker.frame).camera


def marker_for(character_material, material, alternatives):
    weights = (0.2126, 0.7152, 0.0722)
    body_light = sum(channel * weight for channel, weight in zip(character_material.diffuse_color, weights))

    def contrast(rgb):
        mark_light = sum(channel * weight for channel, weight in zip(rgb, weights))
        dark, bright = sorted((body_light, mark_light))
        return (bright + 0.05) / (dark + 0.05)

    if contrast(material.diffuse_color) >= 3:
        return material
    hex_color = max(alternatives, key=lambda color: contrast(linear_color(color)))
    name = f"{material.name} {hex_color}"
    existing = bpy.data.materials.get(name)
    if existing is not None:
        return existing
    adjusted = material.copy()
    adjusted.name = name
    adjusted.diffuse_color = (*linear_color(hex_color), 1.0)
    adjusted.node_tree.nodes.get("Principled BSDF").inputs["Base Color"].default_value = adjusted.diffuse_color
    return adjusted


def build_entity(entity, collections, materials):
    kind = entity["kind"]
    collection = collections[kind]
    name = entity["name"]
    material = entity_material(entity, materials["character"])
    if kind == "person":
        head_mark = marker_for(material, materials["head_mark"], ("#103145", "#D7FDFF"))
        body_mark = marker_for(material, materials["body_mark"], ("#482B14", "#FFF3CB"))
        root, actor, objects = create_actor(entity, collection, material, head_mark, body_mark)
    else:
        root = box(collection, name, entity["size"], material)
        actor, objects = None, [root]
    root["Spatial Entity ID"] = entity["id"]
    root["Spatial Entity Kind"] = kind
    root["Base Size"] = entity["size"]
    return root, actor, objects


def bake_entity(entity, objects, states):
    root, actor, parts_for_visibility = objects
    root.rotation_mode = "XYZ"
    if entity["kind"] == "prop":
        root.rotation_euler.y = math.radians(entity.get("tilt", 0))
    prior_visible = None
    animated_tilt = entity["kind"] == "prop" and any(state is not None and "tilt" in state for state in states)
    for frame, state in enumerate(states, start=1):
        visible = state is not None
        if visible != prior_visible:
            for obj in parts_for_visibility:
                obj.hide_viewport = not visible
                obj.hide_render = not visible
                obj.keyframe_insert(data_path="hide_viewport", frame=frame)
                obj.keyframe_insert(data_path="hide_render", frame=frame)
        prior_visible = visible
        if not visible:
            continue
        root.location = state["position"]
        yaw = math.radians(state["yaw"])
        root.rotation_euler.z += (yaw - root.rotation_euler.z + math.pi) % math.tau - math.pi
        root.keyframe_insert(data_path="location", frame=frame)
        root.keyframe_insert(data_path="rotation_euler", index=2, frame=frame)
        if animated_tilt:
            root.rotation_euler.y = math.radians(state.get("tilt", entity.get("tilt", 0)))
            root.keyframe_insert(data_path="rotation_euler", index=1, frame=frame)
        if actor is not None:
            animate_actor(actor, state, frame)


def annotate(scene, project, solution):
    relations = project["relations"]
    entity_names = {entity["id"]: entity["name"] for entity in project["entities"]}
    scene["Spatial Relationships"] = json.dumps(relations, ensure_ascii=False)
    scene["Spatial Review"] = json.dumps(solution.get("review", []), ensure_ascii=False)
    scene["Spatial Shots"] = json.dumps(project["shots"], ensure_ascii=False)
    scene["Coordinate System"] = "X right, Y back, Z up. Project frame zero is Blender frame one."
    for relation in relations:
        if relation["status"] == "confirmed":
            category = RELATION_NAMES[relation["kind"]]
            a, b = (entity_names.get(relation[key], relation[key]) for key in ("a", "b"))
            scene.timeline_markers.new(f"已确认 {category} {a}→{b}", frame=relation["start"] + 1)
    review_markers = {}
    for review in solution.get("review", []):
        review_markers.setdefault(review["frame"], review["message"])
    for frame in sorted(review_markers)[:200]:
        scene.timeline_markers.new(f"复核 {review_markers[frame]}", frame=frame + 1)


def main(request):
    project, solution = request["project"], request["solution"]
    blend = Path(request["output_blend"]).resolve()
    video = Path(request["render_video"]).resolve() if request.get("render_video") else None
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.name = "Shared White Model"

    palette = {**DEFAULT_PALETTE, **project.get("palette", {}), **request.get("palette", {})}
    materials = create_materials(palette)
    for material in materials.values():
        material.use_fake_user = True
    environment = make_collection(scene, "Environment")
    camera_collection = make_collection(scene, "Camera")
    lights = make_collection(scene, "Lights")
    characters = make_collection(scene, "Character")
    props = make_collection(scene, "Props")
    collections = {"person": characters, "prop": props, "surface": props, "wall": environment}
    setup_ground(scene, environment, project, materials["environment"])
    add_light(lights, "Key Light", (-4.5, -5.0, 7.0), 900, 5.5, color=linear_color(palette["light"]))
    add_light(lights, "Fill Light", (4.5, -2.7, 5.5), 430, 5.5)
    add_light(lights, "Rim Light", (1.4, 5.0, 6.5), 620, 4.5)

    reference = None
    if request.get("reference_video"):
        reference = load_reference(scene, Path(request["reference_video"]), blend.parent)
    setup_cameras(scene, camera_collection, project, solution["cameras"], reference)
    for entity in project["entities"]:
        objects = build_entity(entity, collections, materials)
        bake_entity(entity, objects, solution["entities"][entity["id"]])
    annotate(scene, project, solution)

    frame_rate = project["fps_numerator"] / project["fps_denominator"]
    configure_render(scene, {**project, "frames": range(project["frame_count"])}, frame_rate)
    scene.frame_set(min(max(int(project.get("entry_frame", 0)) + 1, 1), scene.frame_end))
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type == "VIEW_3D":
                area.spaces.active.region_3d.view_perspective = "CAMERA"
                area.spaces.active.shading.color_type = "MATERIAL"
    scene.render.filepath = project_relative(video, blend.parent) if video is not None else "//白模B视频.mp4"
    bpy.ops.wm.save_as_mainfile(filepath=str(blend), relative_remap=False)
    if video is not None:
        scene.render.filepath = str(video)
        result = bpy.ops.render.render(animation=True)
        if "FINISHED" not in result or not video.is_file() or video.stat().st_size == 0:
            raise RuntimeError(f"Blender 没有生成预期的视频：{video}")


if __name__ == "__main__":
    request_path = Path(sys.argv[sys.argv.index("--") + 1])
    main(json.loads(request_path.read_text(encoding="utf-8")))
