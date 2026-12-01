"""Turn a tracked person into a native Blender scene and render it in background mode."""

import json
import math
import statistics
import sys
from pathlib import Path

import bpy
from mathutils import Matrix, Vector


UP = Vector((0.0, 0.0, 1.0))
FRONT = Vector((0.0, -1.0, 0.0))
MIN_VISIBILITY = 0.45
PALETTE_LABELS = {
    "character": "角色",
    "environment": "背景",
    "foreground": "前景",
    "near_prop": "近处交互物",
    "far_prop": "远处交互物",
    "light": "灯光",
    "special": "特殊物体",
    "head_mark": "头部朝向条",
    "body_mark": "身体朝向条",
}


def unit(vector, fallback):
    return vector.normalized() if vector.length_squared > 1e-8 else fallback.copy()


def local_frame(up, forward):
    up = unit(up, UP)
    side = up.cross(forward)
    if side.length_squared < 1e-8:
        side = up.cross(FRONT)
    if side.length_squared < 1e-8:
        side = up.cross(Vector((1.0, 0.0, 0.0)))
    side.normalize()
    back = up.cross(side)
    return Matrix((side, back, up)).transposed().to_quaternion()


def linear_color(hex_color):
    rgb = [int(hex_color[index:index + 2], 16) / 255 for index in (1, 3, 5)]
    return tuple(channel / 12.92 if channel <= 0.04045 else ((channel + 0.055) / 1.055) ** 2.4
                 for channel in rgb)


def create_materials(palette):
    materials = {}
    for role, label in PALETTE_LABELS.items():
        color = (*linear_color(palette[role]), 1.0)
        material = bpy.data.materials.new(label)
        material.diffuse_color = color
        if material.node_tree is None:
            material.use_nodes = True
        surface = material.node_tree.nodes.get("Principled BSDF")
        surface.inputs["Base Color"].default_value = color
        surface.inputs["Roughness"].default_value = 0.8
        surface.inputs["Specular IOR Level"].default_value = 0.24
        materials[role] = material
    return materials


def make_collection(scene, name):
    collection = bpy.data.collections.new(name)
    scene.collection.children.link(collection)
    return collection


def make_shape(collection, name, rings, color, marker=None, stripe_rings=(), stripe_width=0):
    """Create one capped solid with a stripe assigned to front faces of the same mesh."""
    sides = 32 if marker else 20
    vertices = []
    faces = []
    stripe_faces = []
    for z, x_radius, y_radius in rings:
        for side in range(sides):
            angle = -math.pi / 2 + (side - sides / 2) * math.tau / sides
            vertices.append((x_radius * math.cos(angle), y_radius * math.sin(angle), z))

    for ring_index in range(len(rings) - 1):
        bottom = ring_index * sides
        top = bottom + sides
        for side in range(sides):
            next_side = (side + 1) % sides
            if ring_index in stripe_rings and abs(side + 0.5 - sides / 2) < stripe_width:
                stripe_faces.append(len(faces))
            faces.append((bottom + side, bottom + next_side, top + next_side, top + side))

    faces.extend([tuple(reversed(range(sides))), tuple(range(top, top + sides))])
    mesh = bpy.data.meshes.new(f"{name} Mesh")
    mesh.from_pydata(vertices, [], faces)
    mesh.update()
    mesh.materials.append(color)
    if marker:
        mesh.materials.append(marker)
        for index in stripe_faces:
            mesh.polygons[index].material_index = 1
    for polygon in mesh.polygons[:-2]:
        polygon.use_smooth = True

    obj = bpy.data.objects.new(name, mesh)
    collection.objects.link(obj)
    obj.rotation_mode = "QUATERNION"
    return obj


def ellipsoid(collection, name, radii, material, marker=None):
    radii_x, radii_y, radii_z = radii
    rings = []
    for step in range(15):
        angle = (step / 14 - 0.5) * (math.pi - 0.035)
        rings.append((math.sin(angle) * radii_z, math.cos(angle) * radii_x, math.cos(angle) * radii_y))
    return make_shape(collection, name, rings, material, marker, range(3, 12), 2)


def segment(collection, name, radius, length, material, lower_ratio):
    # The long axis is local Z. Rounded ends meet the neighboring segments at the joints.
    rings = [
        (-length / 2 - radius * 0.32, radius * lower_ratio * 0.30, radius * lower_ratio * 0.30),
        (-length / 2, radius * lower_ratio, radius * lower_ratio),
        (-length * 0.25, radius * (lower_ratio + 0.15), radius * (lower_ratio + 0.15)),
        (length * 0.15, radius, radius),
        (length / 2, radius * 0.83, radius * 0.83),
        (length / 2 + radius * 0.37, radius * 0.27, radius * 0.27),
    ]
    return make_shape(collection, name, rings, material)


def prepare_motion(frames, frame_rate):
    parsed = []
    for frame in frames:
        if frame is None:
            parsed.append(None)
            continue
        parsed.append({
            "joints": [Vector(point) for point in frame["joints"]],
            "visibility": frame["visibility"],
            "body_forward": unit(Vector(frame["body_forward"]), FRONT),
            "head_forward": unit(Vector(frame["head_forward"]), FRONT),
        })

    detected = [index for index, frame in enumerate(parsed) if frame is not None]
    if not detected:
        raise ValueError("没有可用于建立白模的角色追踪帧。")

    max_gap = max(1, round(frame_rate * 0.16))
    for left, right in zip(detected, detected[1:]):
        if right - left - 1 > max_gap:
            continue
        first, last = parsed[left], parsed[right]
        for index in range(left + 1, right):
            weight = (index - left) / (right - left)
            parsed[index] = {
                "joints": [a.lerp(b, weight) for a, b in zip(first["joints"], last["joints"])],
                "visibility": [min(a, b) for a, b in zip(first["visibility"], last["visibility"])],
                "body_forward": unit(first["body_forward"].lerp(last["body_forward"], weight),
                                     first["body_forward"]),
                "head_forward": unit(first["head_forward"].lerp(last["head_forward"], weight),
                                     first["head_forward"]),
            }

    max_occlusion = max(1, round(frame_rate * 0.25))
    for joint in range(33):
        reliable = [index for index, frame in enumerate(parsed)
                    if frame is not None and frame["visibility"][joint] >= MIN_VISIBILITY]
        for left, right in zip(reliable, reliable[1:]):
            if right - left <= 1 or right - left - 1 > max_occlusion:
                continue
            window = parsed[left + 1:right]
            if any(frame is None for frame in window):
                continue
            first = parsed[left]["joints"][joint]
            last = parsed[right]["joints"][joint]
            for offset, frame in enumerate(window, start=1):
                frame["joints"][joint] = first.lerp(last, offset / (right - left))
    return parsed


def typical_distance(frames, first, second, fallback):
    lengths = []
    for frame in frames:
        if frame and min(frame["visibility"][first], frame["visibility"][second]) >= MIN_VISIBILITY:
            length = (frame["joints"][first] - frame["joints"][second]).length
            if length > 1e-4:
                lengths.append(length)
    return statistics.median(lengths) if lengths else fallback


def dimensions(frames):
    torso_samples = []
    for frame in frames:
        if frame and min(frame["visibility"][index] for index in (11, 12, 23, 24)) >= MIN_VISIBILITY:
            p = frame["joints"]
            torso_samples.append(((p[11] + p[12] - p[23] - p[24]) / 2).length)
    torso = statistics.median(torso_samples) if torso_samples else 0.48
    torso = max(0.08, torso)
    shoulder = typical_distance(frames, 11, 12, torso * 0.77)
    shoulder = min(max(shoulder, torso * 0.56), torso * 1.04)
    hips = typical_distance(frames, 23, 24, torso * 0.52)
    hips = min(max(hips, torso * 0.35), torso * 0.82)
    return torso, shoulder, hips


def build_character(collection, frames, materials):
    torso_length, shoulder_width, hip_width = dimensions(frames)
    skin = materials["character"]
    character = {}
    character["torso"] = make_shape(collection, "Torso", [
        (-torso_length * 0.49, hip_width * 0.41, torso_length * 0.22),
        (-torso_length * 0.25, hip_width * 0.50, torso_length * 0.25),
        (torso_length * 0.11, shoulder_width * 0.46, torso_length * 0.29),
        (torso_length * 0.35, shoulder_width * 0.51, torso_length * 0.27),
        (torso_length * 0.49, shoulder_width * 0.40, torso_length * 0.19),
        (torso_length * 0.53, shoulder_width * 0.22, torso_length * 0.15),
    ], skin, materials["body_mark"], range(1, 4), 2)
    character["hips"] = ellipsoid(collection, "Pelvis", (hip_width * 0.64, torso_length * 0.26,
                                                         torso_length * 0.24), skin)
    character["neck"] = segment(collection, "Neck", torso_length * 0.105, torso_length * 0.22, skin, 0.91)
    character["head"] = ellipsoid(collection, "Head", (torso_length * 0.22, torso_length * 0.225,
                                                       torso_length * 0.29), skin, materials["head_mark"])

    for label, offset in (("L", 0), ("R", 1)):
        character[f"shoulder_{label}"] = ellipsoid(collection, f"Shoulder.{label}",
                                                     (torso_length * 0.104, torso_length * 0.135,
                                                      0.5), skin)
        for part, radius, first, second, fallback, lower_ratio in (
            ("upper_arm", 0.12, 11, 13, 0.65, 0.67),
            ("forearm", 0.098, 13, 15, 0.55, 0.62),
            ("thigh", 0.177, 23, 25, 0.85, 0.67),
            ("shin", 0.135, 25, 27, 0.79, 0.54),
        ):
            length = typical_distance(frames, first + offset, second + offset, torso_length * fallback)
            length = min(max(length, torso_length * fallback * 0.62), torso_length * fallback * 1.45)
            character[f"{part}_{label}"] = segment(collection, f"{part.replace('_', ' ').title()}.{label}",
                                                   torso_length * radius, length, skin, lower_ratio)
        character[f"hand_{label}"] = ellipsoid(collection, f"Hand.{label}",
                                                (torso_length * 0.08, torso_length * 0.057, torso_length * 0.14), skin)
        character[f"foot_{label}"] = ellipsoid(collection, f"Foot.{label}",
                                                (torso_length * 0.103, torso_length * 0.056, torso_length * 0.19), skin)
        ankle_radius = torso_length * 0.062
        character[f"ankle_{label}"] = ellipsoid(collection, f"Ankle.{label}",
                                                 (ankle_radius, ankle_radius, ankle_radius), skin)
    root = bpy.data.objects.new("Character Root", None)
    root.empty_display_type = "PLAIN_AXES"
    root.empty_display_size = torso_length * 0.3
    collection.objects.link(root)
    for part in character.values():
        part.parent = root
    return character, torso_length


def place_between(obj, low, high, fallback):
    obj.location = (low + high) / 2
    obj.rotation_quaternion = unit(high - low, fallback).to_track_quat("Z", "Y")


def pose_character(character, frame, torso_length):
    points, confidence = frame["joints"], frame["visibility"]
    shoulders = (points[11] + points[12]) / 2
    pelvis = (points[23] + points[24]) / 2
    torso_up = unit(shoulders - pelvis, UP)
    body_forward = frame["body_forward"]
    body_rotation = local_frame(torso_up, body_forward)
    character["torso"].location = (shoulders + pelvis) / 2
    character["torso"].rotation_quaternion = body_rotation
    character["hips"].location = pelvis - torso_up * torso_length * 0.034
    character["hips"].rotation_quaternion = body_rotation

    head_forward = frame["head_forward"]
    head_up = unit(UP - head_forward * UP.dot(head_forward), torso_up)
    if min(confidence[7], confidence[8]) >= MIN_VISIBILITY:
        head_center = (points[7] + points[8]) / 2 + head_up * torso_length * 0.036
    elif confidence[0] >= MIN_VISIBILITY:
        head_center = points[0] - head_forward * torso_length * 0.18 + head_up * torso_length * 0.035
    else:
        head_center = shoulders + torso_up * torso_length * 0.45
    character["head"].location = head_center
    character["head"].rotation_quaternion = local_frame(head_up, head_forward)
    place_between(character["neck"], shoulders + torso_up * torso_length * 0.01,
                  head_center - head_up * torso_length * 0.20, torso_up)

    for label, offset in (("L", 0), ("R", 1)):
        shoulder, elbow, wrist, hip, knee, ankle, heel, toe = (
            points[index + offset] for index in (11, 13, 15, 23, 25, 27, 29, 31)
        )
        hand_direction = unit(wrist - elbow, -torso_up)
        fingers = [points[index + offset] for index in (17, 19, 21)
                   if confidence[index + offset] >= MIN_VISIBILITY]
        if fingers:
            hand_direction = unit(sum(fingers, Vector()) / len(fingers) - wrist, hand_direction)
        foot_direction = body_forward
        if min(confidence[29 + offset], confidence[31 + offset]) >= MIN_VISIBILITY:
            foot_direction = unit(toe - heel, foot_direction)

        # Close the gap from chest to upper arm while keeping the detected arm joints fixed.
        chest_attachment = shoulders.lerp(shoulder, 0.46) - torso_up * torso_length * 0.10
        arm_attachment = shoulder.lerp(elbow, 0.14)
        shoulder_joint = character[f"shoulder_{label}"]
        place_between(shoulder_joint, chest_attachment, arm_attachment, torso_up)
        shoulder_joint.scale.z = (arm_attachment - chest_attachment).length + torso_length * 0.15
        place_between(character[f"upper_arm_{label}"], elbow, shoulder, torso_up)
        place_between(character[f"forearm_{label}"], wrist, elbow, torso_up)
        place_between(character[f"thigh_{label}"], knee, hip, torso_up)
        place_between(character[f"shin_{label}"], ankle, knee, torso_up)
        character[f"ankle_{label}"].location = ankle
        hand = character[f"hand_{label}"]
        hand.location = wrist + hand_direction * torso_length * 0.10
        hand.rotation_quaternion = hand_direction.to_track_quat("Z", "Y")
        foot = character[f"foot_{label}"]
        foot.location = ankle + foot_direction * torso_length * 0.086 - UP * torso_length * 0.050
        foot.rotation_quaternion = foot_direction.to_track_quat("Z", "Y")


def animate(character, frames, torso_length):
    rotations = {}
    last_visible = None
    for number, frame in enumerate(frames, start=1):
        visible = frame is not None
        if visible != last_visible:
            for obj in character.values():
                obj.hide_render = not visible
                obj.hide_viewport = not visible
                obj.keyframe_insert(data_path="hide_render", frame=number)
                obj.keyframe_insert(data_path="hide_viewport", frame=number)
            last_visible = visible
        if not visible:
            continue

        pose_character(character, frame, torso_length)
        for part, obj in character.items():
            rotation = obj.rotation_quaternion.copy()
            if part in rotations:
                rotation.make_compatible(rotations[part])
            rotations[part] = rotation
            obj.rotation_quaternion = rotation
            obj.keyframe_insert(data_path="location", frame=number)
            obj.keyframe_insert(data_path="rotation_quaternion", frame=number)
            if part.startswith("shoulder_"):
                obj.keyframe_insert(data_path="scale", index=2, frame=number)


def build_environment(scene, collection, frames, material):
    shade = material.diffuse_color
    world = scene.world or bpy.data.worlds.new("White Model World")
    scene.world = world
    if world.node_tree is None:
        world.use_nodes = True
    world.color = shade[:3]
    background = world.node_tree.nodes.get("Background")
    background.inputs["Color"].default_value = shade
    background.inputs["Strength"].default_value = 1.0

    lowest_visible = []
    for frame in frames:
        if frame:
            heights = [frame["joints"][index].z for index in (29, 30, 31, 32)
                       if frame["visibility"][index] >= 0.65]
            if heights:
                lowest_visible.append(min(heights))
    if len(lowest_visible) < max(3, len(frames) // 4):
        return
    heights = sorted(lowest_visible)
    floor_height = heights[len(heights) // 6]
    if not 0.025 < floor_height < 2.0:
        return
    floor = bpy.data.meshes.new("Estimated Floor Mesh")
    floor.from_pydata([(-20, -10, floor_height), (20, -10, floor_height),
                      (20, 20, floor_height), (-20, 20, floor_height)], [], [(0, 1, 2, 3)])
    floor.update()
    floor.materials.append(material)
    collection.objects.link(bpy.data.objects.new("Estimated Floor", floor))


def point_at(obj, target):
    obj.rotation_euler = (Vector(target) - obj.location).to_track_quat("-Z", "Y").to_euler()


def build_camera(scene, collection, aspect_ratio):
    camera = bpy.data.cameras.new("Screen Camera")
    camera.type = "ORTHO"
    camera.ortho_scale = 2.8 * max(aspect_ratio, 1.0)
    camera.display_size = 0.3
    obj = bpy.data.objects.new("Screen Camera", camera)
    collection.objects.link(obj)
    obj.location = (0, -8, 1.4)
    point_at(obj, (0, 0, 1.4))
    scene.camera = obj


def add_camera_reference(camera, reference):
    clip = bpy.data.movieclips.load(str(reference))
    clip.filepath = f"//{reference.name}"
    image = camera.background_images.new()
    image.source = "MOVIE_CLIP"
    image.clip = clip
    image.display_depth = "FRONT"
    image.frame_method = "FIT"
    image.alpha = 0.32
    camera.show_background_images = False


def add_light(collection, name, position, power, size, color=(1, 1, 1)):
    light = bpy.data.lights.new(name, "AREA")
    light.energy = power
    light.shape = "DISK"
    light.size = size
    light.color = color
    obj = bpy.data.objects.new(name, light)
    collection.objects.link(obj)
    obj.location = position
    point_at(obj, (0.0, 0.0, 1.3))


def configure_render(scene, track, frame_rate):
    scene.render.engine = "BLENDER_EEVEE"
    scene.eevee.taa_render_samples = 64
    scene.render.resolution_x = track["width"]
    scene.render.resolution_y = track["height"]
    scene.render.resolution_percentage = 100
    scene.render.fps = max(1, round(frame_rate))
    scene.render.fps_base = scene.render.fps / frame_rate
    scene.frame_start = 1
    scene.frame_end = len(track["frames"])
    scene.view_settings.view_transform = "Standard"
    scene.render.image_settings.media_type = "VIDEO"
    scene.render.image_settings.file_format = "FFMPEG"
    scene.render.ffmpeg.format = "MPEG4"
    scene.render.ffmpeg.codec = "H264"
    scene.render.ffmpeg.constant_rate_factor = "HIGH"
    scene.render.ffmpeg.audio_codec = "NONE"
    scene.render.use_file_extension = False


def main(request):
    track = request["track"]
    frame_rate = track["fps_numerator"] / track["fps_denominator"]
    frames = prepare_motion(track["frames"], frame_rate)
    project = Path(request["output_blend"])
    video = Path(request["render_video"])
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.name = "White Model"
    review = track.get("review", request.get("review", []))
    scene["Review Ranges"] = json.dumps(review, ensure_ascii=False)
    marker_labels = {}
    for interval in review:
        marker_labels.setdefault(interval["start_frame"], interval["reason"])
    for frame in sorted(marker_labels)[:200]:
        scene.timeline_markers.new(f"复核 {frame} {marker_labels[frame]}", frame=frame)
    scene["Coordinate System"] = "X screen right, Y away from camera, Z up"
    materials = create_materials(request["palette"])
    environment = make_collection(scene, "Environment")
    cameras = make_collection(scene, "Camera")
    lights = make_collection(scene, "Lights")
    character = make_collection(scene, "Character")
    build_environment(scene, environment, frames, materials["environment"])
    build_camera(scene, cameras, track["width"] / track["height"])
    if request.get("reference_video"):
        add_camera_reference(scene.camera.data, project.parent / request["reference_video"])
    add_light(lights, "Key Light", (-3.4, -4.1, 5.6), 520, 5.0,
              color=linear_color(request["palette"]["light"]))
    add_light(lights, "Fill Light", (3.6, -3.7, 3.7), 280, 4.0)
    add_light(lights, "Rim Light", (0.7, 3.0, 4.1), 420, 3.0)
    parts, torso_length = build_character(character, frames, materials)
    animate(parts, frames, torso_length)
    configure_render(scene, track, frame_rate)
    scene.frame_set(1)

    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type == "VIEW_3D":
                area.spaces.active.region_3d.view_perspective = "CAMERA"
                area.spaces.active.shading.color_type = "MATERIAL"

    for material in materials.values():
        material.use_fake_user = True
    scene.render.filepath = f"//{video.name}"
    bpy.ops.wm.save_as_mainfile(filepath=str(project), relative_remap=False)
    scene.render.filepath = str(video)
    bpy.ops.render.render(animation=True)
    if not video.is_file() or video.stat().st_size == 0:
        raise RuntimeError(f"Blender 没有生成预期的视频：{video}")


if __name__ == "__main__":
    request_path = Path(sys.argv[sys.argv.index("--") + 1])
    main(json.loads(request_path.read_text(encoding="utf-8")))
