"""Build and animate an editable segmented Blender actor for the spatial scene."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite, pi, radians

import bpy
from mathutils import Matrix, Quaternion, Vector

from build_scene import ellipsoid


UP = Vector((0, 0, 1))
FRONT = Vector((0, -1, 0))
SIDES = (("L", "left", 0, 1), ("R", "right", 1, -1))
PARENTS = {"Root": None, "Pelvis": "Root", "Spine": "Pelvis", "Neck": "Spine", "Head": "Neck"}
for tag, _, _, _ in SIDES:
    PARENTS.update({f"Clavicle.{tag}": "Spine", f"UpperArm.{tag}": f"Clavicle.{tag}",
                    f"Forearm.{tag}": f"UpperArm.{tag}", f"Hand.{tag}": f"Forearm.{tag}",
                    f"Thigh.{tag}": "Pelvis", f"Shin.{tag}": f"Thigh.{tag}", f"Foot.{tag}": f"Shin.{tag}"})


@dataclass
class Actor:
    rig: bpy.types.Object
    dimensions: tuple[float, float, float]
    landmarks: dict[int, Vector]
    head: Vector
    up: Vector
    forward: Vector
    yawing: dict[str, Quaternion]


def unit(vector, fallback):
    return vector.normalized() if vector.length_squared > 1e-10 else fallback.copy()


def segment_axes(start, end, forward):
    along = unit(end - start, UP)
    normal = forward - along * forward.dot(along)
    if normal.length_squared < 1e-5:
        fallback = UP if abs(along.dot(UP)) < .9 else FRONT
        normal = fallback - along * fallback.dot(along)
    normal.normalize()
    return along.cross(normal), along, normal


def bone_matrix(start, end, guide, ratio=1.0):
    across, along, normal = segment_axes(start, end, guide)
    matrix = Matrix((across, along * ratio, normal)).transposed().to_4x4()
    matrix.translation = start
    return matrix


def template(entity):
    lying = entity["pose"] == "lying"
    w, d, h = entity["size"] if not lying else (entity["size"][0], entity["size"][2], entity["size"][1])
    transform = Matrix.Rotation(-pi / 2, 4, "X") if lying else Matrix.Identity(4)
    if lying:
        transform.translation = (0, -h / 2, d / 2)

    def point(x, y, z):
        return transform @ Vector((x * w, y * d, z * h))

    points = {}
    for _, _, offset, side in SIDES:
        for index, position in {
            11: (.30, 0, .72), 13: (.405, -.014, .57), 15: (.427, -.04, .412),
            23: (.145, 0, .445), 25: (.153, -.06, .239), 27: (.158, .006, .057),
            29: (.158, .21, .037), 31: (.158, -.43, .032),
        }.items():
            points[index + offset] = point(side * position[0], position[1], position[2])
    orientation = transform.to_3x3()
    return (w, d, h), points, point(0, 0, .881), orientation @ UP, orientation @ FRONT


def midpoint(points, first, second, rest):
    original = (rest[first] + rest[second]) / 2
    offsets = [points[index] - rest[index] for index in (first, second) if index in points]
    return original + sum(offsets, Vector((0, 0, 0))) / len(offsets) if offsets else original


def average(points, indices):
    values = [points[index] for index in indices if index in points]
    return sum(values, Vector((0, 0, 0))) / len(values) if values else None


def head_pose(actor, points, shoulders, rest_shoulders, body_up, body_front):
    _, depth, height = actor.dimensions
    left_eye, right_eye = average(points, (1, 2, 3)), average(points, (4, 5, 6))
    ears = 7 in points and 8 in points
    forward, up = body_front, body_up
    if left_eye is not None and right_eye is not None:
        lateral = left_eye - right_eye
        mouth = average(points, (9, 10))
        if mouth is not None:
            facial_up = (left_eye + right_eye) / 2 - mouth
            if facial_up.length_squared > 1e-5:
                up = unit(body_up.lerp(unit(facial_up, body_up), .64), body_up)
        forward = unit(lateral.cross(up), body_front)
    elif ears:
        forward = unit((points[7] - points[8]).cross(up), body_front)
    elif 0 in points and (7 in points or 8 in points):
        ear = 7 if 7 in points else 8
        side = unit(body_front.cross(body_up), Vector((-1, 0, 0)))
        assumed_center = points[ear] + side * actor.dimensions[0] * (.23 if ear == 7 else -.23)
        facing = points[0] - assumed_center
        forward = unit(facing - up * facing.dot(up), body_front)

    if ears:
        center = (points[7] + points[8]) / 2 + up * height * .014
    elif left_eye is not None and right_eye is not None:
        center = (left_eye + right_eye) / 2 - forward * depth * .29 - up * height * .024
    elif 0 in points:
        center = points[0] - forward * depth * .35 + up * height * .010
    else:
        center = shoulders + body_up * (actor.head - rest_shoulders).length
    return center, up, forward


def targets(actor, points, hands):
    rest = actor.landmarks
    _, depth, height = actor.dimensions
    hips = midpoint(points, 23, 24, rest)
    shoulders = midpoint(points, 11, 12, rest)
    rest_shoulders = (rest[11] + rest[12]) / 2
    body_up = unit(shoulders - hips, actor.up)
    laterals = [points[a] - points[b] for a, b in ((11, 12), (23, 24)) if a in points and b in points]
    body_front = unit(sum(laterals, Vector((0, 0, 0))).cross(body_up), actor.forward)
    head, head_up, head_front = head_pose(actor, points, shoulders, rest_shoulders, body_up, body_front)
    result = {"Root": (Vector((0, 0, 0)), UP * .14, FRONT),
              "Pelvis": (hips, hips + body_up * height * .075, body_front),
              "Spine": (hips + body_up * height * .025, shoulders, body_front),
              "Neck": (shoulders, head - head_up * height * .081, body_front),
              "Head": (head, head + head_up * height * .106, head_front)}
    for tag, side, offset, _ in SIDES:
        shoulder_i, elbow_i, wrist_i = (index + offset for index in (11, 13, 15))
        hip_i, knee_i, ankle_i, toe_i = (index + offset for index in (23, 25, 27, 31))
        shoulder = points.get(shoulder_i, shoulders + rest[shoulder_i] - rest_shoulders)
        elbow = points.get(elbow_i, shoulder + rest[elbow_i] - rest[shoulder_i])
        wrist = points.get(wrist_i, elbow + rest[wrist_i] - rest[elbow_i])
        requested_hand = hands.get(side)
        if requested_hand is not None:
            if elbow_i not in points:
                rest_elbow = elbow - (shoulder + wrist) / 2
                elbow = (shoulder + requested_hand) / 2 + rest_elbow
            hand_axis = unit(requested_hand - elbow, -body_up)
            hand = requested_hand
            wrist = hand - hand_axis * height * .025
        else:
            hand_axis = unit(wrist - elbow, -body_up)
            hand = wrist + hand_axis * height * .020
        hip = points.get(hip_i, hips + rest[hip_i] - (rest[23] + rest[24]) / 2)
        knee = points.get(knee_i, hip + rest[knee_i] - rest[hip_i])
        ankle = points.get(ankle_i, knee + rest[ankle_i] - rest[knee_i])
        foot = points.get(toe_i, ankle + rest[toe_i] - rest[ankle_i])
        # Short overlap at each joint keeps rigid pieces joined when the pose bends.
        sections = {"Clavicle": (shoulders.lerp(shoulder, .31), shoulder, body_front),
                    "UpperArm": (shoulder, elbow, body_front), "Forearm": (elbow, wrist, body_front),
                    "Hand": (hand, hand + hand_axis * height * .038, body_front),
                    "Thigh": (hip, knee, body_front), "Shin": (knee, ankle, body_front),
                    "Foot": (ankle, foot, body_up)}
        result.update({f"{section}.{tag}": points for section, points in sections.items()})
    return result


def colored_block(collection, name, length, width, depth, before, after, material, marker):
    min_y, max_y = -before, length + after
    x, z = width / 2, depth / 2
    vertices = [(-x, min_y, -z), (x, min_y, -z), (x, max_y, -z), (-x, max_y, -z),
                (-x, min_y, z), (x, min_y, z), (x, max_y, z), (-x, max_y, z)]
    faces = [(3, 2, 1, 0), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    if marker is None:
        faces.append((4, 5, 6, 7))
    else:
        y0, y1 = min_y + (max_y - min_y) * .23, min_y + (max_y - min_y) * .76
        stripe = x * .37
        vertices.extend([(-stripe, y0, z), (stripe, y0, z), (stripe, y1, z), (-stripe, y1, z)])
        faces.extend([(4, 5, 9, 8), (5, 6, 10, 9), (6, 7, 11, 10), (7, 4, 8, 11), (8, 9, 10, 11)])
    mesh = bpy.data.meshes.new(f"{name} Mesh")
    mesh.from_pydata(vertices, [], faces)
    mesh.update()
    mesh.materials.append(material)
    if marker is not None:
        mesh.materials.append(marker)
        mesh.polygons[-1].material_index = 1
    obj = bpy.data.objects.new(name, mesh)
    collection.objects.link(obj)
    bevel = obj.modifiers.new("Soft Edges", "BEVEL")
    bevel.limit_method = "ANGLE"
    bevel.segments = 2
    bevel.width = min(width, depth) * .083
    return obj


def bind_piece(actor, obj, bone_name, transform):
    obj.data.transform(transform)
    obj.parent = actor.rig
    weight = obj.vertex_groups.new(name=bone_name)
    weight.add(list(range(len(obj.data.vertices))), 1.0, "REPLACE")
    deform = obj.modifiers.new("Actor Rig", "ARMATURE")
    deform.object = actor.rig


def create_actor(entity, collection, material, head_mark, body_mark):
    name = entity["name"]
    armature = bpy.data.armatures.new(f"{name} Armature")
    armature.display_type = "STICK"
    rig = bpy.data.objects.new(name, armature)
    collection.objects.link(rig)
    actor = Actor(rig, *template(entity), {})
    rest_pose = targets(actor, {}, {})
    bpy.context.view_layer.objects.active = rig
    rig.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    try:
        for bone_name, parent in PARENTS.items():
            start, end, guide = rest_pose[bone_name]
            bone = armature.edit_bones.new(bone_name)
            bone.head, bone.tail = start, end
            bone.align_roll(segment_axes(start, end, guide)[2])
            if parent is not None:
                bone.parent = armature.edit_bones[parent]
                bone.inherit_scale = "NONE"
    finally:
        bpy.ops.object.mode_set(mode="OBJECT")
        rig.select_set(False)

    width, depth, height = actor.dimensions
    scale = {  # Cross-section width/depth plus proportional overlap before and after each joint.
        "Pelvis": (.54, .76, .063, .020), "Spine": (.59, .71, .034, .041),
        "Neck": (.18, .43, .012, .024), "Clavicle": (.135, .37, .014, .025),
        "UpperArm": (.19, .43, .016, .015), "Forearm": (.159, .36, .015, .015),
        "Hand": (.14, .34, .031, .004), "Thigh": (.245, .60, .025, .014),
        "Shin": (.190, .47, .015, .013), "Foot": (.216, .23, .030, .016),
    }
    objects = [rig]
    for bone_name in PARENTS:
        if bone_name == "Root":
            continue
        bone = armature.bones[bone_name]
        if bone_name == "Head":
            obj = ellipsoid(collection, f"{name} Head", (.25 * width, .50 * depth, .119 * height), material, head_mark)
            bone_space = bone.matrix_local
            transform = Matrix((bone_space.col[0].xyz, -bone_space.col[2].xyz, bone_space.col[1].xyz)).transposed().to_4x4()
            transform.translation = bone.head_local
        else:
            section = bone_name.split(".")[0]
            x, z, before, after = scale[section]
            obj = colored_block(collection, f"{name} {bone_name}", bone.length, width * x, depth * z,
                                height * before, height * after, material, body_mark if section == "Spine" else None)
            transform = bone.matrix_local
        bind_piece(actor, obj, bone_name, transform)
        objects.append(obj)
    return rig, actor, objects


def local_vectors(actor, state):
    origin = Vector(state["position"])
    inverse = Quaternion(UP, -radians(state["yaw"]))
    limit = max(actor.dimensions) * 3.5

    def valid(value):
        return len(value) == 3 and all(isfinite(component) for component in value)

    joints = {}
    for key, value in (state.get("joints") or {}).items():
        if not isinstance(key, (str, int)) or not str(key).isdigit() or not valid(value):
            continue
        point = inverse @ (Vector(value) - origin)
        if point.length <= limit:
            joints[int(key)] = point
    hands = {}
    confirmed = set(state.get("contact_hands") or ())
    for _, side, offset, _ in SIDES:
        target = (state.get("hands") or {}).get(side)
        if target is not None and valid(target) and (side in confirmed or 15 + offset not in joints):
            point = inverse @ (Vector(target) - origin)
            if point.length <= limit:
                hands[side] = point
    return joints, hands


def animate_actor(actor, state, frame):
    points, hands = local_vectors(actor, state)
    sections = targets(actor, points, hands)
    pose_matrices = {}
    for name, parent in PARENTS.items():
        pose_bone = actor.rig.pose.bones[name]
        data = pose_bone.bone
        start, end, guide = sections[name]
        length = (end - start).length
        if length < data.length * .14:
            end = start + data.matrix_local.col[1].xyz * data.length
            length = data.length
        ratio = 1.0 if name in {"Root", "Head", "Hand.L", "Hand.R"} else min(length / data.length, 2.8)
        matrix = bone_matrix(start, end, guide, ratio)
        kwargs = {}
        if parent is not None:
            kwargs = {"parent_matrix": pose_matrices[parent], "parent_matrix_local": pose_bone.parent.bone.matrix_local}
        local = data.convert_local_to_pose(matrix, data.matrix_local, invert=True, **kwargs)
        location, rotation, scale = local.decompose()
        if name in actor.yawing:
            rotation.make_compatible(actor.yawing[name])
        actor.yawing[name] = rotation.copy()
        pose_bone.rotation_mode = "QUATERNION"
        pose_bone.location, pose_bone.rotation_quaternion, pose_bone.scale = location, rotation, scale
        pose_bone.keyframe_insert(data_path="location", frame=frame)
        pose_bone.keyframe_insert(data_path="rotation_quaternion", frame=frame)
        pose_bone.keyframe_insert(data_path="scale", frame=frame)
        pose_matrices[name] = matrix
    actor.rig.animation_data.action.name = f"{actor.rig.name} 全身动画"
