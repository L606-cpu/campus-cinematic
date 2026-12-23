"""Write an editable native Blender project with the same geometry and baked poses."""

import math
import tempfile
from pathlib import Path

import numpy as np
from flight import basis
from view import LIGHTS, near_plane, sign_coords, sign_image, wall_coords


def linear(color):
    return tuple(float(v) ** 2.2 for v in color)


def export(data, sites, model, shots, out, song):
    import bpy
    from mathutils import Matrix, Vector
    from PIL import ImageOps

    # Called only in the CLI's private Python process, never an existing editor.
    bpy.ops.wm.read_factory_settings(use_empty=True)
    ctx = bpy.context
    sc = ctx.scene
    sc.name = data["name"]
    sc.render.engine = "CYCLES"
    sc.cycles.samples = 32
    sc.cycles.use_denoising = True
    sc.render.resolution_x, sc.render.resolution_y = data["size"]
    sc.render.resolution_percentage = 100
    sc.render.fps = data["fps"]
    sc.render.image_settings.file_format = "PNG"
    sc.render.filepath = "//frames/"
    sc.frame_start, sc.frame_end = 1, shots[-1]["stop"]
    sc.unit_settings.system = "METRIC"
    sc.world = bpy.data.worlds.new("Atmosphere")
    sc.world.use_nodes = True
    bg = sc.world.node_tree.nodes.get("Background")
    sun = bpy.data.lights.new("Sun", "SUN")
    sun.angle = 0.055
    light = bpy.data.objects.new("Daylight", sun)
    sc.collection.objects.link(light)
    cam = bpy.data.cameras.new("Lens")
    cam.clip_end = 3500
    cam.sensor_fit = "HORIZONTAL"
    cam.sensor_width = 36
    obj = bpy.data.objects.new("Camera", cam)
    sc.collection.objects.link(obj)
    sc.camera = obj
    obj.rotation_mode = "QUATERNION"
    materials = {}

    def material(color, tag, key):
        id_ = (tuple(color), tag, key if tag == 15 else "")
        if id_ in materials:
            return materials[id_]
        name = (
            "Stone",
            "Glass",
            "Leaf",
            "Water",
            "Lamp",
            "Sign",
            "Brick",
            "Lawn",
            "Tile",
            "Road",
            "Roof",
            "Line",
            "Town",
            "Other",
            "Hill",
            "Facade",
        )[tag]
        m = bpy.data.materials.new(name)
        materials[id_] = m
        m.use_nodes = True
        tree = m.node_tree
        mat = tree.nodes.get("Principled BSDF")
        m.diffuse_color = (*linear(color), 1)
        mat.inputs["Base Color"].default_value = m.diffuse_color
        mat.inputs["Roughness"].default_value = 0.16 if tag in [1, 3] else 0.66
        if tag in [5, 15]:
            if tag == 15:
                image = bpy.data.images.load(sites[key]["image"])
            else:
                im = ImageOps.colorize(sign_image(data), "#19313a", "#ffe396")
                with tempfile.TemporaryDirectory() as tmp:
                    path = Path(tmp) / "gate.png"
                    im.save(path)
                    image = bpy.data.images.load(str(path))
                    image.pack()
            if not image.packed_file:
                image.pack()
            node = tree.nodes.new("ShaderNodeTexImage")
            node.image = image
            node.location = (-580, 300)
            tree.links.new(node.outputs["Color"], mat.inputs["Base Color"])
        if tag in [1, 2, 4, 7]:
            for shot in shots:
                f = shot["start"] + 1
                if tag in [1, 4]:
                    mat.inputs["Emission Color"].default_value = (1, 0.54, 0.21, 1)
                    input_ = mat.inputs["Emission Strength"]
                    input_.default_value = LIGHTS[shot["light"]][5] * (
                        2 if tag == 4 else (0.72 if color[0] > 0.42 else 0.04)
                    )
                else:
                    tint = color
                    if shot["season"] == "winter":
                        tint = (0.81, 0.88, 0.96)
                    elif shot["season"] == "autumn":
                        tint = (
                            (0.82, 0.38 + color[0] * 0.5, 0.12)
                            if tag == 2
                            else (0.71, 0.66, 0.38)
                        )
                    elif shot["season"] == "spring" and tag == 2 and color[0] > 0.41:
                        tint = (0.98, 0.73, 0.75)
                    input_ = mat.inputs["Base Color"]
                    input_.default_value = (*linear(tint), 1)
                input_.keyframe_insert("default_value", frame=f)
        return m

    for name, group in model.groups.items():
        # Weld identical positions within each editable object.
        points = group[:, :, :3].reshape(-1, 3)
        unique, indices = np.unique(points, axis=0, return_inverse=True)
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata(unique.tolist(), [], indices.reshape(-1, 3).tolist())
        mesh.update()
        ob = bpy.data.objects.new(name, mesh)
        sc.collection.objects.link(ob)
        key = name[5:] if name.startswith("Site.") else ""
        if key:
            ob["source"] = str(
                sites[key].get("source", data.get("source", "unverified"))
            )
            ob["placement"] = str(sites[key].get("status", "design"))
        colors, index = np.unique(group[:, 0, 6:], axis=0, return_inverse=True)
        for value in colors:
            mesh.materials.append(material(value[:3], int(value[3]), key))
        mesh.polygons.foreach_set(
            "material_index", np.ascontiguousarray(index, dtype="i4")
        )
        if key and sites[key]["type"] in ("gate", "facade"):
            uv = mesh.uv_layers.new(name="UVMap")
            coords = (sign_coords if sites[key]["type"] == "gate" else wall_coords)(
                points, sites[key]
            )
            coords[:, 1] = 1 - coords[:, 1]
            uv.data.foreach_set("uv", coords.astype("f4").ravel())
        if key:
            x, y = sites[key]["xy"]
            mesh.transform(Matrix.Translation((-x, -y, 0.0)))
            ob.location = (x, y, 0.0)
    previous = None
    for j, shot in enumerate(shots):
        start = shot["start"] + 1
        sc.timeline_markers.new(
            f"{j + 1:02d} {shot['move']['move']} / {shot['season']} / {shot['light']}",
            frame=start,
        )
        direct, _, hor, k, _, night, _ = LIGHTS[shot["light"]]
        light.rotation_euler = Vector(direct).to_track_quat("Z", "Y").to_euler()
        light.keyframe_insert("rotation_euler", frame=start)
        sun.energy = 3.8 * (1 - night * 0.64)
        sun.color = tuple(min(1, c) for c in k)
        sun.keyframe_insert("energy", frame=start)
        sun.keyframe_insert("color", frame=start)
        bg.inputs["Color"].default_value = (*linear(hor), 1.0)
        bg.inputs["Color"].keyframe_insert("default_value", frame=start)
        bg.inputs["Strength"].default_value = 0.74 - 0.39 * night
        bg.inputs["Strength"].keyframe_insert("default_value", frame=start)
        for f, p in enumerate(shot["path"], start):
            q = Matrix(basis(p).T.tolist()).to_quaternion()
            if previous is not None and q.dot(previous) < 0:
                q.negate()
            previous = q
            obj.location = p[:3]
            obj.rotation_quaternion = q
            cam.lens = (
                18.0
                * min(data["size"])
                / data["size"][0]
                / math.tan(math.radians(p[6] / 2))
            )
            cam.clip_start = near_plane(p)
            for attr in ("location", "rotation_quaternion"):
                obj.keyframe_insert(attr, frame=f)
            for attr in ("lens", "clip_start"):
                cam.keyframe_insert(attr, frame=f)
    for action in bpy.data.actions:
        for curve in action.fcurves:
            for keyframe in curve.keyframe_points:
                keyframe.interpolation = "CONSTANT"
    if song:
        sequencer = sc.sequence_editor_create()
        audio = sequencer.strips.new_sound("Score", str(song.resolve()), 1, 1)
        audio.sound.pack()
    sc.frame_set(1)
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type == "VIEW_3D":
                area.spaces.active.region_3d.view_perspective = "CAMERA"
                area.spaces.active.shading.color_type = "MATERIAL"
    tmp = out / "scene.part.blend"
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=str(tmp), compress=True)
    bpy.ops.wm.open_mainfile(filepath=str(tmp))
    sc = bpy.context.scene
    assert sc.camera and sc.frame_end == shots[-1]["stop"]
    if song:
        track = sc.sequence_editor.strips["Score"]
        assert (
            track.sound.packed_file
            and abs(track.frame_final_duration - sc.frame_end) <= 1
        )
    assert all(
        i.packed_file for i in bpy.data.images if i.source == "FILE" and i.users > 0
    )
    for shot in shots:
        for idx in [0, len(shot["path"]) - 1]:
            sc.frame_set(1 + shot["start"] + idx)
            p = shot["path"][idx]
            assert np.allclose(sc.camera.location, p[:3], atol=1e-4)
            assert np.allclose(
                np.array(sc.camera.matrix_world)[:3, :3], basis(p).T, atol=1.0e-5
            )
    tmp.replace(out / "scene.blend")
    print(
        "Blender",
        bpy.app.version_string,
        "verified",
        len(sc.objects),
        "objects,",
        len(shots),
        "shots",
        flush=True,
    )
