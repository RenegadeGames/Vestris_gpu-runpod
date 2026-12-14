import bpy
import json
import math
import os
import sys
from mathutils import Vector

argv = sys.argv
if "--" not in argv:
    raise RuntimeError("Missing -- arguments for Vestris Blender render script.")
args = argv[argv.index("--") + 1:]
spec_path = args[0]
glb_path = args[1]
out_dir = args[2]

with open(spec_path, "r", encoding="utf-8") as f:
    spec = json.load(f)

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
view_layer = scene.view_layers[0]

if os.path.exists(glb_path) and os.path.getsize(glb_path) > 64:
    bpy.ops.import_scene.gltf(filepath=glb_path)

engine_name = spec.get("blenderEngine", "CYCLES")
if engine_name == "BLENDER_EEVEE_NEXT":
    scene.render.engine = "BLENDER_EEVEE_NEXT"
    try:
        scene.eevee.use_raytracing = True
        scene.eevee.taa_render_samples = int(spec.get("samples", 64))
    except Exception:
        pass
else:
    scene.render.engine = "CYCLES"
    scene.cycles.device = "GPU"
    scene.cycles.samples = int(spec.get("samples", 96))
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.015
    scene.cycles.use_denoising = True
    try:
        scene.cycles.denoiser = "OPTIX"
    except Exception:
        pass
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
        prefs.compute_device_type = "OPTIX"
        prefs.get_devices()
        enabled_any = False
        for d in prefs.devices:
            if d.type in ("OPTIX", "CUDA"):
                d.use = True
                enabled_any = True
            else:
                d.use = False
        if not enabled_any:
            prefs.compute_device_type = "CUDA"
            prefs.get_devices()
            for d in prefs.devices:
                if d.type == "CUDA":
                    d.use = True
                    enabled_any = True
        if not enabled_any:
            scene.cycles.device = "CPU"
    except Exception:
        scene.cycles.device = "CPU"

res = spec.get("resolution", {"width": 1920, "height": 1080})
fps = int(spec.get("fps", 30))
scene.render.resolution_x = int(res.get("width", 1920))
scene.render.resolution_y = int(res.get("height", 1080))
scene.render.resolution_percentage = 100
scene.render.fps = fps

try:
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - Punchy"
except Exception:
    scene.view_settings.view_transform = "Filmic"
scene.view_settings.exposure = 0.15

for mat in bpy.data.materials:
    if not mat.use_nodes or not mat.node_tree:
        continue
    bsdf = next((n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if not bsdf:
        continue
    name_l = mat.name.lower()
    if any(k in name_l for k in ("skin", "face", "body", "head", "hand")):
        if "Subsurface Weight" in bsdf.inputs:
            bsdf.inputs["Subsurface Weight"].default_value = 0.18
        if "Roughness" in bsdf.inputs and bsdf.inputs["Roughness"].default_value > 0.6:
            bsdf.inputs["Roughness"].default_value = 0.42
    elif any(k in name_l for k in ("cloth", "dress", "tutu", "leotard", "fabric", "shirt", "pants")):
        if "Sheen Weight" in bsdf.inputs:
            bsdf.inputs["Sheen Weight"].default_value = 0.35

look = spec.get("lookPreset", "theatrical_stage")
aovs = spec.get("aovs", {})
transparent_bg = (look == "transparent_shadow_catcher") or bool(aovs.get("transparentAlpha", False))
scene.render.film_transparent = transparent_bg

world = bpy.data.worlds.new("VestrisWorld")
scene.world = world
world.use_nodes = True
bg_node = world.node_tree.nodes.get("Background")
if bg_node:
    if look == "studio_cyclorama":
        bg_node.inputs[0].default_value = (0.86, 0.87, 0.90, 1.0)
        bg_node.inputs[1].default_value = 1.2
    elif look == "clay_playblast":
        bg_node.inputs[0].default_value = (0.04, 0.05, 0.07, 1.0)
        bg_node.inputs[1].default_value = 0.45
    else:
        bg_node.inputs[0].default_value = (0.015, 0.018, 0.028, 1.0)
        bg_node.inputs[1].default_value = 0.3

bpy.ops.mesh.primitive_plane_add(size=18.0, location=(0.0, 0.0, 0.0))
floor_obj = bpy.context.active_object
floor_obj.name = "VestrisStageFloor"
if look == "transparent_shadow_catcher" or aovs.get("shadowCatcher", False):
    floor_obj.is_shadow_catcher = True
else:
    floor_mat = bpy.data.materials.new("VestrisMarleyFloor")
    floor_mat.use_nodes = True
    f_bsdf = floor_mat.node_tree.nodes.get("Principled BSDF")
    if f_bsdf:
        if look == "studio_cyclorama":
            f_bsdf.inputs["Base Color"].default_value = (0.88, 0.89, 0.91, 1.0)
            f_bsdf.inputs["Roughness"].default_value = 0.55
        else:
            f_bsdf.inputs["Base Color"].default_value = (0.035, 0.04, 0.055, 1.0)
            f_bsdf.inputs["Roughness"].default_value = 0.22
            if "Coat Weight" in f_bsdf.inputs:
                f_bsdf.inputs["Coat Weight"].default_value = 0.35
    floor_obj.data.materials.append(floor_mat)

if look == "clay_playblast":
    clay_mat = bpy.data.materials.new("VestrisStudioClay")
    clay_mat.use_nodes = True
    c_bsdf = clay_mat.node_tree.nodes.get("Principled BSDF")
    if c_bsdf:
        c_bsdf.inputs["Base Color"].default_value = (0.68, 0.65, 0.60, 1.0)
        c_bsdf.inputs["Roughness"].default_value = 0.65
    view_layer.material_override = clay_mat


def add_area_light(name, loc, rot_deg, energy, color, size):
    ldata = bpy.data.lights.new(name=name, type="AREA")
    ldata.energy = energy
    ldata.color = color
    ldata.size = size
    lobj = bpy.data.objects.new(name=name, object_data=ldata)
    scene.collection.objects.link(lobj)
    lobj.location = loc
    lobj.rotation_euler = tuple(math.radians(a) for a in rot_deg)
    return lobj


add_area_light("KeyLight", (2.8, -3.4, 3.8), (52, 0, 38), 320.0, (1.0, 0.94, 0.84), 2.2)
add_area_light("RimLight", (-2.4, 3.2, 3.2), (62, 0, -142), 260.0, (0.72, 0.84, 1.0), 1.8)
add_area_light("FillLight", (-3.2, -2.5, 2.0), (72, 0, -48), 95.0, (0.85, 0.88, 0.96), 3.0)

cam_spec = spec.get("camera", {})
pos_y_up = cam_spec.get("position", [0.0, 1.45, 5.2])
tgt_y_up = cam_spec.get("target", [0.0, 1.0, 0.0])
cam_loc = Vector((pos_y_up[0], -pos_y_up[2], pos_y_up[1]))
tgt_loc = Vector((tgt_y_up[0], -tgt_y_up[2], tgt_y_up[1]))

cam_data = bpy.data.cameras.new("VestrisCinemaCam")
cam_data.lens = float(cam_spec.get("focalLengthMm", 50))
if cam_spec.get("autoFocusDof", True):
    cam_data.dof.use_dof = True
    cam_data.dof.focus_distance = (cam_loc - tgt_loc).length
    cam_data.dof.aperture_fstop = float(cam_spec.get("fStop", 2.4))

cam_obj = bpy.data.objects.new("VestrisCinemaCam", cam_data)
scene.collection.objects.link(cam_obj)
cam_obj.location = cam_loc
direction = tgt_loc - cam_loc
cam_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
scene.camera = cam_obj

view_layer.use_pass_combined = True
view_layer.use_pass_z = bool(aovs.get("zDepth", True))
view_layer.use_pass_normal = bool(aovs.get("normals", True))
view_layer.use_pass_shadow_catcher = bool(aovs.get("shadowCatcher", True))
view_layer.use_pass_vector = bool(aovs.get("motionVectors", False))
if aovs.get("cryptomatteId", True):
    view_layer.use_pass_cryptomatte_object = True
    view_layer.use_pass_cryptomatte_material = True
    view_layer.pass_cryptomatte_depth = 6

dur_sec = float(spec.get("durationSec", 4.0))
trim = spec.get("trimRange", {})
if trim.get("enabled", False):
    in_sec = float(trim.get("inSec", 0.0))
    out_sec = float(trim.get("outSec", dur_sec))
else:
    in_sec = 0.0
    out_sec = dur_sec
start_frame = max(1, int(round(in_sec * fps)) + 1)
end_frame = max(start_frame, int(round(out_sec * fps)) + 1)
has_actions = len(bpy.data.actions) > 0
scene.frame_start = start_frame
scene.frame_end = end_frame if has_actions else start_frame

output_format = spec.get("outputFormat", "mp4_and_exr")

if output_format in ("multilayer_exr", "mp4_and_exr"):
    exr_dir = os.path.join(out_dir, "exr_passes")
    os.makedirs(exr_dir, exist_ok=True)
    scene.use_nodes = True
    tree = scene.node_tree
    tree.nodes.clear()
    rl = tree.nodes.new("CompositorNodeRLayers")
    comp = tree.nodes.new("CompositorNodeComposite")
    tree.links.new(rl.outputs["Image"], comp.inputs["Image"])

    file_out = tree.nodes.new("CompositorNodeOutputFile")
    file_out.base_path = exr_dir
    file_out.format.file_format = "OPEN_EXR_MULTILAYER"
    file_out.format.color_depth = "16"
    file_out.format.exr_codec = "ZIP"
    file_out.file_slots.clear()

    def connect_slot(out_name, slot_name):
        if out_name in rl.outputs:
            sock = file_out.file_slots.new(slot_name)
            tree.links.new(rl.outputs[out_name], sock)

    connect_slot("Image", "Beauty")
    if aovs.get("shadowCatcher", True):
        connect_slot("Shadow Catcher", "ShadowCatcher")
    if aovs.get("zDepth", True):
        connect_slot("Depth", "ZDepth")
    if aovs.get("normals", True):
        connect_slot("Normal", "Normals")
    if aovs.get("motionVectors", False):
        connect_slot("Vector", "MotionVectors")
    if aovs.get("cryptomatteId", True):
        connect_slot("CryptoObject00", "CryptoObject00")
        connect_slot("CryptoMaterial00", "CryptoMaterial00")

if output_format in ("mp4", "mp4_and_exr"):
    scene.render.image_settings.file_format = "FFMPEG"
    scene.render.ffmpeg.format = "MPEG4"
    scene.render.ffmpeg.codec = "H264"
    scene.render.ffmpeg.constant_rate_factor = "HIGH"
    scene.render.ffmpeg.ffmpeg_preset = "GOOD"
    scene.render.filepath = os.path.join(out_dir, "vestris_optix_beauty.mp4")
    bpy.ops.render.render(animation=True)
else:
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.filepath = os.path.join(out_dir, "beauty_")
    bpy.ops.render.render(animation=True)

print("VESTRIS_BLENDER_RENDER_DONE")
