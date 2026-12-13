"""Headless Blender 5.2 architectural 3D renders for SyncRev-V3 Fig. 1 and Graphical Abstract.

Exports three studio-lit orthographic isometric cutaway renders (pure white backdrop,
exact maps.py Rooms & Aisles obstacle geometry, heterogeneous mobile robots, task
rendezvous pads, and translucent amber jammed corridor gate barriers) plus exact
3D-to-2D camera projection matrices in blender_cameras.json for pixel-accurate
vector annotations.
"""
import json
import math
from pathlib import Path
import bpy
from mathutils import Vector, Euler
from bpy_extras.object_utils import world_to_camera_view

OUT_DIR = Path(__file__).resolve().parent / "assets_blender"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def hex_rgba(h, alpha=1.0):
    h = h.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4))
    # Convert sRGB to linear for Blender Principled BSDF
    lin = lambda c: c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
    return (lin(r), lin(g), lin(b), alpha)


def make_mat(name, color_hex, roughness=0.55, metallic=0.0, alpha=1.0, emit=0.0):
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    bsdf = nodes.get("Principled BSDF")
    rgba = hex_rgba(color_hex, alpha)
    bsdf.inputs["Base Color"].default_value = rgba
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = metallic
    if alpha < 1.0:
        bsdf.inputs["Alpha"].default_value = alpha
    if emit > 0.0 and "Emission Color" in bsdf.inputs:
        bsdf.inputs["Emission Color"].default_value = rgba
        bsdf.inputs["Emission Strength"].default_value = emit
    return mat


def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    # Use Cycles CPU with OpenImageDenoise (fast, crisp soft contact shadows, pure studio look)
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 48
    scene.cycles.use_denoising = True
    scene.cycles.max_bounces = 4
    scene.cycles.diffuse_bounces = 2
    scene.cycles.glossy_bounces = 2
    scene.cycles.transparent_max_bounces = 4
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.film_transparent = True
    # Clean bright neutral white studio world
    world = bpy.data.worlds.new("StudioWorld")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    bg.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    bg.inputs["Strength"].default_value = 0.95
    # View transform: Standard (keeps exact publication colors crisp without muddy Filmic clipping)
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.0
    return scene


def add_lights():
    # Key sun light (soft shadows)
    sun_data = bpy.data.lights.new(name="KeySun", type="SUN")
    sun_data.energy = 2.4
    sun_data.angle = math.radians(14.0)
    sun = bpy.data.objects.new("KeySun", sun_data)
    bpy.context.collection.objects.link(sun)
    sun.rotation_euler = Euler((math.radians(42), math.radians(18), math.radians(-38)), "XYZ")

    # Gentle cool fill light
    fill_data = bpy.data.lights.new(name="FillSun", type="SUN")
    fill_data.energy = 0.65
    fill_data.angle = math.radians(35.0)
    fill_data.color = (0.92, 0.96, 1.0)
    fill = bpy.data.objects.new("FillSun", fill_data)
    bpy.context.collection.objects.link(fill)
    fill.rotation_euler = Euler((math.radians(55), math.radians(-30), math.radians(125)), "XYZ")


def add_box(name, cx, cy, cz, sx, sy, sz, mat, bevel=0.04):
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(cx, cy, cz))
    obj = bpy.context.active_object
    obj.name = name
    obj.scale = (sx, sy, sz)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    if bevel > 0:
        mod = obj.modifiers.new("Bevel", "BEVEL")
        mod.width = bevel
        mod.segments = 2
    obj.data.materials.append(mat)
    return obj


def add_cylinder(name, cx, cy, cz, r, h, mat, verts=36):
    bpy.ops.mesh.primitive_cylinder_add(vertices=verts, radius=r, depth=h, location=(cx, cy, cz))
    obj = bpy.context.active_object
    obj.name = name
    obj.data.materials.append(mat)
    return obj


def add_floor_and_frame(mat_floor, mat_grid, mat_rim):
    # Subtle off-white studio slab (16 x 16 m)
    add_box("Floor", 8.0, 8.0, -0.15, 16.0, 16.0, 0.30, mat_floor, bevel=0.05)
    # Subtle perimeter low curb (cut-down front walls so isometric view is completely unobstructed)
    curb_h = 0.28
    t = 0.18
    add_box("RimN", 8.0, 16.0 + t / 2, curb_h / 2, 16.0 + 2 * t, t, curb_h, mat_rim, bevel=0.02)
    add_box("RimW", -t / 2, 8.0, curb_h / 2, t, 16.0 + 2 * t, curb_h, mat_rim, bevel=0.02)
    add_box("RimS", 8.0, -t / 2, 0.08, 16.0 + 2 * t, t, 0.16, mat_rim, bevel=0.01)
    add_box("RimE", 16.0 + t / 2, 8.0, 0.08, t, 16.0 + 2 * t, 0.16, mat_rim, bevel=0.01)
    # Subtle 2 m architectural floor tile joints
    for k in range(2, 16, 2):
        add_box(f"GridX_{k}", float(k), 8.0, 0.002, 0.025, 15.8, 0.004, mat_grid, bevel=0.0)
        add_box(f"GridY_{k}", 8.0, float(k), 0.002, 15.8, 0.025, 0.004, mat_grid, bevel=0.0)


def add_walls(layout, mat_wall, mat_wall_top):
    # Exact obstacle coordinates from code/syncrev/maps.py (x, y, half_w, half_h)
    layouts = {
        "rooms": ((5.6, 4.8, 0.35, 3.2), (5.6, 13.6, 0.35, 1.2),
                  (10.4, 2.4, 0.35, 1.2), (10.4, 10.4, 0.35, 3.2)),
        "aisles": ((4.8, 6.4, 0.4, 4.4), (8.0, 10.0, 0.4, 4.0), (11.2, 5.6, 0.4, 3.6)),
    }
    wall_h = 1.45
    for idx, (x, y, hw, hh) in enumerate(layouts[layout]):
        add_box(f"Wall_{idx}", x, y, wall_h / 2, 2 * hw, 2 * hh, wall_h, mat_wall, bevel=0.05)
        add_box(f"WallCap_{idx}", x, y, wall_h + 0.025, 2 * hw + 0.03, 2 * hh + 0.03, 0.05, mat_wall_top, bevel=0.02)


def add_gate_barrier(name, x, y0, y1, mat_gate, mat_post):
    yc = 0.5 * (y0 + y1)
    length = y1 - y0
    # Gate side posts
    add_box(f"{name}_P0", x, y0 + 0.08, 0.62, 0.24, 0.16, 1.24, mat_post, bevel=0.02)
    add_box(f"{name}_P1", x, y1 - 0.08, 0.62, 0.24, 0.16, 1.24, mat_post, bevel=0.02)
    # Translucent amber hazard panel + horizontal warning bars
    add_box(f"{name}_Panel", x, yc, 0.58, 0.10, length - 0.24, 0.96, mat_gate, bevel=0.02)
    for z in (0.30, 0.60, 0.90):
        add_box(f"{name}_Bar_{z:.2f}", x, yc, z, 0.14, length - 0.18, 0.07, mat_post, bevel=0.01)


def add_open_gate_posts(name, x, y0, y1, mat_post_open):
    add_box(f"{name}_OP0", x, y0 + 0.06, 0.45, 0.16, 0.12, 0.90, mat_post_open, bevel=0.015)
    add_box(f"{name}_OP1", x, y1 - 0.06, 0.45, 0.16, 0.12, 0.90, mat_post_open, bevel=0.015)


def add_robot(name, x, y, heading_deg, trim_hex, mat_body, mat_dark):
    mat_trim = make_mat(f"Trim_{name}", trim_hex, roughness=0.35, metallic=0.15)
    # Main cylindrical mobile base (AMR aesthetic)
    add_cylinder(f"{name}_Base", x, y, 0.22, 0.46, 0.36, mat_body, verts=40)
    # Identity color ring
    add_cylinder(f"{name}_Ring", x, y, 0.43, 0.48, 0.11, mat_trim, verts=40)
    # Upper deck & LiDAR turret
    add_cylinder(f"{name}_Top", x, y, 0.52, 0.36, 0.09, mat_body, verts=36)
    add_cylinder(f"{name}_Lidar", x, y, 0.66, 0.16, 0.18, mat_dark, verts=28)
    # Directional visor
    rad = math.radians(heading_deg)
    vx = x + 0.34 * math.cos(rad)
    vy = y + 0.34 * math.sin(rad)
    visor = add_box(f"{name}_Visor", vx, vy, 0.43, 0.18, 0.26, 0.09, mat_dark, bevel=0.02)
    visor.rotation_euler = Euler((0.0, 0.0, rad), "XYZ")


def add_task_pad(name, x, y, skill_hexes, mat_pad, mat_ring):
    # Hexagonal/octagonal rendezvous task pad with recessed skill slots
    add_cylinder(f"{name}_Pad", x, y, 0.04, 0.82, 0.08, mat_pad, verts=8)
    add_cylinder(f"{name}_Rim", x, y, 0.02, 0.94, 0.04, mat_ring, verts=8)
    n = len(skill_hexes)
    for k, hx in enumerate(skill_hexes):
        ox = (k - 0.5 * (n - 1)) * 0.52
        m = make_mat(f"{name}_Sk{k}", hx, roughness=0.35, emit=0.25)
        add_box(f"{name}_Box{k}", x + ox, y, 0.20, 0.34, 0.34, 0.28, m, bevel=0.03)


def setup_ortho_camera(scene, target, azimuth_deg, elev_deg, ortho_scale, res_x, res_y):
    cam_data = bpy.data.cameras.new("OrthoCam")
    cam_data.type = "ORTHO"
    cam_data.ortho_scale = ortho_scale
    cam_data.clip_start = 0.1
    cam_data.clip_end = 200.0
    cam = bpy.data.objects.new("OrthoCam", cam_data)
    bpy.context.collection.objects.link(cam)
    dist = 35.0
    az = math.radians(azimuth_deg)
    el = math.radians(elev_deg)
    eye = Vector((
        target[0] + dist * math.cos(el) * math.cos(az),
        target[1] + dist * math.cos(el) * math.sin(az),
        target[2] + dist * math.sin(el),
    ))
    cam.location = eye
    direction = Vector(target) - eye
    cam.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    scene.camera = cam
    scene.render.resolution_x = res_x
    scene.render.resolution_y = res_y
    scene.render.resolution_percentage = 100
    bpy.context.view_layer.update()
    return cam


def project_points(scene, cam, points_dict):
    out = {}
    for k, pt in points_dict.items():
        co = world_to_camera_view(scene, cam, Vector(pt))
        # (u, v) in [0, 1] where u is left->right, v is bottom->top
        out[k] = [float(co.x), float(co.y)]
    return out


def build_rooms_scene():
    scene = clear_scene()
    add_lights()
    mat_floor = make_mat("Floor", "#F4F6F9", roughness=0.80)
    mat_grid = make_mat("Grid", "#E2E8F0", roughness=0.85)
    mat_rim = make_mat("Rim", "#CBD5E1", roughness=0.65)
    mat_wall = make_mat("Wall", "#DCE3EC", roughness=0.70)
    mat_wall_top = make_mat("WallTop", "#94A3B8", roughness=0.55)
    mat_body = make_mat("RobotBody", "#F8FAFC", roughness=0.35, metallic=0.10)
    mat_dark = make_mat("RobotDark", "#222A35", roughness=0.40, metallic=0.25)
    mat_gate = make_mat("GateAmber", "#D97706", roughness=0.25, alpha=0.52, emit=0.35)
    mat_post = make_mat("GatePost", "#B45309", roughness=0.45, metallic=0.20)
    mat_open = make_mat("OpenPost", "#94A3B8", roughness=0.55)
    mat_pad = make_mat("TaskPad", "#E2E8F0", roughness=0.60)
    mat_ring = make_mat("TaskRim", "#64748B", roughness=0.50)

    add_floor_and_frame(mat_floor, mat_grid, mat_rim)
    add_walls("rooms", mat_wall, mat_wall_top)

    # Active jammed severe gate at Gate 1 (x=5.6, y in [8.0, 12.4])
    add_gate_barrier("Gate1_Jammed", 5.6, 8.0, 12.4, mat_gate, mat_post)
    # Other doorway openings marked subtly
    add_open_gate_posts("Gate0_Open", 5.6, 0.2, 1.6, mat_open)
    add_open_gate_posts("Gate2_Open", 10.4, 3.6, 7.2, mat_open)
    add_open_gate_posts("Gate3_Open", 10.4, 13.6, 15.8, mat_open)

    # Rendezvous tasks (complementary skills)
    # T1 in central room requiring Skill A (#0072B2) + Skill B (#007F61)
    add_task_pad("T1", 8.2, 10.2, ["#0072B2", "#007F61"], mat_pad, mat_ring)
    # T2 in east room requiring Skill B (#007F61) + Skill C (#A26700)
    add_task_pad("T2", 13.4, 6.2, ["#007F61", "#A26700"], mat_pad, mat_ring)

    # Heterogeneous robots
    # R1 (Skill A, contacting jammed Gate 1, non-silent -> emits Severe-Only Push)
    add_robot("R1", 4.6, 10.2, 0.0, "#0072B2", mat_body, mat_dark)
    # R2 (Skill B, approaching Gate 1 from west room -> decides wait vs detour!)
    add_robot("R2", 2.3, 9.6, 10.0, "#007F61", mat_body, mat_dark)
    # R3 (Skill B, already waiting / arriving near T1 via south corridor)
    add_robot("R3", 8.0, 6.2, 85.0, "#007F61", mat_body, mat_dark)
    # R4 (Skill C, experiencing private leg delay gamma=0 in east room)
    add_robot("R4", 12.8, 11.4, -75.0, "#A26700", mat_body, mat_dark)
    # R5 (Skill A, strategic reserve near depot waiting for complementary partner)
    add_robot("R5", 2.4, 3.2, 35.0, "#0072B2", mat_body, mat_dark)

    anchors = {
        "R1": (4.6, 10.2, 0.72),
        "R2": (2.3, 9.6, 0.72),
        "R3": (8.0, 6.2, 0.72),
        "R4": (12.8, 11.4, 0.72),
        "R5": (2.4, 3.2, 0.72),
        "T1": (8.2, 10.2, 0.45),
        "T2": (13.4, 6.2, 0.45),
        "Gate1": (5.6, 10.2, 0.95),
        "Gate1_mid": (5.6, 10.2, 0.15),
        # SoftBayes wait-and-cross path from R2 -> Gate1 -> T1
        "SB_0": (2.3, 9.6, 0.12),
        "SB_1": (4.2, 10.2, 0.12),
        "SB_2": (5.6, 10.2, 0.12),
        "SB_3": (8.2, 10.2, 0.12),
        # Hard-Block long detour path from R2 -> south gap (5.6, 0.8) -> T1
        "HB_0": (2.3, 9.6, 0.12),
        "HB_1": (2.6, 1.0, 0.12),
        "HB_2": (5.6, 0.9, 0.12),
        "HB_3": (7.4, 1.4, 0.12),
        "HB_4": (7.8, 8.8, 0.12),
        "HB_5": (8.2, 10.2, 0.12),
        # Alternate north gap bypass (5.6, 15.3)
        "HN_0": (2.3, 9.6, 0.12),
        "HN_1": (3.2, 15.3, 0.12),
        "HN_2": (5.6, 15.3, 0.12),
        "HN_3": (7.8, 14.4, 0.12),
        "HN_4": (8.2, 10.2, 0.12),
        # R3 path to T1
        "R3_0": (8.0, 6.2, 0.12),
        "R3_1": (8.2, 10.2, 0.12),
        # R4 path to T2 (private delay)
        "R4_0": (12.8, 11.4, 0.12),
        "R4_1": (13.4, 6.2, 0.12),
    }

    # 1. Full Rooms Main Render (isometric 45° azimuth from SE, 36° elevation)
    cam_main = setup_ortho_camera(scene, (8.0, 8.0, 0.5), azimuth_deg=-52.0, elev_deg=36.0, ortho_scale=21.2, res_x=2200, res_y=1380)
    proj_main = project_points(scene, cam_main, anchors)
    scene.render.filepath = str(OUT_DIR / "blender_rooms_main.png")
    bpy.ops.render.render(write_still=True)

    # 2. Same-Camera Doorway Close-Up around Gate 1 (R2 -> Gate1 -> T1 + north bypass)
    bpy.data.objects.remove(cam_main, do_unlink=True)
    cam_door = setup_ortho_camera(scene, (5.4, 11.6, 0.5), azimuth_deg=-52.0, elev_deg=38.0, ortho_scale=11.8, res_x=1400, res_y=860)
    proj_door = project_points(scene, cam_door, anchors)
    scene.render.filepath = str(OUT_DIR / "blender_doorway_closeup.png")
    bpy.ops.render.render(write_still=True)

    return proj_main, proj_door


def build_aisles_scene():
    scene = clear_scene()
    add_lights()
    mat_floor = make_mat("FloorA", "#F4F6F9", roughness=0.80)
    mat_grid = make_mat("GridA", "#E2E8F0", roughness=0.85)
    mat_rim = make_mat("RimA", "#CBD5E1", roughness=0.65)
    mat_wall = make_mat("WallA", "#DCE3EC", roughness=0.70)
    mat_wall_top = make_mat("WallTopA", "#94A3B8", roughness=0.55)
    mat_body = make_mat("RobotBodyA", "#F8FAFC", roughness=0.35, metallic=0.10)
    mat_dark = make_mat("RobotDarkA", "#222A35", roughness=0.40, metallic=0.25)
    mat_gate = make_mat("GateAmberA", "#D97706", roughness=0.25, alpha=0.52, emit=0.35)
    mat_post = make_mat("GatePostA", "#B45309", roughness=0.45, metallic=0.20)
    mat_pad = make_mat("TaskPadA", "#E2E8F0", roughness=0.60)
    mat_ring = make_mat("TaskRimA", "#64748B", roughness=0.50)

    add_floor_and_frame(mat_floor, mat_grid, mat_rim)
    add_walls("aisles", mat_wall, mat_wall_top)
    # Jammed serpentine bottleneck gate at x=8.0, y in [2.0, 6.0]
    add_gate_barrier("AisleGate", 8.0, 2.0, 6.0, mat_gate, mat_post)
    add_task_pad("TA", 13.5, 4.2, ["#0072B2", "#007F61"], mat_pad, mat_ring)
    add_robot("RA1", 6.8, 4.2, 0.0, "#0072B2", mat_body, mat_dark)
    add_robot("RA2", 2.8, 5.4, -15.0, "#007F61", mat_body, mat_dark)

    anchors = {
        "RA1": (6.8, 4.2, 0.72),
        "RA2": (2.8, 5.4, 0.72),
        "TA": (13.5, 4.2, 0.45),
        "AisleGate": (8.0, 4.0, 0.95),
    }
    cam_aisles = setup_ortho_camera(scene, (8.0, 7.6, 0.5), azimuth_deg=-52.0, elev_deg=42.0, ortho_scale=20.5, res_x=1400, res_y=760)
    proj_aisles = project_points(scene, cam_aisles, anchors)
    scene.render.filepath = str(OUT_DIR / "blender_aisles_inset.png")
    bpy.ops.render.render(write_still=True)
    return proj_aisles


if __name__ == "__main__":
    p_main, p_door = build_rooms_scene()
    p_aisles = build_aisles_scene()
    (OUT_DIR / "blender_cameras.json").write_text(
        json.dumps({"rooms_main": p_main, "doorway_closeup": p_door, "aisles_inset": p_aisles}, indent=2)
    )
    print("Blender 3D renders completed successfully.")
