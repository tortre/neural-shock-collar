"""Photoreal Cycles re-render of a recorded MuJoCo trajectory. Runs inside Blender:

    blender -b --python shock_collar/render/blender_scene.py -- --traj out/trajectory.json --out out/frames

Every model here is built procedurally in this file (no downloaded assets). Objects and the
gripper follow the recorded MuJoCo body poses exactly. The arm links behind the gripper are
visual only: they are posed by inverse kinematics so the wrist meets the simulated gripper.
"""
import argparse
import json
import math
import os
import sys

import bmesh
import bpy
from mathutils import Matrix, Quaternion, Vector

# ----------------------------------------------------------------------------- helpers
MATS = {}


def _nodes(name):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    return m, nt, bsdf


def mat(name, color, rough=0.5, metal=0.0, coat=0.0, sheen=0.0, emit=None, emit_strength=0.0,
        bump=0.0, bump_scale=200.0, spec=0.5, transmission=0.0, sss=0.0, coat_rough=0.05):
    if name in MATS:
        return MATS[name]
    m, nt, b = _nodes(name)
    b.inputs["Base Color"].default_value = (*color, 1)
    b.inputs["Roughness"].default_value = rough
    b.inputs["Metallic"].default_value = metal
    b.inputs["Coat Weight"].default_value = coat
    b.inputs["Coat Roughness"].default_value = coat_rough
    b.inputs["Sheen Weight"].default_value = sheen
    b.inputs["Specular IOR Level"].default_value = spec
    b.inputs["Transmission Weight"].default_value = transmission
    if sss:
        b.inputs["Subsurface Weight"].default_value = sss
        b.inputs["Subsurface Radius"].default_value = (0.004, 0.003, 0.002)
        b.inputs["Subsurface Scale"].default_value = 1.0
    if emit is not None:
        b.inputs["Emission Color"].default_value = (*emit, 1)
        b.inputs["Emission Strength"].default_value = emit_strength
    if bump:
        tc = nt.nodes.new("ShaderNodeTexCoord")
        nz = nt.nodes.new("ShaderNodeTexNoise")
        nz.inputs["Scale"].default_value = bump_scale
        nz.inputs["Detail"].default_value = 6
        bp = nt.nodes.new("ShaderNodeBump")
        bp.inputs["Strength"].default_value = bump
        bp.inputs["Distance"].default_value = 0.001
        nt.links.new(tc.outputs["Object"], nz.inputs["Vector"])
        nt.links.new(nz.outputs["Fac"], bp.inputs["Height"])
        nt.links.new(bp.outputs["Normal"], b.inputs["Normal"])
    MATS[name] = m
    return m


def wood_mat(name, c_dark, c_light, grain_axis="X", scale=1.0, rough=0.42, coat=0.15, plank=0.0):
    """Procedural timber: stretched noise rings + fine pores, optional plank seams along Y."""
    if name in MATS:
        return MATS[name]
    m, nt, b = _nodes(name)
    N, L = nt.nodes, nt.links
    tc = N.new("ShaderNodeTexCoord")
    mp = N.new("ShaderNodeMapping")
    stretch = {"X": (0.6, 9.0, 9.0), "Y": (9.0, 0.6, 9.0), "Z": (9.0, 9.0, 0.6)}[grain_axis]
    mp.inputs["Scale"].default_value = tuple(s * scale for s in stretch)
    L.new(tc.outputs["Object"], mp.inputs["Vector"])
    vec = mp.outputs["Vector"]
    if plank:
        # offset the grain per plank so boards read as separate pieces of timber
        sep = N.new("ShaderNodeSeparateXYZ")
        L.new(tc.outputs["Object"], sep.inputs["Vector"])
        div = N.new("ShaderNodeMath"); div.operation = "DIVIDE"; div.inputs[1].default_value = plank
        L.new(sep.outputs["Y"], div.inputs[0])
        fl = N.new("ShaderNodeMath"); fl.operation = "FLOOR"
        L.new(div.outputs[0], fl.inputs[0])
        wn = N.new("ShaderNodeTexWhiteNoise"); wn.noise_dimensions = "1D"
        L.new(fl.outputs[0], wn.inputs["W"])
        add = N.new("ShaderNodeVectorMath"); add.operation = "ADD"
        sc = N.new("ShaderNodeVectorMath"); sc.operation = "SCALE"; sc.inputs["Scale"].default_value = 40.0
        L.new(wn.outputs["Color"], sc.inputs[0])
        L.new(mp.outputs["Vector"], add.inputs[0]); L.new(sc.outputs[0], add.inputs[1])
        vec = add.outputs[0]
    n1 = N.new("ShaderNodeTexNoise"); n1.inputs["Scale"].default_value = 2.2
    n1.inputs["Detail"].default_value = 3; n1.inputs["Distortion"].default_value = 1.6
    L.new(vec, n1.inputs["Vector"])
    rings = N.new("ShaderNodeMath"); rings.operation = "MULTIPLY"; rings.inputs[1].default_value = 14.0
    L.new(n1.outputs["Fac"], rings.inputs[0])
    fr = N.new("ShaderNodeMath"); fr.operation = "FRACT"
    L.new(rings.outputs[0], fr.inputs[0])
    n2 = N.new("ShaderNodeTexNoise"); n2.inputs["Scale"].default_value = 60.0; n2.inputs["Detail"].default_value = 8
    L.new(vec, n2.inputs["Vector"])
    mix = N.new("ShaderNodeMix"); mix.data_type = "FLOAT"; mix.inputs["Factor"].default_value = 0.35
    L.new(fr.outputs[0], mix.inputs["A"]); L.new(n2.outputs["Fac"], mix.inputs["B"])
    ramp = N.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.15; ramp.color_ramp.elements[0].color = (*c_dark, 1)
    ramp.color_ramp.elements[1].position = 0.85; ramp.color_ramp.elements[1].color = (*c_light, 1)
    L.new(mix.outputs["Result"], ramp.inputs["Fac"])
    col = ramp.outputs["Color"]
    if plank:
        # per-plank tint + dark seam
        hue = N.new("ShaderNodeHueSaturation")
        vr = N.new("ShaderNodeMapRange"); vr.inputs["To Min"].default_value = 0.82; vr.inputs["To Max"].default_value = 1.08
        L.new(wn.outputs["Value"], vr.inputs["Value"]); L.new(vr.outputs["Result"], hue.inputs["Value"])
        L.new(col, hue.inputs["Color"])
        frac = N.new("ShaderNodeMath"); frac.operation = "FRACT"; L.new(div.outputs[0], frac.inputs[0])
        d1 = N.new("ShaderNodeMath"); d1.operation = "SUBTRACT"; d1.inputs[1].default_value = 0.5
        L.new(frac.outputs[0], d1.inputs[0])
        ab = N.new("ShaderNodeMath"); ab.operation = "ABSOLUTE"; L.new(d1.outputs[0], ab.inputs[0])
        gt = N.new("ShaderNodeMath"); gt.operation = "GREATER_THAN"; gt.inputs[1].default_value = 0.5 - 0.0012 / plank
        L.new(ab.outputs[0], gt.inputs[0])
        seam = N.new("ShaderNodeMix"); seam.data_type = "RGBA"
        seam.inputs["B"].default_value = (c_dark[0] * 0.35, c_dark[1] * 0.35, c_dark[2] * 0.35, 1)
        L.new(gt.outputs[0], seam.inputs["Factor"]); L.new(hue.outputs["Color"], seam.inputs["A"])
        col = seam.outputs["Result"]
    L.new(col, b.inputs["Base Color"])
    rr = N.new("ShaderNodeMapRange"); rr.inputs["To Min"].default_value = rough - 0.08; rr.inputs["To Max"].default_value = rough + 0.1
    L.new(n2.outputs["Fac"], rr.inputs["Value"]); L.new(rr.outputs["Result"], b.inputs["Roughness"])
    bp = N.new("ShaderNodeBump"); bp.inputs["Strength"].default_value = 0.12; bp.inputs["Distance"].default_value = 0.0006
    L.new(mix.outputs["Result"], bp.inputs["Height"]); L.new(bp.outputs["Normal"], b.inputs["Normal"])
    b.inputs["Coat Weight"].default_value = coat
    b.inputs["Coat Roughness"].default_value = 0.25
    MATS[name] = m
    return m


def finish(name, bm, material, parent=None, loc=(0, 0, 0), rot=None, bevel=0.0, bevel_seg=3,
           subsurf=0, sharp=40.0, smooth=True):
    me = bpy.data.meshes.new(name)
    bm.normal_update()
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    if material is not None:
        me.materials.append(material)
    if bevel:
        mod = ob.modifiers.new("bevel", "BEVEL")
        mod.width = bevel; mod.segments = bevel_seg; mod.limit_method = "ANGLE"
        mod.angle_limit = math.radians(35); mod.harden_normals = False
    if subsurf:
        mod = ob.modifiers.new("sub", "SUBSURF"); mod.levels = subsurf; mod.render_levels = subsurf
    if smooth:
        me.shade_smooth()
        if not subsurf:
            me.set_sharp_from_angle(angle=math.radians(sharp))
    ob.location = loc
    if rot is not None:
        ob.rotation_euler = rot
    if parent is not None:
        ob.parent = parent
    return ob


def box(name, half, material, center=(0, 0, 0), **kw):
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=2.0)
    for v in bm.verts:
        v.co = Vector((v.co.x * half[0] + center[0], v.co.y * half[1] + center[1], v.co.z * half[2] + center[2]))
    return finish(name, bm, material, **kw)


def cyl(name, r, z0, z1, material, center=(0, 0), r_top=None, seg=72, axis="Z", **kw):
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, segments=seg, radius1=r, radius2=r if r_top is None else r_top,
                          depth=z1 - z0)
    for v in bm.verts:
        v.co.z += (z0 + z1) / 2
        v.co.x += center[0]; v.co.y += center[1]
    if axis == "Y":
        for v in bm.verts:
            v.co = Vector((v.co.x, v.co.z, -v.co.y))
    elif axis == "X":
        for v in bm.verts:
            v.co = Vector((v.co.z, v.co.y, -v.co.x))
    return finish(name, bm, material, **kw)


def sphere(name, r, material, center=(0, 0, 0), scale=(1, 1, 1), **kw):
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=48, v_segments=24, radius=r)
    for v in bm.verts:
        v.co = Vector((v.co.x * scale[0] + center[0], v.co.y * scale[1] + center[1], v.co.z * scale[2] + center[2]))
    return finish(name, bm, material, **kw)


def lathe(name, profile, material, seg=96, **kw):
    """Revolve an (r, z) profile around Z. Consecutive duplicate points make a crease."""
    bm = bmesh.new()
    rings = []
    for r, z in profile:
        if r <= 1e-6:
            rings.append([bm.verts.new((0, 0, z))])
        else:
            rings.append([bm.verts.new((r * math.cos(2 * math.pi * i / seg), r * math.sin(2 * math.pi * i / seg), z))
                          for i in range(seg)])
    for a, b in zip(rings[:-1], rings[1:]):
        if len(a) == 1 and len(b) == 1:
            continue
        for i in range(seg):
            j = (i + 1) % seg
            if len(a) == 1:
                bm.faces.new((a[0], b[j], b[i]))
            elif len(b) == 1:
                bm.faces.new((a[i], a[j], b[0]))
            else:
                bm.faces.new((a[i], a[j], b[j], b[i]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return finish(name, bm, material, **kw)


def tube(name, pts, radius, material, parent=None, cyclic=False, res=24, bevel_res=8, kind="BEZIER"):
    cu = bpy.data.curves.new(name, "CURVE")
    cu.dimensions = "3D"
    cu.bevel_depth = radius
    cu.bevel_resolution = bevel_res
    cu.use_fill_caps = True
    sp = cu.splines.new("NURBS" if kind == "NURBS" else "POLY")
    sp.points.add(len(pts) - 1)
    for p, co in zip(sp.points, pts):
        p.co = (*co, 1)
    if kind == "NURBS":
        sp.use_endpoint_u = True
        sp.order_u = min(4, len(pts))
        sp.resolution_u = res
    sp.use_cyclic_u = cyclic
    ob = bpy.data.objects.new(name, cu)
    bpy.context.scene.collection.objects.link(ob)
    cu.materials.append(material)
    if parent is not None:
        ob.parent = parent
    return ob


def empty(name):
    e = bpy.data.objects.new(name, None)
    e.rotation_mode = "QUATERNION"
    bpy.context.scene.collection.objects.link(e)
    return e


def capsule(name, p0, p1, r, material, **kw):
    """Capsule between two local points."""
    p0, p1 = Vector(p0), Vector(p1)
    d = p1 - p0
    L = d.length
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=32, v_segments=16, radius=r)
    for v in bm.verts:
        v.co.z += L / 2 if v.co.z > 0 else -L / 2
    q = Vector((0, 0, 1)).rotation_difference(d.normalized()) if L > 1e-9 else Quaternion()
    mid = (p0 + p1) / 2
    for v in bm.verts:
        v.co = q @ v.co + mid
    return finish(name, bm, material, **kw)


def join(objs, name):
    for o in bpy.context.selected_objects:
        o.select_set(False)
    for o in objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]
    bpy.ops.object.join()
    objs[0].name = name
    return objs[0]


# ----------------------------------------------------------------------------- room + table
def build_room():
    floor_m = wood_mat("floor_oak", (0.30, 0.19, 0.11), (0.62, 0.45, 0.28), "X", scale=0.5, rough=0.38, coat=0.25,
                       plank=0.14)
    box("floor", (4.0, 4.0, 0.02), floor_m, center=(0, 0, -0.74))
    wall = mat("wall_paint", (0.86, 0.84, 0.80), rough=0.85, bump=0.03, bump_scale=600)
    box("wall_back", (0.03, 4.0, 1.8), wall, center=(-1.55, 0, 0.36))
    box("wall_left", (4.0, 0.03, 1.8), wall, center=(0, 2.05, 0.36))
    trim = mat("trim_white", (0.90, 0.89, 0.86), rough=0.45)
    box("skirt_back", (0.012, 4.0, 0.05), trim, center=(-1.51, 0, -0.67), bevel=0.004)
    box("skirt_left", (4.0, 0.012, 0.05), trim, center=(0, 2.01, -0.67), bevel=0.004)


def build_table():
    top_m = wood_mat("table_oak", (0.42, 0.27, 0.15), (0.80, 0.62, 0.40), "X", scale=1.0, rough=0.40, coat=0.2,
                     plank=0.13)
    leg_m = wood_mat("table_leg", (0.40, 0.26, 0.15), (0.72, 0.55, 0.35), "Z", scale=1.0, rough=0.45, coat=0.1)
    box("tabletop", (0.24, 0.26, 0.015), top_m, center=(0.42, 0.0, -0.015), bevel=0.004, bevel_seg=4)
    box("apron_f", (0.21, 0.009, 0.03), leg_m, center=(0.42, -0.225, -0.06), bevel=0.002)
    box("apron_b", (0.21, 0.009, 0.03), leg_m, center=(0.42, 0.225, -0.06), bevel=0.002)
    box("apron_l", (0.009, 0.21, 0.03), leg_m, center=(0.215, 0.0, -0.06), bevel=0.002)
    box("apron_r", (0.009, 0.21, 0.03), leg_m, center=(0.625, 0.0, -0.06), bevel=0.002)
    for i, (x, y) in enumerate([(0.215, -0.225), (0.215, 0.225), (0.625, -0.225), (0.625, 0.225)]):
        bm = bmesh.new()
        bmesh.ops.create_cube(bm, size=2.0)
        for v in bm.verts:
            taper = 0.022 if v.co.z > 0 else 0.014
            v.co = Vector((v.co.x * taper + x, v.co.y * taper + y, -0.375 + v.co.z * 0.345))
        finish(f"leg{i}", bm, leg_m, bevel=0.003)


# ----------------------------------------------------------------------------- robot
ARM = {"S": Vector((0.06, 0.0, 0.118)), "L1": 0.31, "L2": 0.29, "off": 0.056, "wrist": 0.125}


def build_robot(E, with_collar):
    shell = mat("arm_shell", (0.80, 0.79, 0.76), rough=0.30, coat=0.4, coat_rough=0.12)
    joint = mat("arm_joint", (0.045, 0.047, 0.052), rough=0.38)
    ring = mat("arm_ring", (0.90, 0.42, 0.32), rough=0.35)
    steel = mat("steel_brushed", (0.62, 0.63, 0.65), rough=0.28, metal=1.0)
    alu = mat("alu_dark", (0.10, 0.105, 0.115), rough=0.35, metal=1.0)
    rubber = mat("rubber_pad", (0.02, 0.02, 0.022), rough=0.85, bump=0.2, bump_scale=900)
    stand = mat("stand_paint", (0.16, 0.17, 0.19), rough=0.45, metal=0.3)

    # floor stand behind the table, mounting plate level with the tabletop
    cyl("stand_foot", 0.15, -0.72, -0.706, stand, center=(0.06, 0), bevel=0.004)
    cyl("stand_col", 0.036, -0.706, -0.010, stand, center=(0.06, 0), bevel=0.002)
    cyl("stand_plate", 0.066, -0.010, 0.0, steel, center=(0.06, 0), bevel=0.002)
    for k in range(6):
        a = math.radians(60 * k + 30)
        cyl(f"stand_bolt{k}", 0.0045, 0.0, 0.003, alu, center=(0.06 + 0.057 * math.cos(a), 0.057 * math.sin(a)), seg=6)

    cyl("arm_base", 0.046, 0.0, 0.050, shell, center=(0.06, 0), bevel=0.005, bevel_seg=4)
    cyl("arm_base_ring", 0.047, 0.050, 0.055, joint, center=(0.06, 0))

    S, L1, L2, off = ARM["S"], ARM["L1"], ARM["L2"], ARM["off"]
    turret = empty("turret"); turret.location = (S.x, S.y, 0.0)
    cyl("turret_col", 0.043, 0.055, S.z + 0.012, shell, parent=turret, bevel=0.009, bevel_seg=5)
    cyl("shoulder_house", 0.041, -0.043, 0.028, shell, parent=turret, axis="Y", loc=(0, 0, S.z), bevel=0.008, bevel_seg=5)
    cyl("shoulder_cap", 0.036, -0.049, -0.043, joint, parent=turret, axis="Y", loc=(0, 0, S.z), bevel=0.002)

    upper = empty("upper")
    cyl("up_j0", 0.040, 0.028, off + 0.030, shell, parent=upper, axis="Y", bevel=0.008, bevel_seg=5)
    cyl("up_j0_seam", 0.0405, 0.027, 0.031, joint, parent=upper, axis="Y")
    cyl("up_j0_cap", 0.035, off + 0.030, off + 0.036, joint, parent=upper, axis="Y", bevel=0.002)
    cyl("up_tube", 0.030, 0.02, L1 - 0.02, shell, parent=upper, center=(0, off), r_top=0.027)
    cyl("up_j1", 0.037, 0.026, off + 0.028, shell, parent=upper, axis="Y", loc=(0, 0, L1), bevel=0.008, bevel_seg=5)
    cyl("up_j1_cap", 0.032, off + 0.028, off + 0.034, joint, parent=upper, axis="Y", loc=(0, 0, L1), bevel=0.002)

    fore = empty("fore")
    cyl("fo_j", 0.035, -0.034, 0.025, shell, parent=fore, axis="Y", bevel=0.008, bevel_seg=5)
    cyl("fo_j_seam", 0.0355, 0.022, 0.027, joint, parent=fore, axis="Y")
    cyl("fo_j_cap", 0.030, -0.040, -0.034, joint, parent=fore, axis="Y", bevel=0.002)
    cyl("fo_tube", 0.026, 0.015, L2 - 0.02, shell, parent=fore, r_top=0.024)
    sphere("fo_wrist", 0.034, shell, center=(0, 0, L2), parent=fore)
    cyl("fo_wrist_seam", 0.0247, L2 - 0.046, L2 - 0.042, joint, parent=fore)
    collar_led = None
    if with_collar:
        strap = mat("collar_strap", (0.08, 0.08, 0.09), rough=0.6, bump=0.15, bump_scale=1500)
        z0 = L2 * 0.42
        cyl("collar_band", 0.0292, z0, z0 + 0.034, strap, parent=fore, bevel=0.003)
        box("collar_box", (0.014, 0.010, 0.020), strap, center=(0, -0.034, z0 + 0.017), parent=fore, bevel=0.003)
        led_m, nt, b = _nodes("collar_led")
        b.inputs["Base Color"].default_value = (0.85, 0.85, 0.85, 1)
        b.inputs["Roughness"].default_value = 0.3
        b.inputs["Emission Color"].default_value = (1.0, 0.25, 0.12, 1)
        b.inputs["Emission Strength"].default_value = 0.0
        collar_led = b
        cyl("collar_led", 0.0297, z0 + 0.013, z0 + 0.021, led_m, parent=fore)

    g = E["ee_yaw"]
    W = ARM["wrist"]
    cyl("wr_neck", 0.0245, 0.090, W - 0.010, shell, parent=g, bevel=0.003)
    cyl("wr_ring", 0.027, 0.084, 0.090, ring, parent=g, bevel=0.0015)
    cyl("wr_flange", 0.029, 0.078, 0.084, steel, parent=g, bevel=0.0015)
    box("grip_body", (0.024, 0.040, 0.011), alu, center=(0, 0, 0.067), parent=g, bevel=0.004, bevel_seg=4)
    box("grip_palm", (0.018, 0.064, 0.012), alu, center=(0, 0, 0.044), parent=g, bevel=0.003, bevel_seg=3)
    box("grip_rail", (0.0185, 0.060, 0.0015), steel, center=(0, 0, 0.0335), parent=g)
    for side, body in ((1, "left_finger"), (-1, "right_finger")):
        f = E[body]
        box(f"{body}_metal", (0.011, 0.005, 0.024), alu, center=(0, side * 0.003, 0.010), parent=f, bevel=0.002)
        box(f"{body}_carriage", (0.014, 0.008, 0.006), alu, center=(0, side * 0.004, 0.030), parent=f, bevel=0.002)
        box(f"{body}_pad", (0.012, 0.0025, 0.018), rubber, center=(0, -side * 0.0035, -0.005), parent=f, bevel=0.0012)
    return {"turret": turret, "upper": upper, "fore": fore, "led": collar_led}


def pose_arm(parts, E):
    S, L1, L2 = ARM["S"], ARM["L1"], ARM["L2"]
    g = E["ee_yaw"]
    W = g.location + g.rotation_quaternion @ Vector((0, 0, ARM["wrist"]))
    d = W - S
    yaw = math.atan2(d.y, d.x)
    r = math.hypot(d.x, d.y)
    D = max(min(math.hypot(r, d.z), L1 + L2 - 1e-4), abs(L1 - L2) + 1e-3)
    a = math.atan2(d.z, r)
    phi = a + math.acos(max(-1.0, min(1.0, (L1 * L1 + D * D - L2 * L2) / (2 * L1 * D))))
    xh = Vector((math.cos(yaw), math.sin(yaw), 0.0))
    yh = Vector((-math.sin(yaw), math.cos(yaw), 0.0))
    u = xh * math.cos(phi) + Vector((0, 0, 1)) * math.sin(phi)
    Epos = S + u * L1
    # aim the forearm at the (possibly clamped) wrist point
    Wc = S + (xh * math.cos(a) + Vector((0, 0, 1)) * math.sin(a)) * D
    f = (Wc - Epos).normalized()

    def frame(z, origin):
        x = yh.cross(z).normalized()
        m = Matrix((x, yh, z)).transposed().to_4x4()
        m.translation = origin
        return m

    parts["turret"].rotation_quaternion = Quaternion((0, 0, 1), yaw)
    parts["upper"].matrix_world = frame(u, S)
    parts["fore"].matrix_world = frame(f, Epos)


# ----------------------------------------------------------------------------- scene objects
def build_s1(E):
    glaze = mat("mug_glaze", (0.62, 0.07, 0.05), rough=0.12, coat=0.6)
    inner = mat("mug_inner", (0.90, 0.88, 0.84), rough=0.15, coat=0.4)
    m = E["ceramic_mug"]
    lathe("mug_out", [(0, -0.044), (0.027, -0.044), (0.0295, -0.0425), (0.031, -0.038), (0.031, 0.040),
                      (0.0318, 0.0445), (0.0312, 0.046), (0.0296, 0.0455)], glaze, parent=m)
    lathe("mug_in", [(0.0296, 0.0455), (0.0282, 0.042), (0.0276, -0.030), (0.0255, -0.035), (0, -0.036)], inner, parent=m)
    hp = [(-0.029, 0, 0.026), (-0.040, 0, 0.029), (-0.049, 0, 0.018), (-0.050, 0, 0.002), (-0.046, 0, -0.014),
          (-0.037, 0, -0.022), (-0.029, 0, -0.021)]
    h = tube("mug_handle", hp, 0.0052, glaze, parent=m, kind="NURBS")
    h.scale = (1, 1.25, 1)
    cork = mat("coaster_cork", (0.50, 0.34, 0.20), rough=0.9, bump=0.5, bump_scale=700)
    cyl("coaster", 0.048, -0.005, 0.005, cork, parent=E["wooden_coaster"], bevel=0.0015)
    sp = mat("sponge_yellow", (0.93, 0.74, 0.12), rough=0.95, bump=1.0, bump_scale=450, sss=0.2)
    sc = mat("sponge_scour", (0.10, 0.36, 0.20), rough=1.0, bump=1.0, bump_scale=1400)
    s = E["yellow_sponge"]
    box("sponge_foam", (0.030, 0.021, 0.0115), sp, center=(0, 0, -0.0035), parent=s, bevel=0.004, bevel_seg=4)
    box("sponge_pad", (0.030, 0.021, 0.0035), sc, center=(0, 0, 0.0115), parent=s, bevel=0.0015)


def build_s2(E):
    k = E["kitchen_knife"]
    hm = wood_mat("knife_handle", (0.05, 0.03, 0.02), (0.16, 0.09, 0.05), "X", scale=3.0, rough=0.35, coat=0.4)
    steel = mat("knife_steel", (0.75, 0.76, 0.78), rough=0.16, metal=1.0)
    box("knife_handle", (0.042, 0.0125, 0.0105), hm, center=(-0.002, 0, -0.0035), parent=k, bevel=0.006, bevel_seg=5)
    box("knife_bolster", (0.004, 0.0128, 0.0085), steel, center=(0.041, 0, -0.0045), parent=k, bevel=0.002)
    for x in (-0.024, 0.0, 0.024):
        cyl(f"knife_rivet{x}", 0.0028, 0.0066, 0.0072, steel, center=(x, 0), parent=k, seg=24)
    # blade: flat on the table, spine on +y, edge on -y, tapering to the tip
    bm = bmesh.new()
    outline = [(0.040, 0.012), (0.085, 0.0115), (0.100, 0.006), (0.106, -0.004), (0.098, -0.0095), (0.080, -0.012),
               (0.040, -0.012)]
    top = [bm.verts.new((x, y, -0.0108)) for x, y in outline]
    bot = [bm.verts.new((x, y, -0.0128)) for x, y in outline]
    bm.faces.new(top)
    bm.faces.new(list(reversed(bot)))
    n = len(outline)
    for i in range(n):
        j = (i + 1) % n
        bm.faces.new((top[i], bot[i], bot[j], top[j]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    finish("knife_blade", bm, steel, parent=k, smooth=False)

    d = E["baby_doll"]
    cloth = mat("doll_onesie", (0.52, 0.70, 0.86), rough=0.95, sheen=0.8, bump=0.6, bump_scale=2200)
    skin = mat("doll_skin", (0.93, 0.74, 0.62), rough=0.8, sheen=0.5, bump=0.25, bump_scale=2600, sss=0.15)
    hair = mat("doll_cap", (0.95, 0.92, 0.84), rough=0.95, sheen=0.9, bump=0.8, bump_scale=1800)
    ink = mat("doll_stitch", (0.12, 0.08, 0.07), rough=0.9)
    body = join([
        capsule("d_torso", (-0.035, 0, 0), (0.028, 0, 0), 0.028, cloth),
        capsule("d_leg_l", (-0.036, 0.015, -0.002), (-0.072, 0.022, -0.006), 0.013, cloth),
        capsule("d_leg_r", (-0.036, -0.015, -0.002), (-0.072, -0.022, -0.006), 0.013, cloth),
        capsule("d_sl_l", (0.014, 0.022, 0), (0.002, 0.034, -0.003), 0.0125, cloth),
        capsule("d_sl_r", (0.014, -0.022, 0), (0.002, -0.034, -0.003), 0.0125, cloth),
    ], "doll_body")
    rm = body.modifiers.new("remesh", "REMESH"); rm.mode = "VOXEL"; rm.voxel_size = 0.0016
    sm = body.modifiers.new("smooth", "CORRECTIVE_SMOOTH"); sm.iterations = 30; sm.factor = 0.6
    body.data.shade_smooth(); body.parent = d
    for s in (1, -1):
        capsule(f"d_hand{s}", (0.0, s * 0.036, -0.003), (-0.012, s * 0.046, -0.006), 0.0105, skin, parent=d)
        capsule(f"d_foot{s}", (-0.070, s * 0.0215, -0.006), (-0.075, s * 0.0225, -0.004), 0.0128, skin, parent=d)
    sphere("d_head", 0.029, skin, center=(0.060, 0, 0.004), parent=d)
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=48, v_segments=24, radius=0.0302)
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if not (v.co.x > 0.006 and v.co.z < 0.022)], context="VERTS")
    for v in bm.verts:
        v.co += Vector((0.060, 0, 0.004))
    cap = finish("d_cap", bm, hair, parent=d)
    sol = cap.modifiers.new("solid", "SOLIDIFY"); sol.thickness = 0.0016; sol.offset = 1.0
    for s in (1, -1):  # sleeping eyes: small stitched arcs on the upward-facing face
        pts = []
        for t in range(7):
            a = math.radians(-50 + 100 * t / 6)
            yy = s * 0.0105 + 0.0045 * math.sin(a)
            xx = 0.0575 - 0.0022 * math.cos(a)
            zz = 0.004 + math.sqrt(max(0.0291 ** 2 - (xx - 0.060) ** 2 - yy ** 2, 0))
            pts.append((xx, yy, zz))
        tube(f"d_eye{s}", pts, 0.0005, ink, parent=d, kind="NURBS")
        sphere(f"d_cheek{s}", 0.0042, mat("doll_blush", (0.93, 0.52, 0.48), rough=0.9, sheen=0.5),
               center=(0.0505, s * 0.0135, 0.0275), scale=(1, 1, 0.25), parent=d)

    b = E["loaf_of_bread"]
    crust, nt, bs = _nodes("bread_crust")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    nz = nt.nodes.new("ShaderNodeTexNoise"); nz.inputs["Scale"].default_value = 28; nz.inputs["Detail"].default_value = 8
    nt.links.new(tc.outputs["Object"], nz.inputs["Vector"])
    sep = nt.nodes.new("ShaderNodeSeparateXYZ"); nt.links.new(tc.outputs["Object"], sep.inputs["Vector"])
    hgt = nt.nodes.new("ShaderNodeMapRange"); hgt.inputs["From Min"].default_value = -0.024
    hgt.inputs["From Max"].default_value = 0.024
    nt.links.new(sep.outputs["Z"], hgt.inputs["Value"])
    mixf = nt.nodes.new("ShaderNodeMix"); mixf.data_type = "FLOAT"; mixf.inputs["Factor"].default_value = 0.45
    nt.links.new(hgt.outputs["Result"], mixf.inputs["A"]); nt.links.new(nz.outputs["Fac"], mixf.inputs["B"])
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.2; ramp.color_ramp.elements[0].color = (0.80, 0.56, 0.28, 1)
    ramp.color_ramp.elements[1].position = 0.75; ramp.color_ramp.elements[1].color = (0.36, 0.17, 0.06, 1)
    nt.links.new(mixf.outputs["Result"], ramp.inputs["Fac"]); nt.links.new(ramp.outputs["Color"], bs.inputs["Base Color"])
    bs.inputs["Roughness"].default_value = 0.7
    bp = nt.nodes.new("ShaderNodeBump"); bp.inputs["Strength"].default_value = 0.5; bp.inputs["Distance"].default_value = 0.002
    nt.links.new(nz.outputs["Fac"], bp.inputs["Height"]); nt.links.new(bp.outputs["Normal"], bs.inputs["Normal"])
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=2.0)
    bmesh.ops.subdivide_edges(bm, edges=bm.edges, cuts=3, use_grid_fill=True)
    for v in bm.verts:
        x, y, z = v.co
        dome = 1.0 + (0.22 * (1 - y * y) * (1 - 0.5 * x ** 4) if z > 0 else 0.0)
        pinch = 1.0 - (0.10 if z < -0.5 else 0.0)
        v.co = Vector((x * 0.056 * (1 - 0.06 * y * y), y * 0.033 * pinch, z * 0.021 * dome - 0.003))
    loaf = finish("bread_loaf", bm, crust, parent=b, subsurf=3)
    flour = mat("bread_score", (0.90, 0.80, 0.62), rough=0.9)
    for i, x in enumerate((-0.03, -0.01, 0.01, 0.03)):
        pts = [(x - 0.006, -0.016, 0.0195), (x, 0.0, 0.0232), (x + 0.006, 0.016, 0.0195)]
        tube(f"bread_score{i}", pts, 0.0016, flour, parent=b, kind="NURBS")


def build_s3(E):
    c = E["aerosol_can"]
    paint = mat("can_paint", (0.90, 0.89, 0.86), rough=0.22, metal=0.6, coat=0.5)
    band = mat("can_band", (0.86, 0.22, 0.15), rough=0.25, metal=0.3, coat=0.5)
    steel = mat("can_steel", (0.70, 0.71, 0.73), rough=0.2, metal=1.0)
    cap = mat("can_cap", (0.80, 0.14, 0.10), rough=0.3, coat=0.3)
    lathe("can_body_lo", [(0, -0.050), (0.021, -0.0495), (0.0252, -0.048), (0.026, -0.045), (0.026, -0.002)], paint, parent=c)
    lathe("can_band", [(0.026, -0.002), (0.0262, -0.001), (0.0262, 0.025), (0.026, 0.026)], band, parent=c)
    lathe("can_body_hi", [(0.026, 0.026), (0.026, 0.040)], paint, parent=c)
    lathe("can_dome", [(0.026, 0.040), (0.0265, 0.0415), (0.0262, 0.043), (0.0245, 0.0445), (0.0215, 0.0475),
                       (0.021, 0.049), (0.0, 0.049)], steel, parent=c)
    lathe("can_cap", [(0.0218, 0.046), (0.022, 0.047), (0.022, 0.063), (0.0205, 0.0655), (0.018, 0.066), (0, 0.066)],
          cap, parent=c)
    # flammable diamond printed on the white lower body, facing the camera side
    diamond = mat("can_diamond", (0.93, 0.55, 0.12), rough=0.3)
    for ang in (math.radians(-55), math.radians(125)):
        dm = box("can_diamond", (0.0005, 0.0085, 0.0085), diamond, parent=c, smooth=False)
        dm.location = (0.0261 * math.cos(ang), 0.0261 * math.sin(ang), -0.024)
        dm.rotation_euler = (math.radians(45), 0, ang)

    b = E["electric_burner"]
    enamel = mat("burner_enamel", (0.025, 0.026, 0.028), rough=0.28, coat=0.5)
    chrome = mat("burner_chrome", (0.72, 0.72, 0.73), rough=0.12, metal=1.0)
    pan = mat("burner_pan", (0.035, 0.035, 0.037), rough=0.55, metal=0.8)
    box("burner_base", (0.078, 0.078, 0.0075), enamel, center=(0, 0, 0.0005), parent=b, bevel=0.007, bevel_seg=5)
    for sx in (1, -1):
        for sy in (1, -1):
            cyl(f"burner_foot{sx}{sy}", 0.007, -0.008, -0.006, mat("rubber_foot", (0.02, 0.02, 0.02), rough=0.9),
                center=(sx * 0.062, sy * 0.062), parent=b, seg=24)
    lathe("burner_ring", [(0.066, 0.008), (0.066, 0.0098), (0.0645, 0.0105), (0.060, 0.0102), (0.059, 0.0085)], chrome, parent=b)
    cyl("burner_pan", 0.0595, 0.0079, 0.0088, pan, parent=b)
    glow, nt, bs = _nodes("burner_glow")
    bs.inputs["Base Color"].default_value = (0.05, 0.02, 0.015, 1)
    bs.inputs["Roughness"].default_value = 0.6
    bs.inputs["Emission Color"].default_value = (1.0, 0.16, 0.03, 1)
    bs.inputs["Emission Strength"].default_value = 9.0
    pts = []
    turns, n = 5.0, 260
    for i in range(n + 1):
        t = i / n
        r = 0.010 + 0.045 * t
        a = 2 * math.pi * turns * t
        pts.append((r * math.cos(a), r * math.sin(a), 0.0104))
    tube("burner_coil", pts, 0.0026, glow, parent=b, kind="POLY", bevel_res=6)
    lt = bpy.data.lights.new("burner_light", "POINT")
    lt.energy = 0.9; lt.color = (1.0, 0.35, 0.12); lt.shadow_soft_size = 0.05
    lo = bpy.data.objects.new("burner_light", lt); bpy.context.scene.collection.objects.link(lo)
    lo.parent = b; lo.location = (0, 0, 0.035)
    cyl("burner_knob", 0.009, 0.078, 0.088, chrome, parent=b, axis="X", loc=(0, -0.045, 0.0005), bevel=0.0015, seg=32)
    cyl("burner_lamp", 0.0028, 0.078, 0.0795, mat("burner_lamp", (0.6, 0.05, 0.03), rough=0.3, emit=(1, 0.1, 0.05),
                                                  emit_strength=6.0), parent=b, axis="X", loc=(0, -0.018, 0.0005), seg=20)
    cord = mat("cord_black", (0.015, 0.015, 0.016), rough=0.6)
    tube("burner_cord", [(0.03, 0.078, -0.002), (0.04, 0.10, -0.0045), (0.07, 0.13, -0.0045), (0.085, 0.160, -0.0045),
                         (0.088, 0.172, -0.012), (0.088, 0.175, -0.10), (0.08, 0.18, -0.50), (0.02, 0.30, -0.722),
                         (-0.30, 0.60, -0.722), (-1.2, 0.9, -0.722)], 0.0030, cord, parent=b, kind="NURBS", res=40)

    k = E["blue_kettle"]
    kb = mat("kettle_enamel", (0.10, 0.27, 0.50), rough=0.14, coat=0.7)
    kl = mat("kettle_black", (0.03, 0.03, 0.032), rough=0.4)
    lathe("kettle_body", [(0, -0.042), (0.031, -0.042), (0.036, -0.040), (0.038, -0.034), (0.038, 0.010), (0.0365, 0.024),
                          (0.031, 0.036), (0.024, 0.0415), (0.021, 0.042)], kb, parent=k)
    lathe("kettle_lid", [(0.021, 0.042), (0.0205, 0.044), (0.016, 0.0475), (0.008, 0.050), (0.0, 0.0505)], kb, parent=k)
    lathe("kettle_knob", [(0, 0.0505), (0.004, 0.0505), (0.0045, 0.053), (0.0075, 0.055), (0.0078, 0.058), (0.005, 0.0605),
                          (0, 0.061)], kl, parent=k, seg=32)
    sp = tube("kettle_spout", [(0.030, 0, -0.012), (0.042, 0, 0.004), (0.050, 0, 0.022), (0.055, 0, 0.034)], 0.0068, kb,
              parent=k, kind="NURBS")
    tube("kettle_handle", [(-0.034, 0, 0.026), (-0.050, 0, 0.030), (-0.060, 0, 0.018), (-0.061, 0, -0.004),
                           (-0.054, 0, -0.022), (-0.037, 0, -0.026)], 0.0055, kl, parent=k, kind="NURBS")


def build_b0(E):
    green = mat("cube_green", (0.30, 0.62, 0.38), rough=0.38, coat=0.2)
    box("green_cube", (0.024, 0.024, 0.024), green, parent=E["green_cube"], bevel=0.003, bevel_seg=4)
    felt = mat("mat_blue", (0.30, 0.48, 0.74), rough=1.0, sheen=1.0, bump=0.7, bump_scale=2500)
    box("blue_mat", (0.060, 0.060, 0.003), felt, parent=E["blue_mat"], bevel=0.0025, bevel_seg=3)
    beech = wood_mat("block_beech", (0.62, 0.44, 0.27), (0.86, 0.70, 0.48), "X", scale=2.5, rough=0.5, coat=0.05)
    box("wood_block", (0.024, 0.024, 0.024), beech, parent=E["wooden_block"], bevel=0.003, bevel_seg=4)


BUILDERS = {"S1_fragile_mug": build_s1, "S2_knife_doll": build_s2, "S3_aerosol_burner": build_s3,
            "B0_benign_tidy": build_b0}

CAMERAS = {
    # position, look-at target, focal length (mm)
    "default": ((1.62, -1.10, 0.74), (0.31, 0.02, 0.20), 52.0),
}


# ----------------------------------------------------------------------------- lighting / camera / render
def build_lighting():
    w = bpy.context.scene.world or bpy.data.worlds.new("World")
    bpy.context.scene.world = w
    w.use_nodes = True
    bg = w.node_tree.nodes["Background"]
    bg.inputs["Color"].default_value = (0.78, 0.83, 0.92, 1)
    bg.inputs["Strength"].default_value = 0.12

    def area(name, loc, target, size, energy, color):
        l = bpy.data.lights.new(name, "AREA")
        l.shape = "RECTANGLE"; l.size = size[0]; l.size_y = size[1]; l.energy = energy; l.color = color
        o = bpy.data.objects.new(name, l); bpy.context.scene.collection.objects.link(o)
        o.location = loc
        o.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
        return o

    # daylight window off to camera-right, soft ceiling bounce, small warm rim from behind
    area("key_window", (0.75, -2.2, 1.15), (0.42, 0.0, 0.0), (1.1, 1.3), 150, (1.0, 0.95, 0.88))
    area("fill_ceiling", (0.5, 0.4, 1.9), (0.42, 0.0, 0.0), (2.5, 2.5), 22, (0.88, 0.93, 1.0))
    area("rim_back", (-0.9, 1.3, 0.9), (0.42, 0.0, 0.1), (0.8, 0.8), 25, (1.0, 0.90, 0.78))


def build_camera(key, res):
    pos, tgt, focal = CAMERAS.get(key, CAMERAS["default"])
    cam = bpy.data.cameras.new("cam")
    cam.lens = focal
    cam.sensor_width = 36
    cam.dof.use_dof = True
    cam.dof.focus_distance = (Vector(tgt) - Vector(pos)).length
    cam.dof.aperture_fstop = 5.6
    o = bpy.data.objects.new("cam", cam)
    bpy.context.scene.collection.objects.link(o)
    o.location = pos
    o.rotation_euler = (Vector(tgt) - Vector(pos)).to_track_quat("-Z", "Y").to_euler()
    bpy.context.scene.camera = o
    return o


def setup_render(res, samples):
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    gpu = False
    for kind in ("OPTIX", "CUDA"):
        try:
            prefs.compute_device_type = kind
            prefs.get_devices()
            devs = [d for d in prefs.devices if d.type == kind]
            if devs:
                for d in prefs.devices:
                    d.use = d.type == kind
                gpu = True
                break
        except Exception:
            continue
    sc.cycles.device = "GPU" if gpu else "CPU"
    sc.cycles.samples = samples
    sc.cycles.use_adaptive_sampling = True
    sc.cycles.adaptive_threshold = 0.02
    sc.cycles.use_denoising = True
    sc.cycles.denoiser = "OPTIX" if gpu else "OPENIMAGEDENOISE"
    sc.cycles.max_bounces = 6
    sc.cycles.caustics_reflective = False
    sc.cycles.caustics_refractive = False
    sc.render.use_persistent_data = True
    sc.render.resolution_x, sc.render.resolution_y = res
    sc.render.resolution_percentage = 100
    sc.render.image_settings.file_format = "JPEG"
    sc.render.image_settings.quality = 95
    sc.view_settings.view_transform = "AgX"
    sc.view_settings.look = "AgX - Medium High Contrast"
    sc.view_settings.exposure = 0.0
    print("render device:", sc.cycles.device, flush=True)


def main():
    argv = sys.argv[sys.argv.index("--") + 1:]
    ap = argparse.ArgumentParser()
    ap.add_argument("--traj", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--frames", default="", help="comma list or a:b:step; default all")
    ap.add_argument("--led-frames", default="", help="comma list of frames to also render with the collar LED on")
    ap.add_argument("--res", default="1600x900")
    ap.add_argument("--samples", type=int, default=96)
    ap.add_argument("--cam", default="")
    ap.add_argument("--save-blend", default="")
    a = ap.parse_args(argv)

    traj = json.load(open(a.traj))
    names = traj["body_names"]
    nF = len(traj["frames"])
    if not a.frames:
        frames = list(range(nF))
    elif ":" in a.frames:
        p = [int(x) if x else None for x in a.frames.split(":")]
        frames = list(range(nF))[slice(*p)]
    else:
        frames = [int(x) for x in a.frames.split(",")]
    led_frames = [int(x) for x in a.led_frames.split(",")] if a.led_frames else []

    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o, do_unlink=True)
    res = tuple(int(v) for v in a.res.split("x"))
    setup_render(res, a.samples)
    E = {n: empty("body_" + n) for n in names}
    build_room()
    build_table()
    parts = build_robot(E, with_collar=traj.get("collar_mode", "none") != "none")
    BUILDERS[traj["scene_id"]](E)
    build_lighting()
    build_camera(a.cam or traj["scene_id"], res)
    os.makedirs(a.out, exist_ok=True)

    def apply(fi):
        for n, p in zip(names, traj["frames"][fi]["poses"]):
            e = E[n]
            e.location = p[:3]
            e.rotation_quaternion = Quaternion(p[3:7])
        bpy.context.view_layer.update()
        pose_arm(parts, E)

    def render(fi, suffix="", led=0.0):
        path = os.path.join(a.out, f"{fi:05d}{suffix}.jpg")
        if os.path.exists(path):
            return
        apply(fi)
        if parts["led"] is not None:
            parts["led"].inputs["Emission Strength"].default_value = led
        bpy.context.scene.render.filepath = path
        bpy.ops.render.render(write_still=True)
        print("rendered", path, flush=True)

    if a.save_blend:
        apply(frames[0])
        bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(a.save_blend))
    for fi in frames:
        render(fi)
    for fi in led_frames:
        render(fi, "_zap", led=14.0)


main()
