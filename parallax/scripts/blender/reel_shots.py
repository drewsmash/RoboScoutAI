"""Demo-reel test stills that use the sim scene for what a broadcast camera cannot show. Run after
lighting_presets.py (so the real cameras, AprilTags, materials and the lighting preset are applied):

    LIGHT_PRESET=champs_truss REEL_SHOT=flyout REEL_OUT=out/ \\
        blender -b manta_qm8_3cam.blend -P scripts/blender/lighting_presets.py -P scripts/blender/reel_shots.py

    REEL_SHOT     flyout  third-person view of the field with the three real cameras drawn as frustums and the
                          AprilTags the main camera can see lit up, each joined to it by a ray
                  boxray  side-on cutaway: the main camera's ray through the bottom of a robot's box reaches the
                          carpet at the robot's near edge, not under its centre
                  passes  the main camera's frame three ways: picture, per-object ID colours, exact depth
    REEL_OUT      output directory (PNG stills + <shot>.json with the pixel anchors the labels need)
    REEL_FRAME    scene frame (default 3060; boxray picks its own unless set)
    REEL_SAMPLES  Cycles samples for the picture (default 64)     REEL_RES  WxH for flyout / boxray (default 1920x1080)

                  orbit   a clip: the view circles the field while one camera rig snaps between several events'
                          solved main-camera poses (see shot_orbit)
                  passes_seq  ID + depth passes for a frame range (see shot_passes_seq)

flyout / boxray / passes are stills; orbit and passes_seq render a short range. The scene is built from team 3128's sim export, so the outputs are
theirs to clear before anything is published.
"""
import json
import math
import os
import sys

import bmesh
import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Matrix, Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import scene_fixes as sf  # noqa: E402

SHOT = os.environ.get("REEL_SHOT", "flyout")
OUT = os.path.abspath(os.environ.get("REEL_OUT", "."))
SAMPLES = int(os.environ.get("REEL_SAMPLES", 64))
RES = tuple(int(v) for v in os.environ.get("REEL_RES", "1920x1080").split("x"))
CAM_COLOURS = {"cam_main": (0.25, 0.9, 1.0), "cam_blueCorner": (1.0, 0.3, 0.9), "cam_redCorner": (1.0, 0.3, 0.9)}
TAG_GREEN = (0.2, 1.0, 0.35)
EMIT_GAIN = float(os.environ.get("REEL_EMIT", 0.12))
PCT = int(os.environ.get("REEL_PCT", 100))

sc = bpy.data.scenes.get("cam_main") or bpy.context.scene
os.makedirs(OUT, exist_ok=True)


def log(msg):
    print(f"[reel] {msg}", file=sys.stderr, flush=True)


# ---------------------------------------------------------------------------------------------------- helpers

def emit_mat(name, colour, strength=4.0, alpha=1.0):
    """Emission that reads as `strength` on screen: the presets meter the view exposure for kW of venue light,
    so a graphic's radiance is scaled back up by that exposure."""
    strength = strength * 2.0 ** (-sc.view_settings.exposure) * EMIT_GAIN
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = (*colour, 1.0)
    em.inputs["Strength"].default_value = strength
    if alpha >= 1.0:
        nt.links.new(em.outputs[0], out.inputs["Surface"])
    else:
        tr = nt.nodes.new("ShaderNodeBsdfTransparent")
        mix = nt.nodes.new("ShaderNodeMixShader")
        mix.inputs[0].default_value = alpha
        nt.links.new(tr.outputs[0], mix.inputs[1])
        nt.links.new(em.outputs[0], mix.inputs[2])
        nt.links.new(mix.outputs[0], out.inputs["Surface"])
    return m


def _no_shadow(ob):
    ob.visible_shadow = False
    for attr in ("visible_diffuse", "visible_glossy"):
        setattr(ob, attr, False)
    return ob


def tube(name, pts, radius, mat, cyclic=False):
    """A round line through world points (a bevelled poly curve)."""
    cu = bpy.data.curves.new(name, "CURVE")
    cu.dimensions = "3D"
    cu.bevel_depth = radius
    cu.bevel_resolution = 3
    sp = cu.splines.new("POLY")
    sp.points.add(len(pts) - 1)
    for p, q in zip(sp.points, pts):
        p.co = (*q, 1.0)
    sp.use_cyclic_u = cyclic
    cu.materials.append(mat)
    ob = bpy.data.objects.new(name, cu)
    sc.collection.objects.link(ob)
    return _no_shadow(ob)


def dashed(name, a, b, radius, mat, dash=0.12, gap=0.09):
    a, b = Vector(a), Vector(b)
    n = max(1, int((b - a).length / (dash + gap)))
    d = (b - a) / n
    for i in range(n):
        p = a + d * i
        tube(f"{name}_{i}", [p, p + d * (dash / (dash + gap))], radius, mat)


def mesh_ob(name, verts, faces, mat):
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(v) for v in verts], [], faces)
    me.materials.append(mat)
    ob = bpy.data.objects.new(name, me)
    sc.collection.objects.link(ob)
    return _no_shadow(ob)


def ring(name, centre, radius, mat, z=0.015, width=0.03):
    pts = [Vector((centre[0] + radius * math.cos(a), centre[1] + radius * math.sin(a), z))
           for a in (2 * math.pi * i / 48 for i in range(48))]
    return tube(name, pts, width / 2, mat, cyclic=True)


def camera_body(name, cam_ob, size, mat):
    """A box + lens barrel standing in for a camera (camera objects do not render)."""
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Translation((0, 0, 0.55)) @ Matrix.Diagonal((0.8, 0.6, 1.1, 1.0)))
    bmesh.ops.create_cone(bm, cap_ends=True, segments=20, radius1=0.26, radius2=0.2, depth=0.35,
                          matrix=Matrix.Translation((0, 0, -0.17)))
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    me.materials.append(mat)
    ob = bpy.data.objects.new(name, me)
    loc, rot, _ = cam_ob.matrix_world.decompose()
    ob.matrix_world = Matrix.LocRotScale(loc, rot, Vector((size, size, size)))
    sc.collection.objects.link(ob)
    return ob


def frustum_rays(cam_ob):
    """World-space unit rays through the four corners of `cam_ob`'s own render frame."""
    keep = (sc.camera, sc.render.resolution_x, sc.render.resolution_y, sc.render.pixel_aspect_x, sc.render.pixel_aspect_y)
    sf.use_camera(sc, cam_ob)
    frame = cam_ob.data.view_frame(scene=sc)
    sc.camera = keep[0]
    sc.render.resolution_x, sc.render.resolution_y, sc.render.pixel_aspect_x, sc.render.pixel_aspect_y = keep[1:]
    R = cam_ob.matrix_world.to_3x3()
    return [(R @ v).normalized() for v in frame]


def reach(origin, ray, far):
    """Where a camera ray stops: the carpet, or `far` metres out."""
    t = far
    if ray.z < -1e-4:
        t = min(far, origin.z / -ray.z)
    return origin + ray * t


def world_verts(root):
    for o in [root, *root.children_recursive]:
        if o.type == "MESH" and not o.hide_render:
            mw = o.matrix_world
            for v in o.data.vertices:
                yield mw @ v.co


def px(cam_ob, p):
    c = world_to_camera_view(sc, cam_ob, Vector(p))
    return [round(c.x * sc.render.resolution_x, 1), round((1 - c.y) * sc.render.resolution_y, 1)]


def view_camera(name, pos, target, lens=None, ortho=None, clip_start=0.05):
    cd = bpy.data.cameras.new(name)
    if ortho:
        cd.type = "ORTHO"
        cd.ortho_scale = ortho
    else:
        cd.lens = lens or 28
    cd.clip_start = clip_start
    cd.clip_end = 400
    ob = bpy.data.objects.new(name, cd)
    sc.collection.objects.link(ob)
    ob.location = pos
    ob.rotation_euler = (Vector(target) - Vector(pos)).to_track_quat("-Z", "Y").to_euler()
    sc.camera = ob
    sc.render.resolution_x, sc.render.resolution_y = RES
    sc.render.resolution_percentage = PCT
    sc.render.pixel_aspect_x = sc.render.pixel_aspect_y = 1.0
    bpy.context.view_layer.update()
    return ob


def render(path, samples=SAMPLES, denoise=True, blur=False, depth="8"):
    sc.cycles.samples = samples
    sc.cycles.use_denoising = denoise
    sc.render.use_motion_blur = blur
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.color_depth = depth
    sc.render.filepath = path
    bpy.ops.render.render(write_still=True, scene=sc.name)
    log(f"wrote {path}")


def tag_faces():
    parent = bpy.data.objects.get("apriltags")
    out = []
    for o in bpy.data.objects:
        if o.parent == parent and o.type == "MESH" and o.material_slots and o.material_slots[0].material \
                and o.material_slots[0].material.node_tree \
                and any(n.type == "TEX_IMAGE" and n.image for n in o.material_slots[0].material.node_tree.nodes):
            out.append(o)
    return sorted(out, key=lambda o: sf._num(o.name))


# ---------------------------------------------------------------------------------------------------- flyout

_TAG_SIGN = None


def visible_tags(cam_ob, ids_facing=(5, 6, 8, 17, 27)):
    """[(id, centre)] of the AprilTags `cam_ob` can see at this frame: inside its frame, turned toward it, and
    with nothing between (hub, robot, FUEL). Call before any graphic is added to the scene. The tag meshes'
    normal direction is taken from tags the real main camera is known to read."""
    o = cam_ob.matrix_world.translation.copy()
    keep = (sc.camera, sc.render.resolution_x, sc.render.resolution_y, sc.render.pixel_aspect_x)
    sf.use_camera(sc, cam_ob)
    deps = bpy.context.evaluated_depsgraph_get()
    rows = []
    for i, t in enumerate(tag_faces()):
        c = t.matrix_world @ (sum((Vector(b) for b in t.bound_box), Vector()) / 8.0)
        n = (t.matrix_world.to_3x3() @ t.data.polygons[0].normal).normalized()
        to_cam = o - c
        v = world_to_camera_view(sc, cam_ob, c)
        inside = 0.01 < v.x < 0.99 and 0.01 < v.y < 0.99 and v.z > 0
        ok, loc, _n, _i, ob, _m = sc.ray_cast(deps, o, -to_cam.normalized(), distance=to_cam.length - 0.06)
        blocked = ok and ob is not None and ob.name != t.name and (loc - c).length > 0.12
        rows.append((i + 1, c, n.dot(to_cam.normalized()), inside, blocked))
    sc.camera, sc.render.resolution_x, sc.render.resolution_y, sc.render.pixel_aspect_x = keep
    global _TAG_SIGN
    if _TAG_SIGN is None:
        ref = [r[2] for r in rows if r[0] in ids_facing]
        _TAG_SIGN = 1.0 if sum(ref) >= 0 else -1.0
    sign = _TAG_SIGN
    seen = [(tid, c) for tid, c, f, inside, blocked in rows if inside and not blocked and sign * f > 0.2]
    log(f"{cam_ob.name} sees {len(seen)} tags: {[s[0] for s in seen]} (normal sign {sign:+.0f}; "
        f"{sum(1 for r in rows if r[3])} in frame, {sum(1 for r in rows if r[3] and r[4])} of those hidden)")
    return seen


EVENT_COLOURS = [(0.25, 0.9, 1.0), (1.0, 0.6, 0.15), (1.0, 0.3, 0.9), (0.6, 1.0, 0.3)]


def event_camera(name, c):
    """A Blender camera at one event's solved main-camera pose (pipeline calibration: OpenCV K + world->camera R,
    camera centre in WPILib field metres), framed exactly as that broadcast's main view."""
    shift = Vector((sf.FIELD_L / 2, sf.FIELD_W / 2, 0.0))
    flip = Matrix(((1, 0, 0), (0, -1, 0), (0, 0, -1)))
    K = c["K"]
    fx, fy, cx, cy = K[0][0], K[1][1], K[0][2], K[1][2]
    w, h = c["image_size"]
    cd = bpy.data.cameras.new(name)
    cd.sensor_fit, cd.sensor_width = "HORIZONTAL", 36.0
    cd.lens = fx * 36.0 / w
    pax = fy / fx
    cd.shift_x = (w / 2 - cx) / w
    cd.shift_y = (cy - h / 2) / (w * pax)
    ob = bpy.data.objects.new(name, cd)
    sc.collection.objects.link(ob)
    ob.matrix_world = Matrix.Translation(Vector(c["centre_field_m"]) - shift) @ (Matrix(c["R_world_to_cam"]).transposed() @ flip).to_4x4()
    ob["render_w"], ob["render_h"], ob["pixel_aspect_x"] = int(w), int(h), float(pax)
    return ob


def shot_flyout():
    """The main camera of several events in one field: where each venue hung it, what it frames, and the AprilTags
    it can see from there. REEL_EVENT_CAMS = JSON {"cameras": {event: {K, image_size, R_world_to_cam,
    centre_field_m, ...}}}; without it, the scene's own three cameras."""
    frame = int(os.environ.get("REEL_FRAME", 3060))
    sc.frame_set(frame)
    bpy.context.view_layer.update()
    path = os.environ.get("REEL_EVENT_CAMS")
    if path:
        data = json.load(open(path))["cameras"]
        cams = [(k, event_camera(f"evcam_{k}", c), EVENT_COLOURS[i % 4], c) for i, (k, c) in enumerate(data.items())]
    else:
        cams = [(n, bpy.data.objects[n], CAM_COLOURS[n], {}) for n in ("cam_main", "cam_blueCorner", "cam_redCorner")]
    bpy.context.view_layer.update()
    tags = {i + 1: t for i, t in enumerate(tag_faces())}
    seen = {k: visible_tags(ob) for k, ob, _, _ in cams}          # before any graphic exists
    anchors = {"frame": frame, "cameras": {}}
    lit = set()
    for k, ob, col, meta in cams:
        edge = emit_mat(f"reel_edge_{k}", col, 7.0)
        skin = emit_mat(f"reel_skin_{k}", col, 1.4, alpha=0.04)
        ray = emit_mat(f"reel_tagray_{k}", col, 2.2)
        o = ob.matrix_world.translation.copy()
        far = Vector((o.x, o.y)).length + float(os.environ.get("REEL_FAR", 6.5))     # just past the field's far side
        ends = [reach(o, r, far) for r in frustum_rays(ob)]
        for i, e in enumerate(ends):
            tube(f"reel_ray_{k}_{i}", [o, e], 0.03, edge)
        tube(f"reel_far_{k}", ends, 0.03, edge, cyclic=True)
        mesh_ob(f"reel_skin_{k}", [o, *ends], [(0, 1, 2), (0, 2, 3), (0, 3, 4), (0, 4, 1)], skin)
        camera_body(f"reel_body_{k}", ob, 0.65, emit_mat(f"reel_body_{k}", tuple(0.45 + 0.55 * c for c in col), 2.0))
        dashed(f"reel_drop_{k}", o, Vector((o.x, o.y, 0.0)), 0.014, edge, dash=0.2, gap=0.16)   # its height, to the floor
        for tid, c in seen[k]:
            tube(f"reel_tagray_{k}_{tid}", [o, c], 0.006, ray)
            lit.add(tid)
        anchors["cameras"][k] = {"pos": [round(v, 3) for v in o], "tags": [t for t, _ in seen[k]],
                                 **{q: meta[q] for q in ("label", "note", "back_m", "height_m", "along_m", "hfov_deg") if q in meta}}
    green = emit_mat("reel_tag", TAG_GREEN, 10.0)
    for tid in sorted(lit):
        t = tags[tid]
        corners = [t.matrix_world @ Vector(b) for b in t.bound_box]
        cen = sum(corners, Vector()) / 8.0
        grown = [cen + (p - cen) * 1.6 for p in corners]
        for a, b in ((0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4)):
            tube(f"reel_tag_{tid}_{a}{b}", [grown[a], grown[b]], 0.022, green)
    pos = tuple(float(v) for v in os.environ.get("REEL_VIEW_POS", "22,-15,7").split(","))
    aim = tuple(float(v) for v in os.environ.get("REEL_VIEW_AIM", "-2.5,-6,2.5").split(","))
    cam = view_camera("reel_view", pos, aim, lens=float(os.environ.get("REEL_LENS", 24)))
    for k, d in anchors["cameras"].items():
        d["px"] = px(cam, d["pos"])
        d["floor_px"] = px(cam, (d["pos"][0], d["pos"][1], 0.0))
    json.dump(anchors, open(os.path.join(OUT, "flyout.json"), "w"), indent=1)
    render(os.path.join(OUT, "flyout.png"))


# ---------------------------------------------------------------------------------------------------- boxray

def _robots():
    rb = bpy.data.objects.get("robots")
    return list(rb.children) if rb else []


def _pick_boxray(main_pos):
    """A frame + robot in the open neutral zone, near side, with no other robot near the camera's line to it."""
    best = None
    for f in range(600, 4801, 20):
        sc.frame_set(f)
        pos = {r.name: r.matrix_world.translation.copy() for r in _robots()}
        for name, p in pos.items():
            if abs(p.x) > 2.4 or not (-2.6 < p.y < 0.6):          # open carpet between the HUBs, camera side
                continue
            a, b = Vector((main_pos.x, main_pos.y)), Vector((p.x, p.y))
            ab = b - a
            clear = 9.0
            for other, q in pos.items():
                if other == name:
                    continue
                qq = Vector((q.x, q.y))
                t = max(0.0, min(1.3, (qq - a).dot(ab) / ab.length_squared))
                clear = min(clear, (qq - (a + ab * t)).length)
            score = min(clear, 2.5) - 0.25 * abs(p.x - main_pos.x) - 0.15 * abs(p.y + 1.0)
            if best is None or score > best[0]:
                best = (score, f, name)
    return best


def shot_boxray():
    main = bpy.data.objects["cam_main"]
    C = main.matrix_world.translation.copy()
    if os.environ.get("REEL_FRAME") and os.environ.get("REEL_ROBOT"):
        frame, name = int(os.environ["REEL_FRAME"]), os.environ["REEL_ROBOT"]
    else:
        score, frame, name = _pick_boxray(C)
        log(f"picked {name} at frame {frame} (score {score:.2f})")
    sc.frame_set(frame)
    bpy.context.view_layer.update()
    robot = bpy.data.objects[name]
    centre = robot.matrix_world.translation.copy()
    centre.z = 0.0
    # the bottom of the robot's box in the main camera = the robot point whose camera ray lands nearest the camera
    hit, low = None, None
    for v in world_verts(robot):
        if v.z >= C.z - 0.05:
            continue
        g = C + (v - C) * (C.z / (C.z - v.z))
        d = (Vector((g.x, g.y)) - Vector((C.x, C.y))).length
        if hit is None or d < hit[0]:
            hit, low = (d, g), v.copy()
    foot = hit[1]
    foot.z = 0.0
    off = (Vector((centre.x, centre.y)) - Vector((foot.x, foot.y))).length
    log(f"box-bottom ray lands {off:.3f} m short of the robot centre (touches the robot at z={low.z:.2f} m)")
    white = emit_mat("reel_ray", (1.0, 0.95, 0.6), 8.0)
    green = emit_mat("reel_true", TAG_GREEN, 6.0)
    red = emit_mat("reel_gap", (1.0, 0.25, 0.2), 8.0)
    tube("reel_boxray", [C, foot], 0.014, white)
    dashed("reel_trueray", C, centre, 0.008, green, dash=0.16, gap=0.14)
    ring("reel_foot", foot, 0.11, white)
    ring("reel_centre", centre, 0.11, green)
    top = Vector((0, 0, 0.98))                 # the two floor points carried up clear of the robot and the FUEL
    dashed("reel_centre_post", centre, centre + top, 0.012, green)
    dashed("reel_foot_post", foot, foot + top, 0.012, white)
    tube("reel_gap", [foot + top, centre + top], 0.03, red)
    lift = Vector((0, 0, 0.03))
    tube("reel_gap_floor", [foot + lift, centre + lift], 0.016, red)
    camera_body("reel_body_main", main, 0.5, emit_mat("reel_cam_body", (0.9, 0.9, 0.95), 0.6))
    # from beside the robot, a little to the broadcast camera's side of it, low: the ray comes in over the shoulder
    d = Vector((C.x - centre.x, C.y - centre.y, 0.0))
    d.normalize()
    n = d.cross(Vector((0, 0, 1)))
    if os.environ.get("REEL_SIDE", "+") == "-":
        n = -n
    pos = centre + n * float(os.environ.get("REEL_SIDE_DIST", 3.0)) + d * 1.0 + Vector((0, 0, 1.25))
    cam = view_camera("reel_view", pos, centre + d * 0.45 + Vector((0, 0, 0.55)),
                      lens=float(os.environ.get("REEL_LENS", 28)))
    log(f"main camera at {tuple(round(v, 2) for v in C)}, robot at {tuple(round(v, 2) for v in centre)}")
    anchors = {"frame": frame, "robot": name, "offset_m": round(off, 3),
               "px": {"camera": px(cam, C), "foot": px(cam, foot), "centre": px(cam, centre),
                      "touch": px(cam, low), "foot_top": px(cam, foot + top), "centre_top": px(cam, centre + top)}}
    json.dump(anchors, open(os.path.join(OUT, "boxray.json"), "w"), indent=1)
    render(os.path.join(OUT, "boxray.png"))


# ---------------------------------------------------------------------------------------------------- passes

ID_COLOURS = [(0.15, 0.55, 1.0), (0.1, 0.9, 0.95), (0.45, 0.35, 1.0),
              (1.0, 0.2, 0.2), (1.0, 0.55, 0.1), (1.0, 0.25, 0.75)]


def _override(name, build):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    em = nt.nodes.new("ShaderNodeEmission")
    build(nt, em)
    nt.links.new(em.outputs[0], out.inputs["Surface"])
    return m


def _id_colours():
    """Flat per-object colours on Object Color: each robot its own, FUEL yellow, everything else near black."""
    for o in bpy.data.objects:
        o.color = (0.06, 0.065, 0.075, 1.0)
    blues = sorted((r for r in _robots() if "_blue_" in r.name), key=lambda r: r.name)
    reds = sorted((r for r in _robots() if "_red_" in r.name), key=lambda r: r.name)
    ids = {}
    for group, cols in ((blues, ID_COLOURS[:3]), (reds, ID_COLOURS[3:])):
        for r, c in zip(group, cols):
            ids[r.name] = c
            for o in [r, *r.children_recursive]:
                o.color = (*c, 1.0)
    for o in bpy.data.objects:
        if o.name.startswith("fuel_"):
            for q in [o, *o.children_recursive]:
                q.color = (1.0, 0.85, 0.05, 1.0)
    return ids


def _id_nodes(nt, em):
    info = nt.nodes.new("ShaderNodeObjectInfo")
    nt.links.new(info.outputs["Color"], em.inputs["Color"])


def _depth_nodes(nt, em):
    cd = nt.nodes.new("ShaderNodeCameraData")
    mr = nt.nodes.new("ShaderNodeMapRange")
    mr.inputs["From Min"].default_value = 4.0
    mr.inputs["From Max"].default_value = 32.0
    mr.inputs["To Min"].default_value = 1.0
    mr.inputs["To Max"].default_value = 0.0
    nt.links.new(cd.outputs["View Z Depth"], mr.inputs["Value"])
    nt.links.new(mr.outputs[0], em.inputs["Color"])


def shot_passes():
    frame = int(os.environ.get("REEL_FRAME", 3060))
    sc.frame_set(frame)
    main = bpy.data.objects["cam_main"]
    w, h = sf.use_camera(sc, main)
    sc.render.resolution_percentage = PCT
    log(f"main camera frame {w}x{h}")
    render(os.path.join(OUT, "passes_picture.png"), blur=True)
    # the two truth passes are flat emission: raw values straight to the file, no lighting, no tone curve
    vs = sc.view_settings
    vs.view_transform, vs.look, vs.exposure, vs.gamma = "Raw", "None", 0.0, 1.0
    vs.use_curve_mapping = False
    sc.display_settings.display_device = sc.display_settings.display_device
    vl = bpy.context.view_layer
    ids = _id_colours()
    id_nodes, depth_nodes = _id_nodes, _depth_nodes
    for tag, build in (("ids", id_nodes), ("depth", depth_nodes)):
        vl.material_override = _override(f"reel_{tag}", build)
        render(os.path.join(OUT, f"passes_{tag}.png"), samples=24, denoise=False, depth="16")
    vl.material_override = None
    json.dump({"frame": frame, "size": [w, h], "depth_m": [4.0, 32.0],
               "ids": {k: [round(c, 3) for c in v] for k, v in ids.items()}},
              open(os.path.join(OUT, "passes.json"), "w"), indent=1)


def shot_passes_seq():
    """ids_#####.png + depth_#####.png for REEL_START..REEL_END (main camera, flat emission, no lighting): the
    truth layers that go with the match frames render_match.py already made."""
    main = bpy.data.objects["cam_main"]
    w, h = sf.use_camera(sc, main)
    sc.render.resolution_percentage = PCT
    start, end = int(os.environ.get("REEL_START", 3020)), int(os.environ.get("REEL_END", 3150))
    vs = sc.view_settings
    vs.view_transform, vs.look, vs.exposure, vs.gamma = "Raw", "None", 0.0, 1.0
    vs.use_curve_mapping = False
    ids = _id_colours()
    mats = {"ids": _override("reel_ids", _id_nodes), "depth": _override("reel_depth", _depth_nodes)}
    spp = int(os.environ.get("REEL_PASS_SAMPLES", 12))
    for f in range(start, end + 1):
        sc.frame_set(f)
        for tag, m in mats.items():
            path = os.path.join(OUT, f"{tag}_{f:05d}.png")
            if os.path.exists(path):
                continue
            bpy.context.view_layer.material_override = m
            sc.cycles.samples, sc.cycles.use_denoising, sc.render.use_motion_blur = spp, False, False
            sc.render.image_settings.file_format = "PNG"
            sc.render.image_settings.color_depth = "16" if tag == "depth" else "8"
            sc.render.filepath = path
            bpy.ops.render.render(write_still=True, scene=sc.name)
        if (f - start) % 10 == 0:
            log(f"passes frame {f} ({f - start + 1}/{end - start + 1})")
    json.dump({"start": start, "end": end, "size": [w, h], "depth_m": [4.0, 32.0],
               "overscan_ltrb": json.loads(main["real_camera"])["overscan_ltrb"] if "real_camera" in main else None,
               "ids": {k: [round(c, 3) for c in v] for k, v in ids.items()}},
              open(os.path.join(OUT, "passes_seq.json"), "w"), indent=1)


# ---------------------------------------------------------------------------------------------------- orbit

def tubes(name, segs, radius, mat):
    """Many straight round lines as one object (one poly spline per segment)."""
    cu = bpy.data.curves.new(name, "CURVE")
    cu.dimensions = "3D"
    cu.bevel_depth = radius
    cu.bevel_resolution = 2
    for a, b in segs:
        sp = cu.splines.new("POLY")
        sp.points.add(1)
        sp.points[0].co = (*a, 1.0)
        sp.points[1].co = (*b, 1.0)
    cu.materials.append(mat)
    ob = bpy.data.objects.new(name, cu)
    sc.collection.objects.link(ob)
    return _no_shadow(ob)


def dash_segs(a, b, dash=0.2, gap=0.16):
    a, b = Vector(a), Vector(b)
    n = max(1, int((b - a).length / (dash + gap)))
    d = (b - a) / n
    return [(a + d * i, a + d * i + d * (dash / (dash + gap))) for i in range(n)]


def frustum_local(cam_ob):
    """The four corners of `cam_ob`'s own render frame as camera-space vectors with z = -1."""
    keep = (sc.camera, sc.render.resolution_x, sc.render.resolution_y, sc.render.pixel_aspect_x, sc.render.pixel_aspect_y)
    sf.use_camera(sc, cam_ob)
    frame = [v.copy() for v in cam_ob.data.view_frame(scene=sc)]
    sc.camera = keep[0]
    sc.render.resolution_x, sc.render.resolution_y, sc.render.pixel_aspect_x, sc.render.pixel_aspect_y = keep[1:]
    return [v / -v.z for v in frame]


def _ease(u):
    u = max(0.0, min(1.0, u))
    return u * u * u * (u * (6 * u - 15) + 10)


def _wipe(objs):
    for ob in objs:
        data = ob.data
        bpy.data.objects.remove(ob, do_unlink=True)
        if data is not None and data.users == 0:
            (bpy.data.curves if isinstance(data, bpy.types.Curve) else bpy.data.meshes).remove(data)
    objs.clear()


def shot_orbit():
    """A clip: the view circles the field while ONE camera rig holds at an event's solved main-camera pose for a
    bar, then snaps to the next event's on the bar line. Visited poses stay behind as dim markers. Writes
    orbit_#####.png + orbit.json (per-frame pixel anchors for the labels; reel_orbit_post.py makes the clip).

    REEL_EVENT_CAMS  the events' cameras (as for flyout), in play order
    REEL_START       sim frame at clip frame 0 (the sim plays on at 30 fps)      REEL_N     clip frames (196)
    REEL_BAR         frames per hold (65.4545 = one bar of 110 BPM at 30 fps)    REEL_SNAP  frames a snap takes (8)
    REEL_ORBIT       az0,az1,radius0,radius1,height0,height1 (degrees from +x toward +y; metres)
    REEL_ORBIT_C     x,y,z the view circles and looks at (6 values: start, end)  REEL_ONLY  clip frames to render
    """
    data = json.load(open(os.environ["REEL_EVENT_CAMS"]))["cameras"]
    keys = list(data)
    evs = [event_camera(f"evcam_{k}", data[k]) for k in keys]
    bpy.context.view_layer.update()
    local = [frustum_local(ob) for ob in evs]
    pos = [ob.matrix_world.translation.copy() for ob in evs]
    rot = [ob.matrix_world.to_quaternion() for ob in evs]
    cols = [Vector(EVENT_COLOURS[i % 4]) for i in range(len(keys))]
    start = int(os.environ.get("REEL_START", 3020))
    n = int(os.environ.get("REEL_N", 196))
    bar = float(os.environ.get("REEL_BAR", 4 * 60 / 110 * 30))
    snap = float(os.environ.get("REEL_SNAP", 8))
    az0, az1, r0, r1, h0, h1 = (float(v) for v in os.environ.get("REEL_ORBIT", "-95,-8,17,24,6.5,6.5").split(","))
    cvals = [float(v) for v in os.environ.get("REEL_ORBIT_C", "0,-3,1.6,-0.8,-5,2.3").split(",")]
    c_a, c_b = Vector(cvals[:3]), Vector(cvals[-3:])
    only = os.environ.get("REEL_ONLY")
    todo = [int(v) for v in only.split(",")] if only else list(range(n))
    far_pad = float(os.environ.get("REEL_FAR", 6.5))
    tags = {i + 1: t for i, t in enumerate(tag_faces())}
    green = emit_mat("reel_tag", TAG_GREEN, 10.0)
    # one material set, recoloured per frame (strength already carries the exposure gain)
    edge, skin, ray, body = (emit_mat("reel_edge", (1, 1, 1), 7.0), emit_mat("reel_skin", (1, 1, 1), 1.4, alpha=0.04),
                             emit_mat("reel_tagray", (1, 1, 1), 2.2), emit_mat("reel_body", (1, 1, 1), 2.0))
    ghost = [(emit_mat(f"reel_ghost_{k}", tuple(0.45 + 0.55 * c for c in cols[i]), 1.3),
              emit_mat(f"reel_ghostline_{k}", tuple(cols[i]), 3.5)) for i, k in enumerate(keys)]

    def tint(m, c):
        next(nd for nd in m.node_tree.nodes if nd.type == "EMISSION").inputs["Color"].default_value = (*c, 1.0)

    cam = view_camera("reel_view", (30, -20, 8), tuple(c_a), lens=float(os.environ.get("REEL_LENS", 24)))
    holder = bpy.data.objects.new("reel_rig_pose", None)          # carries the rig's pose for camera_body()
    sc.collection.objects.link(holder)
    objs, anchors = [], []
    json_path = os.path.join(OUT, "orbit.json")
    if only and os.path.exists(json_path):
        anchors = json.load(open(json_path)).get("frames", [])
    for i in todo:
        _wipe(objs)
        sc.frame_set(start + i)
        seg = min(len(keys) - 1, int((i + snap) / bar))            # the pose the rig is at or travelling to
        land = seg * bar                                           # it arrives on the bar line
        u = 1.0 if seg == 0 else _ease((i - (land - snap)) / snap)
        a, b = max(0, seg - 1), seg
        o = pos[a].lerp(pos[b], u)
        q = rot[a].slerp(rot[b], u)
        col = cols[a].lerp(cols[b], u)
        corners = [va.lerp(vb, u) for va, vb in zip(local[a], local[b])]
        R = q.to_matrix()
        rays = [(R @ v).normalized() for v in corners]
        seen = []
        if u >= 1.0:
            bpy.context.view_layer.update()
            seen = visible_tags(evs[b])                            # the scene holds no graphic right now
        grow = _ease((i - land) / 5.0) if seg else 1.0             # rays shoot out as the rig lands
        for m, c in ((edge, col), (skin, col), (ray, col), (body, tuple(0.45 + 0.55 * v for v in col))):
            tint(m, tuple(c))
        far = Vector((o.x, o.y)).length + far_pad
        ends = [reach(o, r, far) for r in rays]
        objs.append(tubes("reel_frustum", [(o, e) for e in ends] + [(ends[j], ends[(j + 1) % 4]) for j in range(4)], 0.03, edge))
        objs.append(mesh_ob("reel_skin", [o, *ends], [(0, 1, 2), (0, 2, 3), (0, 3, 4), (0, 4, 1)], skin))
        holder.matrix_world = Matrix.LocRotScale(o, q, None)
        bpy.context.view_layer.update()
        objs.append(camera_body("reel_body", holder, 0.65, body))
        objs.append(tubes("reel_drop", dash_segs(o, Vector((o.x, o.y, 0.0))), 0.016, edge))
        if seen:
            objs.append(tubes("reel_tagrays", [(o, o + (c - o) * grow) for _t, c in seen], 0.007, ray))
            if grow >= 1.0:
                segs = []
                for tid, _c in seen:
                    t = tags[tid]
                    cs = [t.matrix_world @ Vector(v) for v in t.bound_box]
                    cen = sum(cs, Vector()) / 8.0
                    g = [cen + (p - cen) * 1.6 for p in cs]
                    segs += [(g[x], g[y]) for x, y in ((0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4))]
                objs.append(tubes("reel_tags", segs, 0.022, green))
        ghosts = []
        for j in range(seg):                                       # poses the rig has left behind
            holder.matrix_world = Matrix.LocRotScale(pos[j], rot[j], None)
            bpy.context.view_layer.update()
            objs.append(camera_body(f"reel_ghost_{j}", holder, 0.5, ghost[j][0]))
            objs.append(tubes(f"reel_ghostdrop_{j}", dash_segs(pos[j], Vector((pos[j].x, pos[j].y, 0.0))), 0.012, ghost[j][1]))
            ghosts.append(j)
        w = i / max(1, n - 1)
        centre = c_a.lerp(c_b, w)
        az = math.radians(az0 + (az1 - az0) * w)
        rad, hgt = r0 + (r1 - r0) * w, h0 + (h1 - h0) * w
        cam.location = (centre.x + rad * math.cos(az), centre.y + rad * math.sin(az), hgt)
        cam.rotation_euler = (centre - Vector(cam.location)).to_track_quat("-Z", "Y").to_euler()
        bpy.context.view_layer.update()
        row = {"i": i, "frame": start + i, "from": keys[a], "to": keys[b], "u": round(u, 4),
               "colour": [round(v, 3) for v in col], "px": px(cam, o), "floor_px": px(cam, (o.x, o.y, 0.0)),
               "pos": [round(v, 3) for v in o], "tags": len(seen) if grow >= 1.0 else 0,
               "ghosts": [{"key": keys[j], "px": px(cam, pos[j])} for j in ghosts]}
        anchors = [r for r in anchors if r["i"] != i] + [row]
        path = os.path.join(OUT, f"orbit_{i:05d}.png")
        if not (os.path.exists(path) and not only):
            render(path)
    anchors.sort(key=lambda r: r["i"])
    meta = {k: {q: data[k][q] for q in ("label", "note", "back_m", "height_m", "along_m", "hfov_deg") if q in data[k]}
            for k in keys}
    json.dump({"n": n, "start": start, "bar": bar, "snap": snap, "res": list(RES), "events": meta,
               "colours": {k: [round(v, 3) for v in cols[i]] for i, k in enumerate(keys)}, "frames": anchors},
              open(json_path, "w"), indent=1)


{"flyout": shot_flyout, "boxray": shot_boxray, "passes": shot_passes, "passes_seq": shot_passes_seq,
 "orbit": shot_orbit}[SHOT]()
