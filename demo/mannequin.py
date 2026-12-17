"""
================================================================
 示例素材：白模转身视频（Blender 脚本）
----------------------------------------------------------------
   用融球搭一个人台，四套色块衣服，原地匀速转一圈：
   正面 → 脸朝画面左 → 背面 → 脸朝画面右 → 正面（满足 references/clip-prompt.md 的要求）
   blender -b -P demo/mannequin.py -- <输出目录> [preview]
   输出：<输出目录>/L1_frames/ … L4_frames/ 逐帧 PNG（1080×1920，121 帧，按 24 帧/秒合成视频）
================================================================
"""
import math
import sys
from pathlib import Path

import bpy
from mathutils import Vector

ARGS = sys.argv[sys.argv.index("--") + 1:]
OUT = Path(ARGS[0])
PREVIEW = "preview" in ARGS[1:]      # 只渲每 30 帧一张，先看造型
FRAMES = 121            # 第 0 帧和第 120 帧都是正面
SKIN = (0.86, 0.85, 0.83)
HAIR = (0.08, 0.08, 0.09)

# ---------------------------------------------------------------
#  四套衣服：每件 = (部位, 颜色)
# ---------------------------------------------------------------
LOOKS = {
    "L1": [("tee", (0.80, 0.06, 0.12)), ("skirt_short", (0.10, 0.10, 0.10)), ("shoes", (0.95, 0.93, 0.90))],
    "L2": [("hoodie", (0.93, 0.68, 0.02)), ("pants", (0.17, 0.33, 0.66)), ("shoes", (0.95, 0.93, 0.90))],
    "L3": [("dress", (0.11, 0.55, 0.38)), ("shoes", (0.07, 0.28, 0.19))],
    "L4": [("coat", (0.90, 0.52, 0.63)), ("pants", (0.73, 0.60, 0.45)), ("shoes", (0.20, 0.15, 0.12))],
}


# ---------------------------------------------------------------
#  场景
# ---------------------------------------------------------------
def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    for eng in ("BLENDER_EEVEE", "BLENDER_EEVEE_NEXT"):
        try:
            sc.render.engine = eng
            break
        except TypeError:
            continue
    sc.render.resolution_x, sc.render.resolution_y = 1080, 1920
    sc.render.fps = 24
    sc.frame_start, sc.frame_end = 0, FRAMES - 1
    sc.view_settings.view_transform = "Standard"
    world = bpy.data.worlds.new("w"); sc.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes["Background"]
    bg.inputs[0].default_value = (1, 1, 1, 1); bg.inputs[1].default_value = 0.35   # 只当柔和环境光
    sc.render.film_transparent = True                       # 透明底，合成视频时再垫纯白
    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    sc.collection.objects.link(cam); sc.camera = cam
    cam.data.lens = 85
    cam.location = (0, -6.2, 0.88)
    cam.rotation_euler = (math.radians(90), 0, 0)
    for loc, energy in (((-2.5, -3.0, 3.5), 260), ((3.0, -1.5, 2.0), 90), ((0, 3, 3), 120)):
        L = bpy.data.objects.new("l", bpy.data.lights.new("l", "AREA"))
        L.data.energy, L.data.size = energy, 3.0
        L.location = loc
        L.rotation_euler = Vector((0, 0, -1)).rotation_difference(Vector((0, 0, 1)) - Vector(loc)).to_euler()
        sc.collection.objects.link(L)


def material(name, rgb):
    m = bpy.data.materials.new(name); m.use_nodes = True
    p = m.node_tree.nodes["Principled BSDF"]
    p.inputs["Base Color"].default_value = (*rgb, 1)
    p.inputs["Roughness"].default_value = 0.65
    return m


class Kit:
    """往同一个父物体下摆形状；同一个 Kit 共用一种材质。"""

    def __init__(self, name, rgb, parent):
        self.mat, self.parent = material(name, rgb), parent

    def _own(self, ob):
        ob.data.materials.append(self.mat)
        ob.parent = self.parent
        bpy.ops.object.shade_smooth()

    def ball(self, c, r, scale=(1, 1, 1)):
        bpy.ops.mesh.primitive_uv_sphere_add(segments=48, ring_count=24, radius=1, location=c)
        ob = bpy.context.object
        ob.scale = tuple(r * k for k in scale)
        self._own(ob)

    def capsule(self, a, b, r):
        a, b = Vector(a), Vector(b)
        d = b - a
        bpy.ops.mesh.primitive_cylinder_add(vertices=48, radius=r, depth=d.length, location=(a + b) / 2)
        ob = bpy.context.object
        ob.rotation_euler = Vector((0, 0, 1)).rotation_difference(d).to_euler()
        self._own(ob)
        self.ball(a, r); self.ball(b, r)

    def cone(self, z_top, z_bot, r_top, r_bot, depth_scale=0.8):
        bpy.ops.mesh.primitive_cone_add(vertices=64, radius1=r_bot, radius2=r_top, depth=z_top - z_bot,
                                        location=(0, 0, (z_top + z_bot) / 2))
        ob = bpy.context.object
        ob.scale = (1, depth_scale, 1)
        self._own(ob)


# ---------------------------------------------------------------
#  人台（单位：米，脚底 z=0，面朝 -Y 即朝镜头）
# ---------------------------------------------------------------
SH, HIP = 1.40, 0.92                 # 肩高、胯高
ARM = [((s * 0.19, 0, SH), (s * 0.27, 0, 1.12), (s * 0.31, -0.02, 0.86)) for s in (-1, 1)]   # 肩、肘、腕
LEG = [((s * 0.085, 0, HIP), (s * 0.09, 0, 0.50), (s * 0.095, 0, 0.09)) for s in (-1, 1)]    # 胯、膝、踝


def body(root):
    mb = Kit("body", SKIN, root)
    mb.ball((0, 0, 1.63), 0.105, (0.85, 0.95, 1.15))           # 头
    mb.capsule((0, 0, 1.47), (0, 0, 1.54), 0.045)              # 脖子
    mb.ball((0, 0, 1.27), 0.16, (1.1, 0.7, 1.2))               # 胸
    for s in (-1, 1):
        mb.ball((s * 0.18, 0, SH), 0.05)                         # 肩关节
    mb.ball((0, 0, 1.06), 0.13, (1.0, 0.68, 0.9))              # 腰
    mb.ball((0, 0, 0.93), 0.16, (1.0, 0.72, 0.75))             # 胯
    for sh, el, wr in ARM:
        mb.capsule(sh, el, 0.042); mb.capsule(el, wr, 0.034)
        mb.ball((wr[0] * 1.03, -0.02, wr[2] - 0.07), 0.045, (0.7, 0.45, 1.3))   # 手
    for hp, kn, an in LEG:
        mb.capsule(hp, kn, 0.068); mb.capsule(kn, an, 0.048)
    hair = Kit("hair", HAIR, root)
    hair.ball((0, 0.025, 1.66), 0.118, (0.95, 0.95, 1.05))     # 盖住头顶和后脑
    hair.ball((0, 0.06, 1.56), 0.10, (1.0, 0.7, 1.0))          # 后颈的发尾


def garment(root, part, rgb):
    mb = Kit(part, rgb, root)
    if part in ("tee", "hoodie", "coat"):
        mb.ball((0, 0, 1.28), 0.172, (1.12, 0.74, 1.15))
        mb.ball((0, 0, 1.06), 0.145, (1.02, 0.72, 0.95))
        sleeve = {"tee": 0.45, "hoodie": 1.0, "coat": 1.0}[part]
        for sh, el, wr in ARM:
            end = Vector(sh).lerp(Vector(el), min(1, sleeve * 2)) if sleeve < 1 else Vector(wr)
            mb.capsule(sh, el if sleeve >= 1 else end, 0.055)
            if sleeve >= 1:
                mb.capsule(el, Vector(el).lerp(Vector(wr), 0.85), 0.046)
        if part == "hoodie":
            mb.ball((0, 0.07, 1.50), 0.10, (1.1, 0.8, 0.7))    # 帽兜
        if part == "coat":
            mb.cone(1.02, 0.70, 0.165, 0.205)                   # 下摆盖到大腿
    elif part == "skirt_short":
        mb.ball((0, 0, 0.95), 0.168, (1.02, 0.74, 0.55))
        mb.cone(0.96, 0.74, 0.165, 0.215)
    elif part == "dress":
        mb.ball((0, 0, 1.28), 0.172, (1.12, 0.74, 1.15))
        mb.ball((0, 0, 1.06), 0.145, (1.02, 0.72, 0.95))
        mb.cone(1.00, 0.52, 0.15, 0.25)
        for sh, el, wr in ARM:
            mb.capsule(sh, Vector(sh).lerp(Vector(el), 0.3), 0.05)
    elif part == "pants":
        mb.ball((0, 0, 0.94), 0.168, (1.02, 0.74, 0.7))
        for hp, kn, an in LEG:
            mb.capsule(hp, kn, 0.078); mb.capsule(kn, (an[0], an[1], an[2] + 0.04), 0.062)
    elif part == "shoes":
        for _, _, an in LEG:
            mb.ball((an[0], -0.04, 0.045), 0.05, (0.8, 1.9, 0.9))


# ---------------------------------------------------------------
#  出片
# ---------------------------------------------------------------
def render(name, items):
    reset()
    root = bpy.data.objects.new("root", None)
    bpy.context.scene.collection.objects.link(root)
    body(root)
    for part, rgb in items:
        garment(root, part, rgb)
    # 顺时针（俯视）转一圈：正面 → 脸朝画面左（-X）→ 背面
    for f, ang in ((0, 0.0), (FRAMES - 1, -2 * math.pi)):
        root.rotation_euler = (0, 0, ang)
        root.keyframe_insert("rotation_euler", frame=f)
    _linear(root)
    sc = bpy.context.scene
    sc.render.image_settings.file_format = "PNG"
    frames = OUT / f"{name}_frames"
    frames.mkdir(parents=True, exist_ok=True)
    sc.render.filepath = str(frames / "f_")
    sc.frame_step = 30 if PREVIEW else 1
    bpy.ops.render.render(animation=True)


def _linear(ob):
    """把转身的关键帧插值改成线性（匀速）；兼容新版动画数据结构。"""
    act = ob.animation_data.action
    curves = []
    if hasattr(act, "fcurves"):
        curves = list(act.fcurves)
    else:                                                       # 分层动作（Blender 4.4+）
        for layer in act.layers:
            for strip in layer.strips:
                for bag in strip.channelbags:
                    curves += list(bag.fcurves)
    for fc in curves:
        for k in fc.keyframe_points:
            k.interpolation = "LINEAR"


if __name__ == "__main__":
    for name, items in LOOKS.items():
        render(name, items)
