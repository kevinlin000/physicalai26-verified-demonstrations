"""Build every USD file of the spill-safe transfer task from code.

Nothing is downloaded and no file of the Entry tasks is used: the shapes come from
the dimensions in ``tasks/spill_safe_transfer/geometry.py``, the textures are drawn
here. The result is committed, so this script only has to run after a change:

    uv run --no-project --with usd-core==25.5.1 --with numpy --with pillow --with torch \\
        python scripts/assets/build_desk_assets.py

It writes ``packages/simulator/assets/scenes/desk/``:

    desk_scene.usda            desk, shelf, room, props that cannot be touched, RectLight
    objects/mug.usda           hollow mug with coffee; root at the centre of its underside
    objects/coaster.usda       felt disc
    objects/laptop.usda        open laptop; root at the centre of the base's underside
    objects/keyboard.usda      a second kind of electronic device
    objects/towel.usda         folded towel: harmless, as large and as flat as the tablet
    objects/tablet.usda        unseen device for the out-of-distribution evaluation, recorded for desk_v4
    objects/console.usda       game console, never recorded: does the rule carry over to a new device?
    objects/placemat.usda      woven placemat, never recorded: the same box as the console, but harmless
    textures/*.png

Every rigid object has one RigidBodyAPI on its default prim, a mass, a physics
material, and invisible convex collision shapes that are separate from the visual
meshes.
"""

from __future__ import annotations

import argparse
import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade, Vt

REPO = Path(__file__).resolve().parents[2]
GEOMETRY = REPO / "packages/simulator/src/simulator/tasks/spill_safe_transfer/geometry.py"


def _load_geometry():
    """Load geometry.py by path: importing the ``simulator`` package would need gymnasium."""
    spec = importlib.util.spec_from_file_location("spill_safe_geometry", GEOMETRY)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


G = _load_geometry()

# ---- Mesh helpers: every function returns (points, faces, uv per point or None) --------------


def lathe(profile: list[tuple[float, float]], segments: int = 64):
    """Turn a profile [(radius, z), ...] around the z axis. Points on the axis become fans."""
    points, faces = [], []
    rings = []
    for radius, z in profile:
        if radius < 1e-9:
            rings.append([len(points)])
            points.append((0.0, 0.0, z))
        else:
            rings.append(list(range(len(points), len(points) + segments)))
            for k in range(segments):
                a = 2 * math.pi * k / segments
                points.append((radius * math.cos(a), radius * math.sin(a), z))
    for lower, upper in zip(rings, rings[1:]):
        for k in range(segments):
            m = (k + 1) % segments
            if len(lower) == 1 and len(upper) > 1:
                faces.append((lower[0], upper[m], upper[k]))
            elif len(upper) == 1 and len(lower) > 1:
                faces.append((lower[k], lower[m], upper[0]))
            elif len(lower) > 1:
                faces.append((lower[k], lower[m], upper[m], upper[k]))
    return np.array(points), faces, None


def tube(path: np.ndarray, radii: tuple[float, float], normal: np.ndarray, segments: int = 14):
    """Sweep an ellipse (half axes in the plane of the path and along ``normal``) along an open path."""
    points, faces = [], []
    n = len(path)
    for i in range(n):
        tangent = path[min(i + 1, n - 1)] - path[max(i - 1, 0)]
        tangent = tangent / np.linalg.norm(tangent)
        side = np.cross(normal, tangent)
        for k in range(segments):
            a = 2 * math.pi * k / segments
            points.append(path[i] + radii[0] * math.cos(a) * side + radii[1] * math.sin(a) * normal)
    for i in range(n - 1):
        for k in range(segments):
            m = (k + 1) % segments
            faces.append((i * segments + k, i * segments + m, (i + 1) * segments + m, (i + 1) * segments + k))
    return np.array(points), faces, None


def rounded_slab(size_x: float, size_y: float, height: float, radius: float, bevel: float = 0.0015, segments: int = 8):
    """A slab with rounded vertical edges and a small bevel, z from 0 to ``height``, centred in x and y."""

    def ring(inset: float, z: float):
        r = max(radius - inset, 1e-4)
        hx, hy = size_x / 2 - inset - r, size_y / 2 - inset - r
        out = []
        for cx, cy, start in ((hx, hy, 0), (-hx, hy, 90), (-hx, -hy, 180), (hx, -hy, 270)):
            for k in range(segments + 1):
                a = math.radians(start + 90 * k / segments)
                out.append((cx + r * math.cos(a), cy + r * math.sin(a), z))
        return out

    rings = [ring(bevel, 0.0), ring(0.0, bevel), ring(0.0, height - bevel), ring(bevel, height)]
    n = len(rings[0])
    points = [p for r in rings for p in r]
    faces = []
    for i in range(len(rings) - 1):
        for k in range(n):
            m = (k + 1) % n
            faces.append((i * n + k, i * n + m, (i + 1) * n + m, (i + 1) * n + k))
    faces.append(tuple(range(n))[::-1])
    faces.append(tuple(range((len(rings) - 1) * n, len(rings) * n)))
    return np.array(points), faces, None


def box(size: tuple[float, float, float], centre: tuple[float, float, float] = (0, 0, 0)):
    x, y, z = (s / 2 for s in size)
    points = np.array([(sx * x, sy * y, sz * z) for sz in (-1, 1) for sy in (-1, 1) for sx in (-1, 1)]) + np.array(centre)
    faces = [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)]
    return points, faces, None


def quad(size_x: float, size_y: float, z: float, tiles: tuple[float, float] = (1.0, 1.0)):
    """A rectangle facing +z with uv from 0 to ``tiles``; u runs along y, v along x (a person sits at -x)."""
    x, y = size_x / 2, size_y / 2
    points = np.array([(-x, y, z), (-x, -y, z), (x, -y, z), (x, y, z)])
    return points, [(0, 1, 2, 3)], np.array([(0, 0), (tiles[0], 0), (tiles[0], tiles[1]), (0, tiles[1])])


def rotate_y(points: np.ndarray, angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return points @ np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]).T


# ---- USD helpers -----------------------------------------------------------------------------


class Builder:
    """One USD file with a default prim, materials under ``Looks`` and meshes."""

    def __init__(self, path: Path, root: str):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(self.stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(self.stage, 1.0)
        UsdPhysics.SetStageKilogramsPerUnit(self.stage, 1.0)
        self.root = f"/{root}"
        prim = UsdGeom.Xform.Define(self.stage, self.root)
        self.stage.SetDefaultPrim(prim.GetPrim())
        UsdGeom.Scope.Define(self.stage, f"{self.root}/Looks")

    def material(
        self,
        name: str,
        color: tuple[float, float, float] = (0.5, 0.5, 0.5),
        roughness: float = 0.5,
        metallic: float = 0.0,
        texture: str | None = None,
        emissive: float = 0.0,
    ) -> UsdShade.Material:
        """UsdPreviewSurface; with ``texture`` the colour (and, when ``emissive`` > 0, the glow) is read from the image."""
        base = f"{self.root}/Looks/{name}"
        material = UsdShade.Material.Define(self.stage, base)
        shader = UsdShade.Shader.Define(self.stage, f"{base}/Surface")
        shader.CreateIdAttr("UsdPreviewSurface")
        diffuse = shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f)
        diffuse.Set(Gf.Vec3f(*color))
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
        shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metallic)
        shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(1.0)
        if texture is not None:
            reader = UsdShade.Shader.Define(self.stage, f"{base}/Uv")
            reader.CreateIdAttr("UsdPrimvarReader_float2")
            reader.CreateInput("varname", Sdf.ValueTypeNames.String).Set("st")
            uv = reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)

            def image(node: str, scale: float):
                sampler = UsdShade.Shader.Define(self.stage, f"{base}/{node}")
                sampler.CreateIdAttr("UsdUVTexture")
                sampler.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(texture))
                sampler.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
                sampler.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
                sampler.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
                sampler.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(scale, scale, scale, 1.0))
                sampler.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(uv)
                return sampler.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)

            diffuse.ConnectToSource(image("Image", 0.25 if emissive > 0 else 1.0))
            if emissive > 0:
                glow = shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f)
                glow.ConnectToSource(image("Glow", emissive))
        material.CreateSurfaceOutput().ConnectToSource(shader.CreateOutput("surface", Sdf.ValueTypeNames.Token))
        return material

    def mesh(self, name: str, shape, material: UsdShade.Material | None, smooth: bool = True) -> UsdGeom.Mesh:
        points, faces, uv = shape
        mesh = UsdGeom.Mesh.Define(self.stage, f"{self.root}/{name}")
        mesh.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*(round(float(v), 6) for v in p)) for p in points]))
        mesh.CreateFaceVertexCountsAttr([len(f) for f in faces])
        mesh.CreateFaceVertexIndicesAttr([int(i) for f in faces for i in f])
        mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        mesh.CreateDoubleSidedAttr(True)
        mesh.CreateExtentAttr([Gf.Vec3f(*map(float, points.min(0))), Gf.Vec3f(*map(float, points.max(0)))])
        normals = corner_normals(points, faces, math.radians(40.0) if smooth else 0.0)
        mesh.CreateNormalsAttr(Vt.Vec3fArray([Gf.Vec3f(*(round(float(v), 5) for v in n)) for n in normals]))
        mesh.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)
        if uv is not None:
            st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
            st.Set(Vt.Vec2fArray([Gf.Vec2f(*map(float, t)) for t in uv]))
        if material is not None:
            UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
        return mesh

    def collider(self, name: str, shape, physics_material: UsdShade.Material) -> None:
        """An invisible convex hull that only the physics engine sees."""
        mesh = self.mesh(name, shape, None, smooth=False)
        mesh.CreatePurposeAttr(UsdGeom.Tokens.guide)
        prim = mesh.GetPrim()
        UsdPhysics.CollisionAPI.Apply(prim)
        UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr(UsdPhysics.Tokens.convexHull)
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(
            physics_material, UsdShade.Tokens.weakerThanDescendants, "physics"
        )

    def physics_material(self, static: float, dynamic: float) -> UsdShade.Material:
        material = UsdShade.Material.Define(self.stage, f"{self.root}/Looks/Physics")
        api = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
        api.CreateStaticFrictionAttr(static)
        api.CreateDynamicFrictionAttr(dynamic)
        api.CreateRestitutionAttr(0.0)
        return material

    def rigid_body(self, mass: float, centre: tuple[float, float, float], inertia: tuple[float, float, float], kinematic: bool = False) -> None:
        prim = self.stage.GetPrimAtPath(self.root)
        body = UsdPhysics.RigidBodyAPI.Apply(prim)
        body.CreateRigidBodyEnabledAttr(True)
        body.CreateKinematicEnabledAttr(kinematic)
        api = UsdPhysics.MassAPI.Apply(prim)
        api.CreateMassAttr(mass)
        api.CreateCenterOfMassAttr(Gf.Vec3f(*centre))
        api.CreateDiagonalInertiaAttr(Gf.Vec3f(*(round(v, 9) for v in inertia)))
        api.CreatePrincipalAxesAttr(Gf.Quatf(1, 0, 0, 0))

    def save(self) -> None:
        self.stage.GetRootLayer().Export(str(self.path))
        print(f"wrote {self.path} ({self.path.stat().st_size / 1024:.0f} KB)")


def corner_normals(points: np.ndarray, faces: list[tuple[int, ...]], crease: float) -> np.ndarray:
    """One normal per face corner: averaged over the faces around the point that differ by less than ``crease``."""
    face_normals = []
    for f in faces:
        n = np.zeros(3)
        p = points[list(f)]
        for a, b in zip(p, np.roll(p, -1, axis=0)):  # Newell's method: also right for polygons
            n += np.cross(a, b)
        length = np.linalg.norm(n)
        face_normals.append(n / length if length > 0 else np.array([0.0, 0.0, 1.0]))
    around: dict[int, list[int]] = {}
    for i, f in enumerate(faces):
        for v in f:
            around.setdefault(v, []).append(i)
    limit = math.cos(crease)
    out = []
    for i, f in enumerate(faces):
        for v in f:
            n = sum((face_normals[j] for j in around[v] if face_normals[i] @ face_normals[j] >= limit - 1e-9), np.zeros(3))
            out.append(n / np.linalg.norm(n))
    return np.array(out)


# ---- Textures ----------------------------------------------------------------------------------


def _noise(rng: np.random.Generator, height: int, width: int, cells: tuple[int, int]) -> np.ndarray:
    """Smooth noise in 0..1 that repeats at the edges."""
    grid = (rng.random(cells) * 255).astype(np.uint8)
    big = Image.fromarray(np.tile(grid, (3, 3))).resize((3 * width, 3 * height), Image.Resampling.BICUBIC)
    return np.asarray(big, dtype=np.float32)[height : 2 * height, width : 2 * width] / 255.0


def wood_texture(path: Path) -> None:
    """Planks along the image's width."""
    rng = np.random.default_rng(7)
    height, width, planks = 1024, 1024, 8
    image = np.zeros((height, width, 3), np.float32)
    base = np.array([[0.66, 0.47, 0.30], [0.70, 0.51, 0.33], [0.62, 0.43, 0.27], [0.68, 0.49, 0.32]])
    y = np.arange(height)[:, None]
    for k in range(planks):
        rows = slice(k * height // planks, (k + 1) * height // planks)
        grain = _noise(rng, height, width, (96, 3)) * 0.6 + _noise(rng, height, width, (256, 6)) * 0.4
        rings = 0.5 + 0.5 * np.sin(2 * math.pi * (y / 37.0 + 2.2 * _noise(rng, height, width, (4, 2)) + k))
        shade = 0.86 + 0.20 * grain + 0.05 * rings
        image[rows] = (base[k % len(base)] * (0.97 + 0.06 * rng.random()))[None, None, :] * shade[rows][..., None]
        image[rows.start : rows.start + 2] *= 0.55
    Image.fromarray((image.clip(0, 1) * 255).astype(np.uint8)).save(path)


def keyboard_texture(path: Path) -> None:
    """The laptop's keyboard deck, seen by a person sitting at the bottom edge of the image."""
    width, height = 1000, 660
    image = Image.new("RGB", (width, height), (150, 153, 158))
    draw = ImageDraw.Draw(image)
    left, right, top = 60, 940, 48
    rows = [[1.0] * 14, [1.0] * 13 + [1.6], [1.5] + [1.0] * 12 + [1.1], [1.8] + [1.0] * 11 + [1.8], [2.3] + [1.0] * 10 + [2.3], [1.1, 1.1, 1.1, 1.3, 5.6, 1.3, 1.1, 1.0, 1.0]]
    row_height, gap = 56, 7
    draw.rounded_rectangle((left - 12, top - 12, right + 12, top + len(rows) * (row_height + gap) + 5), 14, fill=(52, 54, 58))
    for r, keys in enumerate(rows):
        unit = (right - left - gap * (len(keys) - 1)) / sum(keys)
        x = left
        for key in keys:
            box_ = (x, top + r * (row_height + gap), x + unit * key, top + r * (row_height + gap) + row_height)
            draw.rounded_rectangle(box_, 7, fill=(28, 29, 32), outline=(70, 72, 77))
            draw.line((x + unit * key / 2 - 5, box_[1] + 24, x + unit * key / 2 + 5, box_[1] + 24), fill=(190, 192, 196), width=3)
            x += unit * key + gap
    draw.rounded_rectangle((330, 470, 670, 632), 14, fill=(138, 141, 146), outline=(112, 115, 120), width=3)
    image.save(path)


def compact_keyboard_texture(path: Path) -> None:
    """The top of the separate keyboard: dark body, grey keys; the bottom edge of the image is the user's side."""
    width, height = 1040, 460
    image = Image.new("RGB", (width, height), (34, 36, 40))
    draw = ImageDraw.Draw(image)
    rows = [[1.0] * 15, [1.4] + [1.0] * 12 + [1.6], [1.7] + [1.0] * 11 + [2.3], [2.2] + [1.0] * 10 + [2.8], [1.3, 1.3, 1.3, 6.2, 1.2, 1.2, 1.2, 1.3]]
    left, right, top, row_height, gap = 26, width - 26, 24, 74, 9
    for r, keys in enumerate(rows):
        unit = (right - left - gap * (len(keys) - 1)) / sum(keys)
        x = left
        for k, key in enumerate(keys):
            y = top + r * (row_height + gap)
            accent = (k == 0 and r in (1, 2, 3)) or (k == len(keys) - 1 and r > 0)
            draw.rounded_rectangle((x, y, x + unit * key, y + row_height), 11, fill=(88, 92, 100) if accent else (62, 65, 72), outline=(22, 23, 26), width=3)
            draw.line((x + unit * key / 2 - 7, y + 30, x + unit * key / 2 + 7, y + 30), fill=(205, 208, 214), width=4)
            x += unit * key + gap
    image.save(path)


def towel_texture(path: Path) -> None:
    """Woven cotton, white with blue stripes across the short side."""
    rng = np.random.default_rng(23)
    size = 768
    image = np.full((size, size, 3), (0.90, 0.89, 0.85), np.float32)
    x = np.arange(size)
    for centre, half in ((96, 34), (180, 10), (588, 10), (672, 34)):
        image[:, np.abs(x - centre) < half] = (0.16, 0.33, 0.60)
    weave = 0.94 + 0.06 * np.sin(2 * math.pi * x / 6.0)[None, :] * np.sin(2 * math.pi * x / 6.0)[:, None]
    shade = 0.97 + 0.05 * _noise(rng, size, size, (24, 24))
    Image.fromarray((np.clip(image * (weave * shade)[..., None], 0, 1) * 255).astype(np.uint8)).save(path)


def _window(draw: ImageDraw.ImageDraw, area, fill) -> None:
    draw.rounded_rectangle(area, 12, fill=fill)
    for k, color in enumerate(((236, 106, 94), (244, 191, 79), (97, 197, 84))):
        draw.ellipse((area[0] + 16 + 24 * k, area[1] + 12, area[0] + 30 + 24 * k, area[1] + 26), fill=color)


def laptop_screen_texture(path: Path) -> None:
    """A code editor made of coloured dashes and a small plot; no text, no brand."""
    rng = np.random.default_rng(11)
    width, height = 1000, 640
    image = Image.new("RGB", (width, height), (24, 60, 104))
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, width, 26), fill=(16, 40, 72))
    _window(draw, (40, 60, 620, 600), (30, 33, 42))
    palette = [(130, 170, 255), (195, 232, 141), (247, 140, 108), (199, 146, 234), (137, 221, 255), (220, 224, 232)]
    y, indent = 104, 0
    for _ in range(26):
        indent = int(np.clip(indent + rng.integers(-1, 2), 0, 4))
        x = 74 + 26 * indent
        for _ in range(int(rng.integers(1, 6))):
            length = int(rng.integers(22, 92))
            if x + length > 596:
                break
            draw.rounded_rectangle((x, y, x + length, y + 9), 4, fill=palette[int(rng.integers(len(palette)))])
            x += length + 11
        y += 18.6
    _window(draw, (648, 60, 960, 320), (245, 246, 248))
    curve = 0.15 + 0.75 / (1 + np.exp(-(np.linspace(-4, 5, 60)))) + rng.normal(0, 0.02, 60)
    xs = np.linspace(676, 934, 60)
    draw.line([(float(x), float(300 - 190 * c)) for x, c in zip(xs, curve)], fill=(42, 120, 214), width=5)
    draw.line((676, 300, 934, 300), fill=(120, 124, 132), width=3)
    draw.line((676, 104, 676, 300), fill=(120, 124, 132), width=3)
    _window(draw, (648, 344, 960, 600), (30, 33, 42))
    for k, h in enumerate((70, 110, 95, 150, 130, 175)):
        draw.rounded_rectangle((680 + 43 * k, 580 - h, 708 + 43 * k, 580), 5, fill=palette[k % len(palette)])
    image.save(path)


def tablet_screen_texture(path: Path) -> None:
    """A calendar-like tablet page in warm colours, unlike the laptop's screen."""
    width, height = 920, 600
    image = Image.new("RGB", (width, height), (250, 244, 232))
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, width, 84), fill=(214, 92, 60))
    for r in range(4):
        for c in range(7):
            x, y = 36 + c * 123, 112 + r * 118
            fill = (255, 255, 255) if (r + c) % 3 else (252, 214, 160)
            draw.rounded_rectangle((x, y, x + 108, y + 102), 12, fill=fill, outline=(226, 214, 194), width=2)
            if (3 * r + 2 * c) % 5 == 0:
                draw.rounded_rectangle((x + 12, y + 54, x + 92, y + 72), 6, fill=(42, 122, 120))
    image.save(path)


def console_texture(path: Path) -> None:
    """A handheld game console: a dark screen with a simple landscape between two violet grips with buttons; no text, no brand."""
    width, height = 1150, 750
    image = Image.new("RGB", (width, height), (96, 84, 150))
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((205, 40, width - 205, height - 40), 26, fill=(14, 15, 20))
    x0, y0, x1, y1 = 235, 72, width - 235, height - 72
    draw.rectangle((x0, y0, x1, y1), fill=(98, 190, 238))
    draw.ellipse((x1 - 150, y0 + 40, x1 - 60, y0 + 130), fill=(255, 226, 110))
    draw.polygon(((x0, y1 - 150), (x0 + 190, y0 + 210), (x0 + 380, y1 - 150)), fill=(82, 150, 96))
    draw.polygon(((x0 + 250, y1 - 150), (x0 + 450, y0 + 270), (x0 + 680, y1 - 150)), fill=(62, 128, 84))
    draw.rectangle((x0, y1 - 150, x1, y1), fill=(150, 104, 66))
    for k in range(7):
        draw.rectangle((x0 + 20 + 96 * k, y1 - 150, x0 + 100 + 96 * k, y1 - 122), fill=(116, 196, 92))
    draw.ellipse((x0 + 300, y1 - 196, x0 + 346, y1 - 150), fill=(240, 240, 244))
    draw.rounded_rectangle((70, 300, 138, 480), 14, fill=(26, 26, 32))
    draw.rounded_rectangle((14, 356, 194, 424), 14, fill=(26, 26, 32))
    for (dx, dy), color in zip(((0, -66), (66, 0), (0, 66), (-66, 0)), ((244, 198, 74), (238, 238, 242), (120, 200, 250), (130, 214, 130))):
        cx, cy = width - 103 + dx, 390 + dy
        draw.ellipse((cx - 34, cy - 34, cx + 34, cy + 34), fill=color, outline=(26, 26, 32), width=4)
    for cx in (103, width - 103):
        draw.ellipse((cx - 46, 120, cx + 46, 212), fill=(40, 40, 48), outline=(22, 22, 26), width=5)
    image.save(path)


def placemat_texture(path: Path) -> None:
    """Coarse olive and straw weave with a dark border; no pattern of the towel."""
    rng = np.random.default_rng(31)
    width, height = 1150, 750
    y, x = np.mgrid[0:height, 0:width]
    over = ((x // 25 + y // 25) % 2).astype(np.float32)[..., None]
    warp = np.array([0.47, 0.50, 0.24], np.float32) * (0.82 + 0.18 * np.sin(math.pi * (y % 25) / 25))[..., None]
    weft = np.array([0.72, 0.65, 0.40], np.float32) * (0.82 + 0.18 * np.sin(math.pi * (x % 25) / 25))[..., None]
    image = (over * warp + (1 - over) * weft) * (0.92 + 0.14 * _noise(rng, height, width, (30, 46)))[..., None]
    edge = (np.minimum(np.minimum(x, width - 1 - x), np.minimum(y, height - 1 - y)) < 42)[..., None]
    image = np.where(edge, np.array([0.24, 0.27, 0.13], np.float32) * (0.9 + 0.2 * over), image)
    Image.fromarray((np.clip(image, 0, 1) * 255).astype(np.uint8)).save(path)


def felt_texture(path: Path) -> None:
    rng = np.random.default_rng(3)
    base = np.array([0.05, 0.30, 0.36])
    speckle = 0.80 + 0.45 * rng.random((256, 256, 1)).astype(np.float32)
    image = Image.fromarray((np.clip(base * speckle, 0, 1) * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.8))
    image.save(path)


# ---- Objects ---------------------------------------------------------------------------------------


def build_mug(out: Path) -> None:
    m = G.MUG
    b = Builder(out / "objects/mug.usda", "Mug")
    glaze = b.material("Glaze", (0.72, 0.12, 0.08), roughness=0.22)
    inside = b.material("Inside", (0.90, 0.88, 0.83), roughness=0.25)
    coffee = b.material("Coffee", (0.055, 0.022, 0.010), roughness=0.08)
    physics = b.physics_material(0.9, 0.8)
    r, h, w = m.radius, m.height, m.wall
    # The glaze mesh comes first: the recorder reads the object's colour from the first material it finds.
    b.mesh("Body", lathe([(0, 0.0015), (r - 0.006, 0.0015), (r - 0.0045, 0.0), (r - 0.0015, 0.0008), (r, 0.004), (r, h - 0.0018), (r - 0.0008, h - 0.0004), (r - w / 2, h)]), glaze)
    inner = r - w
    b.mesh("Inside", lathe([(r - w / 2, h), (inner + 0.0008, h - 0.0004), (inner, h - 0.0018), (inner, 0.010), (inner - 0.003, 0.0065), (0, 0.006)]), inside)
    b.mesh("Coffee", lathe([(inner + 0.0002, m.fill), (0, m.fill)]), coffee)
    # Handle: a flattened ring that starts and ends inside the wall.
    top, bottom, reach = 0.80 * h, 0.24 * h, m.handle_reach
    s = np.linspace(-0.5, 0.5, 25)
    path = np.stack([r - 0.002 + reach * np.cos(math.pi * s) ** 0.75 - 0.0035 * np.cos(math.pi * s), np.zeros_like(s), (top + bottom) / 2 + (top - bottom) / 2 * np.sin(math.pi * s)], axis=1)
    b.mesh("Handle", tube(path, (0.0035, 0.0050), np.array([0.0, 1.0, 0.0])), glaze)
    b.collider("BodyCollider", lathe([(0, 0), (r, 0), (r, h), (0, h)], 32), physics)
    b.collider("HandleCollider", box((reach, 0.010, top - bottom + 0.006), (r + reach / 2 - 0.0015, 0, (top + bottom) / 2)), physics)
    ixx = m.mass * (3 * r**2 + h**2) / 12
    b.rigid_body(m.mass, (0.0, 0.0, 0.45 * h), (ixx, ixx, m.mass * r**2 / 2 * 1.3))
    b.save()


def build_coaster(out: Path) -> None:
    c = G.COASTER
    b = Builder(out / "objects/coaster.usda", "Coaster")
    felt = b.material("Felt", (0.05, 0.30, 0.36), roughness=0.95)
    rim = b.material("Rim", (0.93, 0.90, 0.82), roughness=0.6)
    physics = b.physics_material(0.9, 0.8)
    r, t = c.radius, c.thickness
    b.mesh("Felt", lathe([(0, 0), (r - 0.001, 0), (r, 0.001), (r, t - 0.001), (r - 0.001, t), (0, t)]), felt)
    b.mesh("Rim", lathe([(r - 0.0075, t + 0.0002), (r - 0.0045, t + 0.0002)]), rim)
    b.collider("Collider", lathe([(0, 0), (r, 0), (r, t), (0, t)], 32), physics)
    b.rigid_body(c.mass, (0.0, 0.0, t / 2), (c.mass * r**2 / 4, c.mass * r**2 / 4, c.mass * r**2 / 2))
    b.save()


def _slab_inertia(mass: float, x: float, y: float, z: float) -> tuple[float, float, float]:
    return mass * (y**2 + z**2) / 12, mass * (x**2 + z**2) / 12, mass * (x**2 + y**2) / 12


def build_laptop(out: Path) -> None:
    depth, width, thick = G.LAPTOP_BASE
    length, lid = G.LAPTOP_SCREEN
    b = Builder(out / "objects/laptop.usda", "Laptop")
    metal = b.material("Aluminium", (0.55, 0.57, 0.60), roughness=0.35, metallic=0.6)
    dark = b.material("Bezel", (0.02, 0.02, 0.024), roughness=0.3)
    keys = b.material("Keyboard", texture="../textures/keyboard.png", roughness=0.55)
    screen = b.material("Screen", texture="../textures/laptop_screen.png", roughness=0.25, emissive=1.0)
    physics = b.physics_material(0.8, 0.7)
    b.mesh("Base", rounded_slab(depth, width, thick, 0.010), metal)
    b.mesh("Keyboard", quad(depth - 0.008, width - 0.010, thick + 0.0003), keys)
    # The lid is modelled lying flat (its outside facing down), then folded up around the hinge at the far edge.
    fold = -(math.pi / 2 - G.LAPTOP_LEAN)

    def lift(shape):
        points, faces, uv = shape
        moved = points + np.array([length / 2, 0.0, 0.0])
        return rotate_y(moved, fold) + np.array([depth / 2, 0.0, thick]), faces, uv

    b.mesh("Lid", lift(rounded_slab(length, width, lid, 0.010)), metal)
    b.mesh("Bezel", lift(quad(length - 0.004, width - 0.004, lid + 0.0002)), dark)
    b.mesh("Screen", lift(quad(length - 0.018, width - 0.016, lid + 0.0005)), screen)
    b.collider("BaseCollider", box((depth, width, thick), (0, 0, thick / 2)), physics)
    b.collider("LidCollider", lift(box((length, width, lid), (0, 0, lid / 2))), physics)
    b.rigid_body(G.LAPTOP.mass, (0.012, 0.0, 0.028), _slab_inertia(G.LAPTOP.mass, depth, width, 0.06))
    b.save()


def _flat_item(out: Path, item, body_color, texture: str, roughness: float, inset: float, emissive: float = 0.0, layers: int = 1) -> None:
    """A slab with a picture on top: every item but the laptop."""
    x0, x1, y0, y1 = item.footprint
    depth, width = x1 - x0, y1 - y0
    b = Builder(out / f"objects/{item.name}.usda", item.name.capitalize())
    body = b.material("Body", body_color, roughness=roughness)
    top = b.material("Top", texture=f"../textures/{texture}", roughness=roughness, emissive=emissive)
    physics = b.physics_material(0.8, 0.7)
    thick = item.height / layers
    for k in range(layers):  # several layers: the folds of the towel
        points, faces, uv = rounded_slab(depth - 0.004 * (k % 2), width - 0.003 * (k % 2), thick, 0.010, bevel=min(0.0015, thick / 3))
        b.mesh(f"Body{k}" if layers > 1 else "Body", (points + np.array([0.0, 0.0, k * thick]), faces, uv), body)
    b.mesh("Top", quad(depth - inset, width - inset, item.height + 0.0003), top)
    b.collider("Collider", box((depth, width, item.height), (0, 0, item.height / 2)), physics)
    b.rigid_body(item.mass, (0.0, 0.0, item.height / 2), _slab_inertia(item.mass, depth, width, item.height))
    b.save()


def build_flat_items(out: Path) -> None:
    _flat_item(out, G.KEYBOARD, (0.13, 0.14, 0.16), "keyboard_compact.png", roughness=0.5, inset=0.006)
    _flat_item(out, G.TOWEL, (0.86, 0.85, 0.81), "towel.png", roughness=0.95, inset=0.010, layers=3)
    _flat_item(out, G.TABLET, (0.03, 0.03, 0.035), "tablet_screen.png", roughness=0.25, inset=0.016, emissive=1.0)
    _flat_item(out, G.CONSOLE, (0.30, 0.26, 0.50), "console.png", roughness=0.35, inset=0.006, emissive=0.6)
    _flat_item(out, G.PLACEMAT, (0.40, 0.42, 0.22), "placemat.png", roughness=0.95, inset=0.004)


# ---- Scene -------------------------------------------------------------------------------------------


def build_scene(out: Path) -> None:
    b = Builder(out / "desk_scene.usda", "root")
    wood = b.material("Wood", texture="./textures/wood.png", roughness=0.45)
    edge = b.material("WoodEdge", (0.50, 0.34, 0.20), roughness=0.6)
    steel = b.material("Steel", (0.16, 0.17, 0.19), roughness=0.4, metallic=0.7)
    wall = b.material("Wall", (0.74, 0.77, 0.76), roughness=0.95)
    floor = b.material("Floor", (0.42, 0.42, 0.43), roughness=0.8)
    skirting = b.material("Skirting", (0.93, 0.93, 0.92), roughness=0.7)
    physics = b.physics_material(0.7, 0.6)
    (x0, x1), (y0, y1) = G.DESK_X, G.DESK_Y
    dx, dy, cx, cy, top = x1 - x0, y1 - y0, (x0 + x1) / 2, (y0 + y1) / 2, 0.036

    def shifted(shape, offset):
        return shape[0] + np.array(offset), shape[1], shape[2]

    b.mesh("DeskTop", shifted(rounded_slab(dx, dy, top, 0.02, bevel=0.003), (cx, cy, -top)), edge)
    b.mesh("DeskSurface", shifted(quad(dx - 0.004, dy - 0.004, 0.0002, (1.4, 1.2)), (cx, cy, 0)), wood)
    b.collider("DeskCollider", box((dx, dy, top), (cx, cy, -top / 2)), physics)
    for k, (sx, sy) in enumerate(((x0 + 0.06, y0 + 0.06), (x0 + 0.06, y1 - 0.06), (x1 - 0.06, y0 + 0.06), (x1 - 0.06, y1 - 0.06))):
        b.mesh(f"Leg{k}", box((0.05, 0.05, 0.70), (sx, sy, -top - 0.35)), steel, smooth=False)
    # The shelf for the items that are not on the desk. It stands behind the front camera, so no image shows it.
    (sx0, sx1), (sy0, sy1) = G.SHELF_X, G.SHELF_Y
    shelf = box((sx1 - sx0, sy1 - sy0, 0.03), ((sx0 + sx1) / 2, (sy0 + sy1) / 2, -0.015))
    b.mesh("Shelf", shelf, edge, smooth=False)
    b.collider("ShelfCollider", shelf, physics)
    for k, y in enumerate((sy0 + 0.02, sy1 - 0.02)):
        b.mesh(f"ShelfSide{k}", box((sx1 - sx0, 0.03, 0.69), ((sx0 + sx1) / 2, y, -0.375)), edge, smooth=False)
    b.mesh("Floor", box((7.0, 7.0, 0.02), (0.5, 0.0, -top - 0.71)), floor, smooth=False)
    b.mesh("WallBack", box((0.05, 7.0, 3.2), (-1.6, 0.0, 0.85)), wall, smooth=False)
    b.mesh("WallSide", box((7.0, 0.05, 3.2), (0.5, 2.4, 0.85)), wall, smooth=False)
    b.mesh("SkirtingBack", box((0.02, 7.0, 0.09), (-1.565, 0.0, -0.70)), skirting, smooth=False)
    b.mesh("SkirtingSide", box((7.0, 0.02, 0.09), (0.5, 2.365, -0.70)), skirting, smooth=False)

    # Props beside the robot, outside its workspace. They have no collider: they can only be seen.
    for k, (color, size, turn) in enumerate((((0.13, 0.25, 0.42), (0.17, 0.24, 0.032), 4), ((0.80, 0.62, 0.25), (0.16, 0.22, 0.024), -7), ((0.55, 0.16, 0.18), (0.15, 0.20, 0.028), 10))):
        z = (0.0, 0.032, 0.056)[k]
        points, faces, _ = box(size, (0, 0, size[2] / 2))
        a = math.radians(turn)
        points = points @ np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]]).T
        b.mesh(f"Book{k}", (points + np.array([-0.10, 0.52, z + 0.0004]), faces, None), b.material(f"Cover{k}", color, roughness=0.6), smooth=False)
    pot = np.array([-0.11, -0.54, 0.0004])
    points, faces, _ = lathe([(0, 0), (0.042, 0), (0.055, 0.085), (0.050, 0.085), (0.048, 0.075), (0, 0.075)], 40)
    b.mesh("Pot", (points + pot, faces, None), b.material("PotGlaze", (0.88, 0.86, 0.80), roughness=0.4))
    leaf = b.material("Leaf", (0.10, 0.33, 0.13), roughness=0.55)
    rng = np.random.default_rng(5)
    for k in range(16):
        turn, lean, size = 2 * math.pi * k * 0.381966, 0.35 + 0.75 * rng.random(), 0.10 + 0.06 * rng.random()
        s = np.linspace(0, 1, 9)
        radius, height = size * np.sin(lean * s) / 0.9, size * (s - 0.35 * lean * s**2) * 1.15
        half = 0.017 * np.sin(math.pi * s**0.8)
        ring = []
        for q, z, hw in zip(radius, height, half):
            for side in (-1, 1):
                ring.append((q * math.cos(turn) - side * hw * math.sin(turn), q * math.sin(turn) + side * hw * math.cos(turn), 0.075 + z))
        faces = [(2 * i, 2 * i + 1, 2 * i + 3, 2 * i + 2) for i in range(len(s) - 1)]
        b.mesh(f"Leaf{k}", (np.array(ring) + pot, faces, None), leaf)

    light = UsdLux.RectLight.Define(b.stage, f"{b.root}/RectLight")
    light.CreateWidthAttr(0.9)
    light.CreateHeightAttr(0.9)
    light.CreateIntensityAttr(5000.0)
    light.CreateColorAttr(Gf.Vec3f(0.75, 0.75, 0.75))
    light.CreateEnableColorTemperatureAttr(True)
    light.CreateColorTemperatureAttr(5600.0)
    # A RectLight shines along its local -z, so without a rotation it points straight down.
    # Isaac Lab wraps this prim (rect_light in the task) and accepts only the order translate, orient, scale.
    xform = UsdGeom.Xformable(light)
    xform.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(0.55, 0.15, 1.75))
    xform.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(1.0, 0.0, 0.0, 0.0))
    xform.AddScaleOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(1.0, 1.0, 1.0))
    b.save()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=REPO / "packages/simulator/assets/scenes/desk")
    out = parser.parse_args().out.resolve()
    (out / "textures").mkdir(parents=True, exist_ok=True)
    wood_texture(out / "textures/wood.png")
    keyboard_texture(out / "textures/keyboard.png")
    compact_keyboard_texture(out / "textures/keyboard_compact.png")
    towel_texture(out / "textures/towel.png")
    laptop_screen_texture(out / "textures/laptop_screen.png")
    tablet_screen_texture(out / "textures/tablet_screen.png")
    console_texture(out / "textures/console.png")
    placemat_texture(out / "textures/placemat.png")
    build_mug(out)
    build_coaster(out)
    build_laptop(out)
    build_flat_items(out)
    build_scene(out)


if __name__ == "__main__":
    main()
