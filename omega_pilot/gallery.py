"""Procedural gallery with metric labels and independently controlled cameras."""

from dataclasses import dataclass, replace
from itertools import product

import numpy as np

from .design import BASELINES
from .scene import CameraPath, SceneViews

PREVIEW = 41000
HELD_OUT = tuple(range(41100, 41108))
FOCUS = 4.8


@dataclass(frozen=True)
class Condition:
    travel: float
    turn_scale: float
    screen: bool
    recolor: bool


def conditions() -> list[Condition]:
    return [Condition(*row) for row in product(BASELINES, BASELINES, (False, True), (False, True))]


@dataclass(frozen=True)
class Gallery:
    views: SceneViews
    instances: np.ndarray
    names: tuple[str, ...]


@dataclass(frozen=True)
class Solid:
    name: str
    center: tuple
    radii: tuple
    paint: str
    yaw: float = 0.
    sphere: bool = False


def layout(seed: int) -> list[Solid]:
    """Half-extents in metres. All solids have persistent instance IDs."""
    rng = np.random.default_rng(seed)
    dx, dz = rng.uniform([-.30, -.37], [.30, .35])
    tilt = rng.uniform(.22, .63)
    solids = [
        Solid("back", (0, -.4, 6.55), (4., 2.2, .05), "wall"),
        Solid("floor", (0, 1.55, 4), (4., .05, 5), "tile"),
        Solid("ceiling", (0, -2.25, 4), (4., .05, 5), "cream"),
        Solid("left", (-3.35, 0, 4), (.05, 3., 5), "cedar"),
        Solid("right", (3.35, 0, 4), (.05, 3., 5), "blue"),
        Solid("frame", (-.76, -.48, 6.41), (1.15, 1.25, .085), "ink"),
        Solid("print", (-.76, -.48, 6.315), (1.11, 1.21, .012), "print"),
        Solid("slats", (2.5, -.4, 6.39), (.79, 1.9, .11), "cedar"),
        Solid("plinth", (.79+dx, .94, 4.78+dz), (.49, .56, .52), "cream", tilt),
        Solid("orb", (.79+dx, -.13, 4.78+dz), (.51,)*3, "orange", sphere=True),
        Solid("low plinth", (-.64+dx, 1.19, 3.52+dz), (.44, .31, .45), "blue", -tilt),
        Solid("block", (-.64+dx, .595, 3.52+dz), (.275, .285, .27), "yellow", tilt),
        Solid("pendant", (1.35, -1.24, 4.55), (.245,)*3, "lamp", sphere=True),
        Solid("cord", (1.35, -1.85, 4.55), (.012, .39, .012), "ink"),
        Solid("bench", (-1.95, 1., 5.24), (.89, .08, .35), "wood"),
        Solid("leg A", (-2.69, 1.29, 5.24), (.07, .21, .31), "ink"),
        Solid("leg B", (-1.21, 1.29, 5.24), (.07, .21, .31), "ink"),
    ]
    for j in range(4):
        solids.append(Solid(f"screen {j}", (-1.35 + .145*j + dx/2, -.35, 2.68),
                            (.044, 1.85, .08), "wood", -.38))
    if seed != PREVIEW and rng.random() < .5:
        solids = [replace(item, center=(-item.center[0], *item.center[1:]), yaw=-item.yaw)
                  for item in solids]
    return solids


def intersect(solid: Solid, origin: np.ndarray, rays: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return optical depth and world normals. All camera centres are outside solids."""
    offset = origin - np.asarray(solid.center, dtype=np.float32)
    if solid.sphere:
        length = (rays*rays).sum(-1)
        b = rays @ offset
        disc = b*b - length * (offset @ offset - solid.radii[0]**2)
        z = (-b - np.sqrt(np.maximum(disc, 0))) / length
        normal = (offset + z[..., None]*rays) / solid.radii[0]
        return np.where((disc >= 0) & (z > 0), z, np.inf), normal
    c, s = np.cos(solid.yaw), np.sin(solid.yaw)
    basis = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float32)
    d = rays @ basis
    start = offset @ basis
    extent = np.asarray(solid.radii, dtype=np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        left, right = (-extent-start)/d, (extent-start)/d
    near = np.where(d == 0, -np.inf, np.minimum(left, right))
    far = np.where(d == 0, np.inf, np.maximum(left, right))
    blocked = ((d == 0) & (np.abs(start) > extent)).any(-1)
    z = near.max(-1)
    valid = ~blocked & (z > 0) & (z <= far.min(-1))
    axis = near.argmax(-1)
    sign = np.take_along_axis(d, axis[..., None], axis=-1)
    return np.where(valid, z, np.inf), -np.sign(sign)*basis.T[axis]


def surface(paint: str, points: np.ndarray, normals: np.ndarray, recolor: bool,
            center: tuple) -> np.ndarray:
    """World-space materials. Recoloring never changes rays or intersections."""
    palette = dict(cream=(240, 227, 202), ink=(28, 40, 49), orange=(222, 75, 39),
                   yellow=(246, 176, 51), blue=(28, 96, 109), lamp=(255, 248, 217),
                   wall=(237, 223, 200), tile=(195, 178, 153), wood=(164, 93, 47),
                   cedar=(181, 113, 62), print=(248, 235, 207))
    if recolor:
        palette.update(orange=(39, 136, 161), blue=(122, 50, 69), yellow=(127, 170, 98))
    x, y, z = points.T
    rgb = np.broadcast_to(np.array(palette[paint], dtype=np.float32), points.shape).copy()
    if paint == "print":
        u, v = (x-center[0])/1.11, (y-center[1])/1.21
        inside = (abs(u)<.88) & (abs(v)<.88)
        rgb[inside & (v<.32)] = palette["yellow"]
        rgb[inside & ((u-.29)**2 + (v+.37)**2 < .31**2)] = palette["orange"]
        rgb[inside & (v > .28+.17*np.sin(3*u+.5))] = palette["blue"]
        arch = ((u+.36)**2 + np.minimum(v+.04, 0)**2 < .39**2)
        rgb[inside & arch] = palette["ink"]
        rgb[inside & arch & (v > .08) & ((u*13) % 1 < .33)] = palette["cream"]
    if paint in ("cedar", "wood"):
        u = x + z*.55
        rgb *= (1 + .045*np.sin(93*u+np.sin(y*4)) + .025*np.cos(183*u))[:, None]
        if paint == "cedar":
            rgb[(u*9)%1 < .24] *= .38
    if paint == "tile":
        a, b = (x+.23)*1.6, (z+.1)*1.6
        rgb[((a%1 < .018) | (b%1 < .018))] *= .55
        rgb *= (1 + .06*np.cos(np.floor(a)*33 + np.floor(b)*7))[:, None]
    if paint == "lamp":
        return rgb
    diffuse = np.maximum(0, normals @ np.array([-.49, -.70, -.52], dtype=np.float32))
    light = .58 + .57*diffuse
    light *= 1 - .19*np.clip((y-1.)*2, 0, 1)*(paint != "tile")
    if paint == "wall":
        light += .1*np.cos(2.6*x)*np.exp(-((y+1.1)**2))
    grain = np.sin(155*x + 33*z) * np.cos(191*y + 122*z)
    return rgb*light[:, None] + 3*grain[:, None]


def frame(objects: list[Solid], center: np.ndarray, rays: np.ndarray,
          condition: Condition) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    depth = np.full(rays.shape[:2], np.inf, dtype=np.float32)
    ids = np.full(depth.shape, -1, dtype=np.int16)
    normals = np.zeros_like(rays)
    for i, obj in enumerate(objects):
        if not condition.screen and obj.name.startswith("screen"):
            continue
        z, normal = intersect(obj, center, rays)
        hit = z < depth
        depth[hit], normals[hit], ids[hit] = z[hit], normal[hit], i
    if (ids < 0).any():
        raise ValueError("uncovered gallery ray")
    points = center + depth[..., None] * rays
    rgb = np.empty_like(rays)
    for i, obj in enumerate(objects):
        mask = ids == i
        if mask.any():
            rgb[mask] = surface(obj.paint, points[mask], normals[mask], condition.recolor,
                                obj.center)
    floor = ids == next(i for i, obj in enumerate(objects) if obj.name == "floor")
    for obj in objects:
        if not condition.screen and obj.name.startswith("screen"):
            continue
        if abs(obj.center[1]+obj.radii[1]-1.5) < 1e-5:
            delta = (points[floor][:, [0, 2]] - np.array(obj.center)[[0, 2]])
            scale = np.array(obj.radii)[[0, 2]] + .14
            weight = np.exp(-((delta/scale)**2).sum(-1))
            rgb[floor] *= 1 - .46*weight[:, None]
    return np.clip(rgb / 255, 0, 1).transpose(2, 0, 1), depth, ids


def render(seed: int, condition: Condition, size: int = 416) -> Gallery:
    if condition not in conditions() or size < 8:
        raise ValueError("invalid gallery condition or resolution")
    objects = layout(seed)
    focal = size*.96
    y, x = (np.indices((size, size), dtype=np.float32) + .5 - size/2) / focal
    rays = np.stack((x, y, np.ones_like(x)), -1)
    path = CameraPath(focus=FOCUS * condition.travel / condition.turn_scale)
    cameras, centers = path.cameras(condition.travel, FOCUS)
    frames = [frame(objects, center.astype(np.float32), rays @ camera[:, :3].astype(np.float32),
                    condition) for camera, center in zip(cameras, centers, strict=True)]
    rgb, depth, ids = [np.stack(values) for values in zip(*frames, strict=True)]
    return Gallery(SceneViews(rgb, depth, cameras, focal), ids, tuple(o.name for o in objects))
