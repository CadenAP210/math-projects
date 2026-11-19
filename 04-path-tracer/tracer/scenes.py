"""The scenes the tests, the analysis and the web page render.

The Cornell box uses the published Cornell geometry (in metres) and the usual RGB stand-ins
for its measured reflectances. The camera looks down +z into the open side.
"""

from __future__ import annotations

import numpy as np

from tracer.camera import Camera
from tracer.scene import Material, Scene

WHITE = (0.725, 0.71, 0.68)
RED = (0.63, 0.065, 0.05)
GREEN = (0.14, 0.45, 0.091)
LIGHT = (17.0, 12.0, 4.0)
PANEL = (1.6, 1.5, 1.3)  # the whole ceiling glowing; dimmer, so the total light is similar


def cuboid(scene: Scene, centre, size, angle_deg, material: str):
    """A box rotated about the vertical axis, faces wound so normals point outward."""
    c = np.asarray(centre, dtype=float)
    h = np.asarray(size, dtype=float) / 2
    a = np.radians(angle_deg)
    rot = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    for axis in range(3):
        for sign in (-1, 1):
            u, v = [k for k in range(3) if k != axis]
            corners = []
            for su, sv in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                p = np.zeros(3)
                p[axis], p[u], p[v] = sign * h[axis], su * h[u], sv * h[v]
                corners.append(c + rot @ p)
            normal = np.cross(corners[1] - corners[0], corners[2] - corners[0])
            if normal @ (rot[:, axis] * sign) < 0:
                corners = corners[::-1]
            scene.quad(*corners, material)


def cornell(variant: str = "classic", backend: str = "auto") -> tuple[Scene, Camera]:
    """The Cornell box.

    "classic" has the two blocks under the small ceiling light. "panel" makes the whole ceiling the light,
    the case where sampling the light directly does badly near it. "glass" swaps the blocks for a glass
    and a mirror sphere.
    """
    s = Scene(
        materials={
            "white": Material(WHITE),
            "red": Material(RED),
            "green": Material(GREEN),
            "light": Material((0.0, 0.0, 0.0), emission=LIGHT),
            "panel": Material((0.0, 0.0, 0.0), emission=PANEL),
            "glass": Material((1.0, 1.0, 1.0), kind="glass", ior=1.5),
            "mirror": Material((0.95, 0.95, 0.95), kind="mirror"),
        },
        backend=backend,
    )
    W, H, D = 0.556, 0.549, 0.559
    s.quad((0, 0, 0), (0, 0, D), (W, 0, D), (W, 0, 0), "white")  # floor, facing up
    s.quad((0, H, 0), (W, H, 0), (W, H, D), (0, H, D), "panel" if variant == "panel" else "white")  # ceiling
    s.quad((0, 0, D), (0, H, D), (W, H, D), (W, 0, D), "white")  # back wall, facing the camera
    s.quad((W, 0, 0), (W, 0, D), (W, H, D), (W, H, 0), "red")  # the wall on the camera's left
    s.quad((0, 0, 0), (0, H, 0), (0, H, D), (0, 0, D), "green")  # the wall on the camera's right
    if variant != "panel":
        y = H - 1e-3
        s.quad((0.213, y, 0.227), (0.343, y, 0.227), (0.343, y, 0.332), (0.213, y, 0.332), "light")
    if variant == "glass":
        s.sphere((0.17, 0.1, 0.2), 0.1, "glass")
        s.sphere((0.39, 0.12, 0.39), 0.12, "mirror")
    else:
        cuboid(s, (0.185, 0.0825, 0.169), (0.165, 0.165, 0.165), -17, "white")
        cuboid(s, (0.368, 0.165, 0.351), (0.165, 0.33, 0.165), 17, "white")
    cam = Camera(position=(0.278, 0.273, -0.8), look_at=(0.278, 0.273, 0.0), vfov=39.3)
    return s.build(), cam


def depth_of_field(aperture: float = 0.012, focus: str = "near", backend: str = "auto"):
    """The glass Cornell box through a thin lens, focused on the glass sphere or the mirror one."""
    s, cam = cornell("glass", backend)
    target = np.array([0.17, 0.1, 0.2]) if focus == "near" else np.array([0.39, 0.12, 0.39])
    p, forward, *_ = cam.frame()
    cam.aperture = aperture
    cam.focus_distance = float((target - p) @ forward)
    return s, cam


def furnace(kind: str = "diffuse", albedo: float = 1.0, backend: str = "auto"):
    """A white furnace: objects lit evenly from every direction by radiance 1.

    With albedo 1 nothing is absorbed, so every ray must come back with radiance exactly 1.
    A lower result means energy lost (a missing cosine or pdf); a higher one, energy made.
    """
    s = Scene(materials={"m": Material((albedo,) * 3, kind=kind)}, environment=(1.0, 1.0, 1.0), backend=backend)
    s.sphere((0, 0, 0), 1.0, "m")
    s.sphere((1.2, 0.3, 0.4), 0.6, "m")
    cuboid(s, (-0.9, -0.5, 0.5), (0.8, 0.7, 0.9), 25, "m")
    s.quad((-3, -1, -3), (-3, -1, 3), (3, -1, 3), (3, -1, -3), "m")  # a floor, both sides diffuse
    cam = Camera(position=(0, 0.6, -5), look_at=(0, -0.2, 0), vfov=45)
    return s.build(), cam


def lambert(height: float = 1.0, size: float = 0.8, albedo: float = 0.5, emission: float = 4.0, backend="auto"):
    """A grey floor under one square light, for a closed-form check of direct lighting.

    The camera looks straight down at the floor point below the light's corner region.
    Returns the scene, a ray (origin, direction) aimed at a known floor point, and that point.
    """
    s = Scene(materials={"floor": Material((albedo,) * 3), "light": Material((0, 0, 0), emission=(emission,) * 3)},
              backend=backend)
    s.quad((-50, 0, -50), (-50, 0, 50), (50, 0, 50), (50, 0, -50), "floor")
    a = size / 2
    s.quad((-a, height, -a), (a, height, -a), (a, height, a), (-a, height, a), "light")
    s.build()
    return s


SCENES = {
    "cornell": lambda backend="auto": cornell("classic", backend),
    "panel": lambda backend="auto": cornell("panel", backend),
    "glass": lambda backend="auto": cornell("glass", backend),
    "focus": lambda backend="auto": depth_of_field(backend=backend),
    "furnace": lambda backend="auto": furnace(backend=backend),
}
