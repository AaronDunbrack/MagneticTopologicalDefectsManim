"""
Shared visual style and helpers for the topological-defects animations.

Every scene file (intro.py, defects_1d.py, defects_2d.py, defects_3d.py)
imports its palette, spin arrow, captions and fading helpers from here.

Convention used throughout: "up" for a ferromagnetic spin means +Z, i.e. OUT
of the screen when viewed from the default camera angle below. Scenes use
SPIN_UP rather than hardcoding OUT.
"""

import numpy as np
from manim import *

# ---------------------------------------------------------------------------
# Palette
# ---------------------------------------------------------------------------
BACKGROUND_COLOR = "#0e0e12"    # near-black
SPIN_HERO_COLOR = "#e03131"     # the single highlighted spin (red)
SPIN_FIELD_COLOR = "#e9ecef"    # bulk/background spins (off-white)
SPIN_ANTI_COLOR = "#4dabf7"     # antimeron / antiskyrmion / antihedgehog (blue)
SPHERE_COLOR = "#495057"        # faint target-space sphere
SPHERE_OPACITY = 0.12
TEXT_COLOR = "#e9ecef"

# ---------------------------------------------------------------------------
# Geometry / timing shared across scenes
# ---------------------------------------------------------------------------
SPIN_UP = OUT                   # the ferromagnetic ground-state direction
SPIN_LENGTH = 1.0               # length of a single highlighted spin
FIELD_SPIN_LENGTH = 0.7         # length of a spin inside a field of spins
CAPTION_FONT_SIZE = 36
TITLE_FONT_SIZE = 64
DEFAULT_RUN_TIME = 1.2
FADE_TIME = 0.6

# Camera used by every scene. It is held fixed for the whole scene (no ambient
# rotation), which lets depth sorting and arrow-tip orientation (below) be
# computed once per object instead of every frame.
CAMERA_PHI = 65 * DEGREES
CAMERA_THETA = -50 * DEGREES

# Resolution and frame rate come from Manim's own command-line options (for
# example -ql for a quick draft); nothing here depends on them. Only the
# background color is set, so that it applies whichever scene is rendered.
config.background_color = BACKGROUND_COLOR


# ---------------------------------------------------------------------------
# Spin mobject
# ---------------------------------------------------------------------------
def camera_view_direction(phi=CAMERA_PHI, theta=CAMERA_THETA):
    """Unit vector from the scene origin toward the camera. Used for depth
    sorting (`set_z_index_by_depth`) and for orienting flat arrow tips
    (`SpinArrow`)."""
    return np.array([
        np.sin(phi) * np.cos(theta),
        np.sin(phi) * np.sin(theta),
        np.cos(phi),
    ])


def _flat_arrow_roll_target(direction, camera_dir):
    """The width direction a flat arrow should have, for a given shaft
    `direction`, so that its plane faces the camera as squarely as possible
    (the tip then reads as a clean triangle rather than an edge-on sliver).

    Among all directions perpendicular to `direction`, the one along
    `cross(camera_dir, direction)` gives the plane normal closest to
    `camera_dir`. This is degenerate only when `direction` points straight
    toward or away from the camera, where a flat arrow is edge-on anyway."""
    raw = np.cross(camera_dir, direction)
    norm = np.linalg.norm(raw)
    if norm < 1e-6:
        fallback = RIGHT if abs(np.dot(direction, RIGHT)) < 0.9 else UP
        raw = np.cross(fallback, direction)
        norm = np.linalg.norm(raw)
    return raw / norm


class SpinArrow(Polygon):
    """A flat 'spin' arrow drawn as ONE closed polygon: a shaft rectangle
    fused into a triangular head.

    Manim's own `Arrow` builds its shaft and head as separate submobjects,
    so outlining it strokes two contours that meet at the joint and leave a
    visible seam across the arrow. A single polygon has a single outline,
    so there is no seam.

    Shaft thickness and tip size follow Manim's `Arrow` defaults: a shaft
    min(4, 5*length) pixels thick, and an equilateral tip whose length and
    base are both 0.35*length. `width_scale` scales only the shaft and tip
    width, not the length.

    `camera_dir` is the direction the arrow's tip is oriented to face (see
    `_flat_arrow_roll_target`). It is fixed at construction and reused by
    every later `put_start_and_end_on` call. Pass it for arrows viewed from
    a camera other than the default one.

    Implements the parts of Arrow's interface the scenes use (`get_start`,
    `get_end`, `put_start_and_end_on`); `get_start`/`get_end` read the
    current vertices, so they stay correct after a plain `.shift()`."""

    def __init__(self, start, end, color=WHITE, camera_dir=None, width_scale=1.0, **kwargs):
        self._camera_dir = (
            camera_view_direction() if camera_dir is None else np.array(camera_dir, dtype=float)
        )
        self._width_scale = width_scale
        vertices = self._silhouette(np.array(start, dtype=float), np.array(end, dtype=float))
        super().__init__(*vertices, color=color, **kwargs)
        self.set_fill(color, opacity=1)
        self.set_stroke(width=0)

    def _silhouette(self, start, end):
        """The seven polygon vertices of an arrow from `start` to `end`."""
        direction_vec = end - start
        length = np.linalg.norm(direction_vec)
        if length < 1e-9:
            return [start.copy() for _ in range(7)]
        direction = direction_vec / length
        width_dir = _flat_arrow_roll_target(direction, self._camera_dir)
        pixels_per_unit = config.pixel_width / config.frame_width
        shaft_half = min(4.0, 5.0 * length) / pixels_per_unit / 2 * self._width_scale
        tip_len = 0.35 * length
        tip_half = tip_len / 2 * self._width_scale
        shaft_len = length - tip_len
        # (distance along the arrow, offset to the side) of each vertex
        local = [
            (0.0, shaft_half),
            (shaft_len, shaft_half),
            (shaft_len, tip_half),
            (length, 0.0),
            (shaft_len, -tip_half),
            (shaft_len, -shaft_half),
            (0.0, -shaft_half),
        ]
        return [start + x * direction + y * width_dir for x, y in local]

    def get_start(self):
        vertices = self.get_vertices()
        return (vertices[0] + vertices[-1]) / 2

    def get_end(self):
        return self.get_vertices()[3].copy()

    def put_start_and_end_on(self, start, end):
        vertices = self._silhouette(np.array(start, dtype=float), np.array(end, dtype=float))
        self.set_points(Polygon(*vertices).get_points())
        return self

    def scale(self, factor, scale_tips=False, **kwargs):
        # The whole arrow is one shape, so a plain scale already shrinks
        # shaft and head together; `scale_tips` is accepted only because
        # `GrowArrow` passes it.
        return super().scale(factor, **kwargs)


def spin_arrow(direction=SPIN_UP, color=SPIN_HERO_COLOR, length=SPIN_LENGTH, start=ORIGIN, camera_dir=None,
               outline=False, width_scale=1.0):
    """A single 'spin': an arrow of fixed `length` from `start`, pointing
    along `direction`. Every spin in the animations is built with this
    function so they all share proportions and style.

    `camera_dir`: see `SpinArrow`; leave as None under the default camera.

    `outline` adds a thin black border that keeps dense, overlapping arrows
    visually separable. Use it for every spin in a lattice or grid; a lone
    spin doesn't need it.

    `width_scale` widens the shaft and head without lengthening the arrow."""
    direction = np.array(direction, dtype=float)
    direction = direction / np.linalg.norm(direction)
    start = np.array(start, dtype=float)
    end = start + length * direction
    arrow = SpinArrow(start=start, end=end, color=color, camera_dir=camera_dir, width_scale=width_scale)
    if outline:
        arrow.set_stroke(color=BLACK, width=6, background=True)
    return arrow


def grow_spin(arrow, **kwargs):
    """Reveal a `spin_arrow` by growing it from its base point (`GrowArrow`
    scales shaft and head together). Accepts the usual animation kwargs
    (run_time, rate_func, ...)."""
    return GrowArrow(arrow, **kwargs)


def set_spin_direction(arrow, direction, length=None):
    """Point `arrow` along the unit vector `direction` in place, keeping its
    start point fixed. The length is unchanged unless `length` is given.
    Meant for use inside updaters and `UpdateFromAlphaFunc`."""
    direction = np.array(direction, dtype=float)
    direction = direction / np.linalg.norm(direction)
    start = arrow.get_start()
    if length is None:
        length = np.linalg.norm(arrow.get_end() - start)
    arrow.put_start_and_end_on(start, start + length * direction)
    return arrow


def slerp(p0, p1, t):
    """Spherical linear interpolation between unit vectors `p0` and `p1`.
    Moving a spin between two directions this way keeps its length fixed, and
    its tip traces a great-circle arc on the target sphere."""
    p0 = np.array(p0, dtype=float)
    p1 = np.array(p1, dtype=float)
    p0 = p0 / np.linalg.norm(p0)
    p1 = p1 / np.linalg.norm(p1)
    dot = np.clip(np.dot(p0, p1), -1.0, 1.0)
    theta = np.arccos(dot)
    if theta < 1e-6:
        return p0
    if theta > np.pi - 1e-6:
        # Antipodal vectors: the great-circle arc is not unique, and the
        # general formula below divides 0/0. Rotate p0 about an arbitrary
        # perpendicular axis instead.
        reference = RIGHT if abs(np.dot(p0, RIGHT)) < 0.9 else UP
        axis = np.cross(p0, reference)
        axis = axis / np.linalg.norm(axis)
        return rotate_vector(p0, t * theta, axis)
    return (np.sin((1 - t) * theta) * p0 + np.sin(t * theta) * p1) / np.sin(theta)


def rotate_vector(v, angle, axis):
    """Rodrigues' rotation formula: rotate `v` by `angle` (radians) about
    `axis`."""
    v = np.array(v, dtype=float)
    axis = np.array(axis, dtype=float)
    axis = axis / np.linalg.norm(axis)
    return (
        v * np.cos(angle)
        + np.cross(axis, v) * np.sin(angle)
        + axis * np.dot(axis, v) * (1 - np.cos(angle))
    )


def set_z_index_by_depth(mobject, point=None, phi=CAMERA_PHI, theta=CAMERA_THETA):
    """Set `mobject`'s z_index from its depth along the camera direction, so
    nearer objects draw on top of farther ones.

    Manim's Cairo renderer does not depth-test ordinary mobjects in a 3D
    scene; it draws them in z_index order (by default, the order they were
    added). Because the camera is fixed, the depth of an object that stays
    in place can be computed once and used as its z_index. `point` is the
    position whose depth is used (default: the mobject's center).

    Does nothing under the OpenGL renderer, which does its own depth
    testing."""
    if not hasattr(mobject, "set_z_index"):
        return mobject
    if point is None:
        point = mobject.get_center()
    camera_direction = camera_view_direction(phi, theta)
    mobject.set_z_index(float(np.dot(np.array(point, dtype=float), camera_direction)))
    return mobject


def target_sphere(radius=1.6, center=ORIGIN):
    """A faint sphere representing the space of spin directions (S^2)."""
    sphere = Sphere(center=np.array(center, dtype=float), radius=radius, resolution=(24, 24))
    sphere.set_fill(SPHERE_COLOR, opacity=SPHERE_OPACITY)
    sphere.set_stroke(width=0)
    return sphere


# ---------------------------------------------------------------------------
# Fading text that is fixed to the screen
# ---------------------------------------------------------------------------
def fade_in_fixed(mobject, **kwargs):
    """Fade in a mobject registered with `scene.add_fixed_in_frame_mobjects`
    (captions, title cards), keeping it fixed in the frame.

    Manim's built-in `FadeIn`/`FadeOut` can swap in new submobject instances
    during the animation. Those are not registered as fixed-in-frame, so the
    3D camera would project them like ordinary scene objects and the text
    would vanish. `UpdateFromAlphaFunc` changes the opacity of the existing
    mobject in place, so it stays fixed.

    Assumes the mobject's opacity is currently 0. Accepts the usual animation
    kwargs (run_time, ...)."""
    return UpdateFromAlphaFunc(mobject, lambda m, a: m.set_opacity(a), **kwargs)


def fade_out_fixed(mobject, **kwargs):
    """Counterpart of `fade_in_fixed`. Assumes the opacity is currently 1."""
    return UpdateFromAlphaFunc(mobject, lambda m, a: m.set_opacity(1 - a), **kwargs)


# ---------------------------------------------------------------------------
# Subtitle export: every on-screen caption is also written to an .srt file
# next to the rendered .mp4.
#
# Manim's `Scene.add_subcaption(text, duration, offset)` records a subtitle at
# `Scene.time + offset` and writes all of them to an .srt file when the scene
# finishes (`Scene.time` advances only during `play` and `wait`). A scene
# calls `caption_log_start` when a caption starts to appear and
# `caption_log_end` when it has been dismissed; the duration is only known at
# the end.
# ---------------------------------------------------------------------------
def caption_log_start(scene, text):
    """Record that `text` is the caption about to appear. Call it just before
    the `play` that fades the caption in (so `scene.time` is the start time)."""
    scene._pending_caption = (text, scene.time)


def caption_log_end(scene, end_time=None):
    """Write out the caption opened by `caption_log_start`, ending at
    `end_time`. Does nothing if no caption is pending.

    If `end_time` is omitted, the current `scene.time` is used. That is right
    only when called straight after a `play` that lasts exactly as long as
    the caption's fade-out. If the `play` also contains longer animations,
    capture `scene.time` before it and pass `end_time=start + fade_time`."""
    pending = getattr(scene, "_pending_caption", None)
    if pending is None:
        return
    text, start = pending
    scene._pending_caption = None
    if end_time is None:
        end_time = scene.time
    duration = end_time - start
    if duration <= 0:
        return
    scene.add_subcaption(text, duration=duration, offset=start - scene.time)


# ---------------------------------------------------------------------------
# Captions and title cards
# ---------------------------------------------------------------------------
TEXT_SIDE_MARGIN = 1.0  # total horizontal margin (both sides) kept clear of text


def _fit_to_frame_width(text_mob, margin=TEXT_SIDE_MARGIN):
    """Shrink `text_mob` (never enlarge it) so it fits within the frame
    width minus `margin`."""
    max_width = config.frame_width - margin
    if text_mob.width > max_width:
        text_mob.scale_to_fit_width(max_width)
    return text_mob


def caption(text, italic_words=None, font_size=CAPTION_FONT_SIZE, color=TEXT_COLOR):
    """A one-line caption near the bottom of the frame, with any substrings
    listed in `italic_words` set in italics. The caller must register it
    with `add_fixed_in_frame_mobjects` so it stays on screen in a 3D scene."""
    t2s = {w: ITALIC for w in (italic_words or [])}
    text_mob = Text(text, font_size=font_size, color=color, t2s=t2s)
    _fit_to_frame_width(text_mob)
    text_mob.to_edge(DOWN, buff=1.0)
    return text_mob


def title_card(text, font_size=TITLE_FONT_SIZE, color=TEXT_COLOR, italic_words=None):
    """Large text for title cards, with any substrings listed in
    `italic_words` set in italics. Not positioned; the caller places it."""
    t2s = {w: ITALIC for w in (italic_words or [])}
    text_mob = Text(text, font_size=font_size, color=color, t2s=t2s)
    return _fit_to_frame_width(text_mob)


def section_title_card(title, subtitle, subtitle_font_size=None):
    """A section-opening title card: a large title with a smaller subtitle
    below it (e.g. "1D Defects" / "Winding Number"). Returns the pair
    `(title_mob, subtitle_mob)`, stacked and centered as a unit; the caller
    registers them with `add_fixed_in_frame_mobjects` and fades them in."""
    if subtitle_font_size is None:
        subtitle_font_size = CAPTION_FONT_SIZE
    title_mob = title_card(title)
    subtitle_mob = title_card(subtitle, font_size=subtitle_font_size)
    title_mob.move_to(UP * 0.4)
    subtitle_mob.next_to(title_mob, DOWN, buff=0.4)
    return title_mob, subtitle_mob
