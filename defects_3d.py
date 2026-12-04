"""
3D defects: hedgehogs, antihedgehogs and hopfions. Two scenes:

HedgehogScene
    A hedgehog is a texture in which every spin points radially away from a
    core (an antihedgehog: radially toward it). Unlike a 2D vortex, whose
    undefined core can be resolved by tilting nearby spins out of the plane
    (which makes a meron), a hedgehog's core is a genuine discontinuity,
    because there is no further dimension to tilt into. A hedgehog and an
    antihedgehog can still cancel, as a meron and antimeron do.

HopfionScene
    A hopfion is built from a skyrmion by rotating its plane in a circle.
    The points that share any one spin direction form a loop, and every two
    such loops are linked.

Spins are drawn shorter here than in the 1D and 2D scenes, and the 3D lattice
is sparser (5x5x5), because arrows pointing in many different 3D directions
overlap and become hard to tell apart.

Render (-ql: quick draft; see README.md for other qualities):
    manim -pql defects_3d.py HedgehogScene
    manim -pql defects_3d.py HopfionScene
"""

import numpy as np
from manim import *

from style import (
    section_title_card,
    spin_arrow,
    SpinArrow,
    grow_spin,
    fade_in_fixed,
    fade_out_fixed,
    set_spin_direction,
    set_z_index_by_depth,
    slerp,
    rotate_vector,
    caption,
    caption_log_start,
    caption_log_end,
    camera_view_direction,
    SPIN_HERO_COLOR,
    SPIN_FIELD_COLOR,
    SPIN_ANTI_COLOR,
    SPIN_UP,
    SPHERE_COLOR,
    CAMERA_PHI,
    CAMERA_THETA,
    FADE_TIME,
    TEXT_COLOR,
)

TYPE_LABEL_FONT_SIZE = 28

# ---------------------------------------------------------------------------
# Shared geometry
# ---------------------------------------------------------------------------
GUIDE_COLOR = SPHERE_COLOR
GUIDE_OPACITY = 0.35

LOCAL_X = np.array([1.0, 0.0, 0.0])
LOCAL_Y = np.array([0.0, 1.0, 0.0])

# In-plane radial "vortex" / meron figure, a smaller version of the meron in
# defects_2d.py shown as a reminder.
VORTEX_N_SIDE = 11
VORTEX_SPACING = 0.32
VORTEX_SPIN_LEN = 0.22
VORTEX_GRID_HALF = (VORTEX_N_SIDE - 1) / 2 * VORTEX_SPACING
MERON_R_CORE = 1.1

# Hedgehog/antihedgehog geometry: an n_side^3 cubic lattice of spins around
# the core (the center site is left empty), each pointing along its own radius
# (outward for a hedgehog, inward for an antihedgehog).
HEDGE_N_SIDE = 5
HEDGE_SPACING = 0.44
HEDGE_HALF = (HEDGE_N_SIDE - 1) / 2 * HEDGE_SPACING
# Spin length. With only 5x5x5 sites, the spins can be longer than in the 2D
# scene. It is close to the largest that still lets the saddle beat show four
# lattices at once without overlap (see SADDLE_UP, SADDLE_OUTWARD and
# SADDLE_DROP). The core spin has the same length.
HEDGE_SPIN_LEN = 0.24

GAP_VORTEX_HEDGE = 1.6   # clearance between the flat vortex grid and the 3D lattice
GAP_HEDGE_ANTI = 0.6     # clearance between the hedgehog and antihedgehog lattices
# A cube's corner sticks out furthest in any screen direction, so the
# corner-to-center distance (HEDGE_HALF * sqrt(3)) is used as a conservative
# footprint that does not depend on orientation.
HEDGE_FOOTPRINT = HEDGE_HALF * np.sqrt(3) + HEDGE_SPIN_LEN

# The "saddle" beat: a hedgehog and antihedgehog are copied below the
# originals, and the spins of each copy are rotated 180 degrees about the
# world X axis. A rotation of the sphere of spin directions preserves
# orientation, so each copy keeps its topological charge (+1 for the
# hedgehog, -1 for the antihedgehog); only its local appearance changes. The
# hedgehog copy becomes a saddle (radiating along X, converging along Y and
# Z), and likewise for the antihedgehog copy.
#
# The original pair first moves up and apart, and the copies then slide down
# and inward. There is little vertical room above the caption, and four
# lattices must fit without overlapping; these three constants are close to
# the largest values the frame allows.
SADDLE_UP = 1.9        # how far the original pair moves up before cloning
SADDLE_OUTWARD = 2.9   # extra horizontal separation given to the original pair
SADDLE_DROP = 0.48     # how far below the originals' starting row the copies end up


def smoothstep(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3 - 2 * t)


def _camera_right_up(phi=CAMERA_PHI, theta=CAMERA_THETA):
    """Unit vectors, in world coordinates, along the screen's rightward and
    upward directions for a camera at (phi, theta). Used to place whole
    figures (see defects_2d.py's copy of this helper)."""
    forward = -np.array([
        np.sin(phi) * np.cos(theta),
        np.sin(phi) * np.sin(theta),
        np.cos(phi),
    ])
    world_up = np.array([0.0, 0.0, 1.0])
    right = np.cross(forward, world_up)
    right = right / np.linalg.norm(right)
    up = np.cross(right, forward)
    up = up / np.linalg.norm(up)
    return right, up


# The hedgehog scene's camera is rotated a little further than the shared
# default, which makes the hedgehog/antihedgehog comparison read more clearly.
# Every SCREEN_* axis below is derived from this angle.
HEDGE_CAMERA_THETA = CAMERA_THETA + 8 * DEGREES
SCREEN_RIGHT, SCREEN_UP = _camera_right_up(theta=HEDGE_CAMERA_THETA)
# Flat arrows orient their tips toward a camera direction (see `SpinArrow`),
# so arrows in this scene are built with this camera's direction.
HEDGE_CAMERA_VIEW_DIR = camera_view_direction(phi=CAMERA_PHI, theta=HEDGE_CAMERA_THETA)
# Straight into the screen: with SCREEN_RIGHT and SCREEN_UP it forms an
# orthonormal frame. The 3D lattices use it to give themselves a full 3D
# cross-section.
DEPTH_AXIS = np.cross(SCREEN_RIGHT, SCREEN_UP)

# A flat grid's own axes (world X and Y) lie diagonally to the screen, so a
# grid's corner sticks out furthest along SCREEN_RIGHT (see defects_2d.py).
# The 3D lattices do not need this correction.
RIGHT_FACTOR = abs(SCREEN_RIGHT[0]) + abs(SCREEN_RIGHT[1])
VORTEX_EFFECTIVE_HALF = VORTEX_GRID_HALF * RIGHT_FACTOR

DIST_VORTEX_HEDGE = VORTEX_EFFECTIVE_HALF + HEDGE_FOOTPRINT + GAP_VORTEX_HEDGE
DIST_HEDGE_ANTI = 2 * HEDGE_FOOTPRINT + GAP_HEDGE_ANTI

# The hedgehog/antihedgehog merge uses its own lattice, a 3D box spanning both
# cores. Every arrow's direction comes from the single smooth formula
# `merge_field_direction`.
MERGE_SPACING = 0.35
MERGE_N_V = 2                                    # transverse sites run -2..2: a 5x5 cross-section
MERGE_HALF_V = MERGE_N_V * MERGE_SPACING
MERGE_MARGIN = 0.3
MERGE_SEP = DIST_HEDGE_ANTI                       # initial core separation
MERGE_HALF_U = MERGE_SEP / 2 + MERGE_HALF_V + MERGE_MARGIN
CORE_DOT_RADIUS = 0.05
MERGE_ORIGIN = SCREEN_UP * 1.2                    # moves the box up, clear of the panel below it

# A flat, face-on 2D diagram of the merge's horizontal (v = 0) plane, which
# contains the line along which both cores travel. It is fixed in the frame
# (it never tilts with the camera) and placed below the 3D box.
CROSS_SECTION_HALF_U = MERGE_HALF_U
CROSS_SECTION_HALF_W = MERGE_HALF_V
CROSS_SECTION_SPACING = MERGE_SPACING
CROSS_SECTION_CENTER = DOWN * 1.6

# The merge is viewed from a different camera angle than the rest of the
# scene. The scene's own camera looks along the merge box's DEPTH_AXIS, which
# collapses one dimension of the box to a point on screen. A camera with
# forward . SCREEN_RIGHT = 0 would keep the box's long axis undistorted, but
# the only solutions are the scene's own angle (degenerate) and the angle
# 180 degrees away, which views the scene from behind and swaps left and right.
# So the camera instead turns by a moderate 35 degrees, which stays on the
# front side (a view direction within about 35 degrees of the original) while
# giving DEPTH_AXIS a real extent on screen. A higher phi gives a flatter,
# more side-on view.
MERGE_CAMERA_PHI = 78 * DEGREES
MERGE_CAMERA_THETA = HEDGE_CAMERA_THETA - 35 * DEGREES
# The merge arrows are built with this camera direction so their tips are
# oriented correctly for the merge view (see `SpinArrow`).
MERGE_CAMERA_VIEW_DIR = camera_view_direction(phi=MERGE_CAMERA_PHI, theta=MERGE_CAMERA_THETA)


def meron_profile_direction(local_pos, tilt_frac, r_core=MERON_R_CORE, theta_max=np.pi / 2):
    """The field of the 2D vortex/meron figure. At tilt_frac = 0 it is purely
    in-plane and radial (a vortex with an undefined core); as tilt_frac goes
    to 1 the spins near the core tilt up to form a meron. This is the
    single-core case of `field_direction` in defects_2d.py."""
    x, y = local_pos
    r = np.hypot(x, y)
    chi = 0.0 if r < 1e-9 else np.arctan2(y, x)
    theta_full = theta_max * smoothstep(r / r_core)
    theta = tilt_frac * theta_full + (1 - tilt_frac) * theta_max
    return np.array([np.sin(theta) * np.cos(chi), np.sin(theta) * np.sin(chi), np.cos(theta)])


def build_vortex_grid(origin, n_side, spacing, tilt_frac, r_core, color=SPIN_FIELD_COLOR, spin_len=VORTEX_SPIN_LEN,
                       camera_dir=HEDGE_CAMERA_VIEW_DIR):
    """An `n_side` x `n_side` flat grid of spins centered at `origin`, each
    along `meron_profile_direction`. The center site is left empty for a
    separate red core spin. Like `build_grid` in defects_2d.py. Returns
    `(arrows, grid_lines)`."""
    half = (n_side - 1) / 2
    xs = [(i - half) * spacing for i in range(n_side)]
    ys = [(j - half) * spacing for j in range(n_side)]

    def to_world(lx, ly):
        return origin + lx * LOCAL_X + ly * LOCAL_Y

    grid_lines = VGroup()
    for lx in xs:
        line = Line(to_world(lx, ys[0]), to_world(lx, ys[-1]), color=GUIDE_COLOR, stroke_width=2)
        line.set_stroke(opacity=GUIDE_OPACITY)
        grid_lines.add(line)
    for ly in ys:
        line = Line(to_world(xs[0], ly), to_world(xs[-1], ly), color=GUIDE_COLOR, stroke_width=2)
        line.set_stroke(opacity=GUIDE_OPACITY)
        grid_lines.add(line)
    grid_lines.set_z_index(-100)

    arrows = {}
    center_i, center_j = n_side // 2, n_side // 2
    for i, lx in enumerate(xs):
        for j, ly in enumerate(ys):
            if i == center_i and j == center_j:
                continue
            pos = to_world(lx, ly)
            direction = meron_profile_direction((lx, ly), tilt_frac=tilt_frac, r_core=r_core)
            a = spin_arrow(direction=direction, color=color, length=spin_len, start=pos, camera_dir=camera_dir,
                           outline=True)
            set_z_index_by_depth(a, point=pos)
            arrows[(i, j)] = a
    return arrows, grid_lines


def build_lattice_wireframe(origin, n_side, spacing, color=GUIDE_COLOR, opacity=GUIDE_OPACITY):
    """A faint 3D wireframe of the sites of an `n_side`^3 hedgehog lattice (one
    line per row along each axis). It marks the lattice positions during the
    saddle beat, in which only the spins rotate."""
    half = (n_side - 1) / 2
    coords = [(i - half) * spacing for i in range(n_side)]
    lo, hi = coords[0], coords[-1]

    lines = VGroup()
    for y in coords:
        for z in coords:
            lines.add(Line(origin + np.array([lo, y, z]), origin + np.array([hi, y, z]), color=color, stroke_width=1))
    for x in coords:
        for z in coords:
            lines.add(Line(origin + np.array([x, lo, z]), origin + np.array([x, hi, z]), color=color, stroke_width=1))
    for x in coords:
        for y in coords:
            lines.add(Line(origin + np.array([x, y, lo]), origin + np.array([x, y, hi]), color=color, stroke_width=1))
    lines.set_stroke(opacity=opacity)
    lines.set_z_index(-100)
    return lines


def rotate_flat_grid_anims(arrows, target_fn, origin, run_time, **kwargs):
    """Slerp every arrow of a `build_vortex_grid` grid toward
    `target_fn(local_xy)`, with coordinates relative to `origin`. Like
    `rotate_grid_anims` in defects_2d.py."""
    anims = []
    for a in arrows.values():
        pos = a.get_start()
        local = (pos[0] - origin[0], pos[1] - origin[1])
        p0 = a.get_end() - a.get_start()
        p0 = p0 / np.linalg.norm(p0)
        length = np.linalg.norm(a.get_end() - a.get_start())
        target = np.array(target_fn(local), dtype=float)
        target = target / np.linalg.norm(target)
        anims.append(
            UpdateFromAlphaFunc(
                a,
                lambda m, alpha, p0=p0, target=target, length=length: set_spin_direction(
                    m, slerp(p0, target, alpha), length=length
                ),
                run_time=run_time,
                **kwargs,
            )
        )
    return anims


def build_hedgehog_lattice(origin, n_side, spacing, sign=1.0, color=SPIN_FIELD_COLOR, spin_len=HEDGE_SPIN_LEN,
                            camera_dir=HEDGE_CAMERA_VIEW_DIR):
    """A hedgehog (`sign` = +1, spins point away from `origin`) or
    antihedgehog (`sign` = -1, spins point toward it): an n_side^3 cubic
    lattice of spins around `origin`, each along its radius. The center site
    is left empty, since the direction is undefined there. Returns a dict
    keyed by `(i, j, k)`."""
    half = (n_side - 1) / 2
    coords = [(i - half) * spacing for i in range(n_side)]
    center_idx = n_side // 2
    arrows = {}
    for i, x in enumerate(coords):
        for j, y in enumerate(coords):
            for k, z in enumerate(coords):
                if i == center_idx and j == center_idx and k == center_idx:
                    continue
                pos = origin + np.array([x, y, z])
                r = np.linalg.norm(pos - origin)
                direction = sign * (pos - origin) / r
                a = spin_arrow(direction=direction, color=color, length=spin_len, start=pos, camera_dir=camera_dir,
                               outline=True)
                set_z_index_by_depth(a, point=pos)
                arrows[(i, j, k)] = a
    return arrows


def axis_slice_opacity_anims(arrows, target_opacity, run_time, n_side=HEDGE_N_SIDE):
    """Animate every arrow of a `build_hedgehog_lattice` group that is not on
    one of the three coordinate axes through the center to `target_opacity`,
    leaving only the arrows on the axes. Seen along the three axes, a radial
    hedgehog points outward on all of them, while a saddle points outward
    along one and inward along the other two."""
    center = n_side // 2
    anims = []
    for (i, j, k), a in arrows.items():
        on_axis = (
            (j == center and k == center)
            or (i == center and k == center)
            or (i == center and j == center)
        )
        if on_axis:
            continue
        anims.append(a.animate(run_time=run_time).set_opacity(target_opacity))
    return anims


def saddle_rotate_anims(mobjects, run_time):
    """Animate each of `mobjects` (spin arrows) rotating by 180 degrees about
    the world X axis, along the actual rotation (Rodrigues' formula at a
    growing angle). A slerp between a direction and its rotated image would
    take a shortest great-circle path, which is not in general the rotation
    about X and is ambiguous for some directions."""
    anims = []
    for a in mobjects:
        p0 = a.get_end() - a.get_start()
        length = np.linalg.norm(p0)
        p0 = p0 / length

        def updater(m, alpha, p0=p0, length=length):
            direction = rotate_vector(p0, alpha * np.pi, RIGHT)
            set_spin_direction(m, direction, length=length)

        anims.append(UpdateFromAlphaFunc(a, updater, run_time=run_time))
    return anims


def move_hedgehog_group_anims(arrows, core, from_origin, to_origin, fade_to=1.0, run_time=2.0):
    """Translate a whole `build_hedgehog_lattice` group (its `arrows` dict and
    its separate `core` spin) rigidly from `from_origin` to `to_origin`,
    fading each spin's opacity to `fade_to` on the way. Used to slide an
    invisible copy into place, becoming visible as it goes."""
    shift = to_origin - from_origin
    anims = []
    for m in list(arrows.values()) + [core]:
        start0, end0 = m.get_start(), m.get_end()
        start_opacity = m.get_stroke_opacity()

        def updater(mob, alpha, start0=start0, end0=end0, o0=start_opacity):
            mob.put_start_and_end_on(start0 + alpha * shift, end0 + alpha * shift)
            mob.set_opacity(o0 + alpha * (fade_to - o0))

        anims.append(UpdateFromAlphaFunc(m, updater, run_time=run_time))
    return anims


def merge_field_direction(pos, u_a, u_b):
    """Spin direction at `pos` in one smooth vector field containing a
    hedgehog (charge +1) at `u_a` and an antihedgehog (charge -1) at `u_b`,
    both on the SCREEN_RIGHT axis. It is a single closed-form function, not
    separate formulas for two half-spaces.

    It uses the axially symmetric hedgehog ansatz
    n = (sin(Theta) cos(phi), sin(Theta) sin(phi), cos(Theta)) in cylindrical
    coordinates (u, rho, phi) about the axis through the two cores. For any
    smooth Theta(u, rho) this is a unit vector, and it is smooth everywhere
    except at the two cores, which are genuine point singularities.

    Here Theta = theta_a - theta_b, where theta_a and theta_b are the polar
    angles (measured from +u) of `pos` as seen from each core. Working out the
    winding (checked by numerically integrating the degree), the core at the
    smaller u has degree -1 (an antihedgehog: a plain sink) and the core at
    the larger u has degree +1 (a hedgehog, which locally looks like the
    "saddle", diverging along u and converging transversely). This follows
    from the ansatz, so callers must put the hedgehog on the right and the
    antihedgehog on the left.

    When u_a and u_b coincide, theta_a = theta_b everywhere, so Theta = 0 and
    every spin points along SCREEN_RIGHT: the field becomes exactly uniform
    with no separate step."""
    u = float(np.dot(pos, SCREEN_RIGHT))
    v = float(np.dot(pos, SCREEN_UP))
    w = float(np.dot(pos, DEPTH_AXIS))
    rho = np.hypot(v, w)
    phi = np.arctan2(w, v)
    theta_a = np.arctan2(rho, u - u_a)
    theta_b = np.arctan2(rho, u - u_b)
    Theta = theta_a - theta_b
    return (
        np.cos(Theta) * SCREEN_RIGHT
        + np.sin(Theta) * np.cos(phi) * SCREEN_UP
        + np.sin(Theta) * np.sin(phi) * DEPTH_AXIS
    )


def build_merge_lattice(spacing, sep, half_v, margin, display_origin=ORIGIN,
                         color=SPIN_FIELD_COLOR, spin_len=HEDGE_SPIN_LEN):
    """A 3D lattice, along the axes SCREEN_RIGHT, SCREEN_UP and DEPTH_AXIS,
    spanning both cores, for the merge. Every arrow's direction comes from
    `merge_field_direction` at core separation `sep`. Arrows keep their
    positions during the merge. `display_origin` shifts the whole box on
    screen; the field is evaluated in the box's own frame."""
    half_u = sep / 2 + half_v + margin
    u_a, u_b = -sep / 2, sep / 2

    def coords(half):
        n = int(np.ceil(half / spacing))
        return [i * spacing for i in range(-n, n + 1)]

    us, vs, ws = coords(half_u), coords(half_v), coords(half_v)
    arrows = {}
    for i, u in enumerate(us):
        for j, v in enumerate(vs):
            for k, w in enumerate(ws):
                field_pos = u * SCREEN_RIGHT + v * SCREEN_UP + w * DEPTH_AXIS
                direction = merge_field_direction(field_pos, u_a, u_b)
                a = spin_arrow(direction=direction, color=color, length=spin_len,
                               start=display_origin + field_pos, camera_dir=MERGE_CAMERA_VIEW_DIR,
                               outline=True)
                arrows[(i, j, k)] = a
    return arrows


def merge_core_motion_anims(arrows, sep, run_time, display_origin=ORIGIN):
    """Animate the merge. The cores move linearly along the shared axis from
    +-sep/2 to 0, and each frame every arrow's direction is re-evaluated from
    `merge_field_direction` at the current separation. The motion is smooth
    except that an arrow exactly on a core's line of travel flips as the core
    passes. At separation 0 the field is exactly uniform."""
    anims = []
    for a in arrows.values():
        field_pos = a.get_start() - display_origin

        def updater(m, alpha, field_pos=field_pos):
            s = (1 - alpha) * (sep / 2)
            direction = merge_field_direction(field_pos, -s, s)
            set_spin_direction(m, direction, length=HEDGE_SPIN_LEN)

        anims.append(UpdateFromAlphaFunc(a, updater, run_time=run_time))
    return anims


def core_dot_anim(dot, start, run_time, origin=ORIGIN):
    """Move a core marker from `start` to `origin`, in step with the cores of
    `merge_core_motion_anims`."""
    return UpdateFromAlphaFunc(
        dot, lambda m, alpha: m.move_to(origin + (1 - alpha) * (start - origin)), run_time=run_time,
    )


def build_cross_section_grid(display_center, half_u, half_w, spacing, sep,
                              spin_len=HEDGE_SPIN_LEN, color=SPIN_FIELD_COLOR):
    """A flat, face-on 2D diagram, fixed in the frame, of the merge's v = 0
    plane. That plane contains the line along which both cores travel (they
    stay at v = w = 0), so the two points are seen approaching and merging
    here as well as in the 3D box. Each arrow shows the (u, w) projection of
    `merge_field_direction` at that point, a simplification (the panel has no
    depth to show the remaining v component). Returns
    `(arrows, positions, grid_lines)`."""
    def coords(half):
        n = int(np.ceil(half / spacing))
        return [i * spacing for i in range(-n, n + 1)]

    us, ws = coords(half_u), coords(half_w)
    u_a, u_b = -sep / 2, sep / 2

    grid_lines = VGroup()
    for u in us:
        grid_lines.add(
            Line(display_center + np.array([u, ws[0], 0]), display_center + np.array([u, ws[-1], 0]),
                 color=GUIDE_COLOR, stroke_width=2).set_stroke(opacity=GUIDE_OPACITY)
        )
    for w in ws:
        grid_lines.add(
            Line(display_center + np.array([us[0], w, 0]), display_center + np.array([us[-1], w, 0]),
                 color=GUIDE_COLOR, stroke_width=2).set_stroke(opacity=GUIDE_OPACITY)
        )
    grid_lines.set_z_index(-100)

    def flat_direction(u, w):
        field_pos = u * SCREEN_RIGHT + w * DEPTH_AXIS
        direction = merge_field_direction(field_pos, u_a, u_b)
        dx, dy = float(np.dot(direction, SCREEN_RIGHT)), float(np.dot(direction, DEPTH_AXIS))
        norm = np.hypot(dx, dy)
        return (1.0, 0.0) if norm < 1e-6 else (dx / norm, dy / norm)

    arrows = {}
    positions = {}
    for i, u in enumerate(us):
        for j, w in enumerate(ws):
            start2d = display_center + np.array([u, w, 0.0])
            dx, dy = flat_direction(u, w)
            end2d = start2d + spin_len * np.array([dx, dy, 0.0])
            # camera_dir is OUT: the panel is fixed in the frame, so it is
            # always viewed face-on.
            arrow = SpinArrow(start=start2d, end=end2d, color=color, camera_dir=OUT)
            arrow.set_stroke(color=BLACK, width=6, background=True)
            arrows[(i, j)] = arrow
            positions[(i, j)] = (u, w)
    return arrows, positions, grid_lines


def cross_section_motion_anims(arrows, positions, sep, run_time, spin_len=HEDGE_SPIN_LEN):
    """Companion to `merge_core_motion_anims` for the cross-section panel:
    re-evaluates `merge_field_direction` at the shrinking separation for each
    arrow's fixed (u, w) position, projected onto the panel's plane."""
    anims = []
    for key, arrow in arrows.items():
        u, w = positions[key]
        start2d = arrow.get_start()
        field_pos = u * SCREEN_RIGHT + w * DEPTH_AXIS

        def updater(m, alpha, field_pos=field_pos, start2d=start2d):
            s = (1 - alpha) * (sep / 2)
            direction = merge_field_direction(field_pos, -s, s)
            dx, dy = float(np.dot(direction, SCREEN_RIGHT)), float(np.dot(direction, DEPTH_AXIS))
            norm = np.hypot(dx, dy)
            dx, dy = (1.0, 0.0) if norm < 1e-6 else (dx / norm, dy / norm)
            end2d = start2d + spin_len * np.array([dx, dy, 0.0])
            m.put_start_and_end_on(start2d, end2d)

        anims.append(UpdateFromAlphaFunc(arrow, updater, run_time=run_time))
    return anims


def cross_section_core_dot_anim(dot, u_start, display_center, run_time):
    """Move a cross-section panel's core marker along its u-axis from
    `u_start` to 0 (`display_center`), in step with the 3D cores."""
    return UpdateFromAlphaFunc(
        dot, lambda m, alpha: m.move_to(display_center + (1 - alpha) * u_start * RIGHT),
        run_time=run_time,
    )


def play_section_title(scene, title, subtitle):
    """Fade a section title card in, hold it, then fade it out. The card is
    logged as one subtitle (title and subtitle on separate lines)."""
    title_mob, subtitle_mob = section_title_card(title, subtitle)
    scene.add_fixed_in_frame_mobjects(title_mob, subtitle_mob)
    title_mob.set_opacity(0)
    subtitle_mob.set_opacity(0)
    caption_log_start(scene, f"{title}\n{subtitle}")
    scene.play(
        fade_in_fixed(title_mob, run_time=1.2),
        fade_in_fixed(subtitle_mob, run_time=1.2),
    )
    scene.wait(1.0)
    scene.play(
        fade_out_fixed(title_mob, run_time=FADE_TIME),
        fade_out_fixed(subtitle_mob, run_time=FADE_TIME),
    )
    caption_log_end(scene)
    scene.remove(title_mob, subtitle_mob)


class CaptionMixin:
    """Caption helpers shared by the scenes in this file (the same as in
    defects_2d.py)."""

    def caption_anims(self, text, italic_words=None):
        """Return the animation that fades in a new caption, to be unpacked
        into the same `self.play(...)` as the graphic it describes. The
        previous caption, if any, is faded out completely first (in its own
        `self.play`), so two captions are never visible at once. The caption's
        on-screen time is also logged for the subtitle file."""
        if self.current_caption is not None:
            self.play(fade_out_fixed(self.current_caption, run_time=FADE_TIME))
            caption_log_end(self)
        new_cap = caption(text, italic_words=italic_words)
        self.add_fixed_in_frame_mobjects(new_cap)
        # Fixed-in-frame mobjects compete with other mobjects only through
        # z_index, and depth-sorted 3D content can have z_index above 0, so
        # the caption gets a very large one to stay on top.
        new_cap.set_z_index(1000)
        new_cap.set_opacity(0)
        caption_log_start(self, text)
        self.current_caption = new_cap
        return [fade_in_fixed(new_cap, run_time=FADE_TIME)]

    def dismiss_caption(self, run_time=FADE_TIME, extra_anims=()):
        """Fade out the current caption (if any), together with `extra_anims`,
        and leave no caption on screen until the next `caption_anims` call. The
        caption's end is logged as `run_time` after the `play` starts, even if
        `extra_anims` lasts longer."""
        if self.current_caption is None:
            return
        play_start = self.time
        self.play(fade_out_fixed(self.current_caption, run_time=run_time), *extra_anims)
        caption_log_end(self, end_time=play_start + run_time)
        self.current_caption = None

    def tear_down(self):
        """Log a caption that is still showing when the scene ends."""
        caption_log_end(self)
        super().tear_down()


# Directions the hedgehog core spin visits while it "points in arbitrary
# directions": the same waypoints as the spin in intro.py.
def _spherical_to_cartesian(phi, theta):
    return np.array([
        np.sin(phi) * np.cos(theta),
        np.sin(phi) * np.sin(theta),
        np.cos(phi),
    ])


WAYPOINT_DIRECTIONS = [
    _spherical_to_cartesian(np.pi / 4, 0),
    _spherical_to_cartesian(np.pi / 2, 2 * np.pi / 3),
    _spherical_to_cartesian(3 * np.pi / 4, -2 * np.pi / 3),
]


class HedgehogScene(CaptionMixin, ThreeDScene):
    """Hedgehogs and antihedgehogs, ending with their cancellation."""

    def construct(self):
        self.current_caption = None
        self.set_camera_orientation(phi=CAMERA_PHI, theta=HEDGE_CAMERA_THETA)

        # -------------------------------------------------------------
        # Opening title card.
        # -------------------------------------------------------------
        play_section_title(self, "3D Defects", "Hedgehogs")

        # -------------------------------------------------------------
        # "If we take the same idea as the meron into 3d," A vortex field:
        # purely in-plane and radially outward, with an undefined (red)
        # core. This is `meron_profile_direction` with tilt_frac = 0.
        # -------------------------------------------------------------
        vortex_origin = np.zeros(3)
        vortex_arrows, vortex_grid_lines = build_vortex_grid(
            vortex_origin, VORTEX_N_SIDE, VORTEX_SPACING, tilt_frac=0.0, r_core=MERON_R_CORE,
        )
        vortex_core = spin_arrow(
            direction=SPIN_UP, color=SPIN_HERO_COLOR, length=VORTEX_SPIN_LEN, start=vortex_origin.copy(),
            camera_dir=HEDGE_CAMERA_VIEW_DIR,
        )
        set_z_index_by_depth(vortex_core, point=vortex_core.get_start())

        by_distance = sorted(vortex_arrows.values(), key=lambda a: np.linalg.norm(a.get_start()[:2]))
        self.play(
            FadeIn(vortex_grid_lines, run_time=2.4),
            LaggedStart(*[grow_spin(a) for a in by_distance], lag_ratio=0.02, run_time=2.4),
            grow_spin(vortex_core, run_time=0.8),
            *self.caption_anims("If we take the same idea as the meron into 3d,"),
        )
        self.wait(1.0)

        # -------------------------------------------------------------
        # "we get a spin texture known as a hedgehog." The vortex figure
        # slides left; a hedgehog lattice (spins radiating outward from a
        # red core) grows in on the right.
        # -------------------------------------------------------------
        vortex_group = VGroup(vortex_grid_lines, *vortex_arrows.values(), vortex_core)
        vortex_target = -SCREEN_RIGHT * (DIST_VORTEX_HEDGE / 2)
        vortex_shift = vortex_target - vortex_origin

        hedge_origin = SCREEN_RIGHT * (DIST_VORTEX_HEDGE / 2)
        hedge_arrows = build_hedgehog_lattice(hedge_origin, HEDGE_N_SIDE, HEDGE_SPACING, sign=1.0)
        hedge_core = spin_arrow(
            direction=SPIN_UP, color=SPIN_HERO_COLOR, length=HEDGE_SPIN_LEN, start=hedge_origin.copy(),
            camera_dir=HEDGE_CAMERA_VIEW_DIR,
        )
        set_z_index_by_depth(hedge_core, point=hedge_core.get_start())

        by_distance_hedge = sorted(
            hedge_arrows.values(), key=lambda a: np.linalg.norm(a.get_start() - hedge_origin)
        )
        self.play(
            vortex_group.animate(run_time=3.0).shift(vortex_shift),
            LaggedStart(*[grow_spin(a) for a in by_distance_hedge], lag_ratio=0.006, run_time=3.0),
            grow_spin(hedge_core, run_time=1.0),
            *self.caption_anims("we get a spin texture known as a hedgehog.", italic_words=["hedgehog."]),
        )
        vortex_origin = vortex_origin + vortex_shift
        self.wait(1.2)

        # -------------------------------------------------------------
        # "Unlike the meron, where the core can be removed with out-of-plane
        # spins..." The vortex figure (left) tilts into a meron: the core
        # spin does not change, but the field around it resolves the
        # discontinuity. The hedgehog (right) is untouched.
        # -------------------------------------------------------------
        self.play(
            *rotate_flat_grid_anims(
                vortex_arrows, lambda pos: meron_profile_direction(pos, tilt_frac=1.0, r_core=MERON_R_CORE),
                origin=vortex_origin, run_time=2.2,
            ),
            *self.caption_anims(
                "Unlike the meron, where the core can be removed with out-of-plane spins...",
            ),
        )
        self.wait(0.6)

        # -------------------------------------------------------------
        # "the core of a hedgehog is a genuine discontinuity that can't be
        # removed." The hedgehog's core spin tours a few directions (the same
        # waypoints as the intro's spin) and returns to "up". Wherever it
        # points, the surrounding lattice keeps radiating outward, so no
        # choice of core direction resolves anything.
        # -------------------------------------------------------------
        self.play(*self.caption_anims("the core of a hedgehog is a genuine discontinuity that can't be removed."))

        # This tour runs three times faster than the intro's, to read as
        # "no direction helps" rather than as a leisurely tour.
        WAYPOINT_RUN_TIME = 1.8 / 3
        waypoints = [SPIN_UP] + WAYPOINT_DIRECTIONS
        current_dir = np.array(SPIN_UP, dtype=float)
        for target_dir in waypoints[1:]:
            self.play(
                UpdateFromAlphaFunc(
                    hedge_core,
                    lambda m, a, p0=current_dir, p1=target_dir: set_spin_direction(m, slerp(p0, p1, a)),
                ),
                run_time=WAYPOINT_RUN_TIME,
            )
            current_dir = target_dir
        self.play(
            UpdateFromAlphaFunc(
                hedge_core, lambda m, a, p0=current_dir: set_spin_direction(m, slerp(p0, SPIN_UP, a)),
            ),
            run_time=WAYPOINT_RUN_TIME,
        )
        self.wait(0.6)

        # -------------------------------------------------------------
        # "There are also antihedgehogs." The vortex/meron figure fades out and
        # the hedgehog lattice moves left. Only afterward does the
        # antihedgehog grow in on the right, so it is clear that the
        # hedgehog is just relocating.
        # -------------------------------------------------------------
        hedge_target = -SCREEN_RIGHT * (DIST_HEDGE_ANTI / 2)
        hedge_shift = hedge_target - hedge_origin
        hedge_group = VGroup(*hedge_arrows.values(), hedge_core)

        # The "genuine discontinuity" caption fades out as the lattice starts
        # moving, leaving no caption until the antihedgehog caption appears.
        self.dismiss_caption(extra_anims=[
            FadeOut(vortex_group),
            hedge_group.animate(run_time=3.6).shift(hedge_shift),
        ])
        self.remove(vortex_group)
        hedge_origin = hedge_origin + hedge_shift
        self.wait(0.3)

        anti_origin = SCREEN_RIGHT * (DIST_HEDGE_ANTI / 2)
        anti_arrows = build_hedgehog_lattice(anti_origin, HEDGE_N_SIDE, HEDGE_SPACING, sign=-1.0)
        anti_core = spin_arrow(
            direction=SPIN_UP, color=SPIN_HERO_COLOR, length=HEDGE_SPIN_LEN, start=anti_origin.copy(),
            camera_dir=HEDGE_CAMERA_VIEW_DIR,
        )
        by_distance_anti = sorted(
            anti_arrows.values(), key=lambda a: np.linalg.norm(a.get_start() - anti_origin)
        )

        # -------------------------------------------------------------
        # A vertical divider with the labels "Hedgehogs" and "Antihedgehogs" on
        # either side, showing that these are two distinct classes of object.
        # They are fixed in the frame and stay on screen, moving with the
        # lattices, through the saddle beat. They are built before the
        # antihedgehog grows in so that they fade in together with it. Their
        # size is chosen to still clear the top of the frame after the
        # SADDLE_UP shift.
        # -------------------------------------------------------------
        type_divider_half_height = HEDGE_FOOTPRINT + 0.1
        type_divider = Line(UP * type_divider_half_height, DOWN * type_divider_half_height,
                             color=GUIDE_COLOR, stroke_width=2)
        type_divider.set_stroke(opacity=0.6)

        hedge_label = Text("Hedgehogs", font_size=TYPE_LABEL_FONT_SIZE, color=TEXT_COLOR)
        hedge_label.move_to(RIGHT * float(np.dot(hedge_origin, SCREEN_RIGHT)) + UP * (HEDGE_FOOTPRINT + 0.15))
        anti_label = Text("Antihedgehogs", font_size=TYPE_LABEL_FONT_SIZE, color=TEXT_COLOR)
        anti_label.move_to(RIGHT * float(np.dot(anti_origin, SCREEN_RIGHT)) + UP * (HEDGE_FOOTPRINT + 0.15))

        self.add_fixed_in_frame_mobjects(type_divider, hedge_label, anti_label)
        type_divider.set_opacity(0)
        hedge_label.set_opacity(0)
        anti_label.set_opacity(0)

        self.play(
            LaggedStart(*[grow_spin(a) for a in by_distance_anti], lag_ratio=0.006, run_time=3.6),
            grow_spin(anti_core, run_time=1.2),
            fade_in_fixed(type_divider, run_time=1.6),
            fade_in_fixed(hedge_label, run_time=1.6),
            fade_in_fixed(anti_label, run_time=1.6),
            *self.caption_anims("There are also antihedgehogs.", italic_words=["antihedgehogs"]),
        )
        anti_group = VGroup(*anti_arrows.values(), anti_core)
        self.wait(1.2)

        # -------------------------------------------------------------
        # "Hedgehogs and antihedgehogs can also look like this." Move both
        # figures up and further apart. Then build an invisible copy of each
        # on top of its original and slide it down to a lower row, becoming
        # visible as it goes. The copies keep the narrower original spacing,
        # so each slides down and inward, clear of the originals and of the
        # caption. Finally, rotate the spins of the two lower copies by 180
        # degrees about the world X axis, which turns each into a saddle
        # (see SADDLE_UP).
        # -------------------------------------------------------------
        hedge_mid_origin = hedge_origin
        anti_mid_origin = anti_origin

        # The labels move up with their lattices. The divider lengthens so
        # that it separates both the raised originals and the copies below.
        up_shift = SCREEN_UP * SADDLE_UP
        outward = SCREEN_RIGHT * SADDLE_OUTWARD
        hedge_disp_shift = up_shift - outward
        anti_disp_shift = up_shift + outward
        divider_margin = 0.1
        divider_top = np.array([0.0, SADDLE_UP + HEDGE_FOOTPRINT + divider_margin, 0.0])
        divider_bottom = np.array([0.0, -SADDLE_DROP - HEDGE_FOOTPRINT - divider_margin, 0.0])
        # The "antihedgehogs" caption fades out as this move starts.
        antihedgehogs_caption = self.current_caption
        self.current_caption = None
        self.play(
            hedge_group.animate.shift(hedge_disp_shift),
            anti_group.animate.shift(anti_disp_shift),
            type_divider.animate.put_start_and_end_on(divider_top, divider_bottom),
            hedge_label.animate.shift(RIGHT * (-SADDLE_OUTWARD) + UP * SADDLE_UP),
            anti_label.animate.shift(RIGHT * SADDLE_OUTWARD + UP * SADDLE_UP),
            fade_out_fixed(antihedgehogs_caption, run_time=FADE_TIME),
            run_time=1.6,
        )
        caption_log_end(self)
        hedge_origin = hedge_origin + hedge_disp_shift
        anti_origin = anti_origin + anti_disp_shift
        self.wait(0.3)

        hedge_copy_arrows = build_hedgehog_lattice(hedge_origin, HEDGE_N_SIDE, HEDGE_SPACING, sign=1.0)
        hedge_copy_core = spin_arrow(
            direction=SPIN_UP, color=SPIN_HERO_COLOR, length=HEDGE_SPIN_LEN, start=hedge_origin.copy(),
            camera_dir=HEDGE_CAMERA_VIEW_DIR,
        )
        anti_copy_arrows = build_hedgehog_lattice(anti_origin, HEDGE_N_SIDE, HEDGE_SPACING, sign=-1.0)
        anti_copy_core = spin_arrow(
            direction=SPIN_UP, color=SPIN_HERO_COLOR, length=HEDGE_SPIN_LEN, start=anti_origin.copy(),
            camera_dir=HEDGE_CAMERA_VIEW_DIR,
        )
        for m in list(hedge_copy_arrows.values()) + [hedge_copy_core] + list(anti_copy_arrows.values()) + [anti_copy_core]:
            m.set_opacity(0)
        self.add(*hedge_copy_arrows.values(), hedge_copy_core, *anti_copy_arrows.values(), anti_copy_core)

        hedge_down_origin = hedge_mid_origin - SCREEN_UP * SADDLE_DROP
        anti_down_origin = anti_mid_origin - SCREEN_UP * SADDLE_DROP
        self.play(
            *move_hedgehog_group_anims(hedge_copy_arrows, hedge_copy_core, hedge_origin, hedge_down_origin, run_time=1.8),
            *move_hedgehog_group_anims(anti_copy_arrows, anti_copy_core, anti_origin, anti_down_origin, run_time=1.8),
        )
        self.wait(0.3)

        # A faint 3D wireframe marks the copies' lattice positions. It appears
        # after the spins have landed and stays fixed through the rotation:
        # only the spins change, not the positions.
        hedge_wireframe = build_lattice_wireframe(hedge_down_origin, HEDGE_N_SIDE, HEDGE_SPACING)
        anti_wireframe = build_lattice_wireframe(anti_down_origin, HEDGE_N_SIDE, HEDGE_SPACING)
        self.play(FadeIn(hedge_wireframe, run_time=1.2), FadeIn(anti_wireframe, run_time=1.2))
        self.wait(0.3)

        # The two red core spins are not rotated; only the surrounding arrows
        # turn into the saddle.
        saddle_mobjects = list(hedge_copy_arrows.values()) + list(anti_copy_arrows.values())
        self.play(
            *saddle_rotate_anims(saddle_mobjects, run_time=4.0),
            *self.caption_anims("Hedgehogs and antihedgehogs can also look like this."),
        )
        self.wait(1.2)

        # -------------------------------------------------------------
        # Briefly show only the arrows on the x, y and z axes through the
        # center of each of the four lattices, fading out all the others. From
        # a generic angle, a saddle and a radial hedgehog can look alike (both
        # have arrows pointing every which way). On the axes alone, the radial
        # one points outward along all three, while the saddle points outward
        # along one and inward along the other two. The red core spins sit at
        # the intersection of the axes and are unaffected.
        # -------------------------------------------------------------
        self.play(
            *axis_slice_opacity_anims(hedge_arrows, 0.0, run_time=1.0),
            *axis_slice_opacity_anims(anti_arrows, 0.0, run_time=1.0),
            *axis_slice_opacity_anims(hedge_copy_arrows, 0.0, run_time=1.0),
            *axis_slice_opacity_anims(anti_copy_arrows, 0.0, run_time=1.0),
        )
        self.wait(2.2)
        self.play(
            *axis_slice_opacity_anims(hedge_arrows, 1.0, run_time=1.0),
            *axis_slice_opacity_anims(anti_arrows, 1.0, run_time=1.0),
            *axis_slice_opacity_anims(hedge_copy_arrows, 1.0, run_time=1.0),
            *axis_slice_opacity_anims(anti_copy_arrows, 1.0, run_time=1.0),
        )
        self.wait(0.5)

        # -------------------------------------------------------------
        # Fade out all four figures and the saddle caption, then draw the merge
        # lattice. The merge uses the plain (radial) hedgehog and the saddle
        # antihedgehog: that pairing is what makes the two fields agree once
        # the cores meet (see `merge_field_direction`).
        # -------------------------------------------------------------
        saddle_caption = self.current_caption
        self.current_caption = None
        self.play(
            FadeOut(hedge_group), FadeOut(anti_group),
            FadeOut(VGroup(*hedge_copy_arrows.values(), hedge_copy_core)),
            FadeOut(VGroup(*anti_copy_arrows.values(), anti_copy_core)),
            FadeOut(hedge_wireframe), FadeOut(anti_wireframe),
            fade_out_fixed(type_divider), fade_out_fixed(hedge_label), fade_out_fixed(anti_label),
            fade_out_fixed(saddle_caption),
            run_time=1.6,
        )
        caption_log_end(self)
        self.wait(0.3)

        # -------------------------------------------------------------
        # "Antihedgehogs cancel out with hedgehogs." Draw one 3D lattice whose
        # arrows all follow `merge_field_direction`, mark each core with a red
        # point, and move the cores together. Every arrow stays at its lattice
        # position, and its direction is re-evaluated as the separation
        # shrinks. A flat, face-on diagram of the merge's horizontal plane
        # (which contains the line along which the cores travel) appears below
        # the 3D box with its own pair of red points. Everything simply
        # appears rather than growing in. Both halves are labeled.
        # -------------------------------------------------------------
        merge_arrows = build_merge_lattice(
            MERGE_SPACING, MERGE_SEP, MERGE_HALF_V, MERGE_MARGIN, display_origin=MERGE_ORIGIN,
        )
        core1_start = MERGE_ORIGIN - SCREEN_RIGHT * (MERGE_SEP / 2)
        core2_start = MERGE_ORIGIN + SCREEN_RIGHT * (MERGE_SEP / 2)
        core1_dot = Dot(point=core1_start, radius=CORE_DOT_RADIUS, color=RED)
        core2_dot = Dot(point=core2_start, radius=CORE_DOT_RADIUS, color=RED)
        core1_dot.set_opacity(0)
        core2_dot.set_opacity(0)
        self.add(core1_dot, core2_dot)

        cross_arrows, cross_positions, cross_grid_lines = build_cross_section_grid(
            CROSS_SECTION_CENTER, CROSS_SECTION_HALF_U, CROSS_SECTION_HALF_W, CROSS_SECTION_SPACING, MERGE_SEP,
        )
        cross_core1_dot = Dot(point=CROSS_SECTION_CENTER - RIGHT * (MERGE_SEP / 2), radius=CORE_DOT_RADIUS, color=RED)
        cross_core2_dot = Dot(point=CROSS_SECTION_CENTER + RIGHT * (MERGE_SEP / 2), radius=CORE_DOT_RADIUS, color=RED)
        cross_core1_dot.set_opacity(0)
        cross_core2_dot.set_opacity(0)
        self.add_fixed_in_frame_mobjects(cross_grid_lines, *cross_arrows.values(), cross_core1_dot, cross_core2_dot)
        cross_grid_lines.set_opacity(0)
        for a in cross_arrows.values():
            a.set_opacity(0)

        # `merge_field_direction` is not symmetric: the core on the right
        # (larger u) is the hedgehog and the one on the left is the
        # antihedgehog, so the labels are placed accordingly. The height
        # includes MERGE_ORIGIN's shift, so that the labels sit above the box.
        merge_label_y = float(np.dot(MERGE_ORIGIN, SCREEN_UP)) + MERGE_HALF_V + 0.6
        merge_hedge_label = Text("Hedgehog", font_size=TYPE_LABEL_FONT_SIZE, color=TEXT_COLOR)
        merge_hedge_label.move_to(RIGHT * float(np.dot(core2_start, SCREEN_RIGHT)) + UP * merge_label_y)
        merge_anti_label = Text("Antihedgehog", font_size=TYPE_LABEL_FONT_SIZE, color=TEXT_COLOR)
        merge_anti_label.move_to(RIGHT * float(np.dot(core1_start, SCREEN_RIGHT)) + UP * merge_label_y)
        self.add_fixed_in_frame_mobjects(merge_hedge_label, merge_anti_label)
        merge_hedge_label.set_opacity(0)
        merge_anti_label.set_opacity(0)

        # The merge box is spanned by SCREEN_RIGHT, SCREEN_UP and DEPTH_AXIS, and
        # DEPTH_AXIS is this scene's own camera direction, so from that camera
        # the box's depth extent collapses to a point. For this beat the
        # camera moves to MERGE_CAMERA_PHI / THETA, whose view direction is well
        # spread across all three axes. The cross-section panel is fixed in the
        # frame, so it is unaffected.
        #
        # Nothing is visible yet (everything for this beat is still at opacity
        # 0), so the camera jumps to its final angle now, and the merge lattice
        # then fades in with no camera motion.
        self.set_camera_orientation(phi=MERGE_CAMERA_PHI, theta=MERGE_CAMERA_THETA)
        self.play(
            FadeIn(VGroup(*merge_arrows.values()), run_time=4.4),
            fade_in_fixed(cross_grid_lines, run_time=4.4),
            *[fade_in_fixed(a, run_time=4.4) for a in cross_arrows.values()],
            core1_dot.animate.set_opacity(1), core2_dot.animate.set_opacity(1),
            cross_core1_dot.animate.set_opacity(1), cross_core2_dot.animate.set_opacity(1),
            fade_in_fixed(merge_hedge_label, run_time=4.4),
            fade_in_fixed(merge_anti_label, run_time=4.4),
            *self.caption_anims("Antihedgehogs cancel out with hedgehogs."),
        )
        self.wait(0.5)

        # As the separation shrinks to 0, `merge_field_direction` becomes
        # exactly uniform, so no further animation is needed.
        self.play(
            *merge_core_motion_anims(merge_arrows, MERGE_SEP, run_time=8.0, display_origin=MERGE_ORIGIN),
            *cross_section_motion_anims(cross_arrows, cross_positions, MERGE_SEP, run_time=8.0),
            core_dot_anim(core1_dot, core1_start, run_time=8.0, origin=MERGE_ORIGIN),
            core_dot_anim(core2_dot, core2_start, run_time=8.0, origin=MERGE_ORIGIN),
            cross_section_core_dot_anim(cross_core1_dot, -(MERGE_SEP / 2), CROSS_SECTION_CENTER, run_time=8.0),
            cross_section_core_dot_anim(cross_core2_dot, MERGE_SEP / 2, CROSS_SECTION_CENTER, run_time=8.0),
        )
        self.wait(0.5)

        # The red dots and the labels fade out: there is no longer a singular
        # point or a distinction between the two. The field is already uniform.
        self.play(
            FadeOut(core1_dot), FadeOut(core2_dot),
            FadeOut(cross_core1_dot), FadeOut(cross_core2_dot),
            fade_out_fixed(merge_hedge_label), fade_out_fixed(merge_anti_label),
            run_time=2.0,
        )
        self.wait(1.5)

        # Fade to black.
        self.play(
            FadeOut(VGroup(*merge_arrows.values())),
            fade_out_fixed(cross_grid_lines),
            *[fade_out_fixed(a) for a in cross_arrows.values()],
            fade_out_fixed(self.current_caption, run_time=FADE_TIME),
            run_time=FADE_TIME,
        )
        caption_log_end(self)
        self.wait(0.3)


# ---------------------------------------------------------------------------
# Hopfion geometry
# ---------------------------------------------------------------------------
# The hopfion is built from the plane of a single skyrmion (see
# `hopfion_skyrmion_direction`) with two rotations about two different axes,
# both pivoting about the same point `hinge_point` to the right of the plane:
#
# 1. The plane starts out spanning "left-right" (LOCAL_X) and "front-back"
#    (LOCAL_Y), with its background spin pointing "down" (-OUT, the opposite
#    of SPIN_UP). A rotation of the lattice alone
#    (`hinge_rotate_lattice_anims`, not a camera move) swings it by 90 degrees
#    about LOCAL_X so that it spans "left-right" and "up-down" (OUT). Each
#    arrow keeps pointing in the same absolute direction, so the background is
#    still "down". (Moving the camera instead would not do this, because
#    viewing a plane from a new angle is equivalent to rotating the spins
#    together with the lattice.)
# 2. Now that the plane spans "left-right" and "up-down", hinging about the
#    "up-down" axis (OUT) is like turning a page about its spine. This hinge
#    (`hinge_rotate_anims`, `hinge_rotated_copy`) rotates position and spin
#    together, in four quarter-turns that build a full circle.
#
# The skyrmion's polar angle runs from 0 (up, at the core) to pi (down), so
# beyond r_core the field is exactly uniform (straight down) at every azimuth.
# Rotating about the up-down axis never changes the up-down component of a
# spin, so this uniform background is untouched by step 2, as it was by step
# 1. The grid is deliberately asymmetric about the core (much more grid to the
# right than to the left), which puts `hinge_point` well outside r_core; this
# is for layout and camera framing.
HOPFION_R_CORE = 2.0    # core radius of the starting skyrmion; the size of the
                        # finished loops scales with this
HOPFION_SPACING = 0.25
HOPFION_LEFT_N = 10    # grid steps to the left of the core
HOPFION_RIGHT_N = 16   # grid steps to the right of the core, out to the hinge
HOPFION_Y_N = 8        # grid steps above and below the core's row
HOPFION_SPIN_LEN = 0.22

HOPFION_THETA = CAMERA_THETA
# The camera is not moved during this scene: a camera move changes only the
# viewing angle, not the spins, so it could not stand in for the rotations
# above. The camera is the same as the shared default in style.py, so the
# arrows in this scene use style.py's default arguments.
HOPFION_PHI_ESTABLISH = CAMERA_PHI
# World position of the starting skyrmion's core. It is raised so that the
# four-page fan, which extends further below the core than the single plane,
# clears the caption.
HOPFION_ORIGIN = np.array([-1.7, 0.85, 0.0])
# Screen-up direction for this scene's camera, used to recenter the fan a
# little above the middle of the frame so that its spin textures clear the
# caption.
HOPFION_SCREEN_UP = _camera_right_up()[1]


def hopfion_skyrmion_direction(local_pos, r_core=HOPFION_R_CORE):
    """The flat skyrmion field this scene starts from. The in-plane component
    is radial (Neel), as for `skyrmion_direction` in defects_2d.py. The polar
    angle theta runs from 0 (SPIN_UP, at the core) to pi (straight down) at
    `r_core` and stays at pi beyond it, so the far field is exactly uniform
    (straight down) at every azimuth."""
    x, y = local_pos
    r = np.hypot(x, y)
    chi = 0.0 if r < 1e-9 else np.arctan2(y, x)
    theta = np.pi * smoothstep(r / r_core)
    return np.array([np.sin(theta) * np.cos(chi), np.sin(theta) * np.sin(chi), np.cos(theta)])


def build_hopfion_plane(origin, left_n=HOPFION_LEFT_N, right_n=HOPFION_RIGHT_N, y_n=HOPFION_Y_N,
                         spacing=HOPFION_SPACING, r_core=HOPFION_R_CORE, color=SPIN_FIELD_COLOR,
                         spin_len=HOPFION_SPIN_LEN, camera_dir=None):
    """A flat grid in the world XY plane, built from
    `hopfion_skyrmion_direction` and centered on its core at `origin`. The grid
    extends further along +LOCAL_X (`right_n` steps) than along -LOCAL_X
    (`left_n` steps); see the note on hopfion geometry above. No grid lines are
    drawn, since the spins are dense enough. Returns `(arrows, core,
    edge_point)`: a dict of arrows keyed by `(i, j)`, the core arrow, and a
    point on the hinge line used by the later rotations."""
    xs = [i * spacing for i in range(-left_n, right_n + 1)]
    ys = [j * spacing for j in range(-y_n, y_n + 1)]

    def to_world(lx, ly):
        return origin + lx * LOCAL_X + ly * LOCAL_Y

    arrows = {}
    core = None
    for i, lx in enumerate(xs):
        for j, ly in enumerate(ys):
            pos = to_world(lx, ly)
            direction = hopfion_skyrmion_direction((lx, ly), r_core=r_core)
            if lx == 0.0 and ly == 0.0:
                core = spin_arrow(direction=direction, color=SPIN_HERO_COLOR, length=spin_len, start=pos,
                                   camera_dir=camera_dir)
                set_z_index_by_depth(core, point=pos)
                continue
            a = spin_arrow(direction=direction, color=color, length=spin_len, start=pos, camera_dir=camera_dir,
                           outline=True)
            set_z_index_by_depth(a, point=pos)
            arrows[(i, j)] = a
    edge_point = to_world(xs[-1], 0.0)
    return arrows, core, edge_point


def hinge_rotate_anims(mobjects, axis_point, angle, run_time, axis_dir=LOCAL_Y):
    """Animate each of `mobjects` (spin arrows) rotating by `angle` from its
    current pose about the world line through `axis_point` along `axis_dir`.
    Position and direction rotate together, as the whole plane and the field
    on it rotate as one rigid body."""
    anims = []
    for m in mobjects:
        start0 = m.get_start()
        direction0 = m.get_end() - start0
        length = np.linalg.norm(direction0)
        direction0 = direction0 / length
        rel0 = start0 - axis_point

        def updater(mob, alpha, rel0=rel0, direction0=direction0, length=length):
            a = alpha * angle
            new_start = axis_point + rotate_vector(rel0, a, axis_dir)
            new_direction = rotate_vector(direction0, a, axis_dir)
            mob.put_start_and_end_on(new_start, new_start + length * new_direction)
            set_z_index_by_depth(mob, new_start)

        anims.append(UpdateFromAlphaFunc(m, updater, run_time=run_time))
    return anims


def hinge_rotate_lattice_anims(mobjects, axis_point, angle, run_time, axis_dir=LOCAL_Y):
    """Like `hinge_rotate_anims`, but rotate only each mobject's position
    about `axis_point` and `axis_dir`; its direction (the spin) is left as it
    was. This bends the flat skyrmion plane without rotating its spins."""
    anims = []
    for m in mobjects:
        start0 = m.get_start()
        direction0 = m.get_end() - start0
        length = np.linalg.norm(direction0)
        direction0 = direction0 / length
        rel0 = start0 - axis_point

        def updater(mob, alpha, rel0=rel0, direction0=direction0, length=length):
            new_start = axis_point + rotate_vector(rel0, alpha * angle, axis_dir)
            mob.put_start_and_end_on(new_start, new_start + length * direction0)
            set_z_index_by_depth(mob, new_start)

        anims.append(UpdateFromAlphaFunc(m, updater, run_time=run_time))
    return anims


def translate_anims(mobjects, shift, run_time):
    """Animate each of `mobjects` sliding by `shift`. Directions are
    unchanged. Used to recenter the plane on its hinge point before the fan
    sweep: the hinge is far from the core, and the fan would otherwise run off
    the side of the frame."""
    anims = []
    for m in mobjects:
        start0 = m.get_start()
        end0 = m.get_end()

        def updater(mob, alpha, start0=start0, end0=end0):
            new_start = start0 + alpha * shift
            new_end = end0 + alpha * shift
            mob.put_start_and_end_on(new_start, new_end)
            set_z_index_by_depth(mob, new_start)

        anims.append(UpdateFromAlphaFunc(m, updater, run_time=run_time))
    return anims


def hinge_rotated_copy(arrows, core, angle, axis_point, camera_dir, axis_dir=LOCAL_Y,
                        color=SPIN_FIELD_COLOR, core_color=SPIN_HERO_COLOR):
    """A new, independent set of arrows, sharing no mobjects with `arrows` and
    `core`, at the pose obtained by hinge-rotating them by `angle` about
    `axis_point` and `axis_dir`. It leaves a permanent copy of the rotating
    plane behind at each stop, without interfering with the rotating plane's
    own animation. With `angle` = 0 it makes an exact stationary clone."""
    def rotated(start, direction):
        rel = start - axis_point
        return axis_point + rotate_vector(rel, angle, axis_dir), rotate_vector(direction, angle, axis_dir)

    new_arrows = {}
    for key, a in arrows.items():
        start = a.get_start()
        direction = a.get_end() - start
        length = np.linalg.norm(direction)
        direction = direction / length
        new_start, new_direction = rotated(start, direction)
        na = spin_arrow(direction=new_direction, color=color, length=length, start=new_start,
                         camera_dir=camera_dir, outline=True)
        set_z_index_by_depth(na, new_start)
        new_arrows[key] = na

    new_core = None
    if core is not None:
        start = core.get_start()
        direction = core.get_end() - start
        length = np.linalg.norm(direction)
        direction = direction / length
        new_start, new_direction = rotated(start, direction)
        new_core = spin_arrow(direction=new_direction, color=core_color, length=length, start=new_start,
                               camera_dir=camera_dir)
        set_z_index_by_depth(new_core, new_start)
    return new_arrows, new_core


def depth_sorted_curve(point_fn, t_range, n_segments, color, stroke_width, opacity=1.0,
                        phi=CAMERA_PHI, theta=CAMERA_THETA):
    """A VGroup of `n_segments` short ParametricFunction pieces tracing
    `point_fn` over `t_range`, each depth-sorted at its midpoint for the camera
    (`phi`, `theta`). A single ParametricFunction has one z_index for its whole
    length, which is wrong for a curve that passes both nearer and farther
    than other mobjects, as every loop in this scene does. Many short pieces,
    each with its own z_index, approximate the correct depth ordering."""
    t0, t1 = t_range
    edges = np.linspace(t0, t1, n_segments + 1)
    segments = VGroup()
    for i in range(n_segments):
        a, b = edges[i], edges[i + 1]
        seg = ParametricFunction(point_fn, t_range=[a, b, (b - a) / 12], color=color)
        seg.set_stroke(width=stroke_width, opacity=opacity)
        set_z_index_by_depth(seg, point_fn((a + b) / 2), phi=phi, theta=theta)
        segments.add(seg)
    return segments


def create_curve_group(segments, run_time):
    """Draw the segments of a `depth_sorted_curve` as one continuous sweep,
    like the trail of a single moving point. A Succession is used, in which
    each segment starts after the previous one finishes."""
    n = len(segments)
    per_segment = run_time / n
    return Succession(*[Create(seg, run_time=per_segment) for seg in segments])


def smoothstep_inverse(y, iters=50):
    """Inverse of `smoothstep` on [0, 1], by bisection. Gives the radius (as a
    fraction of `r_core`) at which a skyrmion's polar angle is a given value,
    by inverting theta = pi * smoothstep(r / r_core)."""
    y = float(np.clip(y, 0.0, 1.0))
    lo, hi = 0.0, 1.0
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if smoothstep(mid) < y:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def hopfion_locus_point_fn(target, hinge_point, r_core=HOPFION_R_CORE):
    """Return `point(phi)`, the world position, at hinge angle `phi`, of the
    point where the hopfion's spin direction equals `target`. The locus of
    these points over a full turn of `phi` is a closed loop.

    At hinge angle `phi` the spin at template point (lx, ly) is
    `rotate_vector(hopfion_skyrmion_direction(lx, ly), phi, OUT)`, because
    the first (lattice-only) hinge step does not touch the spins. To find the
    point whose spin is `target`, invert that rotation:
    S = rotate_vector(target, -phi, OUT). A rotation about OUT does not change
    the OUT component, so the polar angle of S, and hence its radius
    r = r_core * smoothstep_inverse(theta / pi), is the same for every `phi`;
    only the azimuth of S changes, as atan2(target_y, target_x) - phi.

    The world position of that template point then follows the two hinge
    rotations the lattice goes through, both about `hinge_point`: the fixed
    bend of 90 degrees about LOCAL_X, then the sweep by `phi` about OUT.

    The core's offset from the hinge point is always
    -HOPFION_RIGHT_N * HOPFION_SPACING * LOCAL_X (see `build_hopfion_plane`).
    It is used directly instead of an origin argument, so the result stays
    correct after the plane is translated to recenter the hinge point."""
    target = np.array(target, dtype=float)
    target = target / np.linalg.norm(target)
    theta = np.arccos(np.clip(target[2], -1.0, 1.0))
    r = r_core * smoothstep_inverse(theta / np.pi)
    base_chi = np.arctan2(target[1], target[0])
    flat_origin_rel = -(HOPFION_RIGHT_N * HOPFION_SPACING) * LOCAL_X

    def point(phi):
        chi = base_chi - phi
        local = r * np.cos(chi) * LOCAL_X + r * np.sin(chi) * LOCAL_Y
        rel0 = flat_origin_rel + local
        rel1 = rotate_vector(rel0, np.pi / 2, LOCAL_X)
        rel2 = rotate_vector(rel1, phi, OUT)
        return hinge_point + rel2

    return point


HOPFION_BIG_SPIN_LEN = 0.45  # about twice the ordinary arrow length; used for the highlight arrows
                              # that mark where a loop crosses a page
HOPFION_MARKER_WIDTH_SCALE = 2.2  # extra shaft/head width (see SpinArrow's width_scale), so a
                                    # highlight arrow looks bold and not just long
HOPFION_MARKER_Z_BUMP = 0.1  # added to a highlight arrow's z_index: it sits at the same position
                              # as an ordinary arrow, so their depths tie, and this makes the
                              # highlight draw in front


def create_locus_with_crossings(target, hinge_point, color, run_time=2.4, n_segments=64, stroke_width=6):
    """Draw the loop of points whose spin direction is `target` (see
    `hopfion_locus_point_fn`) as one continuous sweep. A large highlighted
    spin, in `color` and pointing along `target`, pops in at each of the four
    page angles (phi = 0, pi/2, pi, 3*pi/2, where the fan's copies sit) just as
    the sweep reaches it. `n_segments` must be a multiple of 4 so that these
    angles fall on segment boundaries.

    Returns `(anim, segments, markers)`: the animation, the loop's segments
    (see `depth_sorted_curve`) and a VGroup of the highlight arrows."""
    point_fn = hopfion_locus_point_fn(target, hinge_point)
    segments = depth_sorted_curve(point_fn, (0, TAU), n_segments, color, stroke_width, opacity=0.9)
    per_segment = run_time / n_segments
    page_indices = {round(i * n_segments / 4) % n_segments for i in range(4)}
    markers = VGroup()

    def marker_anim(phi):
        pos = point_fn(phi)
        arrow = spin_arrow(direction=target, color=color, length=HOPFION_BIG_SPIN_LEN, start=pos,
                            width_scale=HOPFION_MARKER_WIDTH_SCALE)
        set_z_index_by_depth(arrow, pos)
        arrow.set_z_index(arrow.z_index + HOPFION_MARKER_Z_BUMP)
        markers.add(arrow)
        return grow_spin(arrow, run_time=0.5)

    edges = np.linspace(0, TAU, n_segments + 1)
    items = []
    if 0 in page_indices:
        items.append(marker_anim(0.0))
    for i, seg in enumerate(segments):
        items.append(Create(seg, run_time=per_segment))
        if (i + 1) in page_indices:
            items.append(marker_anim(edges[i + 1]))
    return Succession(*items), segments, markers


class HopfionScene(CaptionMixin, ThreeDScene):
    """Hopfions: building one from a skyrmion, then showing that the loops of
    fixed spin direction are linked."""

    def construct(self):
        self.current_caption = None
        self.set_camera_orientation(phi=HOPFION_PHI_ESTABLISH, theta=HOPFION_THETA)

        # -------------------------------------------------------------
        # Opening title card.
        # -------------------------------------------------------------
        play_section_title(self, "3D Defects", "Hopfions")

        # -------------------------------------------------------------
        # "Start with a skyrmion." A skyrmion texture (see
        # `hopfion_skyrmion_direction`), built asymmetrically (see the note on
        # hopfion geometry above). From this camera it looks like an
        # ordinary flat grid, as for the skyrmion in defects_2d.py.
        # -------------------------------------------------------------
        plane_arrows, plane_core, hinge_point = build_hopfion_plane(HOPFION_ORIGIN)
        by_distance = sorted(
            plane_arrows.values(), key=lambda a: np.linalg.norm(a.get_start() - HOPFION_ORIGIN)
        )
        self.play(
            LaggedStart(*[grow_spin(a) for a in by_distance], lag_ratio=0.01, run_time=3.0),
            grow_spin(plane_core, run_time=1.0),
            *self.caption_anims("Start with a skyrmion..."),
        )
        self.wait(1.0)

        # -------------------------------------------------------------
        # "oriented like this..." Rotate the lattice alone by 90 degrees about
        # LOCAL_X (`hinge_rotate_lattice_anims`). Each arrow's position moves
        # from the "left-right + front-back" plane into the "left-right +
        # up-down" plane, while its direction does not change, so the "down"
        # background is unchanged. The camera does not move.
        # -------------------------------------------------------------
        self.play(
            *hinge_rotate_lattice_anims(
                list(plane_arrows.values()) + [plane_core],
                hinge_point, np.pi / 2, run_time=1.4, axis_dir=LOCAL_X,
            ),
            *self.caption_anims("oriented like this..."),
        )
        self.wait(0.3)

        # Recenter on the hinge. The fan will spread out from `hinge_point` in
        # every direction, and where it is now it would run off the frame. Slide
        # everything rigidly (directions unchanged) to a point 5 spacings above
        # the world origin along the screen's up direction, so that the fan's
        # spin textures clear the caption. Only its uniform "down" edges reach
        # the caption or the top of the frame.
        recenter_target = ORIGIN + 5 * HOPFION_SPACING * HOPFION_SCREEN_UP
        shift = recenter_target - hinge_point
        self.play(*translate_anims(list(plane_arrows.values()) + [plane_core], shift, run_time=0.8))
        hinge_point = hinge_point + shift

        # -------------------------------------------------------------
        # "...and rotate it in a circle like so." The plane, now in the
        # "left-right + up-down" plane, hinges about an "up-down" axis (OUT)
        # through the same `hinge_point`, rotating position and spin together
        # (`hinge_rotate_anims`). A copy of the plane is made on top of the
        # original, and that copy rotates in four quarter-turns, leaving a
        # static copy behind at each 90 degrees. This builds four skyrmion
        # planes fanned around a shared "up-down" spine. The rotating copy
        # (which ends on top of the last static copy) is then removed.
        # -------------------------------------------------------------
        spinner_arrows, spinner_core = hinge_rotated_copy(
            plane_arrows, plane_core, angle=0.0, axis_point=hinge_point, camera_dir=None,
        )
        self.add(*spinner_arrows.values(), spinner_core)

        all_fan_mobjects = VGroup(*plane_arrows.values(), plane_core)
        for step in range(3):
            self.play(
                *hinge_rotate_anims(
                    list(spinner_arrows.values()) + [spinner_core], hinge_point, np.pi / 2, run_time=1.1,
                    axis_dir=OUT,
                ),
                *(self.caption_anims("and rotate it in a circle like so.") if step == 0 else []),
            )
            static_arrows, static_core = hinge_rotated_copy(
                spinner_arrows, spinner_core, angle=0.0, axis_point=hinge_point, camera_dir=None,
            )
            self.add(*static_arrows.values(), static_core)
            all_fan_mobjects.add(*static_arrows.values(), static_core)

        self.remove(*spinner_arrows.values(), spinner_core)
        self.wait(1.5)

        # -------------------------------------------------------------
        # "The resulting spin texture is called a hopfion." Caption only.
        # -------------------------------------------------------------
        self.play(*self.caption_anims("The resulting spin texture is called a hopfion.", italic_words=["hopfion."]))
        self.wait(2.5)

        # -------------------------------------------------------------
        # "The points with a fixed spin (other than down) make a circle." This
        # caption is shown while the first loop (the "up" loop, in yellow) is
        # drawn; "Here are the points with some other spin directions." then
        # covers the other four. The fan stays visible while five loops are
        # drawn, one for each spin direction along an axis except "down" (the
        # uniform background outside r_core, which is not a localized curve).
        # Each loop is exact, from `hopfion_locus_point_fn`.
        # `create_locus_with_crossings` also pops in a highlighted spin, in
        # the loop's color, at each of the four points where the loop crosses
        # a page, as the sweep reaches it.
        # -------------------------------------------------------------
        locus_targets = [
            ("up", OUT, YELLOW),
            ("left", LEFT, SPIN_ANTI_COLOR),
            ("right", RIGHT, SPIN_HERO_COLOR),
            ("front", LOCAL_Y, GREEN),
            ("back", -LOCAL_Y, ORANGE),
        ]
        loci = {}
        for i, (name, direction, color) in enumerate(locus_targets):
            anim, segments, markers = create_locus_with_crossings(direction, hinge_point, color, run_time=1.8)
            if i == 0:
                self.play(
                    anim,
                    *self.caption_anims("The points with a fixed spin (other than down) make a circle."),
                )
                self.wait(1.2)
            elif i == 1:
                self.play(anim, *self.caption_anims("Here are the points with some other spin directions."))
            else:
                self.play(anim)
            loci[name] = VGroup(segments, markers)

        self.wait(0.3)

        # -------------------------------------------------------------
        # The caption fades out as the field spins fade out, leaving the five
        # loops and their markers. A set of reference axes through
        # `hinge_point` fades in with them, to give a fixed spatial anchor once
        # the camera starts moving.
        # -------------------------------------------------------------
        axes_half_len = 3.0
        hopfion_axes = VGroup(*[
            Line(hinge_point - axes_half_len * axis_dir, hinge_point + axes_half_len * axis_dir,
                 color=GUIDE_COLOR, stroke_width=2)
            for axis_dir in (LOCAL_X, LOCAL_Y, OUT)
        ])
        hopfion_axes.set_stroke(opacity=GUIDE_OPACITY)
        hopfion_axes.set_z_index(-50)
        self.dismiss_caption(
            run_time=1.2,
            extra_anims=[FadeOut(all_fan_mobjects, run_time=1.2), FadeIn(hopfion_axes, run_time=1.2)],
        )
        self.wait(0.3)

        # -------------------------------------------------------------
        # "Any two of these loops are linked." The caption appears as the
        # loops fade down to two, and stays up while one loop at a time is
        # swapped out for another, cycling through four different linked pairs
        # to show that this is not just one pair. The camera rotates slowly
        # during this stretch to give depth cues to the swapping loops, and
        # stops before the final reveal.
        # -------------------------------------------------------------
        pair_order = ["up", "left", "right", "front", "back"]
        shown, hold = pair_order[0], pair_order[1]
        self.begin_ambient_camera_rotation(rate=0.15)
        self.play(
            *[FadeOut(loci[name], run_time=0.8) for name in pair_order if name not in (shown, hold)],
            *self.caption_anims("Any two of these loops are linked."),
        )
        self.wait(1.0)
        for next_name in pair_order[2:]:
            self.play(
                FadeOut(loci[hold], run_time=0.6),
                FadeIn(loci[next_name], run_time=0.6),
            )
            hold = next_name
            self.wait(1.0)
        self.stop_ambient_camera_rotation()

        # -------------------------------------------------------------
        # "This linking is what makes the hopfion topological." Every
        # loop hidden since the fade-down to two reappears together.
        # -------------------------------------------------------------
        self.play(
            *[FadeIn(loci[name], run_time=1.0) for name in pair_order if name not in (shown, hold)],
            *self.caption_anims("This linking is what makes the hopfion topological."),
        )
        self.wait(2.0)

        # Fade to black.
        self.play(
            *[FadeOut(loci[name]) for name in pair_order],
            FadeOut(hopfion_axes),
            fade_out_fixed(self.current_caption, run_time=FADE_TIME),
            run_time=FADE_TIME,
        )
        caption_log_end(self)
        self.wait(0.3)
