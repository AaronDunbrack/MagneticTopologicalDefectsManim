"""
2D defects: merons, antimerons, skyrmions and antiskyrmions on a 2D spin
lattice. Two scenes:

TwoDScene (merons)
    In a 2D ferromagnet whose spins prefer to lie in the plane, an isolated
    vortex core has an undefined spin unless nearby spins tilt out of the
    plane. That smooth texture is a meron, classified by its polarity (the
    direction of the core spin) and its vorticity (the winding number of the
    in-plane angle around the core). A meron and an antimeron (opposite
    vorticity) can be smoothly deformed into a uniform texture.

SkyrmionScene (skyrmions)
    A skyrmion wraps the plane once around the sphere of spin directions.
    Includes the sweep-versus-sphere picture of the skyrmion number, the
    contrast with a magnon, antiskyrmions, and the skyrmion/antiskyrmion
    merge.

Render (-ql: quick draft; see README.md for other qualities):
    manim -pql defects_2d.py TwoDScene
    manim -pql defects_2d.py SkyrmionScene
"""

import numpy as np
from manim import *

from style import (
    section_title_card,
    spin_arrow,
    grow_spin,
    fade_in_fixed,
    fade_out_fixed,
    set_spin_direction,
    set_z_index_by_depth,
    camera_view_direction,
    slerp,
    caption,
    caption_log_start,
    caption_log_end,
    SPIN_HERO_COLOR,
    SPIN_FIELD_COLOR,
    SPIN_ANTI_COLOR,
    SPIN_UP,
    SPHERE_COLOR,
    CAMERA_PHI,
    CAMERA_THETA,
    FADE_TIME,
)

# ---------------------------------------------------------------------------
# Lattice / meron geometry
# ---------------------------------------------------------------------------
N_SIDE = 13  # odd -> an exact center lattice point for the meron core
SPACING = 0.35
SPIN_LEN_2D = 0.26
GRID_HALF = (N_SIDE - 1) / 2 * SPACING  # 2.1

R_CORE = 1.5        # radius at which the meron's out-of-plane tilt has fully relaxed
POLARITY = 1.0      # +1: the core points along SPIN_UP
CIRCLE_R = 1.45     # radius of the circle walked around the core to show the vorticity

VORTICITY_MERON = 1
VORTICITY_ANTI = -1

# The "aux" circle is a dashed reference circle on which a clock hand shows
# the winding of the in-plane angle.
AUX_R = 0.9
GAP_AUX = 1.2    # clearance between a grid's edge and the aux circle
GAP_PAIR = 1.5   # clearance between the meron and antimeron grids, edge to edge
AUX_UP_GAP = 0.4  # clearance between the pair's top edge and the aux circle above it

PROBE_ARROW_LEN = 0.5
AUX_HAND_LEN = AUX_R  # the clock hand reaches the aux circle's edge

GUIDE_COLOR = SPHERE_COLOR
GUIDE_OPACITY = 0.35
CIRCLE_OPACITY = 0.6
ORANGE = "#f08c00"

# The meron/antimeron merge uses a larger, denser lattice than the single
# figures above. Its size, separation and density match the
# skyrmion/antiskyrmion merge (SKY_MERGE_R_CORE, SKY_BIG_N, ... below).
MERGE_R_CORE = 1.8
BIG_N = 25
BIG_SPACING = 0.34
PAIR_SEP = 4.3     # meron/antimeron core separation in the merge lattice
STRIP_WIDTH = 1.4  # half-width of the strip of spins joining the two cores (see the merge)
# Far from the pair, the in-plane angle is windowed to exactly 0, so the
# lattice boundary is a constant direction and the merge happens entirely
# inside the lattice. The angle is untouched within MERGE_FAR_IN of the
# segment joining the cores and exactly 0 beyond MERGE_FAR_OUT. MERGE_FAR_OUT
# must be less than the distance from that segment to the nearest lattice
# edge (about 2.56 here).
MERGE_FAR_IN = 1.4
MERGE_FAR_OUT = 2.4


# The lattice's own in-plane axes: plain world X and Y, wherever the grid's
# origin is placed (see SCREEN_RIGHT / SCREEN_UP below).
LOCAL_X = np.array([1.0, 0.0, 0.0])
LOCAL_Y = np.array([0.0, 1.0, 0.0])

# ---------------------------------------------------------------------------
# Skyrmion geometry (SkyrmionScene)
# ---------------------------------------------------------------------------
SKY_N_SIDE = 19
SKY_SPACING = 0.3
SKY_SPIN_LEN = 0.22
SKY_GRID_HALF = (SKY_N_SIDE - 1) / 2 * SKY_SPACING

# Radius at which the polar angle theta reaches pi (the background direction)
# for a single skyrmion/antiskyrmion/magnon grid. It is close to SKY_GRID_HALF
# so that almost every spin in the grid is part of the texture.
SKY_R_CORE = 2.5
SKY_MERON_R = SKY_R_CORE / 2  # radius at which theta = pi/2: the purely in-plane circle
SKY_HELICITY = 0.0         # Neel-type: the in-plane component is radial
SKY_VORTICITY = 1

# A magnon here has the same out-of-plane profile as the skyrmion but no
# winding of the in-plane angle. If its in-plane angle were constant, every
# spin would lie in one plane and the sweep-versus-sphere curve would
# degenerate to a line. MAGNON_Y_TILT adds a small smooth angle that is an
# odd function of y, which bows the two halves of the curve apart without
# adding any winding around the core.
MAGNON_Y_TILT = np.pi / 4
MAGNON_Y_SCALE = SKY_R_CORE / 3

SKY_SPHERE_RADIUS = 1.2
SKY_DISK_OPACITY = 0.4  # opacity of the flat disk standing in for the sphere (see target_sphere_disk)
SPHERE_GAP = 0.5
SKY_SIDE_GAP = 1.0     # clearance between a grid's edge and its neighbor (sphere or other grid)
SKY_WRAP_SAFE_Y = -2.25  # lowest on-screen y that a wrapping spin may reach (clear of the caption)

# The skyrmion/antiskyrmion merge uses its own larger, denser lattice and a
# smaller core radius than a single skyrmion grid (SKY_R_CORE would make the
# two cores overlap at this separation).
SKY_MERGE_R_CORE = 1.8
SKY_BIG_N = 25
SKY_BIG_SPACING = 0.34
SKY_PAIR_SEP = 4.3       # skyrmion/antiskyrmion core separation in the merge lattice
SKY_STRIP_WIDTH = 1.4    # half-width of the strip of spins joining the two cores
# Size of the triangle cut off the front corner of each merge lattice (see
# front_corner_exclude_fn).
MERGE_CORNER_CUT = 2.2
SKY_MERGE_LABEL_UP_GAP = 3.0  # height of the core labels above the cores, clear of the lattice


def smoothstep(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3 - 2 * t)


def _camera_right_up(phi=CAMERA_PHI, theta=CAMERA_THETA):
    """Unit vectors, in world coordinates, along the screen's rightward and
    upward directions for the fixed camera. A displacement along the
    lattice's own X axis looks diagonal through the tilted camera, so these
    are used to place whole figures so that they line up horizontally or
    vertically on screen. Each figure's internal geometry still uses
    LOCAL_X / LOCAL_Y."""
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


SCREEN_RIGHT, SCREEN_UP = _camera_right_up()

# A square grid's on-screen extent along SCREEN_RIGHT (or SCREEN_UP) is not
# its half-width: for this camera, SCREEN_RIGHT lies almost along the grid's
# diagonal, so a corner sticks out about sqrt(2) times further than an edge
# midpoint. These factors convert a grid's half-width into its on-screen
# half-extent in each direction, and the layout distances below are built
# from them. The grids look wide and short on screen, so there is much more
# room vertically than horizontally.
RIGHT_FACTOR = abs(SCREEN_RIGHT[0]) + abs(SCREEN_RIGHT[1])
UP_FACTOR = abs(SCREEN_UP[0]) + abs(SCREEN_UP[1])

SKY_EFFECTIVE_GRID_HALF_UP = SKY_GRID_HALF * UP_FACTOR
SKY_EFFECTIVE_GRID_HALF_PAIR = SKY_GRID_HALF * RIGHT_FACTOR

# Distance from the shared center to either slot of a symmetric side-by-side
# pair of skyrmion grids. (Also used for the sphere layout below.)
SKY_PAIR_HALF_DIST = SKY_EFFECTIVE_GRID_HALF_PAIR + SKY_SIDE_GAP / 2

EFFECTIVE_GRID_HALF = GRID_HALF * RIGHT_FACTOR
EFFECTIVE_GRID_HALF_UP = GRID_HALF * UP_FACTOR

DIST_MERON_AUX = EFFECTIVE_GRID_HALF + AUX_R + GAP_AUX  # meron to aux circle, while there is only one meron
DIST_MERON_ANTI = 2 * EFFECTIVE_GRID_HALF + GAP_PAIR    # meron to antimeron, center to center
DIST_PAIR_AUX_UP = EFFECTIVE_GRID_HALF_UP + AUX_R + AUX_UP_GAP  # height of the aux circle above the pair


def field_direction(local_pos, cores, polarity=POLARITY, tilt_frac=1.0, r_core=R_CORE,
                     theta_max=np.pi / 2, helicity=0.0):
    """Spin direction at the 2D point `local_pos` (in the grid's own
    coordinates) for a texture built from vortex `cores`, a list of
    ((cx, cy), vorticity) pairs.

    In-plane angle: the sum over cores of vorticity times the azimuthal angle
    about that core, plus a constant `helicity`. Summing phases is how
    vortices combine, so as a core and an anti-core approach each other their
    angles cancel and the field becomes uniform.

    Polar angle theta: set by the distance to the nearest core. It rises
    smoothly from 0 at the core (direction `polarity`) to `theta_max` at
    `r_core` and beyond. theta_max = pi/2 (the default) gives a meron, whose
    spins end up purely in-plane; theta_max = pi gives a skyrmion, whose
    spins end up antiparallel to the core.

    `tilt_frac` blends from the full profile (1) to a flat field at
    `theta_max` (0), which removes the out-of-plane tilt."""
    x, y = local_pos[0], local_pos[1]
    chi = helicity
    min_r = None
    for (cx, cy), w in cores:
        dx, dy = x - cx, y - cy
        r = np.hypot(dx, dy)
        chi += w * np.arctan2(dy, dx)
        min_r = r if min_r is None else min(min_r, r)
    theta_full = theta_max * smoothstep(min_r / r_core)
    theta = tilt_frac * theta_full + (1 - tilt_frac) * theta_max
    return np.array([
        np.sin(theta) * np.cos(chi),
        np.sin(theta) * np.sin(chi),
        polarity * np.cos(theta),
    ])


def skyrmion_direction(local_pos, core=(0.0, 0.0), vorticity=SKY_VORTICITY,
                        helicity=SKY_HELICITY, r_core=SKY_R_CORE):
    """A single-core `field_direction` with theta_max = pi: theta runs from 0
    at the core to pi (the background direction) at `r_core`. Unlike a meron,
    which reaches only the equator, this covers the whole sphere of directions
    once, which is why a skyrmion has an integer topological charge and a
    meron a half-integer one. `helicity` rotates the in-plane angle away from
    radial by a fixed offset; the default 0 gives the radial (Neel) profile
    used for the meron."""
    return field_direction(
        local_pos, cores=[(core, vorticity)], polarity=1.0, tilt_frac=1.0,
        r_core=r_core, theta_max=np.pi, helicity=helicity,
    )


def move_arrows_anims(arrows, key_to_target_fn, fade_to=None, **kwargs):
    """One UpdateFromAlphaFunc per (key, arrow) pair in the dict `arrows`,
    translating each arrow rigidly (direction and length unchanged) so that
    its midpoint ends at `key_to_target_fn(key)`. If `fade_to` is given, each
    arrow's opacity is also interpolated from its current value to `fade_to`
    during the same animation (a separate opacity animation on the same
    mobject would conflict with this one)."""
    anims = []
    for key, a in arrows.items():
        start0, end0 = a.get_start(), a.get_end()
        direction = end0 - start0
        length = np.linalg.norm(direction)
        direction = direction / length
        target_center = np.array(key_to_target_fn(key), dtype=float)
        start1 = target_center - (length / 2) * direction
        end1 = target_center + (length / 2) * direction
        start_opacity = a.get_stroke_opacity() if fade_to is not None else None

        def updater(m, alpha, s0=start0, e0=end0, s1=start1, e1=end1, o0=start_opacity):
            m.put_start_and_end_on(s0 + alpha * (s1 - s0), e0 + alpha * (e1 - e0))
            if o0 is not None:
                m.set_opacity(o0 + alpha * (fade_to - o0))

        anims.append(UpdateFromAlphaFunc(a, updater, **kwargs))
    return anims


def _rotation_to_face(direction, from_axis=OUT):
    """(angle, axis) that rotates `from_axis` onto unit vector `direction`."""
    direction = direction / np.linalg.norm(direction)
    axis = np.cross(from_axis, direction)
    axis_norm = np.linalg.norm(axis)
    if axis_norm < 1e-8:
        return 0.0, UP
    return np.arccos(np.clip(np.dot(from_axis, direction), -1.0, 1.0)), axis / axis_norm


def target_sphere_disk(radius, center, phi=CAMERA_PHI, theta=CAMERA_THETA):
    """A flat, camera-facing disk that stands in for `style.target_sphere`.

    Manim's Cairo renderer draws 3D surfaces such as `Sphere` in a separate
    pass from ordinary mobjects and ignores z_index between the two, so
    spin arrows could never be drawn correctly behind a real sphere. A flat
    circle is an ordinary mobject and sorts by z_index like the arrows do.
    Since the camera is fixed, a disk facing it looks like a sphere. A
    directional sheen makes it look lit."""
    disk = Circle(radius=radius, color=SPHERE_COLOR, fill_opacity=SKY_DISK_OPACITY)
    disk.set_stroke(width=0)
    disk.set_sheen(0.6, direction=UL)
    angle, axis = _rotation_to_face(camera_view_direction(phi, theta))
    if angle != 0.0:
        disk.rotate(angle, axis=axis, about_point=ORIGIN)
    disk.move_to(np.array(center, dtype=float))
    return disk


def disk_surface_point(direction, sphere_center, radius, phi=CAMERA_PHI, theta=CAMERA_THETA):
    """Where a point in unit `direction` from a sphere's center lands on the
    flat disk of `target_sphere_disk`. This is an orthographic projection:
    only the component of `direction` perpendicular to the camera axis is
    kept, scaled by `radius`. A point facing the camera lands at the disk's
    center, and one on the visual equator lands on its rim. (A true
    sphere-surface point would sit off the disk everywhere but the equator.)
    Use it for curves meant to look drawn on the disk."""
    direction = np.asarray(direction, dtype=float)
    direction = direction / np.linalg.norm(direction)
    cam_dir = camera_view_direction(phi, theta)
    perp = direction - np.dot(direction, cam_dir) * cam_dir
    return sphere_center + radius * perp


def sphere_wrap_point(start_pos, sphere_center, target_direction, radius, alpha):
    """A point moving from `start_pos` to the point at distance `radius` from
    `sphere_center` in direction `target_direction`, as `alpha` goes from 0
    to 1. Its direction from the sphere's center is slerped along a great
    circle, while its distance from the center eases from the starting
    distance to `radius`. This makes the plane look as if it wraps onto (or
    unwraps off) the sphere, rather than flying in a straight line."""
    r0_vec = start_pos - sphere_center
    r0 = np.linalg.norm(r0_vec)
    dir0 = r0_vec / r0
    dir_alpha = slerp(dir0, target_direction, alpha)
    r_alpha = (1 - alpha) * r0 + alpha * radius
    return sphere_center + dir_alpha * r_alpha


SKY_WRAP_OCCLUDE_MARGIN = 1.1  # test front/back only within this multiple of the radius, on screen, from the sphere's center


def _occlusion_facing(rel, cam_dir):
    """(facing, perp_dist) for a point at `rel`, relative to the sphere's
    center. `facing` is the dot product of the point's outward direction with
    the camera direction: positive on the near side of the sphere, negative on
    the far side. `perp_dist` is the point's distance from the camera axis
    through the sphere's center, which is its on-screen distance from the
    sphere's center and so decides whether it can overlap the sphere at all."""
    r = np.linalg.norm(rel)
    depth = np.dot(rel, cam_dir)
    perp_dist = np.linalg.norm(rel - depth * cam_dir)
    return np.dot(rel / r, cam_dir), perp_dist


def sphere_occlusion_opacity(base_rel, tip_rel, radius, phi=CAMERA_PHI, theta=CAMERA_THETA):
    """Opacity in [0, 1] for a short arrow from `base_rel` to `tip_rel` (both
    relative to the sphere's center), based on how much of it is hidden
    behind the sphere. Each endpoint is tested separately; if the arrow
    straddles the visibility boundary, the opacity is the fraction of it on
    the near side. (Manim cannot clip part of a mobject, so a partly hidden
    arrow is faded as a whole.) Arrows whose both endpoints are far from the
    sphere's silhouette on screen are left fully visible."""
    cam_dir = camera_view_direction(phi, theta)
    facing_base, perp_base = _occlusion_facing(base_rel, cam_dir)
    facing_tip, perp_tip = _occlusion_facing(tip_rel, cam_dir)
    if perp_base > radius * SKY_WRAP_OCCLUDE_MARGIN and perp_tip > radius * SKY_WRAP_OCCLUDE_MARGIN:
        return 1.0
    vis_base = facing_base >= 0
    vis_tip = facing_tip >= 0
    if vis_base and vis_tip:
        return 1.0
    if not vis_base and not vis_tip:
        return 0.0
    # The arrow straddles the visibility boundary: `t_star` is where, going
    # linearly from base (t=0) to tip (t=1), `facing` crosses zero. The
    # visible fraction is t_star if the base is the visible end, else 1 - t_star.
    t_star = facing_base / (facing_base - facing_tip)
    return t_star if vis_base else 1.0 - t_star


def wrap_anims(arrows, sphere_center, radius, **kwargs):
    """One UpdateFromAlphaFunc per arrow in `arrows` (dict or list), moving
    each arrow's midpoint along the `sphere_wrap_point` path from its lattice
    position to the sphere's surface, in the direction the arrow already
    points. Arrow directions never change. Each lattice spin, read as a point
    on the sphere of spin directions, covers the whole sphere as the lattice
    covers the plane."""
    values = arrows.values() if isinstance(arrows, dict) else arrows
    anims = []
    for a in values:
        start0, end0 = a.get_start(), a.get_end()
        direction = end0 - start0
        length = np.linalg.norm(direction)
        direction = direction / length
        mid0 = (start0 + end0) / 2

        def updater(m, alpha, mid0=mid0, direction=direction, length=length):
            mid = sphere_wrap_point(mid0, sphere_center, direction, radius, alpha)
            m.put_start_and_end_on(mid - (length / 2) * direction, mid + (length / 2) * direction)

        anims.append(UpdateFromAlphaFunc(a, updater, **kwargs))
    return anims


def unwrap_anims(arrows, sphere_center, key_to_target_fn, **kwargs):
    """The reverse of `wrap_anims`: moves each arrow's midpoint from the
    sphere's surface back to the flat position `key_to_target_fn(key)`."""
    anims = []
    for key, a in arrows.items():
        start0, end0 = a.get_start(), a.get_end()
        direction = end0 - start0
        length = np.linalg.norm(direction)
        direction = direction / length
        mid0 = (start0 + end0) / 2
        target_mid = np.array(key_to_target_fn(key), dtype=float)
        target_vec = target_mid - sphere_center
        target_radius = np.linalg.norm(target_vec)
        target_direction = target_vec / target_radius

        def updater(m, alpha, mid0=mid0, direction=direction, length=length,
                    target_direction=target_direction, target_radius=target_radius):
            mid = sphere_wrap_point(mid0, sphere_center, target_direction, target_radius, alpha)
            m.put_start_and_end_on(mid - (length / 2) * direction, mid + (length / 2) * direction)

        anims.append(UpdateFromAlphaFunc(a, updater, **kwargs))
    return anims


def sample_wrap_min_lift(scene, arrows, sphere_center, radius, safe_y, n_samples=101):
    """For `n_samples` evenly spaced values of alpha in [0, 1], compute the
    upward screen shift needed so that every arrow of `wrap_anims` stays at or
    above `safe_y` on screen (projected through the scene's camera). Returns
    `(alphas, required)`. `fit_smooth_lift` fits a smooth curve to this."""
    values = list(arrows.values())
    infos = []
    for a in values:
        start0, end0 = a.get_start(), a.get_end()
        direction = end0 - start0
        direction = direction / np.linalg.norm(direction)
        mid0 = (start0 + end0) / 2
        infos.append((mid0, direction))

    alphas = np.linspace(0.0, 1.0, n_samples)
    required = np.empty(n_samples)
    for i, alpha in enumerate(alphas):
        raw = np.array([
            sphere_wrap_point(mid0, sphere_center, direction, radius, alpha)
            for mid0, direction in infos
        ])
        proj = scene.renderer.camera.project_points(raw)
        required[i] = max(0.0, safe_y - proj[:, 1].min())
    return alphas, required


def fit_smooth_lift(alphas, required, margin_frac=0.15):
    """Fit one smooth lift curve f(alpha) with f(0) = 0 that stays at or above
    `required` everywhere, and return it as a function `lift(alpha)`.
    Evaluating it at `1 - alpha` gives the time-reversed curve for the unwrap,
    so that the wrap ends and the unwrap begins at the same lift.

    The curve is a quarter sine that rises to the (padded) peak requirement
    and then holds. A sine has its steepest slope at alpha = 0, so the sphere
    starts moving as soon as the spins do; it reaches zero slope at the peak,
    which joins smoothly into the hold. The required lift is padded by the
    factor `1 + margin_frac`, which leaves it at 0 wherever no lift is needed.
    A final maximum against the padded requirement guarantees the curve never
    dips below it."""
    padded = required * (1.0 + margin_frac)
    peak_idx = int(np.argmax(padded))
    rise_end = alphas[peak_idx]
    peak_height = padded[peak_idx]
    if rise_end > 0:
        sine = peak_height * np.sin(np.pi / 2 * np.minimum(alphas / rise_end, 1.0))
    else:
        sine = np.full_like(padded, peak_height)
    envelope = np.maximum(sine, padded)
    envelope = np.maximum(envelope, 0.0)
    envelope = np.maximum.accumulate(envelope)

    def lift(alpha):
        return float(np.interp(alpha, alphas, envelope))

    return lift


def wrap_smooth_anim(arrows, sphere, sphere_center, radius, lift_fn, run_time):
    """One UpdateFromAlphaFunc that wraps `arrows` (a dict) onto the sphere
    along the `sphere_wrap_point` path, while lifting the arrows and the
    `sphere` together along SCREEN_UP by `lift_fn(alpha)`. Each frame it also
    recomputes every arrow's z_index from its current depth (the arrows move
    in depth relative to the sphere) and sets its opacity with
    `sphere_occlusion_opacity`, so arrows behind the sphere are hidden."""
    values = list(arrows.values())
    infos = []
    for a in values:
        start0, end0 = a.get_start(), a.get_end()
        direction = end0 - start0
        length = np.linalg.norm(direction)
        direction = direction / length
        mid0 = (start0 + end0) / 2
        infos.append((a, mid0, direction, length))
    cam_dir = camera_view_direction(CAMERA_PHI, CAMERA_THETA)

    def group_updater(mob, alpha):
        shift = lift_fn(alpha) * SCREEN_UP
        for a, mid0, direction, length in infos:
            raw = sphere_wrap_point(mid0, sphere_center, direction, radius, alpha)
            half = (length / 2) * direction
            a.set_opacity(sphere_occlusion_opacity(raw - half - sphere_center, raw + half - sphere_center, radius))
            mid = raw + shift
            a.set_z_index(float(np.dot(mid, cam_dir)))
            a.put_start_and_end_on(mid - half, mid + half)
        sphere.move_to(sphere_center + shift)

    return UpdateFromAlphaFunc(VGroup(*values, sphere), group_updater, run_time=run_time)


def unwrap_smooth_anim(arrows, sphere, sphere_center, radius, key_to_target_fn, lift_fn, run_time):
    """The reverse of `wrap_smooth_anim`: it unwraps the arrows to the flat
    positions `key_to_target_fn(key)` while the lift follows
    `lift_fn(1 - alpha)`, the time-reversal of the wrap's lift. `radius` is
    the sphere's radius."""
    start_lift = lift_fn(1.0) * SCREEN_UP  # the arrows start lifted; remove it to get their unlifted positions
    infos = []
    for key, a in arrows.items():
        start0, end0 = a.get_start(), a.get_end()
        direction = end0 - start0
        length = np.linalg.norm(direction)
        direction = direction / length
        mid0 = (start0 + end0) / 2 - start_lift
        target_mid = np.array(key_to_target_fn(key), dtype=float)
        target_vec = target_mid - sphere_center
        target_radius = np.linalg.norm(target_vec)
        target_direction = target_vec / target_radius
        infos.append((a, mid0, direction, length, target_direction, target_radius))
    cam_dir = camera_view_direction(CAMERA_PHI, CAMERA_THETA)

    def group_updater(mob, alpha):
        shift = lift_fn(1 - alpha) * SCREEN_UP
        for a, mid0, direction, length, target_direction, target_radius in infos:
            raw = sphere_wrap_point(mid0, sphere_center, target_direction, target_radius, alpha)
            half = (length / 2) * direction
            a.set_opacity(sphere_occlusion_opacity(raw - half - sphere_center, raw + half - sphere_center, radius))
            mid = raw + shift
            a.set_z_index(float(np.dot(mid, cam_dir)))
            a.put_start_and_end_on(mid - half, mid + half)
        sphere.move_to(sphere_center + shift)

    return UpdateFromAlphaFunc(VGroup(*[info[0] for info in infos], sphere), group_updater, run_time=run_time)


SWEEP_MARGIN = 1.15       # the sweep starts and ends this multiple of the grid's half-width from the center
SWEEP_SAMPLE_FRAC = 0.85  # the sampled spins span this fraction of the grid's half-height
SWEEP_PROBE_LEN = 0.35
SWEEP_N_SAMPLES = 5
SWEEP_COLORS = color_gradient([TEAL, ORANGE, "#e64980"], SWEEP_N_SAMPLES)
SWEEP_CURVE_SAMPLES = 48  # points used to draw the continuous curve on the sphere


def run_sweep_demo(scene, grid_origin, direction_fn, sphere_center, sphere_radius,
                    intro_anims=(), outro_anims=(), run_time=6.0, grid_half=SKY_GRID_HALF,
                    outro_dismisses_caption=False):
    """Show how the spins along a scanning line map onto the sphere of
    directions (the picture behind the skyrmion number).

    A vertical orange line, with a few colored sample spins along it, grows in
    on the lattice at `grid_origin`. On the sphere at `sphere_center`, an
    orange curve traces the direction of every spin along the line, and a few
    colored vectors mark where the sampled spins sit on it. The line then
    sweeps across the lattice, dragging the curve over the sphere. Everything
    it creates is removed before it returns.

    `intro_anims` are played together with the initial grow-in (for example a
    caption), and `outro_anims` together with the final fade-out.

    Pass `outro_dismisses_caption=True` if `outro_anims` fades out the scene's
    current caption. The final `play` may last longer than that fade, so the
    caption's end is then logged for the subtitle file as FADE_TIME after the
    `play` starts, rather than when it finishes."""
    sample_ys = np.linspace(-grid_half * SWEEP_SAMPLE_FRAC, grid_half * SWEEP_SAMPLE_FRAC, SWEEP_N_SAMPLES)
    x_start = -grid_half * SWEEP_MARGIN
    x_end = grid_half * SWEEP_MARGIN

    def line_at(x_local):
        return Line(
            grid_origin + x_local * LOCAL_X - grid_half * LOCAL_Y,
            grid_origin + x_local * LOCAL_X + grid_half * LOCAL_Y,
            color=ORANGE, stroke_width=4,
        )

    def curve_at(x_local):
        ys = np.linspace(-grid_half, grid_half, SWEEP_CURVE_SAMPLES)
        pts = [disk_surface_point(direction_fn((x_local, y)), sphere_center, sphere_radius) for y in ys]
        curve = VMobject(color=ORANGE, stroke_width=3)
        curve.set_points_smoothly(pts)
        curve.set_stroke(opacity=0.85)
        curve.set_z_index(110)
        return curve

    scan_line = line_at(x_start)
    scan_line.set_z_index(80)
    sphere_curve = curve_at(x_start)

    probes, vectors = [], []
    for y_local, col in zip(sample_ys, SWEEP_COLORS):
        d0 = direction_fn((x_start, y_local))
        pos0 = grid_origin + x_start * LOCAL_X + y_local * LOCAL_Y
        probe = spin_arrow(direction=d0, color=col, length=SWEEP_PROBE_LEN, start=pos0)
        probe.set_z_index(85)
        vec = spin_arrow(direction=d0, color=col, length=sphere_radius, start=sphere_center)
        vec.set_z_index(115)
        probes.append((probe, y_local))
        vectors.append((vec, y_local))

    scene.play(
        Create(scan_line, run_time=0.8),
        Create(sphere_curve, run_time=0.8),
        *[grow_spin(p, run_time=0.6) for p, _ in probes],
        *[grow_spin(v, run_time=0.6) for v, _ in vectors],
        *intro_anims,
    )
    scene.wait(0.3)

    def line_updater(m, alpha):
        m.become(line_at(x_start + alpha * (x_end - x_start)))

    def curve_updater(m, alpha):
        m.become(curve_at(x_start + alpha * (x_end - x_start)))

    anims = [
        UpdateFromAlphaFunc(scan_line, line_updater, run_time=run_time, rate_func=linear),
        UpdateFromAlphaFunc(sphere_curve, curve_updater, run_time=run_time, rate_func=linear),
    ]
    for probe, y_local in probes:
        def probe_updater(m, alpha, y_local=y_local):
            x = x_start + alpha * (x_end - x_start)
            pos = grid_origin + x * LOCAL_X + y_local * LOCAL_Y
            direction = direction_fn((x, y_local))
            m.put_start_and_end_on(pos, pos + SWEEP_PROBE_LEN * direction)
        anims.append(UpdateFromAlphaFunc(probe, probe_updater, run_time=run_time, rate_func=linear))
    for vec, y_local in vectors:
        def vec_updater(m, alpha, y_local=y_local):
            x = x_start + alpha * (x_end - x_start)
            direction = direction_fn((x, y_local))
            m.put_start_and_end_on(sphere_center, sphere_center + sphere_radius * direction)
        anims.append(UpdateFromAlphaFunc(vec, vec_updater, run_time=run_time, rate_func=linear))

    scene.play(*anims)
    scene.wait(0.8)

    outro_play_start = scene.time
    scene.play(
        FadeOut(scan_line, run_time=FADE_TIME), FadeOut(sphere_curve, run_time=FADE_TIME),
        *[FadeOut(p, run_time=FADE_TIME) for p, _ in probes],
        *[FadeOut(v, run_time=FADE_TIME) for v, _ in vectors],
        *outro_anims,
    )
    if outro_dismisses_caption:
        caption_log_end(scene, end_time=outro_play_start + FADE_TIME)
        scene.current_caption = None
    scene.remove(scan_line, sphere_curve, *[p for p, _ in probes], *[v for v, _ in vectors])


def circle_point(origin, radius, phi):
    """A point at angle `phi` on the circle of radius `radius` centered at
    `origin`, in the lattice plane (LOCAL_X, LOCAL_Y)."""
    return origin + radius * np.cos(phi) * LOCAL_X + radius * np.sin(phi) * LOCAL_Y


LABEL_UP_GAP = 1.1        # height of a core's label above the core, along SCREEN_UP
LABEL_ARROW_BUFF = 0.12   # gap between a callout arrow and its label and core


def defect_label_callout(core_point, text, font_size=28, up_gap=LABEL_UP_GAP):
    """An orange label with a pointer arrow, calling out the defect core at
    world position `core_point`. The label sits `up_gap` above the core along
    SCREEN_UP, and the arrow points down to the core. The caller must register
    the label with `scene.add_fixed_orientation_mobjects` so that it is drawn
    upright rather than tilted with the lattice. Returns `(label, arrow)`."""
    core_point = np.array(core_point, dtype=float)
    label = Text(text, font_size=font_size, color=ORANGE)
    label.move_to(core_point + up_gap * SCREEN_UP)
    arrow_start = label.get_center() - (label.height / 2 + LABEL_ARROW_BUFF) * SCREEN_UP
    arrow = Arrow(
        start=arrow_start, end=core_point, color=ORANGE, buff=LABEL_ARROW_BUFF,
        stroke_width=3, max_tip_length_to_length_ratio=0.35,
    )
    return label, arrow


def build_grid(origin, n_side, spacing, direction_fn, color=SPIN_FIELD_COLOR,
                spin_len=SPIN_LEN_2D, exclude_center=False, exclude_fn=None):
    """An `n_side` x `n_side` lattice of spin arrows in the plane through
    `origin`, each pointing along `direction_fn(local_xy)`. `direction_fn`
    receives coordinates relative to the grid's own center, so the same
    function works wherever the grid is placed.

    Returns `(arrows, grid_lines)`: the arrows in a dict keyed by grid index
    `(i, j)`, and a faint backdrop of grid lines. Arrows never change
    position, so each one's z_index is computed once here from its depth.
    `exclude_fn(lx, ly)`, if given, omits the arrow wherever it returns True
    (the grid lines are unaffected)."""
    half = (n_side - 1) / 2
    local_xs = [(i - half) * spacing for i in range(n_side)]
    local_ys = [(j - half) * spacing for j in range(n_side)]

    def to_world(lx, ly):
        return origin + lx * LOCAL_X + ly * LOCAL_Y

    grid_lines = VGroup()
    for lx in local_xs:
        line = Line(to_world(lx, local_ys[0]), to_world(lx, local_ys[-1]), color=GUIDE_COLOR, stroke_width=2)
        line.set_stroke(opacity=GUIDE_OPACITY)
        grid_lines.add(line)
    for ly in local_ys:
        line = Line(to_world(local_xs[0], ly), to_world(local_xs[-1], ly), color=GUIDE_COLOR, stroke_width=2)
        line.set_stroke(opacity=GUIDE_OPACITY)
        grid_lines.add(line)
    grid_lines.set_z_index(-100)  # always behind the arrows

    arrows = {}
    center_i, center_j = n_side // 2, n_side // 2
    for i, lx in enumerate(local_xs):
        for j, ly in enumerate(local_ys):
            if exclude_center and i == center_i and j == center_j:
                continue
            if exclude_fn is not None and exclude_fn(lx, ly):
                continue
            pos = to_world(lx, ly)
            direction = direction_fn((lx, ly))
            a = spin_arrow(direction=direction, color=color, length=spin_len, start=pos, outline=True)
            set_z_index_by_depth(a, point=pos)
            arrows[(i, j)] = a
    return arrows, grid_lines


def front_corner_exclude_fn(half_extent, cut_size, phi=CAMERA_PHI, theta=CAMERA_THETA):
    """An `exclude_fn(lx, ly)` for `build_grid` that cuts a small right
    triangle of arrows off the corner of a square lattice (centered, with
    local half-extent `half_extent`) that is nearest the camera. That corner
    is drawn last, so on a lattice large enough to reach the caption it would
    be drawn over the caption text. `cut_size` is the length of each leg of
    the triangle, in local units."""
    cam = camera_view_direction(phi, theta)
    corner_x = half_extent if cam[0] >= 0 else -half_extent
    corner_y = half_extent if cam[1] >= 0 else -half_extent

    def exclude_fn(lx, ly):
        dist_x = (corner_x - lx) if corner_x > 0 else (lx - corner_x)
        dist_y = (corner_y - ly) if corner_y > 0 else (ly - corner_y)
        return dist_x + dist_y <= cut_size

    return exclude_fn


def rotate_grid_anims(arrows, target_fn, origin=np.zeros(3), **kwargs):
    """One UpdateFromAlphaFunc per arrow in `arrows` (dict or list), each
    slerping the arrow from its current direction to `target_fn(local_xy)`.
    `target_fn` receives coordinates relative to `origin`, the center of the
    grid. Each arrow is the direct target of its own animation."""
    values = arrows.values() if isinstance(arrows, dict) else arrows
    anims = []
    for a in values:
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
                **kwargs,
            )
        )
    return anims


def wobble_direction(alpha, cone_angle=22 * DEGREES, cycles=2.5):
    """A direction that precesses around SPIN_UP inside a cone whose angle
    rises and falls as sin(pi * alpha). It starts and ends exactly at SPIN_UP,
    so the spin wobbles indecisively and then settles back to "up"."""
    cone = cone_angle * np.sin(np.pi * alpha)
    az = 2 * np.pi * cycles * alpha
    return np.array([np.sin(cone) * np.cos(az), np.sin(cone) * np.sin(az), np.cos(cone)])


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
    """Caption helpers shared by the scenes in this file."""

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


class TwoDScene(CaptionMixin, ThreeDScene):
    def construct(self):
        self.current_caption = None
        self.set_camera_orientation(phi=CAMERA_PHI, theta=CAMERA_THETA)

        # -------------------------------------------------------------
        # Opening title card.
        # -------------------------------------------------------------
        play_section_title(self, "2D Defects", "Merons")

        # -------------------------------------------------------------
        # "Now let's consider 2d ferromagnets." A lattice of up-spins on a
        # grid of thin gray lines, growing outward from the center.
        # -------------------------------------------------------------
        meron_origin = np.zeros(3)
        field_arrows, grid_lines = build_grid(
            meron_origin, N_SIDE, SPACING, lambda pos: SPIN_UP, exclude_center=True,
        )
        center_spin = spin_arrow(
            direction=SPIN_UP, color=SPIN_FIELD_COLOR, length=SPIN_LEN_2D, start=meron_origin.copy(),
            outline=True,
        )
        set_z_index_by_depth(center_spin, point=center_spin.get_start())

        by_distance = sorted(
            list(field_arrows.values()) + [center_spin],
            key=lambda a: np.linalg.norm(a.get_start()[:2]),
        )
        self.play(
            FadeIn(grid_lines, run_time=2.2),
            LaggedStart(*[grow_spin(a) for a in by_distance], lag_ratio=0.02, run_time=2.2),
            *self.caption_anims("Now let's consider 2d ferromagnets."),
        )
        self.wait(0.8)

        # -------------------------------------------------------------
        # "In some materials, the spins prefer to be horizontal."
        # -------------------------------------------------------------
        HORIZONTAL_DIR = np.array(LEFT, dtype=float)
        self.play(
            *rotate_grid_anims(field_arrows, lambda pos: HORIZONTAL_DIR, run_time=1.5),
            UpdateFromAlphaFunc(
                center_spin,
                lambda m, alpha, p0=SPIN_UP: set_spin_direction(m, slerp(p0, HORIZONTAL_DIR, alpha)),
                run_time=1.5,
            ),
            *self.caption_anims("In some materials, the spins prefer to be horizontal."),
        )
        self.wait(1.0)
        self.dismiss_caption()  # no caption during the reorientation below

        # -------------------------------------------------------------
        # "In a configuration like this, the middle spin doesn't know
        # which direction to point..." The center spin turns red and rotates
        # back to "up" (it cannot stay in the plane and still be well
        # defined), and every other spin rotates to point radially outward
        # from the center: an in-plane vortex of vorticity +1.
        # -------------------------------------------------------------
        self.play(
            center_spin.animate.set_color(SPIN_HERO_COLOR),
            UpdateFromAlphaFunc(
                center_spin,
                lambda m, alpha, p0=HORIZONTAL_DIR: set_spin_direction(m, slerp(p0, SPIN_UP, alpha)),
                run_time=1.2,
            ),
            *rotate_grid_anims(
                field_arrows,
                lambda pos: field_direction(pos, cores=[((0.0, 0.0), VORTICITY_MERON)], tilt_frac=0.0),
                run_time=1.2,
            ),
        )
        self.play(*self.caption_anims(
            "In a configuration like this, the middle spin doesn't know which direction to point..."
        ))
        self.wait(0.3)

        # A question mark grows in above the core, and the red spin wiggles
        # indecisively, precessing in a small cone around "up".
        question = Text("?", font_size=48, color=SPIN_HERO_COLOR)
        question.move_to(meron_origin + np.array([0.0, 0.9, 0.0]))
        self.add_fixed_orientation_mobjects(question)
        self.play(GrowFromCenter(question), run_time=0.5)
        self.play(
            UpdateFromAlphaFunc(center_spin, lambda m, alpha: set_spin_direction(m, wobble_direction(alpha))),
            run_time=1.8, rate_func=linear,
        )
        self.wait(0.2)

        # -------------------------------------------------------------
        # "so the other spins around it also point out of plane a bit."
        # The field settles into the full meron profile: near the core, spins
        # tilt out of the plane toward the core's direction; far from it,
        # they stay in the plane and point radially.
        # -------------------------------------------------------------
        self.play(
            FadeOut(question),
            *rotate_grid_anims(
                field_arrows,
                lambda pos: field_direction(pos, cores=[((0.0, 0.0), VORTICITY_MERON)], tilt_frac=1.0),
                run_time=1.8,
            ),
            *self.caption_anims("so the other spins around it also point out of plane a bit."),
        )
        self.remove(question)
        self.wait(1.0)

        # -------------------------------------------------------------
        # "This configuration is called a meron." Caption only.
        # -------------------------------------------------------------
        self.play(*self.caption_anims("This configuration is called a meron.", italic_words=["meron"]))
        self.wait(1.5)

        # -------------------------------------------------------------
        # "A meron is classified both by its polarity, which is this
        # central up or down spin..." An orange arrow points at the core.
        # -------------------------------------------------------------
        # The arrow's direction is built from SCREEN_RIGHT and SCREEN_UP so
        # that it is 30 degrees above horizontal on screen. It points at the
        # midpoint of the red spin.
        polarity_tail_dir = np.cos(30 * DEGREES) * SCREEN_RIGHT + np.sin(30 * DEGREES) * SCREEN_UP
        polarity_head = (center_spin.get_start() + center_spin.get_end()) / 2
        polarity_arrow = Arrow(
            start=polarity_head + (4.0 * 2 / 3) * polarity_tail_dir,  # clear of the grid
            end=polarity_head,
            color=ORANGE, stroke_width=4, buff=0.35,  # stops short of the core
            max_tip_length_to_length_ratio=0.25,
        )
        self.play(
            GrowArrow(polarity_arrow),
            *self.caption_anims(
                "A meron is classified both by its polarity, which is this central up or down spin...",
                italic_words=["polarity"],
            ),
        )
        self.wait(2.0)

        # -------------------------------------------------------------
        # "...and the vorticity, which is the winding number as you go
        # around the meron." The polarity arrow and caption fade out, the
        # core fades back to white, and two circles appear: one around the
        # meron, and a dashed reference ("aux") circle beside it. Each has a
        # point (orange) and a tracking arrow (red), both starting aligned.
        # The aux circle is placed along SCREEN_RIGHT so that it is level
        # with the meron on screen.
        # -------------------------------------------------------------
        meron_circle = Circle(radius=CIRCLE_R, color=GUIDE_COLOR, stroke_width=3)
        meron_circle.set_stroke(opacity=CIRCLE_OPACITY)
        meron_circle.move_to(meron_origin)
        meron_circle.set_z_index(-50)

        aux_origin = meron_origin + SCREEN_RIGHT * DIST_MERON_AUX
        aux_circle = DashedVMobject(Circle(radius=AUX_R, color=GUIDE_COLOR, stroke_width=3), num_dashes=24)
        aux_circle.set_stroke(opacity=CIRCLE_OPACITY)
        aux_circle.move_to(aux_origin)
        aux_circle.set_z_index(-50)

        meron_dot = Dot(point=circle_point(meron_origin, CIRCLE_R, 0.0), color=ORANGE, radius=0.07)
        meron_dot.set_z_index(100)
        meron_probe = spin_arrow(
            direction=(1.0, 0.0, 0.0), color=SPIN_HERO_COLOR, length=PROBE_ARROW_LEN,
            start=circle_point(meron_origin, CIRCLE_R, 0.0),
        )
        meron_probe.set_z_index(90)
        aux_hand = spin_arrow(
            direction=(1.0, 0.0, 0.0), color=SPIN_HERO_COLOR, length=AUX_HAND_LEN, start=aux_origin,
        )
        aux_hand.set_z_index(90)

        # The polarity arrow disappears together with the polarity caption.
        self.dismiss_caption(extra_anims=[FadeOut(polarity_arrow)])

        self.play(
            center_spin.animate.set_color(SPIN_FIELD_COLOR),
            Create(meron_circle, run_time=1.2),
            Create(aux_circle, run_time=1.2),
            GrowFromCenter(meron_dot, run_time=0.6),
            grow_spin(meron_probe, run_time=0.6),
            grow_spin(aux_hand, run_time=0.6),
            *self.caption_anims(
                "...and the vorticity, which is the winding number as you go around the meron.",
                italic_words=["vorticity"],
            ),
        )
        self.remove(polarity_arrow)
        self.wait(0.4)

        # Walk the point once around the meron circle at constant angular
        # velocity. The red probe arrow follows the in-plane spin direction at
        # the point, and the clock hand on the aux circle shows the same angle.
        # With vorticity +1, the hand makes exactly one full turn.
        def meron_direction(phi):
            chi = VORTICITY_MERON * phi
            return np.cos(chi) * LOCAL_X + np.sin(chi) * LOCAL_Y

        self.play(
            UpdateFromAlphaFunc(
                meron_dot, lambda m, a, o=meron_origin: m.move_to(circle_point(o, CIRCLE_R, 2 * np.pi * a))
            ),
            UpdateFromAlphaFunc(
                meron_probe,
                lambda m, a, o=meron_origin: m.put_start_and_end_on(
                    circle_point(o, CIRCLE_R, 2 * np.pi * a),
                    circle_point(o, CIRCLE_R, 2 * np.pi * a) + PROBE_ARROW_LEN * meron_direction(2 * np.pi * a),
                ),
            ),
            UpdateFromAlphaFunc(
                aux_hand,
                lambda m, a, o=aux_origin: m.put_start_and_end_on(
                    o, o + AUX_HAND_LEN * meron_direction(2 * np.pi * a)
                ),
            ),
            run_time=3.0, rate_func=linear,
        )
        self.wait(0.6)

        # -------------------------------------------------------------
        # "A negative vorticity makes what is called an antimeron..." The
        # meron (grid, core, circle, dot and probe) slides left and an
        # antimeron grows in on the right, the pair centered about the
        # origin. The aux circle moves up to sit above the pair's midpoint,
        # where there is more room than beside the two grids. The two
        # textures start far enough apart to read as separate defects.
        # -------------------------------------------------------------
        meron_group = VGroup(
            grid_lines, *field_arrows.values(), center_spin, meron_circle, meron_dot, meron_probe,
        )
        aux_group = VGroup(aux_circle, aux_hand)

        anti_origin = SCREEN_RIGHT * (DIST_MERON_ANTI / 2)
        anti_field_arrows, anti_grid_lines = build_grid(
            anti_origin, N_SIDE, SPACING,
            lambda pos: field_direction(pos, cores=[((0.0, 0.0), VORTICITY_ANTI)], tilt_frac=1.0),
        )
        by_distance_anti = sorted(
            anti_field_arrows.values(), key=lambda a: np.linalg.norm(a.get_start()[:2] - anti_origin[:2]),
        )

        meron_target = -SCREEN_RIGHT * (DIST_MERON_ANTI / 2)
        aux_target = SCREEN_UP * DIST_PAIR_AUX_UP
        meron_shift = meron_target - meron_origin
        aux_shift = aux_target - aux_origin
        self.play(
            meron_group.animate.shift(meron_shift),
            aux_group.animate.shift(aux_shift),
            FadeIn(anti_grid_lines, run_time=1.8),
            LaggedStart(*[grow_spin(a) for a in by_distance_anti], lag_ratio=0.02, run_time=1.8),
            *self.caption_anims(
                "A negative vorticity makes what is called an antimeron...",
                italic_words=["antimeron"],
            ),
        )
        meron_origin = meron_origin + meron_shift
        aux_origin = aux_origin + aux_shift
        self.wait(1.2)

        # -------------------------------------------------------------
        # With the caption held, draw the antimeron's circle, orange point and
        # blue tracking arrow, plus a second, blue clock hand on the aux
        # circle. Both hands start aligned.
        # -------------------------------------------------------------
        anti_circle = Circle(radius=CIRCLE_R, color=GUIDE_COLOR, stroke_width=3)
        anti_circle.set_stroke(opacity=CIRCLE_OPACITY)
        anti_circle.move_to(anti_origin)
        anti_circle.set_z_index(-50)

        anti_dot = Dot(point=circle_point(anti_origin, CIRCLE_R, 0.0), color=ORANGE, radius=0.07)
        anti_dot.set_z_index(100)
        anti_probe = spin_arrow(
            direction=(1.0, 0.0, 0.0), color=SPIN_ANTI_COLOR, length=PROBE_ARROW_LEN,
            start=circle_point(anti_origin, CIRCLE_R, 0.0),
        )
        anti_probe.set_z_index(90)
        aux_hand_blue = spin_arrow(
            direction=(1.0, 0.0, 0.0), color=SPIN_ANTI_COLOR, length=AUX_HAND_LEN, start=aux_origin,
        )
        aux_hand_blue.set_z_index(90)

        self.play(
            Create(anti_circle, run_time=1.0),
            GrowFromCenter(anti_dot, run_time=0.6),
            grow_spin(anti_probe, run_time=0.6),
            grow_spin(aux_hand_blue, run_time=0.6),
        )
        self.wait(0.4)

        # Move the points around their circles together. The two clock hands
        # (red for the meron, blue for the antimeron) turn in opposite
        # directions from the same starting alignment.
        def anti_direction(phi):
            chi = VORTICITY_ANTI * phi
            return np.cos(chi) * LOCAL_X + np.sin(chi) * LOCAL_Y

        self.play(
            UpdateFromAlphaFunc(
                meron_dot, lambda m, a, o=meron_origin: m.move_to(circle_point(o, CIRCLE_R, 2 * np.pi * a))
            ),
            UpdateFromAlphaFunc(
                meron_probe,
                lambda m, a, o=meron_origin: m.put_start_and_end_on(
                    circle_point(o, CIRCLE_R, 2 * np.pi * a),
                    circle_point(o, CIRCLE_R, 2 * np.pi * a) + PROBE_ARROW_LEN * meron_direction(2 * np.pi * a),
                ),
            ),
            UpdateFromAlphaFunc(
                anti_dot, lambda m, a, o=anti_origin: m.move_to(circle_point(o, CIRCLE_R, 2 * np.pi * a))
            ),
            UpdateFromAlphaFunc(
                anti_probe,
                lambda m, a, o=anti_origin: m.put_start_and_end_on(
                    circle_point(o, CIRCLE_R, 2 * np.pi * a),
                    circle_point(o, CIRCLE_R, 2 * np.pi * a) + PROBE_ARROW_LEN * anti_direction(2 * np.pi * a),
                ),
            ),
            UpdateFromAlphaFunc(
                aux_hand,
                lambda m, a, o=aux_origin: m.put_start_and_end_on(
                    o, o + AUX_HAND_LEN * meron_direction(2 * np.pi * a)
                ),
            ),
            UpdateFromAlphaFunc(
                aux_hand_blue,
                lambda m, a, o=aux_origin: m.put_start_and_end_on(
                    o, o + AUX_HAND_LEN * anti_direction(2 * np.pi * a)
                ),
            ),
            run_time=4.0, rate_func=linear,
        )
        self.wait(0.8)

        # -------------------------------------------------------------
        # Remove the circles, points and arrows, and the caption.
        # -------------------------------------------------------------
        old_caption = self.current_caption
        self.current_caption = None
        self.play(
            FadeOut(meron_circle), FadeOut(anti_circle), FadeOut(aux_circle),
            FadeOut(meron_dot), FadeOut(meron_probe),
            FadeOut(anti_dot), FadeOut(anti_probe),
            FadeOut(aux_hand), FadeOut(aux_hand_blue),
            fade_out_fixed(old_caption, run_time=FADE_TIME),
            run_time=FADE_TIME,
        )
        caption_log_end(self)
        self.remove(
            meron_circle, anti_circle, aux_circle, meron_dot, meron_probe,
            anti_dot, anti_probe, aux_hand, aux_hand_blue, old_caption,
        )

        # -------------------------------------------------------------
        # "...because it can cancel out with a meron of the same polarity."
        # The two small grids fade out and one larger lattice grows in that
        # contains both cores, placed along a diagonal. The in-plane angle is
        # windowed to a constant direction around the whole boundary (see
        # `dipole_chi` below), so the merge happens inside the lattice and no
        # winding escapes through an edge.
        # -------------------------------------------------------------
        DIAG_2D = np.array([1.0, 1.0]) / np.sqrt(2)
        MERGE_P1 = tuple(-(PAIR_SEP / 2) * DIAG_2D)  # meron core (fixed during the merge)
        MERGE_P2 = tuple((PAIR_SEP / 2) * DIAG_2D)   # antimeron core (fixed during the merge)

        def dist_to_pair_segment(local_pos):
            """Distance from `local_pos` to the segment [MERGE_P1, MERGE_P2]."""
            p = np.array(local_pos, dtype=float)
            a = np.array(MERGE_P1, dtype=float)
            b = np.array(MERGE_P2, dtype=float)
            ab = b - a
            t = np.clip(np.dot(p - a, ab) / np.dot(ab, ab), 0.0, 1.0)
            return np.linalg.norm(p - (a + t * ab))

        def dipole_theta(local_pos):
            x, y = local_pos
            r1 = np.hypot(x - MERGE_P1[0], y - MERGE_P1[1])
            r2 = np.hypot(x - MERGE_P2[0], y - MERGE_P2[1])
            return (np.pi / 2) * smoothstep(min(r1, r2) / MERGE_R_CORE)

        def dipole_chi(local_pos):
            """The in-plane angle of the meron/antimeron pair, windowed so that
            it is exactly 0 (spins along LOCAL_X, with theta already pi/2)
            beyond MERGE_FAR_OUT of the segment joining the cores, and equal
            to the bare angle of the pair within MERGE_FAR_IN of it. The bare
            angle is arg((z - p1) / (z - p2)), whose branch cut lies on that
            segment."""
            x, y = local_pos
            z = complex(x, y)
            w = (z - complex(*MERGE_P1)) / (z - complex(*MERGE_P2))
            window = 1.0 - smoothstep(
                (dist_to_pair_segment(local_pos) - MERGE_FAR_IN) / (MERGE_FAR_OUT - MERGE_FAR_IN)
            )
            return window * np.arctan2(w.imag, w.real)

        def strip_profile(local_pos):
            """1 on the segment [MERGE_P1, MERGE_P2], falling smoothly to 0 at
            STRIP_WIDTH from it: the strip of spins between the two cores."""
            return smoothstep(1.0 - dist_to_pair_segment(local_pos) / STRIP_WIDTH)

        def direction_from(theta, chi):
            return np.array([np.sin(theta) * np.cos(chi), np.sin(theta) * np.sin(chi), np.cos(theta)])

        big_arrows, big_grid_lines = build_grid(
            np.zeros(3), BIG_N, BIG_SPACING,
            lambda pos: direction_from(dipole_theta(pos), dipole_chi(pos)),
            exclude_fn=front_corner_exclude_fn((BIG_N - 1) / 2 * BIG_SPACING, MERGE_CORNER_CUT),
        )
        by_distance_big = sorted(big_arrows.values(), key=lambda a: np.linalg.norm(a.get_start()[:2]))

        self.play(
            FadeOut(meron_group),
            FadeOut(VGroup(anti_grid_lines, *anti_field_arrows.values())),
            FadeIn(big_grid_lines, run_time=1.47),
            LaggedStart(*[grow_spin(a) for a in by_distance_big], lag_ratio=0.01, run_time=1.47),
            *self.caption_anims("...because it can cancel out with a meron of the same polarity."),
        )
        self.remove(meron_group, anti_grid_lines, *anti_field_arrows.values())
        self.wait(0.2)

        # -------------------------------------------------------------
        # Label each core before the merge starts, so it is clear which
        # defect is which. The caption from the lattice's grow-in stays up.
        # -------------------------------------------------------------
        meron_core_point = MERGE_P1[0] * LOCAL_X + MERGE_P1[1] * LOCAL_Y
        anti_core_point = MERGE_P2[0] * LOCAL_X + MERGE_P2[1] * LOCAL_Y
        meron_label, meron_label_arrow = defect_label_callout(meron_core_point, "Meron")
        anti_label, anti_label_arrow = defect_label_callout(anti_core_point, "Antimeron")
        self.add_fixed_orientation_mobjects(meron_label, anti_label)
        self.play(
            GrowArrow(meron_label_arrow), GrowArrow(anti_label_arrow),
            FadeIn(meron_label), FadeIn(anti_label),
            run_time=0.67,
        )
        self.wait(0.5)
        self.play(
            FadeOut(meron_label_arrow), FadeOut(anti_label_arrow),
            FadeOut(meron_label), FadeOut(anti_label),
            run_time=0.67,
        )
        self.remove(meron_label_arrow, anti_label_arrow, meron_label, anti_label)

        # -------------------------------------------------------------
        # The meron-antimeron merge, as a three-stage deformation of the
        # field. The cores never move; only the spins change:
        #
        #   1) Push the strip of spins joining the two cores up to +z, the
        #      cores' polarity. A spin pointing straight up has no defined
        #      in-plane angle (sin(theta) = 0), so the strip no longer
        #      carries any visible winding.
        #   2) Rotate the in-plane angle of every other spin to a common
        #      value. With the strip removed, the plane is simply connected,
        #      so an angle field there can be unwound continuously to a
        #      constant. The unavoidable discontinuity (a vortex and an
        #      antivortex have opposite winding) was moved onto the strip in
        #      stage 1, where it cannot be seen.
        #   3) All in-plane angles now agree, so rotate every spin, strip
        #      included, down into the plane together. The result is a
        #      uniform texture.
        #
        # Stage 2 is smooth only if the strip lies exactly along the segment
        # between the cores. `dipole_chi` ensures this by using
        # arg((z - p1) / (z - p2)): that ratio is a negative real number
        # exactly when z is on the segment between p1 and p2, so the
        # argument's branch cut (where arctan2 jumps by 2*pi) falls on the
        # strip. The angle is then a genuine real-valued function that can be
        # interpolated toward a constant everywhere off the strip.
        # -------------------------------------------------------------
        # Stage 1: theta relaxes to 0 on the strip (weighted by
        # `strip_profile`) while the in-plane angle keeps its dipole value.
        def stage1(local, s):
            f = strip_profile(local)
            theta = dipole_theta(local) * (1 - s * f)
            return direction_from(theta, dipole_chi(local))

        # Stage 2: theta stays at its stage 1 value while the in-plane angle
        # relaxes from the dipole value to 0 (LOCAL_X, the constant boundary
        # direction).
        def stage2(local, s):
            f = strip_profile(local)
            theta_fixed = dipole_theta(local) * (1 - f)
            chi = (1 - s) * dipole_chi(local)
            return direction_from(theta_fixed, chi)

        # Stage 3: the in-plane angle stays at 0 while theta relaxes to pi/2
        # (fully in-plane) everywhere, strip included, giving a uniform field.
        def stage3(local, s):
            f = strip_profile(local)
            theta_start = dipole_theta(local) * (1 - f)
            theta = (1 - s) * theta_start + s * (np.pi / 2)
            return direction_from(theta, 0.0)

        def stage_anims(arrows_dict, stage_fn, run_time):
            anims = []
            for a in arrows_dict.values():
                pos = a.get_start()
                local = (pos[0], pos[1])  # the merge lattice is centered at the world origin
                anims.append(
                    UpdateFromAlphaFunc(
                        a, lambda m, alpha, local=local: set_spin_direction(m, stage_fn(local, alpha)),
                        run_time=run_time,
                    )
                )
            return anims

        self.play(*stage_anims(big_arrows, stage1, run_time=2.67))
        self.play(*stage_anims(big_arrows, stage2, run_time=3.0))
        self.play(*stage_anims(big_arrows, stage3, run_time=2.67))
        self.wait(0.4)

        # Fade to black.
        self.play(
            FadeOut(VGroup(*big_arrows.values())),
            FadeOut(big_grid_lines),
            fade_out_fixed(self.current_caption, run_time=FADE_TIME),
            run_time=FADE_TIME,
        )
        caption_log_end(self)
        self.wait(0.3)


class SkyrmionScene(CaptionMixin, ThreeDScene):
    """Skyrmions: the skyrmion profile, the sweep-versus-sphere picture, the
    contrast with a magnon, antiskyrmions, and the skyrmion/antiskyrmion
    merge."""

    def construct(self):
        self.current_caption = None
        self.set_camera_orientation(phi=CAMERA_PHI, theta=CAMERA_THETA)

        # -------------------------------------------------------------
        # Opening title card.
        # -------------------------------------------------------------
        play_section_title(self, "2D Defects", "Skyrmions")

        # -------------------------------------------------------------
        # "Now let's suppose the spins generally want to point down."
        # A uniform lattice of down-pointing spins, growing outward from the
        # center.
        # -------------------------------------------------------------
        sky_origin = np.zeros(3)
        sky_arrows, sky_grid_lines = build_grid(
            sky_origin, SKY_N_SIDE, SKY_SPACING, lambda pos: -SPIN_UP, spin_len=SKY_SPIN_LEN,
        )
        by_distance_sky = sorted(sky_arrows.values(), key=lambda a: np.linalg.norm(a.get_start()[:2]))

        # Helpers that map a grid index to the arrow's lattice position, for
        # moving arrows back to their lattice sites after they have been
        # moved onto the sphere.
        sky_half_n = (SKY_N_SIDE - 1) / 2

        def sky_key_local(key):
            i, j = key
            return ((i - sky_half_n) * SKY_SPACING, (j - sky_half_n) * SKY_SPACING)

        def sky_key_world(key, origin):
            lx, ly = sky_key_local(key)
            return origin + lx * LOCAL_X + ly * LOCAL_Y
        self.play(
            FadeIn(sky_grid_lines, run_time=2.2),
            LaggedStart(*[grow_spin(a) for a in by_distance_sky], lag_ratio=0.02, run_time=2.2),
            *self.caption_anims("Now let's suppose the spins generally want to point down."),
        )
        self.wait(0.8)
        self.dismiss_caption()  # no caption during the reorientation below

        # -------------------------------------------------------------
        # "A configuration like this is then called a skyrmion." Rotate the
        # lattice into the skyrmion profile (see `skyrmion_direction`).
        # -------------------------------------------------------------
        self.play(
            *rotate_grid_anims(sky_arrows, lambda pos: skyrmion_direction(pos), origin=sky_origin, run_time=2.2),
        )
        self.play(*self.caption_anims("A configuration like this is then called a skyrmion.", italic_words=["skyrmion"]))
        self.wait(1.2)

        # -------------------------------------------------------------
        # "(A meron is sometimes called half of a skyrmion.)" Fade out every
        # spin outside the inner region where theta only reaches pi/2 (purely
        # in-plane), which has the same profile as the meron shown earlier.
        # Hold, then fade them back in.
        # -------------------------------------------------------------
        meron_outside = [
            a for a in sky_arrows.values()
            if np.linalg.norm(a.get_start()[:2] - sky_origin[:2]) > SKY_MERON_R
        ]

        self.play(
            *[a.animate.set_opacity(0.08) for a in meron_outside],
            *self.caption_anims("(A meron is sometimes called half of a skyrmion.)"),
            run_time=1.0,
        )
        self.wait(1.8)
        # The caption disappears as the spins fade back in.
        self.dismiss_caption(
            run_time=1.0, extra_anims=[a.animate.set_opacity(1.0) for a in meron_outside],
        )

        # -------------------------------------------------------------
        # "A skyrmion wraps the plane around the sphere." The lattice shifts
        # up on screen to make room, and a sphere fades in below it. Its
        # position uses the same on-screen footprint factors as the meron
        # layout, so the two never overlap.
        # -------------------------------------------------------------
        sky_group = VGroup(sky_grid_lines, *sky_arrows.values())
        sky_shift_up = SCREEN_UP * 1.4
        new_sky_origin = sky_origin + sky_shift_up
        sphere_center = new_sky_origin - SCREEN_UP * (
            SKY_EFFECTIVE_GRID_HALF_UP + SKY_SPHERE_RADIUS + SPHERE_GAP
        )
        # A flat camera-facing disk stands in for the sphere, so that arrows
        # can be drawn correctly behind it (see `target_sphere_disk`).
        sphere = target_sphere_disk(radius=SKY_SPHERE_RADIUS, center=sphere_center)
        set_z_index_by_depth(sphere, point=sphere_center)

        self.play(
            sky_group.animate.shift(sky_shift_up),
            FadeIn(sphere, run_time=1.5),
            *self.caption_anims("A skyrmion wraps the plane around the sphere."),
        )
        sky_origin = new_sky_origin
        self.wait(0.4)

        # Each lattice spin, read as a point on the sphere of directions,
        # covers the whole sphere exactly once as its home position covers
        # the plane. To show this, every arrow moves from its lattice
        # position to the sphere's surface, along a curved path, keeping its
        # direction. The grid lines simply fade out first.
        self.play(sky_grid_lines.animate(run_time=0.6).set_opacity(0))
        self.remove(sky_grid_lines)

        # The sphere rises to meet the descending spins, keeping every
        # wrapping arrow clear of the caption below. The lift follows one
        # smooth curve fitted to the minimum lift this wrap needs, computed
        # through the real camera projection. The sphere itself may pass
        # behind the caption; only the spins must not.
        wrap_alphas, wrap_required = sample_wrap_min_lift(
            self, sky_arrows, sphere_center, SKY_SPHERE_RADIUS, SKY_WRAP_SAFE_Y,
        )
        wrap_lift = fit_smooth_lift(wrap_alphas, wrap_required)
        self.play(wrap_smooth_anim(sky_arrows, sphere, sphere_center, SKY_SPHERE_RADIUS, wrap_lift, run_time=3.0))
        self.wait(1.5)

        # -------------------------------------------------------------
        # Reverse process, in three beats: (1) the arrows unwrap back to their
        # lattice positions while the sphere settles back down, following
        # the time-reversal of the wrap's lift curve; (2) the grid lines
        # reappear; (3) the lattice and sphere slide sideways into a pair.
        # -------------------------------------------------------------
        self.play(unwrap_smooth_anim(
            sky_arrows, sphere, sphere_center, SKY_SPHERE_RADIUS, lambda key: sky_key_world(key, sky_origin),
            wrap_lift, run_time=3.0,
        ))
        self.wait(0.3)

        self.add(sky_grid_lines)  # still at opacity 0, flat at sky_origin
        self.play(sky_grid_lines.animate(run_time=0.8).set_opacity(GUIDE_OPACITY))
        self.wait(0.3)

        sky_left_origin = -SCREEN_RIGHT * SKY_PAIR_HALF_DIST
        sphere_pair_center = SCREEN_RIGHT * (SKY_SPHERE_RADIUS + SKY_SIDE_GAP / 2)

        # A skyrmion grid placed at its final SKY_PAIR_HALF_DIST position (for
        # the antiskyrmion pair later) would run off the left edge of the frame
        # during the sweep demos. Move it, and the sphere by the same shift,
        # two thirds of the way toward the world origin instead.
        sky_sweep_shift = (2.0 / 3.0) * (np.zeros(3) - sky_left_origin)
        sky_sweep_origin = sky_left_origin + sky_sweep_shift
        sphere_sweep_center = sphere_pair_center + sky_sweep_shift

        self.play(
            *move_arrows_anims(sky_arrows, lambda key: sky_key_world(key, sky_sweep_origin), run_time=3.0),
            sky_grid_lines.animate(run_time=3.0).shift(sky_sweep_origin - sky_origin),
            sphere.animate(run_time=3.0).shift(sphere_sweep_center - sphere_center),
        )
        sky_origin = sky_sweep_origin
        sphere_center = sphere_sweep_center
        self.wait(0.3)

        # The caption appears with the scan line's grow-in, after the parts
        # have finished moving.
        run_sweep_demo(
            self, sky_origin, skyrmion_direction, sphere_center, SKY_SPHERE_RADIUS, run_time=4.0,
            intro_anims=self.caption_anims(
                "The skyrmion number is equal to one because the sphere passes through the loop once.",
                italic_words=["skyrmion number"],
            ),
        )
        self.wait(0.5)

        # -------------------------------------------------------------
        # "For a magnon, the sphere does not pass through the loop."
        # Rather than building a separate magnon figure, morph the same grid
        # in place from the skyrmion to a magnon. The magnon has the same
        # theta(r), and so the same z-component everywhere, but no winding of
        # the in-plane angle (see `magnon_direction`). They are linked by a
        # plain per-arrow slerp. A skyrmion (charge 1) cannot be continuously
        # deformed into a magnon (charge 0), so this slerp cannot be fully
        # smooth: on the circle theta = pi/2 (where sin(theta) = 1, so only the
        # in-plane angle matters), some point must have the two textures
        # pointing in exactly opposite directions, and the slerp is ambiguous
        # there. A red arc marks that location.
        # -------------------------------------------------------------
        def magnon_direction(pos):
            # Same theta(r) as the skyrmion, so the same z-component and mirror
            # symmetry in y, but the in-plane angle is a smooth odd function
            # of y instead of winding around the core (see MAGNON_Y_TILT).
            # The curve in the sweep demo then separates into two arcs, and
            # there is no winding around the core, so no topological charge.
            x, y = pos[0], pos[1]
            r = np.hypot(x, y)
            theta = np.pi * smoothstep(r / SKY_R_CORE)
            chi = MAGNON_Y_TILT * np.tanh(y / MAGNON_Y_SCALE)
            return np.array([np.sin(theta) * np.cos(chi), np.sin(theta) * np.sin(chi), np.cos(theta)])

        # The marker is an arc on the circle r = SKY_R_CORE / 2, centered on the
        # angle `seam_phi` where the skyrmion and magnon in-plane angles
        # differ by pi. Both fields share theta(r), so their endpoints lie on
        # the same latitude circle and differ only in azimuth, by an angle
        # omega. The slerp between them overshoots toward a pole by the factor
        # 1 / cos(omega / 2): spins inside this circle swing up past their
        # starting theta and spins outside swing down. The factor is
        # unbounded as omega approaches pi, which happens only at `seam_phi`,
        # so the dramatic swing is concentrated in an arc around that point,
        # fading with angular distance from it.
        #
        # `seam_phi` is pi plus a small correction from the y-tilt, found by
        # fixed-point iteration.
        seam_r = SKY_R_CORE / 2
        seam_phi = np.pi
        for _ in range(30):
            seam_phi = np.pi + MAGNON_Y_TILT * np.tanh((seam_r * np.sin(seam_phi)) / MAGNON_Y_SCALE)
        SEAM_ARC_HALF_WIDTH = 40 * DEGREES
        seam_line = Arc(
            radius=seam_r, arc_center=sky_origin,
            start_angle=seam_phi - SEAM_ARC_HALF_WIDTH, angle=2 * SEAM_ARC_HALF_WIDTH,
            color=RED, stroke_width=2,
        )
        seam_line.set_stroke(opacity=0)
        seam_line.set_z_index(90)
        self.add(seam_line)

        # The arc fades in quickly, holds, and fades out quickly, over the same
        # run time as the morph it accompanies.
        def seam_envelope(alpha, fade_frac=0.15):
            if alpha < fade_frac:
                return alpha / fade_frac
            if alpha > 1 - fade_frac:
                return (1 - alpha) / fade_frac
            return 1.0

        def seam_fade_anim(run_time, shift=None):
            """Fade `seam_line` in and out following its envelope, optionally
            also shifting it by `shift` over the same animation (when the
            lattice it marks is moving). Both must happen in one
            UpdateFromAlphaFunc: a separate `.animate.shift` in the same
            `play` would overwrite the opacity set here."""
            base_points = seam_line.get_points().copy()
            shift = np.zeros(3) if shift is None else np.asarray(shift, dtype=float)

            def updater(m, a):
                if shift.any():
                    m.set_points(base_points + a * shift)
                m.set_stroke(opacity=seam_envelope(a))

            return UpdateFromAlphaFunc(seam_line, updater, run_time=run_time)

        self.play(
            seam_fade_anim(run_time=2.5),
            *rotate_grid_anims(sky_arrows, magnon_direction, origin=sky_origin, run_time=2.5),
            *self.caption_anims("For a magnon, the sphere does not pass through the loop."),
        )
        self.wait(0.5)

        # At the end of this demo, all of the cleanup happens at once (through
        # `run_sweep_demo`'s `outro_anims`): the scan line and arrows fade out,
        # the sphere fades out, the caption fades out, and the lattice changes
        # from the magnon back to the skyrmion while moving to the left slot
        # of the skyrmion/antiskyrmion pair. The red arc fades in and out
        # again as the field changes.
        def revert_and_move_anims(run_time):
            anims = []
            for key, a in sky_arrows.items():
                start0, end0 = a.get_start(), a.get_end()
                mid0 = (start0 + end0) / 2
                length = np.linalg.norm(end0 - start0)
                dir0 = (end0 - start0) / length
                target_mid = sky_key_world(key, sky_left_origin)
                target_dir = np.array(skyrmion_direction(sky_key_local(key)), dtype=float)
                target_dir = target_dir / np.linalg.norm(target_dir)

                def updater(m, alpha, mid0=mid0, target_mid=target_mid, dir0=dir0,
                            target_dir=target_dir, length=length):
                    mid = mid0 + alpha * (target_mid - mid0)
                    direction = slerp(dir0, target_dir, alpha)
                    m.put_start_and_end_on(mid - (length / 2) * direction, mid + (length / 2) * direction)

                anims.append(UpdateFromAlphaFunc(a, updater, run_time=run_time))
            return anims

        magnon_caption = self.current_caption
        self.current_caption = None
        run_sweep_demo(
            self, sky_origin, magnon_direction, sphere_center, SKY_SPHERE_RADIUS, run_time=4.0,
            outro_anims=[
                fade_out_fixed(magnon_caption, run_time=FADE_TIME),
                FadeOut(sphere, run_time=2.0),
                # The seam arc moves with the lattice.
                seam_fade_anim(run_time=2.0, shift=sky_left_origin - sky_origin),
                sky_grid_lines.animate(run_time=2.0).shift(sky_left_origin - sky_origin),
                *revert_and_move_anims(run_time=2.0),
            ],
            outro_dismisses_caption=True,
        )
        self.remove(seam_line, sphere)
        sky_origin = sky_left_origin
        self.wait(0.3)

        # -------------------------------------------------------------
        # "Like merons, skyrmions have antiskyrmions." Appears after all of the
        # cleanup above has finished.
        # -------------------------------------------------------------
        anti_sky_origin = SCREEN_RIGHT * SKY_PAIR_HALF_DIST

        self.play(*self.caption_anims("Like merons, skyrmions have antiskyrmions.", italic_words=["antiskyrmions"]))
        self.wait(0.3)

        # Make an invisible copy of the skyrmion directly on top of the
        # original, then slide it to the other slot as it becomes visible.
        # This shows that it starts as a copy, which is then mirrored in the
        # next step.
        anti_sky_arrows, anti_sky_grid_lines = build_grid(
            sky_origin, SKY_N_SIDE, SKY_SPACING, skyrmion_direction, spin_len=SKY_SPIN_LEN,
        )
        anti_sky_grid_lines.set_opacity(0)
        for a in anti_sky_arrows.values():
            a.set_opacity(0)
        self.add(anti_sky_grid_lines, *anti_sky_arrows.values())

        self.play(
            *move_arrows_anims(
                anti_sky_arrows, lambda key: sky_key_world(key, anti_sky_origin), fade_to=1.0, run_time=2.0,
            ),
            anti_sky_grid_lines.animate(run_time=2.0).set_opacity(GUIDE_OPACITY).shift(anti_sky_origin - sky_origin),
        )
        self.wait(0.5)

        # -------------------------------------------------------------
        # Then swap each arrow's position with its mirror partner's, without
        # changing any arrow's direction: grid index (i, j) goes to
        # (n_side - 1 - i, j), i.e. local x goes to -x. The arrow showing
        # `skyrmion_direction(x, y)` ends up at (-x, y) still pointing the same
        # way. Mirroring the positions but not the directions reverses the
        # vorticity and leaves the polarity alone, which gives an antiskyrmion.
        # -------------------------------------------------------------
        def mirror_key(key):
            i, j = key
            return (SKY_N_SIDE - 1 - i, j)

        self.play(
            *move_arrows_anims(
                anti_sky_arrows,
                lambda key: sky_key_world(mirror_key(key), anti_sky_origin),
                run_time=2.5,
            ),
        )
        self.wait(1.2)

        # -------------------------------------------------------------
        # With the antiskyrmion drawn, a vector in each figure walks around the
        # circle where that figure is purely in-plane (r = SKY_MERON_R,
        # theta = pi/2), following the local spin direction, as in the meron
        # section. The skyrmion's vector turns once in step with the walking
        # point (vorticity +1), while the antiskyrmion's turns the opposite
        # way (vorticity -1).
        # -------------------------------------------------------------
        def sky_vort_direction(phi):
            return skyrmion_direction((SKY_MERON_R * np.cos(phi), SKY_MERON_R * np.sin(phi)))

        def anti_vort_direction(phi):
            return skyrmion_direction((-SKY_MERON_R * np.cos(phi), SKY_MERON_R * np.sin(phi)))

        sky_vort_circle = Circle(radius=SKY_MERON_R, color=GUIDE_COLOR, stroke_width=2)
        sky_vort_circle.set_stroke(opacity=CIRCLE_OPACITY)
        sky_vort_circle.move_to(sky_origin)
        sky_vort_circle.set_z_index(-50)

        anti_vort_circle = Circle(radius=SKY_MERON_R, color=GUIDE_COLOR, stroke_width=2)
        anti_vort_circle.set_stroke(opacity=CIRCLE_OPACITY)
        anti_vort_circle.move_to(anti_sky_origin)
        anti_vort_circle.set_z_index(-50)

        sky_vort_probe = spin_arrow(
            direction=sky_vort_direction(0.0), color=RED, length=PROBE_ARROW_LEN,
            start=circle_point(sky_origin, SKY_MERON_R, 0.0),
        )
        sky_vort_probe.set_z_index(90)
        anti_vort_probe = spin_arrow(
            direction=anti_vort_direction(0.0), color=SPIN_ANTI_COLOR, length=PROBE_ARROW_LEN,
            start=circle_point(anti_sky_origin, SKY_MERON_R, 0.0),
        )
        anti_vort_probe.set_z_index(90)

        self.play(
            Create(sky_vort_circle, run_time=1.0),
            Create(anti_vort_circle, run_time=1.0),
            grow_spin(sky_vort_probe, run_time=0.6),
            grow_spin(anti_vort_probe, run_time=0.6),
        )
        self.wait(0.3)

        self.play(
            UpdateFromAlphaFunc(
                sky_vort_probe,
                lambda m, a, o=sky_origin: m.put_start_and_end_on(
                    circle_point(o, SKY_MERON_R, 2 * np.pi * a),
                    circle_point(o, SKY_MERON_R, 2 * np.pi * a) + PROBE_ARROW_LEN * sky_vort_direction(2 * np.pi * a),
                ),
            ),
            UpdateFromAlphaFunc(
                anti_vort_probe,
                lambda m, a, o=anti_sky_origin: m.put_start_and_end_on(
                    circle_point(o, SKY_MERON_R, 2 * np.pi * a),
                    circle_point(o, SKY_MERON_R, 2 * np.pi * a) + PROBE_ARROW_LEN * anti_vort_direction(2 * np.pi * a),
                ),
            ),
            run_time=4.0, rate_func=linear,
        )
        self.wait(0.8)

        self.play(
            FadeOut(sky_vort_circle), FadeOut(anti_vort_circle),
            FadeOut(sky_vort_probe), FadeOut(anti_vort_probe),
        )
        self.remove(sky_vort_circle, anti_vort_circle, sky_vort_probe, anti_vort_probe)

        # -------------------------------------------------------------
        # "And skyrmions and antiskyrmions also cancel out." The two small
        # grids fade out and one larger lattice grows in that contains both
        # cores along a diagonal, as for the meron/antimeron merge. The field
        # is built with the same `field_direction`, with theta_max = pi.
        # -------------------------------------------------------------
        sky_diag = np.array([1.0, 1.0]) / np.sqrt(2)
        MERGE_P1_SKY = tuple(-(SKY_PAIR_SEP / 2) * sky_diag)  # skyrmion core (fixed during the merge)
        MERGE_P2_SKY = tuple((SKY_PAIR_SEP / 2) * sky_diag)   # antiskyrmion core (fixed during the merge)
        sky_pair_cores = [(MERGE_P1_SKY, SKY_VORTICITY), (MERGE_P2_SKY, -SKY_VORTICITY)]

        big_sky_arrows, big_sky_grid_lines = build_grid(
            np.zeros(3), SKY_BIG_N, SKY_BIG_SPACING,
            lambda pos: field_direction(pos, cores=sky_pair_cores, r_core=SKY_MERGE_R_CORE,
                                         theta_max=np.pi, helicity=SKY_HELICITY),
            spin_len=SKY_SPIN_LEN,
            exclude_fn=front_corner_exclude_fn((SKY_BIG_N - 1) / 2 * SKY_BIG_SPACING, MERGE_CORNER_CUT),
        )
        by_distance_big_sky = sorted(big_sky_arrows.values(), key=lambda a: np.linalg.norm(a.get_start()[:2]))

        self.play(
            FadeOut(VGroup(sky_grid_lines, *sky_arrows.values())),
            FadeOut(VGroup(anti_sky_grid_lines, *anti_sky_arrows.values())),
            FadeIn(big_sky_grid_lines, run_time=1.47),
            LaggedStart(*[grow_spin(a) for a in by_distance_big_sky], lag_ratio=0.01, run_time=1.47),
            *self.caption_anims("And skyrmions and antiskyrmions also cancel out."),
        )
        self.remove(sky_grid_lines, *sky_arrows.values(), anti_sky_grid_lines, *anti_sky_arrows.values())
        self.wait(0.2)

        # -------------------------------------------------------------
        # Label each core before the merge starts, as in TwoDScene. The labels
        # sit high enough (SKY_MERGE_LABEL_UP_GAP) to clear the merge lattice.
        # -------------------------------------------------------------
        sky_core_point = MERGE_P1_SKY[0] * LOCAL_X + MERGE_P1_SKY[1] * LOCAL_Y
        anti_sky_core_point = MERGE_P2_SKY[0] * LOCAL_X + MERGE_P2_SKY[1] * LOCAL_Y
        sky_label, sky_label_arrow = defect_label_callout(
            sky_core_point, "Skyrmion", up_gap=SKY_MERGE_LABEL_UP_GAP,
        )
        anti_sky_label, anti_sky_label_arrow = defect_label_callout(
            anti_sky_core_point, "Antiskyrmion", up_gap=SKY_MERGE_LABEL_UP_GAP,
        )
        self.add_fixed_orientation_mobjects(sky_label, anti_sky_label)
        self.play(
            GrowArrow(sky_label_arrow), GrowArrow(anti_sky_label_arrow),
            FadeIn(sky_label), FadeIn(anti_sky_label),
            run_time=0.67,
        )
        self.wait(0.5)
        self.play(
            FadeOut(sky_label_arrow), FadeOut(anti_sky_label_arrow),
            FadeOut(sky_label), FadeOut(anti_sky_label),
            run_time=0.67,
        )
        self.remove(sky_label_arrow, anti_sky_label_arrow, sky_label, anti_sky_label)

        # -------------------------------------------------------------
        # The same three-stage deformation as the meron/antimeron merge (see
        # TwoDScene), with theta_max = pi: the strip's winding is removed
        # first, then the in-plane angle is unwound everywhere else, and
        # finally theta relaxes, now to pi (rather than pi/2) in stage 3. It
        # carries over because sin(theta) vanishes both at the cores
        # (theta = 0) and in the far field (theta = pi), so the far field is
        # already a constant direction.
        # -------------------------------------------------------------
        def sky_dipole_theta(local_pos):
            x, y = local_pos
            r1 = np.hypot(x - MERGE_P1_SKY[0], y - MERGE_P1_SKY[1])
            r2 = np.hypot(x - MERGE_P2_SKY[0], y - MERGE_P2_SKY[1])
            return np.pi * smoothstep(min(r1, r2) / SKY_MERGE_R_CORE)

        def sky_dipole_chi(local_pos):
            x, y = local_pos
            z = complex(x, y)
            w = (z - complex(*MERGE_P1_SKY)) / (z - complex(*MERGE_P2_SKY))
            return np.arctan2(w.imag, w.real) + SKY_HELICITY

        def sky_strip_profile(local_pos):
            p = np.array(local_pos, dtype=float)
            a = np.array(MERGE_P1_SKY, dtype=float)
            b = np.array(MERGE_P2_SKY, dtype=float)
            ab = b - a
            t = np.clip(np.dot(p - a, ab) / np.dot(ab, ab), 0.0, 1.0)
            dist = np.linalg.norm(p - (a + t * ab))
            return smoothstep(1.0 - dist / SKY_STRIP_WIDTH)

        def sky_direction_from(theta, chi):
            return np.array([np.sin(theta) * np.cos(chi), np.sin(theta) * np.sin(chi), np.cos(theta)])

        def sky_stage1(local, s):
            f = sky_strip_profile(local)
            theta = sky_dipole_theta(local) * (1 - s * f)
            return sky_direction_from(theta, sky_dipole_chi(local))

        def sky_stage2(local, s):
            f = sky_strip_profile(local)
            theta_fixed = sky_dipole_theta(local) * (1 - f)
            chi = (1 - s) * sky_dipole_chi(local)
            return sky_direction_from(theta_fixed, chi)

        def sky_stage3(local, s):
            f = sky_strip_profile(local)
            theta_start = sky_dipole_theta(local) * (1 - f)
            theta = (1 - s) * theta_start + s * np.pi
            return sky_direction_from(theta, 0.0)

        def sky_stage_anims(arrows_dict, stage_fn, run_time):
            anims = []
            for a in arrows_dict.values():
                pos = a.get_start()
                local = (pos[0], pos[1])
                anims.append(
                    UpdateFromAlphaFunc(
                        a, lambda m, alpha, local=local: set_spin_direction(m, stage_fn(local, alpha)),
                        run_time=run_time,
                    )
                )
            return anims

        self.play(*sky_stage_anims(big_sky_arrows, sky_stage1, run_time=2.67))
        self.play(*sky_stage_anims(big_sky_arrows, sky_stage2, run_time=3.0))
        self.play(*sky_stage_anims(big_sky_arrows, sky_stage3, run_time=2.67))
        self.wait(0.4)

        # Fade to black.
        self.play(
            FadeOut(VGroup(*big_sky_arrows.values())),
            FadeOut(big_sky_grid_lines),
            fade_out_fixed(self.current_caption, run_time=FADE_TIME),
            run_time=FADE_TIME,
        )
        caption_log_end(self)
        self.wait(0.3)
