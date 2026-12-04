"""
1D defects: the winding number of a chain of spins.

A smooth twist along an open chain can be undone only by (a) making two
adjacent spins very different (a discontinuity), or (b) pushing the twist out
through a free end. On a closed ring neither is possible, so the winding
number there is protected.

Render (-ql: quick draft; see README.md for other qualities):
    manim -pql defects_1d.py OneDScene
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
    slerp,
    rotate_vector,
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
# Chain geometry
# ---------------------------------------------------------------------------
N_SPINS = 14  # even, so the "two central adjacent spins" split the chain evenly
HALF_LENGTH = 3.5
SPIN_LEN = 0.42
CHAIN_AXIS = RIGHT  # the chain runs along +X; spins twist in the Y-Z plane around it

# Colors for the w = 2 and w = -1 comparison spirals (the w = 1 spiral uses
# SPIN_ANTI_COLOR).
WINDING_2_COLOR = "#51cf66"
WINDING_NEG1_COLOR = "#f59f00"

XS = np.linspace(-HALF_LENGTH, HALF_LENGTH, N_SPINS)
FRACS = (XS - XS[0]) / (XS[-1] - XS[0])  # 0 at the left end, 1 at the right end
MID = N_SPINS // 2 - 1  # MID, MID+1 are the "two central adjacent spins"


def winding_direction(theta, axis=CHAIN_AXIS):
    """Direction of a spin obtained by rotating SPIN_UP by `theta` about
    `axis`. A winding texture assigns each spin along the chain a `theta`
    that varies smoothly with position."""
    return rotate_vector(SPIN_UP, theta, axis)


def helix_point(x, theta, radius, offset=ORIGIN):
    """A point on the curve traced by the tips of a twisted chain: position
    `x` along the chain, at radius `radius` around it, twisted by `theta`.
    Used for the comparison spirals."""
    d = winding_direction(theta)
    return np.array([x, radius * d[1], radius * d[2]]) + offset


def polyline(points, color, stroke_width, opacity=1.0):
    """Build the path through `points` as many short Line segments, each
    z-indexed by its own camera depth. A single path has only one z_index,
    but the winding spirals pass in front of and behind their axis lines,
    which needs depth to vary along the curve."""
    group = VGroup()
    for p0, p1 in zip(points[:-1], points[1:]):
        seg = Line(p0, p1, color=color, stroke_width=stroke_width)
        if opacity != 1.0:
            seg.set_stroke(opacity=opacity)
        set_z_index_by_depth(seg, point=(p0 + p1) / 2)
        group.add(seg)
    return group


def update_polyline(group, points):
    """Move an existing `polyline()` group, in place, to trace new `points`
    (updating each segment's z_index)."""
    for seg, p0, p1 in zip(group, points[:-1], points[1:]):
        seg.put_start_and_end_on(p0, p1)
        set_z_index_by_depth(seg, point=(p0 + p1) / 2)


def sweep_create(group, run_time):
    """Draw a `polyline()` group as one continuous left-to-right sweep."""
    return LaggedStart(*[Create(seg) for seg in group], lag_ratio=1.0 / len(group), run_time=run_time)


N_GUIDE = 40  # sample points of the faint guide curve that follows the chain's axis
GUIDE_COLOR = SPHERE_COLOR
GUIDE_OPACITY = 0.35


# The w = 2 and w = -1 comparison spirals are offset from the chain by
# +/- STACK_OFFSET along STACK_DIR.
STACK_DIR = UP
STACK_OFFSET = 1.6


class OneDScene(ThreeDScene):
    def construct(self):
        self.current_caption = None
        self.set_camera_orientation(phi=CAMERA_PHI, theta=CAMERA_THETA)

        # -------------------------------------------------------------
        # Opening title card, fading in from and back out to black.
        # -------------------------------------------------------------
        title_mob, subtitle_mob = section_title_card("1D Defects", "Winding Number")
        self.add_fixed_in_frame_mobjects(title_mob, subtitle_mob)
        title_mob.set_opacity(0)
        subtitle_mob.set_opacity(0)
        caption_log_start(self, "1D Defects\nWinding Number")
        self.play(
            fade_in_fixed(title_mob, run_time=1.2),
            fade_in_fixed(subtitle_mob, run_time=1.2),
        )
        self.wait(1.0)
        self.play(
            fade_out_fixed(title_mob, run_time=FADE_TIME),
            fade_out_fixed(subtitle_mob, run_time=FADE_TIME),
        )
        caption_log_end(self)
        self.remove(title_mob, subtitle_mob)

        # -------------------------------------------------------------
        # "Suppose we have a one dimensional ferromagnet."
        # -------------------------------------------------------------
        thetas = np.zeros(N_SPINS)
        arrows = [
            spin_arrow(
                direction=winding_direction(0.0),
                color=SPIN_FIELD_COLOR,
                length=SPIN_LEN,
                start=np.array([x, 0.0, 0.0]),
                outline=True,
            )
            for x in XS
        ]
        for a in arrows:
            set_z_index_by_depth(a)

        def set_chain_thetas(new_thetas, indices=None):
            """Set the twist angle of the spins listed in `indices` (default:
            all) to `new_thetas`. Spins that should stay fixed (such as the
            pinned ends) are left out of `indices` rather than being
            re-set to an unchanged value, since repeatedly rebuilding an
            unchanged arrow can slowly distort its shape."""
            idx_iter = range(len(arrows)) if indices is None else indices
            for i in idx_iter:
                set_spin_direction(arrows[i], winding_direction(new_thetas[i]))
                set_z_index_by_depth(arrows[i])

        # A faint, thin guide follows the chain's axis throughout the scene.
        # It starts as a straight line and later bends into a ring and back,
        # making the shape of the chain easier to read.
        def line_guide_points(f):
            return np.array([XS[0] + f * (XS[-1] - XS[0]), 0.0, 0.0])

        axis_guide = polyline(
            [line_guide_points(k / (N_GUIDE - 1)) for k in range(N_GUIDE)],
            color=GUIDE_COLOR, stroke_width=2, opacity=GUIDE_OPACITY,
        )

        self.play(
            LaggedStart(*[grow_spin(a) for a in arrows], lag_ratio=0.08, run_time=2.2),
            FadeIn(axis_guide, run_time=2.2),
            *self.caption_anims("Suppose we have a one dimensional ferromagnet."),
        )
        self.wait(1.0)

        # -------------------------------------------------------------
        # "Then we grab one end, and twist it." Both ends turn red (they are
        # held fixed), then the chain twists into a smooth winding-1
        # texture: the left end stays at theta = 0, the right end rotates a
        # full turn, and each spin in between rotates in proportion to its
        # position along the chain.
        # -------------------------------------------------------------
        self.play(
            arrows[0].animate.set_color(SPIN_HERO_COLOR),
            arrows[-1].animate.set_color(SPIN_HERO_COLOR),
            run_time=FADE_TIME,
        )

        self.play(
            UpdateFromAlphaFunc(
                VGroup(*arrows),
                lambda m, alpha: set_chain_thetas(FRACS * 2 * np.pi * alpha),
                run_time=2.2,
            ),
            *self.caption_anims("Then we grab one end, and twist it."),
        )
        self.wait(1.0)
        base_thetas = FRACS * 2 * np.pi  # current state: winding number 1

        # -------------------------------------------------------------
        # "The twist makes a winding number of one." A spiral traces the
        # tips of the twisted spins, and a red line through its center marks
        # the axis it winds around. Both are built with `polyline()` so that
        # the spiral can pass in front of and behind the axis.
        # -------------------------------------------------------------
        def spiral_and_axis(w, y_offset, color, n_segments=32):
            ts = np.linspace(0, 1, n_segments + 1)
            spiral_pts = [
                helix_point(
                    XS[0] + t * (XS[-1] - XS[0]), t * 2 * np.pi * w, SPIN_LEN,
                    offset=y_offset * STACK_DIR,
                )
                for t in ts
            ]
            axis_pts = [np.array([XS[0] + t * (XS[-1] - XS[0]), 0.0, 0.0]) + y_offset * STACK_DIR for t in ts]
            spiral = polyline(spiral_pts, color=color, stroke_width=3)
            axis = polyline(axis_pts, color=SPIN_HERO_COLOR, stroke_width=6)
            return spiral, axis

        spiral_1, axis_1 = spiral_and_axis(1, 0, SPIN_ANTI_COLOR)
        self.play(
            sweep_create(spiral_1, run_time=1.5),
            sweep_create(axis_1, run_time=1.5),
            *self.caption_anims(
                "The twist makes a winding number of one.",
                italic_words=["winding number"],
            ),
        )
        self.wait(0.8)
        self.play(*[a.animate.set_opacity(0.3) for a in arrows], run_time=FADE_TIME)
        self.wait(0.4)

        # -------------------------------------------------------------
        # "The winding number counts how many times the spins go around
        # the central axis." Two more spirals, each with its own axis line,
        # are drawn above and below the chain and labeled with their winding
        # numbers in matching colors.
        # -------------------------------------------------------------
        spiral_2, axis_2 = spiral_and_axis(2, STACK_OFFSET, WINDING_2_COLOR)
        spiral_neg1, axis_neg1 = spiral_and_axis(-1, -STACK_OFFSET, WINDING_NEG1_COLOR)

        # The w = 1 spiral uses the (dimmed) chain itself as its spins. The
        # other two spirals get their own rows of spins, at the same
        # x-positions and twisted according to their winding numbers.
        def spin_row(w, y_offset, color):
            row = [
                spin_arrow(
                    direction=winding_direction(f * 2 * np.pi * w),
                    color=color,
                    length=SPIN_LEN,
                    start=np.array([x, 0.0, 0.0]) + y_offset * STACK_DIR,
                )
                for x, f in zip(XS, FRACS)
            ]
            for a in row:
                set_z_index_by_depth(a)
            return row

        row_2 = spin_row(2, STACK_OFFSET, WINDING_2_COLOR)
        row_neg1 = spin_row(-1, -STACK_OFFSET, WINDING_NEG1_COLOR)

        label_1 = Text("w = 1", font_size=28, color=SPIN_ANTI_COLOR)
        label_2 = Text("w = 2", font_size=28, color=WINDING_2_COLOR)
        label_neg1 = Text("w = -1", font_size=28, color=WINDING_NEG1_COLOR)
        label_1.next_to(spiral_1, RIGHT, buff=0.3)
        label_2.next_to(spiral_2, RIGHT, buff=0.3)
        label_neg1.next_to(spiral_neg1, RIGHT, buff=0.3)
        self.add_fixed_orientation_mobjects(label_1, label_2, label_neg1)
        label_1.set_opacity(0)
        label_2.set_opacity(0)
        label_neg1.set_opacity(0)

        self.play(
            sweep_create(spiral_2, run_time=1.5), sweep_create(axis_2, run_time=1.5),
            sweep_create(spiral_neg1, run_time=1.5), sweep_create(axis_neg1, run_time=1.5),
            LaggedStart(*[grow_spin(a) for a in row_2], lag_ratio=0.06, run_time=1.5),
            LaggedStart(*[grow_spin(a) for a in row_neg1], lag_ratio=0.06, run_time=1.5),
            fade_in_fixed(label_1, run_time=1.0),
            fade_in_fixed(label_2, run_time=1.0),
            fade_in_fixed(label_neg1, run_time=1.0),
            *self.caption_anims(
                "The winding number counts how many times the spins go around "
                "the central axis."
            ),
        )
        self.wait(2.6)

        # -------------------------------------------------------------
        # "You can't make the twist go away." Hide the spirals and axes,
        # restore the chain's opacity, and wiggle the twist angle of every
        # interior spin (the two pinned ends stay fixed) to show that the
        # winding survives small perturbations.
        # -------------------------------------------------------------
        self.play(
            fade_out_fixed(label_1, run_time=FADE_TIME),
            fade_out_fixed(label_2, run_time=FADE_TIME),
            fade_out_fixed(label_neg1, run_time=FADE_TIME),
            FadeOut(spiral_1), FadeOut(spiral_2), FadeOut(spiral_neg1),
            FadeOut(axis_1), FadeOut(axis_2), FadeOut(axis_neg1),
            *[FadeOut(a) for a in row_2 + row_neg1],
            *[a.animate.set_opacity(1.0) for a in arrows],
            run_time=FADE_TIME,
        )
        self.remove(
            spiral_1, spiral_2, spiral_neg1, axis_1, axis_2, axis_neg1,
            label_1, label_2, label_neg1, *row_2, *row_neg1,
        )

        rng = np.random.default_rng(7)
        wiggle_amp = 0.35
        wiggle_phase = rng.uniform(0, 2 * np.pi, size=N_SPINS)
        wiggle_cycles = rng.uniform(1.5, 2.5, size=N_SPINS)

        def wiggle_thetas(alpha):
            new_thetas = base_thetas.copy()
            for i in range(1, N_SPINS - 1):  # leave the two pinned ends untouched
                new_thetas[i] += wiggle_amp * np.sin(2 * np.pi * wiggle_cycles[i] * alpha + wiggle_phase[i])
            return new_thetas

        interior = range(1, N_SPINS - 1)
        self.play(
            UpdateFromAlphaFunc(
                VGroup(*arrows),
                lambda m, alpha: set_chain_thetas(wiggle_thetas(alpha), indices=interior),
                run_time=2.4,
                rate_func=linear,
            ),
            *self.caption_anims("You can't make the twist go away."),
        )
        self.wait(0.4)

        # Settle back to the uniform w = 1 texture.
        wiggle_end_thetas = wiggle_thetas(1.0)
        self.play(
            UpdateFromAlphaFunc(
                VGroup(*arrows),
                lambda m, alpha: set_chain_thetas(
                    wiggle_end_thetas * (1 - alpha) + base_thetas * alpha, indices=interior
                ),
                run_time=1.0,
            ),
        )
        self.wait(0.6)

        # -------------------------------------------------------------
        # "...unless you make two adjacent spins very different..." Mark the
        # point between the two central spins, then relax the left half
        # toward the left end (theta -> 0) and the right half toward the
        # right end (theta -> 2*pi, the same direction) independently. The
        # ends stay fixed, but the two central spins end up pointing in very
        # different directions.
        # -------------------------------------------------------------
        dot_pos = np.array([(XS[MID] + XS[MID + 1]) / 2, 0, 0])
        defect_dot = Dot(point=dot_pos, color=SPIN_HERO_COLOR, radius=0.08)
        self.play(
            GrowFromCenter(defect_dot, run_time=0.6),
            *self.caption_anims("...unless you make two adjacent spins very different..."),
        )
        self.wait(0.6)

        def unwind_split_thetas(alpha):
            new_thetas = base_thetas.copy()
            new_thetas[: MID + 1] *= (1 - alpha)
            new_thetas[MID + 1 :] = base_thetas[MID + 1 :] * (1 - alpha) + 2 * np.pi * alpha
            return new_thetas

        # The two ends never change, so only the interior spins are updated.
        self.play(
            UpdateFromAlphaFunc(
                VGroup(*arrows),
                lambda m, alpha: set_chain_thetas(unwind_split_thetas(alpha), indices=interior),
                run_time=2.0,
            ),
        )
        self.wait(1.0)

        # -------------------------------------------------------------
        # Return to the w = 1 configuration (the reverse of the split
        # above) and remove the dot. No caption.
        # -------------------------------------------------------------
        self.play(
            UpdateFromAlphaFunc(
                VGroup(*arrows),
                lambda m, alpha: set_chain_thetas(unwind_split_thetas(1 - alpha), indices=interior),
                run_time=1.6,
            ),
            FadeOut(defect_dot, run_time=FADE_TIME),
        )
        self.remove(defect_dot)
        self.wait(0.6)

        # -------------------------------------------------------------
        # "...or you push it out one edge." Every spin's angle decreases
        # toward 0 at the same constant angular velocity and stops on
        # reaching 0. The slope of the twist is therefore unchanged and
        # only its extent shrinks, as if the twisted region were being
        # pushed out of the left end. The right end has the farthest to go
        # and is still rotating after the others have stopped. The linear
        # rate_func keeps the angular velocity constant.
        # -------------------------------------------------------------
        # The left end is already at 0 and stays there, so it is skipped.
        all_but_left = range(1, N_SPINS)
        self.play(
            UpdateFromAlphaFunc(
                VGroup(*arrows),
                lambda m, alpha: set_chain_thetas(
                    np.maximum(base_thetas - 2 * np.pi * alpha, 0.0), indices=all_but_left
                ),
                run_time=2.2,
                rate_func=linear,
            ),
            *self.caption_anims("...or you push it out one edge."),
        )
        self.wait(1.0)

        # -------------------------------------------------------------
        # Re-wind to w = 1, curl the chain into half of a ring, then fill in
        # the other half. No caption is shown during this setup. Each spin's
        # position moves from the line to the ring, and its rotation axis
        # moves from the chain axis to the local ring tangent, while its
        # twist angle stays at its w = 1 value, so the winding is unchanged.
        #
        # The left end of the line goes to the left side of the ring and the
        # right end to the right side, so the two red spins are easy to
        # follow.
        # -------------------------------------------------------------
        old_caption = self.current_caption
        self.current_caption = None
        play_start = self.time
        self.play(
            UpdateFromAlphaFunc(
                VGroup(*arrows),
                lambda m, alpha: set_chain_thetas(base_thetas * alpha, indices=all_but_left),
                run_time=1.1,
            ),
            fade_out_fixed(old_caption, run_time=FADE_TIME),
        )
        # The chain animation outlasts the caption's fade, so the caption's
        # end time is given explicitly.
        caption_log_end(self, end_time=play_start + FADE_TIME)
        self.remove(old_caption)
        self.wait(0.2)

        RING_RADIUS = 2.0
        TOTAL_RING_SPINS = 2 * N_SPINS
        # Angles decrease from pi (the leftmost point of the ring), so the
        # first spin is on the left and the last spin of the original chain
        # is on the right.
        ring_angles = np.pi - np.linspace(0, 2 * np.pi, TOTAL_RING_SPINS, endpoint=False)
        line_positions = [np.array([x, 0.0, 0.0]) for x in XS]
        ring_positions = [RING_RADIUS * np.array([np.cos(a), np.sin(a), 0.0]) for a in ring_angles]
        # Tangent in the direction of increasing spin index (clockwise).
        ring_tangents = [np.array([np.sin(a), -np.cos(a), 0.0]) for a in ring_angles]

        def half_ring_guide_point(f, alpha):
            line_pt = line_guide_points(f)
            angle = ring_angles[0] + f * (ring_angles[N_SPINS - 1] - ring_angles[0])
            ring_pt = RING_RADIUS * np.array([np.cos(angle), np.sin(angle), 0.0])
            return (1 - alpha) * line_pt + alpha * ring_pt

        def morph_updater(m, alpha):
            for i, a in enumerate(arrows):
                pos = (1 - alpha) * line_positions[i] + alpha * ring_positions[i]
                axis = slerp(CHAIN_AXIS, ring_tangents[i], alpha)
                direction = rotate_vector(SPIN_UP, base_thetas[i], axis)
                a.put_start_and_end_on(pos, pos + SPIN_LEN * direction)
                set_z_index_by_depth(a)

        def guide_morph_updater(m, alpha):
            update_polyline(axis_guide, [half_ring_guide_point(k / (N_GUIDE - 1), alpha) for k in range(N_GUIDE)])

        # The guide is animated by its own UpdateFromAlphaFunc, because
        # changing a mobject only as a side effect of another mobject's
        # updater is not reliably redrawn in a ThreeDScene.
        self.play(
            UpdateFromAlphaFunc(VGroup(*arrows), morph_updater, run_time=0.5, rate_func=linear),
            UpdateFromAlphaFunc(axis_guide, guide_morph_updater, run_time=0.5, rate_func=linear),
        )

        self.play(
            arrows[0].animate.set_color(SPIN_FIELD_COLOR),
            arrows[-1].animate.set_color(SPIN_FIELD_COLOR),
            run_time=0.25,
        )

        # Fill in the other half of the ring with up-spins at the same
        # spacing. A separate guide piece is drawn along the new arc, rather
        # than reshaping the existing guide, which would shift the half
        # already in place away from the arrows it follows.
        filler_arrows = [
            spin_arrow(
                direction=rotate_vector(SPIN_UP, 0.0, ring_tangents[j]),
                color=SPIN_FIELD_COLOR,
                length=SPIN_LEN,
                start=ring_positions[j],
                outline=True,
            )
            for j in range(N_SPINS, TOTAL_RING_SPINS)
        ]
        for a in filler_arrows:
            set_z_index_by_depth(a)

        N_EXT_GUIDE = 20

        def ext_guide_point(g):
            slot = (N_SPINS - 1) + g * (TOTAL_RING_SPINS - (N_SPINS - 1))
            angle = ring_angles[0] - slot * (2 * np.pi / TOTAL_RING_SPINS)
            return RING_RADIUS * np.array([np.cos(angle), np.sin(angle), 0.0])

        ext_guide = polyline(
            [ext_guide_point(k / (N_EXT_GUIDE - 1)) for k in range(N_EXT_GUIDE)],
            color=GUIDE_COLOR, stroke_width=2, opacity=GUIDE_OPACITY,
        )

        self.play(
            LaggedStart(*[grow_spin(a) for a in filler_arrows], lag_ratio=0.06, run_time=0.9),
            sweep_create(ext_guide, run_time=0.9),
        )
        self.wait(0.2)

        # Propagate the twist once around the full ring. At any moment the
        # twist occupies a fixed-width arc of ring slots, starting at a
        # moving slot `slot_0`: across that arc the angle ramps from 0 to
        # 2*pi, and all other spins sit at 0. Moving `slot_0` at constant
        # speed makes each spin's angle change at constant angular velocity
        # while the arc passes over it. A ring has no edge, so after one lap
        # everything is back where it started.
        ring_arrows = arrows + filler_arrows
        ring_thetas = list(base_thetas) + [0.0] * N_SPINS
        ramp_width_slots = N_SPINS - 1  # matches base_thetas' own spacing exactly

        def ring_theta_at(slot, slot_0):
            rel = (slot - slot_0) % TOTAL_RING_SPINS
            return 2 * np.pi * rel / ramp_width_slots if rel < ramp_width_slots else 0.0

        last_ring_thetas = list(ring_thetas)

        def propagate_updater(m, alpha):
            slot_0 = TOTAL_RING_SPINS * alpha  # one full lap
            for j in range(TOTAL_RING_SPINS):
                th = ring_theta_at(j, slot_0)
                if abs(th - last_ring_thetas[j]) > 1e-9:
                    set_spin_direction(ring_arrows[j], rotate_vector(SPIN_UP, th, ring_tangents[j]))
                    set_z_index_by_depth(ring_arrows[j])
                    last_ring_thetas[j] = th

        self.play(
            UpdateFromAlphaFunc(VGroup(*ring_arrows), propagate_updater, run_time=4.4, rate_func=linear),
            *self.caption_anims("You can't push a twist out the end of a ring..."),
        )

        # Open the ring back into the winding-1 chain: remove the filler
        # spins and guide extension, restore the red ends, and reverse the
        # morph (including the guide). The caption fades out here, and none
        # is shown until the next beat.
        untwist_caption = self.current_caption
        self.current_caption = None
        self.play(
            *[FadeOut(a) for a in filler_arrows],
            FadeOut(ext_guide),
            arrows[0].animate.set_color(SPIN_HERO_COLOR),
            arrows[-1].animate.set_color(SPIN_HERO_COLOR),
            fade_out_fixed(untwist_caption, run_time=FADE_TIME),
            run_time=0.6,
        )
        caption_log_end(self)
        self.remove(*filler_arrows, ext_guide, untwist_caption)

        def reverse_morph_updater(m, alpha):
            for i, a in enumerate(arrows):
                pos = alpha * line_positions[i] + (1 - alpha) * ring_positions[i]
                axis = slerp(ring_tangents[i], CHAIN_AXIS, alpha)
                direction = rotate_vector(SPIN_UP, base_thetas[i], axis)
                a.put_start_and_end_on(pos, pos + SPIN_LEN * direction)
                set_z_index_by_depth(a)

        def guide_reverse_morph_updater(m, alpha):
            update_polyline(
                axis_guide, [half_ring_guide_point(k / (N_GUIDE - 1), 1 - alpha) for k in range(N_GUIDE)]
            )

        self.play(
            UpdateFromAlphaFunc(VGroup(*arrows), reverse_morph_updater, run_time=0.5, rate_func=linear),
            UpdateFromAlphaFunc(axis_guide, guide_reverse_morph_updater, run_time=0.5, rate_func=linear),
        )
        self.wait(0.2)

        # -------------------------------------------------------------
        # "...and it's difficult on a very long chain." The same 14-spin
        # twisted segment shrinks into the middle of a much longer chain,
        # with up-spins growing in on either side: a localized twist in a
        # long chain.
        # -------------------------------------------------------------
        LONG_N_SPINS = 50
        WING_COUNT = (LONG_N_SPINS - N_SPINS) // 2  # up-spins on each side
        long_xs = np.linspace(XS[0], XS[-1], LONG_N_SPINS)
        LONG_SPIN_LEN = SPIN_LEN * (N_SPINS - 1) / (LONG_N_SPINS - 1)
        scale_factor = LONG_SPIN_LEN / SPIN_LEN

        wing_arrows = [
            spin_arrow(direction=SPIN_UP, color=SPIN_FIELD_COLOR, length=LONG_SPIN_LEN, start=np.array([x, 0.0, 0.0]),
                       outline=True)
            for j, x in enumerate(long_xs)
            if j < WING_COUNT or j >= WING_COUNT + N_SPINS
        ]
        for a in wing_arrows:
            set_z_index_by_depth(a)

        # Stage 1: the 14 spins and the guide line shrink and slide into
        # the middle of the long chain's span.
        mid_x0, mid_x1 = long_xs[WING_COUNT], long_xs[WING_COUNT + N_SPINS - 1]

        def shrink_line_guide_point(f, alpha):
            x0 = (1 - alpha) * XS[0] + alpha * mid_x0
            x1 = (1 - alpha) * XS[-1] + alpha * mid_x1
            return np.array([x0 + f * (x1 - x0), 0.0, 0.0])

        self.play(
            *[
                arrows[i].animate.scale(scale_factor, scale_tips=True, about_point=arrows[i].get_start())
                .shift(np.array([long_xs[WING_COUNT + i] - XS[i], 0.0, 0.0]))
                for i in range(N_SPINS)
            ],
            UpdateFromAlphaFunc(
                axis_guide,
                lambda m, alpha: update_polyline(
                    axis_guide, [shrink_line_guide_point(k / (N_GUIDE - 1), alpha) for k in range(N_GUIDE)]
                ),
                run_time=0.6,
            ),
            run_time=0.6,
        )

        # Stage 2: grow in the remaining spins outward from the center and
        # extend the guide line back to the full span of the long chain.
        wings_by_distance = sorted(wing_arrows, key=lambda a: abs(a.get_start()[0]))
        self.play(
            LaggedStart(*[grow_spin(a) for a in wings_by_distance], lag_ratio=0.02, run_time=1.8),
            UpdateFromAlphaFunc(
                axis_guide,
                lambda m, alpha: update_polyline(
                    axis_guide, [shrink_line_guide_point(k / (N_GUIDE - 1), 1 - alpha) for k in range(N_GUIDE)]
                ),
                run_time=1.8,
            ),
            *self.caption_anims("...and it's difficult on a very long chain."),
        )
        self.wait(0.4)

        # Fade the two red ends back to white, then slide the twist along
        # the whole chain at the same angular velocity as in the ring. The
        # long distance makes this take visibly longer than before.
        self.play(
            arrows[0].animate.set_color(SPIN_FIELD_COLOR),
            arrows[-1].animate.set_color(SPIN_FIELD_COLOR),
            run_time=0.25,
        )

        long_arrows = wing_arrows[:WING_COUNT] + arrows + wing_arrows[WING_COUNT:]
        LONG_RAMP_WIDTH = N_SPINS - 1  # same twist slope as base_thetas

        def sliding_theta(j, j0):
            rel = j - j0
            if 0 <= rel < LONG_RAMP_WIDTH:
                return 2 * np.pi * rel / LONG_RAMP_WIDTH
            return 0.0

        j0_start = float(WING_COUNT)
        j0_end = float(LONG_N_SPINS)  # far enough right that the twist fully exits
        last_long_thetas = [sliding_theta(j, j0_start) for j in range(LONG_N_SPINS)]

        def long_propagate_updater(m, alpha):
            j0 = j0_start + alpha * (j0_end - j0_start)
            for j in range(LONG_N_SPINS):
                th = sliding_theta(j, j0)
                if abs(th - last_long_thetas[j]) > 1e-9:
                    set_spin_direction(long_arrows[j], winding_direction(th))
                    set_z_index_by_depth(long_arrows[j])
                    last_long_thetas[j] = th

        self.play(
            UpdateFromAlphaFunc(VGroup(*long_arrows), long_propagate_updater, run_time=6.0, rate_func=linear),
        )
        self.wait(0.8)

        # Fade to black.
        self.play(
            *[FadeOut(a) for a in arrows + wing_arrows],
            FadeOut(axis_guide),
            fade_out_fixed(self.current_caption, run_time=FADE_TIME),
            run_time=FADE_TIME,
        )
        caption_log_end(self)
        self.wait(0.3)

    def caption_anims(self, text, italic_words=None):
        """Return the animations that switch to a new caption, to be
        unpacked into the same `self.play(...)` as the graphic it describes.
        The previous caption, if any, fades out as the new one fades in. The
        old caption's end and the new one's start are logged for the subtitle
        file at the same time, the start of the upcoming `play`."""
        new_cap = caption(text, italic_words=italic_words)
        self.add_fixed_in_frame_mobjects(new_cap)
        new_cap.set_opacity(0)
        anims = [fade_in_fixed(new_cap, run_time=FADE_TIME)]
        if self.current_caption is not None:
            anims.append(fade_out_fixed(self.current_caption, run_time=FADE_TIME))
            caption_log_end(self)
        caption_log_start(self, text)
        self.current_caption = new_cap
        return anims

    def tear_down(self):
        """Log a caption that is still showing when the scene ends."""
        caption_log_end(self)
        super().tear_down()
