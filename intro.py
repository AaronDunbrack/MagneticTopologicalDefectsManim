"""
Introduction: a single spin, a field of spins, a ferromagnet, magnons, and
the idea that some configurations cannot be smoothed out. Introduces the
vocabulary and the "spins live on a sphere" picture reused by the later
sections.

Ends on a closing title card, then fades to black (every section ends with
a fade to black).

Render (-ql: quick draft; see README.md for other qualities):
    manim -pql intro.py IntroScene
"""

import numpy as np
from manim import *

from style import (
    caption,
    caption_log_start,
    caption_log_end,
    title_card,
    spin_arrow,
    grow_spin,
    fade_in_fixed,
    fade_out_fixed,
    set_spin_direction,
    set_z_index_by_depth,
    target_sphere,
    slerp,
    rotate_vector,
    SPIN_HERO_COLOR,
    SPIN_FIELD_COLOR,
    SPIN_UP,
    SPIN_LENGTH,
    FIELD_SPIN_LENGTH,
    CAMERA_PHI,
    CAMERA_THETA,
    FADE_TIME,
    DEFAULT_RUN_TIME,
)

SEED = 42  # fixed seed: the grid jitter and magnon wiggle axes are reproducible


def _spherical_to_cartesian(phi, theta):
    """Unit vector at polar angle `phi` from the north pole (+Z, SPIN_UP)
    and azimuthal angle `theta`."""
    return np.array([
        np.sin(phi) * np.cos(theta),
        np.sin(phi) * np.sin(theta),
        np.cos(phi),
    ])


# Directions the highlighted spin visits while demonstrating "it can point in
# any direction", given as (phi, theta) = (angle from the north pole,
# azimuthal angle). The path starts at SPIN_UP, visits these three points,
# and returns to SPIN_UP in a separate step after the waypoint loop.
WAYPOINT_DIRECTIONS = [
    _spherical_to_cartesian(np.pi / 4, 0),
    _spherical_to_cartesian(np.pi / 2, 2 * np.pi / 3),
    _spherical_to_cartesian(3 * np.pi / 4, -2 * np.pi / 3),
]

# Directions cycled across the field of spins to give it a "pointing every
# which way" look.
FIELD_DIRECTIONS = [
    v / np.linalg.norm(v)
    for v in [
        (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1),
        (1, 1, 1), (1, 1, -1), (1, -1, 1), (1, -1, -1),
        (-1, 1, 1), (-1, 1, -1), (-1, -1, 1), (-1, -1, -1),
    ]
]


class IntroScene(ThreeDScene):
    def construct(self):
        rng = np.random.default_rng(SEED)
        self.current_caption = None

        self.set_camera_orientation(phi=CAMERA_PHI, theta=CAMERA_THETA)

        # -------------------------------------------------------------
        # Opening title card, fading in from and back out to black.
        # -------------------------------------------------------------
        intro_card = title_card("Introduction")
        self.add_fixed_in_frame_mobjects(intro_card)
        intro_card.set_opacity(0)
        caption_log_start(self, "Introduction")
        self.play(fade_in_fixed(intro_card), run_time=1.2)
        self.wait(1.0)
        self.play(fade_out_fixed(intro_card), run_time=FADE_TIME)
        caption_log_end(self)
        self.remove(intro_card)

        # -------------------------------------------------------------
        # "This is a spin."
        # -------------------------------------------------------------
        start_direction = SPIN_UP
        hero = spin_arrow(direction=start_direction, color=SPIN_HERO_COLOR)
        self.play(
            grow_spin(hero, run_time=DEFAULT_RUN_TIME),
            *self.caption_anims("This is a spin."),
        )
        self.wait(1.0)

        # -------------------------------------------------------------
        # "It can point in any direction, but always has the same length."
        # Introduce the target sphere by visiting a few fixed directions.
        # The sphere's radius equals the arrow's length, so the tip stays on
        # the sphere's surface. A short fading trail follows the tip.
        # -------------------------------------------------------------
        sphere = target_sphere(radius=SPIN_LENGTH)
        trace = TracedPath(
            hero.get_end,
            stroke_color=SPIN_HERO_COLOR,
            stroke_width=3,
            stroke_opacity=0.7,
            dissipating_time=0.3,
        )
        self.play(
            FadeIn(sphere, run_time=FADE_TIME),
            *self.caption_anims("It can point in any direction, but always has the same length."),
        )
        self.add(trace)

        # Move the spin through each waypoint in turn along a great-circle arc.
        waypoints = [start_direction] + WAYPOINT_DIRECTIONS
        current_dir = start_direction
        for target_dir in waypoints[1:]:
            self.play(
                UpdateFromAlphaFunc(
                    hero,
                    lambda m, a, p0=current_dir, p1=target_dir: set_spin_direction(m, slerp(p0, p1, a)),
                ),
                run_time=1.1,
            )
            current_dir = target_dir

        # Return the highlighted spin to "up", the direction the rest of the
        # ferromagnet will align to.
        self.play(
            UpdateFromAlphaFunc(
                hero,
                lambda m, a, p0=current_dir: set_spin_direction(m, slerp(p0, SPIN_UP, a)),
            ),
            run_time=DEFAULT_RUN_TIME,
        )
        self.play(FadeOut(sphere), FadeOut(trace), run_time=FADE_TIME)
        trace.clear_updaters()
        self.remove(sphere, trace)

        # Shrink the highlighted spin to the length of the field spins it is
        # about to join. Scaling (rather than `set_spin_direction`) resizes
        # the head along with the shaft.
        self.play(
            hero.animate.scale(
                FIELD_SPIN_LENGTH / SPIN_LENGTH, scale_tips=True, about_point=hero.get_start()
            ),
            run_time=FADE_TIME,
        )

        # -------------------------------------------------------------
        # "In most materials, they can point any which way..."
        # Populate a field of white spins on a jittered grid around the
        # highlighted spin. The 7x7 grid's center cell is where that spin
        # already sits.
        # -------------------------------------------------------------
        n_side = 7
        spacing = 0.9
        jitter = 0.12
        field_arrows = {}
        direction_idx = 0
        for i in range(n_side):
            for j in range(n_side):
                x = (i - (n_side - 1) / 2) * spacing
                y = (j - (n_side - 1) / 2) * spacing
                if abs(x) < 1e-9 and abs(y) < 1e-9:
                    continue  # reserved for the hero spin
                x += rng.uniform(-jitter, jitter)
                y += rng.uniform(-jitter, jitter)
                pos = np.array([x, y, 0.0])
                direction = FIELD_DIRECTIONS[direction_idx % len(FIELD_DIRECTIONS)]
                direction_idx += 1
                field_arrows[(i, j)] = spin_arrow(
                    direction=direction,
                    color=SPIN_FIELD_COLOR,
                    length=FIELD_SPIN_LENGTH,
                    start=pos,
                    outline=True,
                )

        # Each arrow stays at a fixed base point and only rotates in place, so
        # its depth along the camera direction can be computed once and used
        # as its z_index (see `set_z_index_by_depth`).
        set_z_index_by_depth(hero, point=hero.get_start())
        for a in field_arrows.values():
            set_z_index_by_depth(a, point=a.get_start())

        # Grow outward from the center.
        field_by_distance = sorted(field_arrows.values(), key=lambda a: np.linalg.norm(a.get_start()))
        self.play(
            LaggedStart(*[grow_spin(a) for a in field_by_distance], lag_ratio=0.02, run_time=3.0),
            *self.caption_anims("In most materials, they can point any which way..."),
        )
        self.wait(1.0)

        # -------------------------------------------------------------
        # "but in some materials, nearby spins like to point the same way."
        # Rotate the immediate neighbors of the highlighted spin to "up",
        # turning them red as they go so the alignment is easy to see. The
        # color fades back to white once the whole field is aligned.
        # -------------------------------------------------------------
        def snap_to_up_and_redden(arrow):
            p0 = arrow.get_end() - arrow.get_start()
            p0 = p0 / np.linalg.norm(p0)

            def updater(m, alpha):
                set_spin_direction(m, slerp(p0, SPIN_UP, alpha))
                m.set_color(interpolate_color(ManimColor(SPIN_FIELD_COLOR), ManimColor(SPIN_HERO_COLOR), alpha))

            return UpdateFromAlphaFunc(arrow, updater)

        neighbor_radius = 1.3 * spacing
        neighbors = [
            a for a in field_arrows.values()
            if np.linalg.norm(a.get_start()) < neighbor_radius
        ]
        # A small stagger keeps the neighbors from rotating in lockstep.
        self.play(
            LaggedStart(
                *[snap_to_up_and_redden(a) for a in neighbors],
                lag_ratio=0.15,
                run_time=1.5,
            ),
            *self.caption_anims("but in some materials, nearby spins like to point the same way."),
        )
        self.wait(1.8)

        # -------------------------------------------------------------
        # "When they all line up, they make a magnet."
        # Ordered by distance from the center, so the alignment ripples outward.
        # -------------------------------------------------------------
        remainder = sorted(
            (a for a in field_arrows.values() if a not in neighbors),
            key=lambda a: np.linalg.norm(a.get_start()),
        )
        self.play(
            LaggedStart(
                *[snap_to_up_and_redden(a) for a in remainder],
                lag_ratio=0.05,
                run_time=2.0,
            ),
            *self.caption_anims("When they all line up, they make a magnet."),
        )
        self.wait(1.0)

        all_arrows = [hero] + list(field_arrows.values())

        # -------------------------------------------------------------
        # Fade every spin, including the highlighted one, back to white now
        # that the field is a uniform magnet.
        # -------------------------------------------------------------
        self.play(
            *[
                UpdateFromAlphaFunc(
                    a,
                    lambda m, alpha: m.set_color(interpolate_color(ManimColor(SPIN_HERO_COLOR), ManimColor(SPIN_FIELD_COLOR), alpha)),
                )
                for a in all_arrows
            ],
            run_time=0.8,
        )

        # -------------------------------------------------------------
        # "Small wiggles away from a perfect magnet are called magnons."
        # Every spin oscillates a little about "up", for a non-integer number
        # of cycles so that it ends mid-wiggle.
        # -------------------------------------------------------------
        wiggle_axes = []
        for _ in all_arrows:
            v = rng.normal(size=3)
            up = np.array(SPIN_UP, dtype=float)
            v = v - np.dot(v, up) * up  # project out the "up" component
            wiggle_axes.append(v / np.linalg.norm(v))

        amplitude = 12 * DEGREES
        cycles = 2.3
        # The sine is steepest at alpha = 0, so the amplitude is ramped in
        # with a smoothstep over the first part of the animation to let the
        # wiggle ease in.
        ramp_in_frac = 0.15

        def wiggle_updater(m, alpha, axis):
            ramp = min(alpha / ramp_in_frac, 1.0)
            envelope = ramp * ramp * (3 - 2 * ramp)  # smoothstep
            angle = amplitude * envelope * np.sin(2 * np.pi * cycles * alpha)
            set_spin_direction(m, rotate_vector(np.array(SPIN_UP, dtype=float), angle, axis))

        self.play(
            *[
                UpdateFromAlphaFunc(
                    a,
                    lambda m, alpha, ax=axis: wiggle_updater(m, alpha, ax),
                    run_time=2.4,
                    rate_func=linear,
                )
                for a, axis in zip(all_arrows, wiggle_axes)
            ],
            *self.caption_anims(
                "Small wiggles away from a perfect magnet are called magnons.",
                italic_words=["magnons"],
            ),
        )
        self.wait(0.6)

        # -------------------------------------------------------------
        # "But magnons can always be smoothed out."
        # Return every spin to exactly "up" from wherever the wiggle left it.
        # -------------------------------------------------------------
        self.play(
            LaggedStart(
                *[
                    UpdateFromAlphaFunc(
                        a,
                        lambda m, alpha, p0=a.get_end() - a.get_start(): set_spin_direction(
                            m, slerp(p0 / np.linalg.norm(p0), SPIN_UP, alpha)
                        ),
                    )
                    for a in all_arrows
                ],
                lag_ratio=0.03,
                run_time=1.2,
            ),
            *self.caption_anims("But magnons can always be smoothed out."),
        )
        self.wait(1.0)

        # -------------------------------------------------------------
        # "Some configurations cannot be smoothed out. These configurations
        # are called topological defects."
        # -------------------------------------------------------------
        self.play(
            FadeOut(VGroup(*all_arrows)),
            fade_out_fixed(self.current_caption),
            run_time=FADE_TIME,
        )
        caption_log_end(self)
        self.remove(self.current_caption)
        self.current_caption = None

        line1 = title_card("Some configurations cannot be smoothed out.")
        line2 = title_card(
            "These configurations are called topological defects.",
            italic_words=["topological defects."],
        )
        line1.move_to(UP * 0.5)
        line2.next_to(line1, DOWN, buff=0.6)
        self.add_fixed_in_frame_mobjects(line1, line2)
        line1.set_opacity(0)
        line2.set_opacity(0)

        # Both lines are logged as one subtitle, even though the second line
        # appears a little after the first.
        caption_log_start(
            self,
            "Some configurations cannot be smoothed out.\n"
            "These configurations are called topological defects.",
        )
        self.play(fade_in_fixed(line1, run_time=1.5))
        self.wait(0.8)
        self.play(fade_in_fixed(line2), run_time=1.0)
        self.wait(2.0)

        # Fade to black.
        self.play(fade_out_fixed(line1), fade_out_fixed(line2), run_time=1.2)
        caption_log_end(self)
        self.wait(0.3)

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

    def tear_down(self):
        """Log a caption that is still showing when the scene ends."""
        caption_log_end(self)
        super().tear_down()
