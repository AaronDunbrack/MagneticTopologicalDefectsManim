# Topological defects in magnets: Manim animations

The source code of a [Manim Community](https://www.manim.community/)
animation that introduces topological defects in magnets: spins and
magnets, winding numbers in 1D, merons and skyrmions in 2D, and hedgehogs
and hopfions in 3D. It is published so that anyone can reuse a snippet, such
as the 3D spin-arrow helper, the sphere-wrapping animation or the hopfion
construction.

## Contents

| File | Contents |
| --- | --- |
| `style.py` | Shared palette, the `SpinArrow` / `spin_arrow` mobject, rotation helpers (`slerp`, `rotate_vector`), depth sorting, fixed-in-frame fading and caption helpers, and subtitle export. |
| `intro.py` | `IntroScene`: a spin, a field of spins, a ferromagnet and magnons. |
| `defects_1d.py` | `OneDScene`: the winding number of a spin chain. |
| `defects_2d.py` | `TwoDScene`: merons and antimerons. `SkyrmionScene`: skyrmions, antiskyrmions, the sweep-versus-sphere picture of the skyrmion number, and the merge of a skyrmion with an antiskyrmion. |
| `defects_3d.py` | `HedgehogScene`: hedgehogs, antihedgehogs and their cancellation. `HopfionScene`: building a hopfion from a skyrmion and showing that its loops are linked. |
| `render_all.sh` | Renders every scene and joins them into one video. |
| `add_subtitles.sh`, `concat_srt.py` | Helpers for subtitles (see below). |

## Requirements

- Python 3 and Manim Community Edition (developed with 0.21.0)
- `ffmpeg`, only for `render_all.sh` and `add_subtitles.sh`
- the `srt` Python package, only for `concat_srt.py`

```bash
pip install -r requirements.txt
```

Manim itself needs Cairo and Pango; see the
[installation guide](https://docs.manim.community/en/stable/installation.html).
No LaTeX installation is needed.

## Rendering

Render a single scene as a quick draft:

```bash
manim -pql intro.py IntroScene
```

The scenes are `IntroScene` (`intro.py`), `OneDScene` (`defects_1d.py`),
`TwoDScene` and `SkyrmionScene` (`defects_2d.py`), and `HedgehogScene` and
`HopfionScene` (`defects_3d.py`).

Resolution and frame rate are chosen with Manim's own options. `-ql` is a
quick draft (854x480 at 15 fps), and `-qh` is 1920x1080 at 60 fps. The video
was rendered at 1920x1080 and 30 fps:

```bash
manim -p -r 1920,1080 --fps 30 intro.py IntroScene
```

To render everything and join the scenes into one video:

```bash
./render_all.sh draft    # or: ./render_all.sh final
```

The result is `DraftVideos/fullvideo.mp4` (or `FinalVideos/`), together with
one mp4 per scene.

## Subtitles

Every on-screen caption is also written, with its timing, to an `.srt`
subtitle file next to the rendered mp4. `render_all.sh` embeds these as a
selectable English subtitle track in each mp4, and builds
`fullvideo.en.srt` for the joined video.

To add a translation, translate the text lines of an `.srt` file (leave the
numbers and timestamps alone), then embed the result without re-rendering:

```bash
./add_subtitles.sh DraftVideos/fullvideo.mp4 DraftVideos/fullvideo_multi.mp4 \
    eng:DraftVideos/fullvideo.en.srt spa:DraftVideos/fullvideo.es.srt
```

Use ISO 639-2 language codes (`eng`, `spa`, `fra`, `deu`, ...).

## Notes for reusing the code

- All scenes use a fixed camera (`CAMERA_PHI`, `CAMERA_THETA` in `style.py`).
  Depth sorting and arrow-tip orientation are computed once from that
  camera, so a scene that moves its camera has to account for that (see the
  merge in `HedgehogScene`, which builds its arrows for its own camera).
- Spins are flat polygons (`SpinArrow`), not 3D meshes, which keeps scenes
  with hundreds of simultaneously animated arrows fast to render.
- Manim's Cairo renderer draws 3D surfaces (such as `Sphere`) in a separate
  pass from other mobjects and ignores `z_index` between them. Where arrows
  must pass behind a sphere, `defects_2d.py` uses a flat disk instead
  (`target_sphere_disk`).

## License

The source code in this repository is released under the [MIT License](LICENSE),
which allows use, modification and redistribution for any purpose, including
commercial use, as long as the copyright and license notice are kept. Manim
Community Edition, which the code depends on, is also MIT-licensed and is not
included here.

The MIT License covers the code only. The video made with it, including its
narration script and visual design, is licensed separately under
[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/): it may be
shared and adapted with attribution for noncommercial purposes such as
teaching and presentations. See [NOTICE](NOTICE).

## Authorship

The animation, its design and choreography, and the narration script are by
Aaron Dunbrack. Much of the code was written with the help of an AI coding
assistant (Claude, by Anthropic), working from the author's detailed
direction and revised by the author over many iterations of reviewing the
rendered video.
