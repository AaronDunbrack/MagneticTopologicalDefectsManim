#!/usr/bin/env bash
# Render every scene and join them into one video, fullvideo.mp4.
#
# Usage:
#   ./render_all.sh draft   # Manim's -ql preset: 854x480 at 15 fps
#   ./render_all.sh final   # 1920x1080 at 30 fps
#
# Output goes in DraftVideos/ or FinalVideos/: one mp4 per scene
# (e.g. 02_Meron.mp4) and fullvideo.mp4. Each scene's captions are also
# written as an English subtitle file (.en.srt) and embedded in the mp4 as a
# selectable subtitle track; fullvideo.en.srt holds them all, with timestamps
# shifted to match fullvideo.mp4. Requires ffmpeg and the `srt` Python
# package (see README.md).

set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"

QUALITY="${1:-}"
if [[ "$QUALITY" != "draft" && "$QUALITY" != "final" ]]; then
    echo "Usage: $0 [draft|final]" >&2
    exit 1
fi

# Manim options for each quality. (Manim's -qh preset is 1920x1080 at 60 fps;
# the explicit options below give 30 fps instead.)
if [[ "$QUALITY" == "final" ]]; then
    MANIM_QUALITY=(-r 1920,1080 --fps 30)
    OUTDIR="FinalVideos"
else
    MANIM_QUALITY=(-ql)
    OUTDIR="DraftVideos"
fi

mkdir -p "$OUTDIR"

# file : Scene : output name, in the order the scenes are joined
SCENES=(
    "intro.py:IntroScene:00_Intro"
    "defects_1d.py:OneDScene:01_WindingNumber"
    "defects_2d.py:TwoDScene:02_Meron"
    "defects_2d.py:SkyrmionScene:03_Skyrmion"
    "defects_3d.py:HedgehogScene:04_Hedgehog"
    "defects_3d.py:HopfionScene:05_Hopfion"
)

CONCAT_LIST="$(mktemp)"
trap 'rm -f "$CONCAT_LIST"' EXIT

SRT_OFFSET_ARGS=()
CUM_DURATION=0

for entry in "${SCENES[@]}"; do
    IFS=':' read -r file scene outname <<< "$entry"
    echo "=== Rendering $scene from $file ==="
    manim "${MANIM_QUALITY[@]}" --disable_caching "$file" "$scene"

    # Manim names its output folder after the resolution and frame rate, and
    # an earlier render at another quality may be sitting in a different
    # folder, so take the most recently written file for this scene.
    src="$(find "media/videos/${file%.py}" -name "${scene}.mp4" -printf '%T@ %p\n' | sort -rn | head -n1 | cut -d' ' -f2-)"
    if [[ -z "$src" ]]; then
        echo "Could not find rendered output for $scene" >&2
        exit 1
    fi
    cp "$src" "$OUTDIR/${outname}.mp4"
    echo "file '$(pwd)/$OUTDIR/${outname}.mp4'" >> "$CONCAT_LIST"

    # Manim writes a same-named .srt next to the mp4 when the scene logged
    # captions. Subtitles are embedded after the concatenation step: joining
    # clips with `-c copy` only works if they all have the same streams.
    srt_src="${src%.mp4}.srt"
    if [[ -f "$srt_src" && -s "$srt_src" ]]; then
        cp "$srt_src" "$OUTDIR/${outname}.en.srt"
        SRT_OFFSET_ARGS+=("$OUTDIR/${outname}.en.srt:$CUM_DURATION")
    fi

    duration="$(ffprobe -v error -show_entries format=duration -of csv=p=0 "$OUTDIR/${outname}.mp4")"
    CUM_DURATION="$(python3 -c "print($CUM_DURATION + $duration)")"
done

echo "=== Concatenating into $OUTDIR/fullvideo.mp4 ==="
ffmpeg -y -v error -f concat -safe 0 -i "$CONCAT_LIST" -c copy "$OUTDIR/fullvideo.mp4"

if [[ ${#SRT_OFFSET_ARGS[@]} -gt 0 ]]; then
    echo "=== Embedding per-scene subtitles ==="
    for pair in "${SRT_OFFSET_ARGS[@]}"; do
        srt_path="${pair%%:*}"
        outname="$(basename "${srt_path%.en.srt}")"
        ./add_subtitles.sh "$OUTDIR/${outname}.mp4" "$OUTDIR/${outname}_subbed.mp4" "eng:$srt_path"
        mv "$OUTDIR/${outname}_subbed.mp4" "$OUTDIR/${outname}.mp4"
    done

    echo "=== Building $OUTDIR/fullvideo.en.srt ==="
    python3 concat_srt.py "$OUTDIR/fullvideo.en.srt" "${SRT_OFFSET_ARGS[@]}"
    if [[ -s "$OUTDIR/fullvideo.en.srt" ]]; then
        echo "=== Embedding subtitles into $OUTDIR/fullvideo.mp4 ==="
        ./add_subtitles.sh "$OUTDIR/fullvideo.mp4" "$OUTDIR/fullvideo_subbed.mp4" "eng:$OUTDIR/fullvideo.en.srt"
        mv "$OUTDIR/fullvideo_subbed.mp4" "$OUTDIR/fullvideo.mp4"
    fi
fi

echo "Done. The scenes and fullvideo.mp4 are in $OUTDIR/."
