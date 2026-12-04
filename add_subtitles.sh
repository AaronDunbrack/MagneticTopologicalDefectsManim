#!/usr/bin/env bash
# Embed one or more .srt subtitle files in an existing mp4 as selectable
# (soft) subtitle tracks, without re-rendering. Typically used to add a
# translation of the .srt files written by render_all.sh (see README.md).
#
# Usage:
#   ./add_subtitles.sh <input.mp4> <output.mp4> lang1:sub1.srt [lang2:sub2.srt ...]
#
# Example (English and Spanish tracks in one file, switchable in any player
# that supports mp4 soft subtitles):
#   ./add_subtitles.sh DraftVideos/fullvideo.mp4 DraftVideos/fullvideo_multi.mp4 \
#       eng:DraftVideos/fullvideo.en.srt spa:DraftVideos/fullvideo.es.srt
#
# Use ISO 639-2 language codes (eng, spa, fra, deu, jpn, zho, ...) so that
# players label the tracks correctly.

set -euo pipefail

if [[ $# -lt 3 ]]; then
    echo "Usage: $0 <input.mp4> <output.mp4> lang1:sub1.srt [lang2:sub2.srt ...]" >&2
    exit 1
fi

INPUT="$1"
OUTPUT="$2"
shift 2

if [[ ! -f "$INPUT" ]]; then
    echo "Input video not found: $INPUT" >&2
    exit 1
fi

FFMPEG_ARGS=(-y -v error -i "$INPUT")
# The "?" makes each map optional: the animations have no audio track.
MAPS=(-map 0:v? -map 0:a?)
META=()
track=0
for pair in "$@"; do
    lang="${pair%%:*}"
    srt_path="${pair#*:}"
    if [[ -z "$lang" || -z "$srt_path" || "$lang" == "$pair" ]]; then
        echo "Bad argument '$pair': expected lang:path.srt" >&2
        exit 1
    fi
    if [[ ! -f "$srt_path" ]]; then
        echo "Subtitle file not found: $srt_path" >&2
        exit 1
    fi
    FFMPEG_ARGS+=(-i "$srt_path")
    track=$((track + 1))
    MAPS+=(-map "$track")
    META+=(-metadata:s:s:"$((track - 1))" "language=$lang")
done

ffmpeg "${FFMPEG_ARGS[@]}" "${MAPS[@]}" -c:v copy -c:a copy -c:s mov_text "${META[@]}" "$OUTPUT"

echo "Wrote $OUTPUT with $track subtitle track(s)."
