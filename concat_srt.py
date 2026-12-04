#!/usr/bin/env python3
"""Concatenate several .srt subtitle files into one, shifting each by a time
offset (in seconds) so that the result lines up with a video made by
concatenating the corresponding clips. render_all.sh uses it to combine the
per-scene subtitles into one file for fullvideo.mp4.

Usage:
    concat_srt.py OUTPUT.srt scene1.srt:OFFSET1 [scene2.srt:OFFSET2 ...]

An entry whose .srt file does not exist is skipped. If there are no
subtitles at all, OUTPUT.srt is not created.
"""
import datetime
import sys

import srt


def main():
    if len(sys.argv) < 3:
        print(__doc__, file=sys.stderr)
        sys.exit(1)

    out_path = sys.argv[1]
    subtitles = []
    for arg in sys.argv[2:]:
        path, _, offset_str = arg.rpartition(":")
        offset = datetime.timedelta(seconds=float(offset_str))
        try:
            with open(path, encoding="utf-8") as f:
                content = f.read()
        except FileNotFoundError:
            continue
        for sub in srt.parse(content):
            subtitles.append(srt.Subtitle(
                index=0,
                start=sub.start + offset,
                end=sub.end + offset,
                content=sub.content,
            ))

    if not subtitles:
        return

    subtitles.sort(key=lambda s: s.start)
    for i, sub in enumerate(subtitles, start=1):
        sub.index = i

    with open(out_path, "w", encoding="utf-8") as f:
        f.write(srt.compose(subtitles))


if __name__ == "__main__":
    main()
