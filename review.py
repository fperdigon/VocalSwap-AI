"""Offline before/after review page for VocalSwap AI.

Cuts short MP3 clips of the original and edited audio around every handled occurrence and writes an
index.html (no external resources) with two players per row.
"""
import html
import os
import subprocess

_CSS = ("body{font-family:sans-serif;margin:2em auto;max-width:56em;padding:0 1em;color:#222}"
        "table{border-collapse:collapse;width:100%}th,td{border-bottom:1px solid #ccc;padding:.5em;text-align:left;vertical-align:middle}"
        "th{background:#f2f2f2}audio{width:100%;min-width:14em}.muted{color:#a60}.take{color:#060}.original{color:#666}")


def describe_choice(choice):
    """Maps an occurrence's `choice` field to (label, kind) with kind in changed/muted/original.

    Integers (take numbers) -> 'take N'; strings mentioning silence/mute -> 'muted';
    strings starting with 'original' -> 'original'; 'best (unverified)' -> 'best take (unverified)';
    anything else (missing) -> 'replaced'.
    """
    if isinstance(choice, bool):
        return "replaced", "changed"
    if isinstance(choice, int) or (isinstance(choice, str) and choice.isdigit()):
        return f"take {int(choice)}", "changed"
    c = str(choice or "").lower()
    if c.startswith("original"):
        return "original", "original"
    if "silence" in c or "mute" in c:
        return "muted", "muted"
    if c.startswith("best"):
        return "best take (unverified)", "changed"
    return "replaced", "changed"


def fmt_time(seconds):
    """Formats seconds as m:ss."""
    s = int(max(0, seconds))
    return f"{s // 60}:{s % 60:02d}"


def _clip(src, dst, start, dur, stream=0):
    """Cuts [start, start+dur) of an audio stream into a mono MP3 (multichannel is downmixed)."""
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-ss", f"{start:.3f}", "-t", f"{dur:.3f}",
                    "-i", src, "-vn", "-map", f"0:a:{stream}", "-ac", "1", "-c:a", "libmp3lame", "-q:a", "4", dst],
                   check=True)


def export_review(original_audio, edited_audio, occurrences, out_dir, clip_s=10, original_stream=0, edited_stream=0):
    """Writes before/after clips and an offline index.html for the occurrences that were changed.

    Args:
        original_audio, edited_audio: audio (or video) files; any channel layout (downmixed to mono).
        occurrences: process_audio's list (start, end, choice); the target text is never written.
        out_dir: output folder (created).
        clip_s: clip length in seconds, centred on each occurrence.
        original_stream, edited_stream: audio stream index to use in each file.
    Returns: path of index.html. Occurrences kept as original are listed without players.
    """
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    for i, occ in enumerate(occurrences, 1):
        label, kind = describe_choice(occ.get("choice"))
        mid = (float(occ["start"]) + float(occ["end"])) / 2
        t0 = max(0.0, mid - clip_s / 2)
        cells = ""
        if kind != "original":
            try:
                for tag, src, st in (("before", original_audio, original_stream), ("after", edited_audio, edited_stream)):
                    name = f"occurrence_{i:03d}_{tag}.mp3"
                    _clip(src, os.path.join(out_dir, name), t0, clip_s, st)
                    cells += f'<td><audio controls preload="none" src="{name}"></audio></td>'
            except subprocess.CalledProcessError:
                cells = '<td colspan="2">clip could not be created</td>'
        else:
            cells = '<td colspan="2">unchanged</td>'
        rows.append(f'<tr><td>{i}</td><td>{fmt_time(mid)}</td><td class="{kind}">{html.escape(label)}</td>{cells}</tr>')
    page = ("<!DOCTYPE html>\n<html lang=\"en\"><head><meta charset=\"utf-8\"><title>VocalSwap AI review</title>"
            f"<style>{_CSS}</style></head><body><h1>Before / after review</h1>"
            f"<p>{len(rows)} occurrence(s). Each clip is {clip_s} s centred on the change; playing one pauses the others.</p>"
            "<table><thead><tr><th>#</th><th>Time</th><th>Handled as</th><th>Before</th><th>After</th></tr></thead><tbody>\n"
            + "\n".join(rows) + "\n</tbody></table>\n"
            "<script>document.addEventListener('play',function(e){document.querySelectorAll('audio').forEach(function(a){"
            "if(a!==e.target)a.pause();});},true);</script></body></html>\n")
    index = os.path.join(out_dir, "index.html")
    with open(index, "w", encoding="utf-8") as f:
        f.write(page)
    return index
