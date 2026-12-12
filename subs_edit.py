"""Subtitle editing for VocalSwap AI.

Replaces the target word or phrase (and any spelling variants) inside SRT text, optionally shifts
timestamps, and rebuilds the output video's subtitle tracks (external SRT files added as tracks,
embedded text tracks edited in place). Pure Python apart from the ffmpeg/ffprobe calls, so it can
be imported and tested without the AI stack.
"""
import difflib
import json
import os
import re
import subprocess
import unicodedata

TEXT_CODECS = {"subrip", "srt", "ass", "ssa", "mov_text", "webvtt", "text"}

_TS = re.compile(r"(\d+):(\d{2}):(\d{2})[,.](\d{1,3})")
_TIMING = re.compile(r"^(\s*)(\d+:\d{2}:\d{2}[,.]\d{1,3})(\s*-->\s*)(\d+:\d{2}:\d{2}[,.]\d{1,3})(.*)$")
_TAG = r"(?:<[^>]*>|\{[^}]*\})"
_WORD = r"[^\W\d_]+(?:['’][^\W\d_]+)*"


def parse_target_variants(text):
    """Reads the variants of a target from the text of a target file.

    Args:
        text: file content, one variant per line; blank lines and lines starting with '#' are ignored.
    Returns: list of unique variants in file order; the first one is the canonical target
        (empty list if the file holds none).
    """
    out = []
    for line in text.replace("﻿", "").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and line not in out:
            out.append(line)
    return out


def _phonetic(word):
    """Rough phonetic key; uses VocalSwapAI._phonetic when importable, else an identical local copy."""
    try:
        from vocal_swap import VocalSwapAI
        return VocalSwapAI._phonetic(word)
    except Exception:
        w = "".join(c for c in unicodedata.normalize("NFD", word.lower()) if unicodedata.category(c) != "Mn")
        for a, b in (("ph", "f"), ("qu", "k"), ("ce", "se"), ("ci", "si"), ("c", "k"), ("z", "s"), ("v", "b"),
                     ("y", "i"), ("h", ""), ("ll", "i"), ("ai", "e"), ("ei", "e")):
            w = w.replace(a, b)
        return re.sub(r"(.)\1+", r"\1", w)


def _ts_to_ms(ts):
    """Converts 'HH:MM:SS,mmm' (or '.') to integer milliseconds."""
    h, m, s, f = _TS.match(ts).groups()
    return ((int(h) * 60 + int(m)) * 60 + int(s)) * 1000 + int(f.ljust(3, "0"))


def _ms_to_ts(ms):
    """Formats integer milliseconds (clamped at 0) as 'HH:MM:SS,mmm'."""
    ms = max(0, int(ms))
    return "%02d:%02d:%02d,%03d" % (ms // 3600000, ms % 3600000 // 60000, ms % 60000 // 1000, ms % 1000)


def _match_case(plain, replacement):
    """Applies the capitalisation of the matched text to the replacement.

    ALL CAPS -> upper, Capitalised -> first letter upper, otherwise lower case.
    """
    letters = [c for c in plain if c.isalpha()]
    if not letters:
        return replacement
    if len(letters) > 1 and all(c.isupper() for c in letters):
        return replacement.upper()
    if letters[0].isupper():
        return replacement[:1].upper() + replacement[1:]
    return replacement.lower()


def _variant_regex(variants):
    """Builds the regex alternation for the variants (longest first, words joined by whitespace or tags)."""
    parts = []
    for v in sorted(variants, key=len, reverse=True):
        words = [re.escape(w) for w in v.split()]
        if words:
            parts.append(r"(?<!\w)" + (r"(?:\s|" + _TAG + r")+").join(words) + r"(?!\w)")
    return "|".join(parts)


def edit_text(text, variants, replacement, phonetic_threshold=None):
    """Replaces every variant inside one cue text, leaving markup tags untouched.

    Args:
        text: cue text (may contain <i>, <font ...> or {\\an8} tags and line breaks).
        variants: strings to replace (single words or phrases), matched case-insensitively.
        replacement: new text; its case follows each match.
        phonetic_threshold: if set (0-1), single-word variants also match words of length >= 4
            that sound alike (similarity of the phonetic keys >= threshold).
    Returns: (new_text, number_of_replacements).
    """
    variants = [v for v in variants if v and v.strip()]
    if not variants:
        return text, 0
    single = [v.strip() for v in variants if len(v.split()) == 1]
    keys = [_phonetic(re.sub(r"^\W+|\W+$", "", v.lower())) for v in single]
    pattern = _TAG + "|(?P<m>" + _variant_regex(variants) + ")"
    if phonetic_threshold is not None and single:
        pattern += "|(?P<w>" + _WORD + ")"
    count = 0

    def sub(mo):
        """Regex callback: replaces variant matches and sound-alike words, passes tags through."""
        nonlocal count
        if mo.group("m"):
            plain = re.sub(_TAG, "", mo.group("m"))
        elif mo.groupdict().get("w") and len(mo.group("w")) >= 4:
            plain = mo.group("w")
            pk = _phonetic(plain)
            if not any(difflib.SequenceMatcher(None, pk, k).ratio() >= phonetic_threshold for k in keys):
                return mo.group(0)
        else:
            return mo.group(0)
        count += 1
        return _match_case(plain, replacement)

    return re.sub(pattern, sub, text, flags=re.IGNORECASE), count


def edit_srt(text, variants, replacement, offset_s=0.0, phonetic_threshold=None):
    """Edits an SRT document: shifts timestamps and replaces the target variants in cue text.

    Args:
        text: SRT content (BOM and CRLF are accepted and preserved).
        variants: list of strings to replace (multi-word phrases allowed).
        replacement: new text; case-preserving (ALL CAPS, Capitalised, lower).
        offset_s: seconds added to every cue time (may be negative; clamped at 0).
        phonetic_threshold: optional 0-1 similarity for matching spelling variants of single words.
    Returns: (new_text, number_of_replacements). Cue numbers, blank lines and tags are kept.
    """
    bom = text.startswith("﻿")
    body = text.lstrip("﻿")
    crlf = "\r\n" in body
    lines = body.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    shift = int(round(offset_s * 1000))
    out, buf, total, in_cue = [], [], 0, False

    def flush():
        """Edits the buffered text lines of the current cue and appends them to the output."""
        nonlocal buf, total
        if buf:
            new, n = edit_text("\n".join(buf), variants, replacement, phonetic_threshold)
            total += n
            out.extend(new.split("\n"))
            buf = []

    for line in lines:
        mo = _TIMING.match(line)
        if mo and not in_cue:
            pre, a, mid, b, rest = mo.groups()
            out.append(pre + _ms_to_ts(_ts_to_ms(a) + shift) + mid + _ms_to_ts(_ts_to_ms(b) + shift) + rest)
            in_cue = True
        elif in_cue and line.strip():
            buf.append(line)
        else:
            flush()
            in_cue = False
            out.append(line)
    flush()
    res = "\n".join(out)
    if crlf:
        res = res.replace("\n", "\r\n")
    return ("﻿" if bom else "") + res, total


def parse_edit_spec(spec):
    """Parses '--edit-subs FILE[:LANG[:TITLE]]' into (path, language or None, title or None)."""
    parts = spec.split(":", 2)
    path = parts[0]
    lang = parts[1] if len(parts) > 1 and parts[1] else None
    title = parts[2] if len(parts) > 2 and parts[2] else None
    return path, lang, title


def _read_text(path):
    """Reads a subtitle file as UTF-8 (BOM kept), falling back to cp1252."""
    with open(path, "rb") as f:
        raw = f.read()
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("cp1252")


def edit_srt_file(src, dst, variants, replacement, offset_s=0.0, phonetic_threshold=None):
    """Edits the SRT file `src` into `dst` (UTF-8). Returns the number of replacements."""
    new, n = edit_srt(_read_text(src), variants, replacement, offset_s, phonetic_threshold)
    with open(dst, "w", encoding="utf-8", newline="") as f:
        f.write(new)
    return n


def probe_subtitle_streams(video_path):
    """Lists subtitle streams of a file.

    Returns: list of dicts (codec_name, language, title, default, forced, text) in subtitle-stream
    order (index i is ffmpeg's 0:s:i); `text` is True for subrip/ass/mov_text style tracks.
    """
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "s", "-show_entries",
                          "stream=codec_name:stream_tags=language,title:stream_disposition=default,forced",
                          "-of", "json", video_path], capture_output=True, text=True, check=True).stdout
    res = []
    for s in json.loads(out).get("streams", []):
        tags, disp = s.get("tags", {}), s.get("disposition", {})
        res.append({"codec_name": s.get("codec_name"), "language": tags.get("language"), "title": tags.get("title"),
                    "default": bool(disp.get("default")), "forced": bool(disp.get("forced")),
                    "text": s.get("codec_name") in TEXT_CODECS})
    return res


def build_subtitle_output(base_video, original_video, output_path, variants, replacement, work_dir,
                          external=(), edit_embedded=False, external_offset=0.0, phonetic_threshold=None):
    """Writes the final video with edited subtitle tracks.

    Args:
        base_video: video with the new audio (its subtitle tracks are kept unless edit_embedded).
        original_video: the input video (source of embedded subtitle tracks to edit).
        output_path: final file (MP4/MOV get mov_text, WebM gets WebVTT, Matroska and the rest get SRT).
        variants, replacement, phonetic_threshold: see edit_srt.
        work_dir: scratch folder for the intermediate SRT files.
        external: iterable of 'FILE[:LANG[:TITLE]]' specs to add as new tracks.
        edit_embedded: edit every text-based subtitle track of original_video and use those in place
            of the base video's own (same language, title and disposition); bitmap tracks are copied.
        external_offset: seconds added to the external files' timestamps.
    Returns: list of {"track", "replacements"} (and "warning" for tracks that could not be edited).
    The target text is never part of the result.
    """
    os.makedirs(work_dir, exist_ok=True)
    report, new_files = [], []
    ext = os.path.splitext(output_path)[1].lower()
    scodec = "mov_text" if ext in (".mp4", ".m4v", ".mov") else ("webvtt" if ext == ".webm" else "srt")
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", base_video]
    maps = ["-map", "0:v?", "-map", "0:a?", "-map", "0:t?"]
    n_in, meta = 1, []   # meta entries: (language, title, default, forced, edited)
    if edit_embedded:
        cmd += ["-i", original_video]
        orig_in = n_in
        n_in += 1
        for k, st in enumerate(probe_subtitle_streams(original_video)):
            label = f"embedded #{k + 1} ({st['language'] or 'und'}" + (f", {st['title']}" if st["title"] else "") + ")"
            if not st["text"]:
                maps += ["-map", f"{orig_in}:s:{k}"]
                meta.append((st, False))
                report.append({"track": label, "replacements": 0,
                               "warning": f"bitmap subtitle ({st['codec_name']}) copied but could not be edited"})
                print(f"Warning: {label} is a bitmap subtitle and could not be edited; copied as is.")
                continue
            raw = os.path.join(work_dir, f"embedded_{k}_raw.srt")
            dst = os.path.join(work_dir, f"embedded_{k}.srt")
            subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", original_video, "-map", f"0:s:{k}",
                            "-c:s", "srt", raw], check=True)
            n = edit_srt_file(raw, dst, variants, replacement, 0.0, phonetic_threshold)
            os.remove(raw)
            cmd += ["-i", dst]
            maps += ["-map", f"{n_in}:0"]
            n_in += 1
            meta.append((st, True))
            report.append({"track": label, "replacements": n})
    else:
        maps += ["-map", "0:s?"]
        base_n = len(probe_subtitle_streams(base_video))
        meta += [(None, False)] * base_n
    for spec in external:
        path, lang, title = parse_edit_spec(spec)
        dst = os.path.join(work_dir, f"external_{len(new_files)}.srt")
        n = edit_srt_file(path, dst, variants, replacement, external_offset, phonetic_threshold)
        new_files.append(dst)
        cmd += ["-i", dst]
        maps += ["-map", f"{n_in}:0"]
        n_in += 1
        meta.append(({"language": lang, "title": title, "default": False, "forced": False}, True))
        report.append({"track": f"external {os.path.basename(path)} ({lang or 'und'}"
                                + (f", {title}" if title else "") + ")", "replacements": n})
    cmd += maps + ["-map_metadata", "0", "-map_chapters", "0", "-c", "copy"]
    for i, (st, edited) in enumerate(meta):
        if st is None:
            continue
        if edited:
            cmd += [f"-c:s:{i}", scodec]
        for tag in ("language", "title"):
            if st.get(tag):
                cmd += [f"-metadata:s:s:{i}", f"{tag}={st[tag]}"]
        flags = "+".join(f for f, on in (("default", st.get("default")), ("forced", st.get("forced"))) if on)
        cmd += [f"-disposition:s:{i}", flags or "0"]
    cmd.append(output_path)
    subprocess.run(cmd, check=True)
    return report


def add_to_report(report_path, entries):
    """Adds the per-track subtitle replacement counts to an existing JSON report (no-op without a path)."""
    if not report_path or not os.path.exists(report_path):
        return
    with open(report_path) as f:
        data = json.load(f)
    data["subtitle_edits"] = entries
    with open(report_path, "w") as f:
        json.dump(data, f, indent=1, default=str)
