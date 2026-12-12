"""Surround (5.1 / 7.1) support for VocalSwap AI.

A multichannel track is edited through its dialogue (centre, FC) channel only:

1. ``extract_centre`` writes FC as a mono WAV at the native rate, plus a stereo 44.1 kHz copy
   (FC duplicated to both sides) that the normal pipeline (Demucs, Whisper, XTTS) analyses.
2. ``extract_native_pcm`` decodes the whole multichannel track to raw 16-bit PCM.
3. ``splice_centre`` copies that PCM and, only inside the changed windows, crossfades the
   processed centre in (and optionally ducks FL/FR). Every sample outside the windows, and every
   untouched channel inside them, stays bit-identical.
4. ``remux_replace_surround`` re-encodes only the edited track with its original codec (or the
   closest one ffmpeg can encode), layout and sample rate, and stream-copies everything else.

Raw PCM is used instead of WAV because a feature-length 7.1 track exceeds the 4 GB RIFF limit.
Only numpy and the ffmpeg/ffprobe binaries are required; scipy is used for resampling if present.
"""
import json
import os
import shutil
import subprocess
import wave

import numpy as np

# ffmpeg's native channel order for the layouts this module edits (decoded PCM uses this order).
LAYOUTS = {
    "3.0": ["FL", "FR", "FC"],
    "3.1": ["FL", "FR", "FC", "LFE"],
    "4.0": ["FL", "FR", "FC", "BC"],
    "4.1": ["FL", "FR", "FC", "LFE", "BC"],
    "5.0": ["FL", "FR", "FC", "BL", "BR"],
    "5.0(side)": ["FL", "FR", "FC", "SL", "SR"],
    "5.1": ["FL", "FR", "FC", "LFE", "BL", "BR"],
    "5.1(side)": ["FL", "FR", "FC", "LFE", "SL", "SR"],
    "6.1": ["FL", "FR", "FC", "LFE", "BC", "SL", "SR"],
    "7.1": ["FL", "FR", "FC", "LFE", "BL", "BR", "SL", "SR"],
    "7.1(wide)": ["FL", "FR", "FC", "LFE", "BL", "BR", "FLC", "FRC"],
    "7.1(wide-side)": ["FL", "FR", "FC", "LFE", "FLC", "FRC", "SL", "SR"],
    # Layouts without a centre channel: recognised so they are refused, not guessed.
    "2.1": ["FL", "FR", "LFE"],
    "3.0(back)": ["FL", "FR", "BC"],
    "quad": ["FL", "FR", "BL", "BR"],
    "quad(side)": ["FL", "FR", "SL", "SR"],
}
# Layout ffmpeg assumes for a channel count when the stream does not declare one.
DEFAULT_LAYOUT = {3: "3.0", 4: "4.0", 5: "5.0", 6: "5.1", 7: "6.1", 8: "7.1"}

# Bit-rate floors/caps (bits per second) for the re-encoded track.
AC3_MIN, AC3_MAX = 448000, 640000
EAC3_MIN, EAC3_MAX = 640000, 1536000
AAC51_MIN, AAC71_MIN, AAC_MAX_PER_CH = 384000, 768000, 256000


def probe_track(video_path, index):
    """Describes one audio stream of a file, with what surround editing needs.

    Args:
        video_path: media file.
        index: audio stream index (ffmpeg 0:a:N).
    Returns: dict with codec_name, profile, channels, channel_layout (ffmpeg name; the default
        for the channel count if the stream declares none), layout_guessed (bool), channel_names
        (list in decoded order; generic "c0".. names for an unrecognised layout), sample_rate, bit_rate (int or None), language, title and
        disposition (dict flag -> 0/1).
    """
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", f"a:{index}", "-show_entries",
         "stream=codec_name,profile,channels,channel_layout,sample_rate,bit_rate:stream_tags:stream_disposition",
         "-of", "json", video_path], capture_output=True, text=True, check=True).stdout
    streams = json.loads(out).get("streams", [])
    if not streams:
        raise ValueError(f"No audio stream a:{index} in {video_path}")
    s = streams[0]
    tags = {k.lower(): v for k, v in s.get("tags", {}).items()}
    ch = int(s.get("channels", 2))
    layout = s.get("channel_layout")
    guessed = not layout or layout == "unknown"
    if guessed:
        layout = DEFAULT_LAYOUT.get(ch, layout)
    br = s.get("bit_rate") or tags.get("bps")
    return {"codec_name": s.get("codec_name"), "profile": s.get("profile"), "channels": ch,
            "channel_layout": layout, "layout_guessed": guessed,
            "channel_names": channel_names(layout, ch), "sample_rate": int(s.get("sample_rate", 48000)),
            "bit_rate": int(br) if br and str(br).isdigit() else None,
            "language": tags.get("language"), "title": tags.get("title"),
            "disposition": s.get("disposition", {})}


def channel_names(layout, channels):
    """Returns the channel names of a layout in ffmpeg's decoded order.

    Args: ffmpeg layout name and channel count. Unknown layouts get generic names "c0".."cN".
    Returns: list of str, one per channel.
    """
    names = LAYOUTS.get(layout)
    if names and len(names) == channels:
        return list(names)
    return [f"c{k}" for k in range(channels)]


def centre_index(info):
    """Index of the dialogue (FC) channel of a probed track.

    Args: dict from probe_track.
    Returns: int. Raises ValueError for layouts without a centre channel (e.g. quad).
    """
    names = info["channel_names"]
    if "FC" in names:
        return names.index("FC")
    if names[0] == "c0" and info["channels"] >= 3:
        return 2  # undeclared layout: WAVE/SMPTE order puts the centre third
    raise ValueError(f"Layout {info['channel_layout']} has no centre channel; use --surround downmix")


def extract_centre(video_path, index, info, centre_path, analysis_path, reuse=True):
    """Extracts the centre channel for analysis.

    Writes centre_path (mono 16-bit WAV at the track's native rate) and analysis_path (the
    same channel duplicated to stereo, 44.1 kHz, the format extract_audio produces, so Demucs
    and the rest of the pipeline run unchanged on it).
    Args: media file, audio stream index, probe_track dict, the two output paths, reuse
        (skip files that already exist).
    Returns: (centre_path, analysis_path).
    """
    fc = centre_index(info)
    if not (reuse and os.path.exists(centre_path)):
        print(f"Extracting the centre channel (FC, channel {fc} of {info['channel_layout']}) of track {index}...")
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", video_path, "-map", f"0:a:{index}",
                        "-af", f"pan=mono|c0=c{fc}", "-c:a", "pcm_s16le", "-ar", str(info["sample_rate"]),
                        centre_path], check=True)
    if not (reuse and os.path.exists(analysis_path)):
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", centre_path, "-ac", "2", "-ar", "44100",
                        "-c:a", "pcm_s16le", analysis_path], check=True)
    return centre_path, analysis_path


def extract_native_pcm(video_path, index, info, raw_path, reuse=True):
    """Decodes the whole multichannel track to raw interleaved s16le PCM at its native rate.

    Args: media file, audio stream index, probe_track dict, output path, reuse.
    Returns: raw_path. Channel order is ffmpeg's decoded order (info["channel_names"]).
    """
    if not (reuse and os.path.exists(raw_path)):
        print(f"Decoding the full {info['channel_layout']} track {index} to PCM...")
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", video_path, "-map", f"0:a:{index}",
                        "-ac", str(info["channels"]), "-ar", str(info["sample_rate"]),
                        "-f", "s16le", "-c:a", "pcm_s16le", raw_path], check=True)
    return raw_path


def splice_windows(length_ms, occurrences, margin_ms=60, fade_ms=40):
    """Computes the splice windows exactly as VocalSwapAI._splice does.

    Args: track length in ms, occurrences (final start/end in seconds), margin and fade in ms.
    Each window is an occurrence +/- margin_ms, kept 2*fade_ms away from both ends of the track;
    windows closer than 3*fade_ms are merged.
    Returns: list of [start_ms, end_ms, [occurrences]].
    """
    wins = []
    for occ in sorted(occurrences, key=lambda o: o["start"]):
        a = max(2 * fade_ms, int(occ["start"] * 1000) - margin_ms)
        b = min(length_ms - 2 * fade_ms, int(occ["end"] * 1000) + margin_ms)
        if b <= a:
            continue
        if wins and a - wins[-1][1] < 3 * fade_ms:
            wins[-1][1] = max(wins[-1][1], b)
            wins[-1][2].append(occ)
        else:
            wins.append([a, b, [occ]])
    return wins


def _read_wav(path, start_s, stop_s):
    """Reads [start_s, stop_s) of a PCM WAV file as float32 in [-1, 1].

    Uses soundfile when installed, otherwise the standard wave module (8/16/24/32-bit PCM).
    Returns: (array of shape (frames, channels), sample_rate).
    """
    try:
        import soundfile as sf
        sr = sf.info(path).samplerate
        y, _ = sf.read(path, start=max(0, int(start_s * sr)), stop=int(stop_s * sr), dtype="float32", always_2d=True)
        return y, sr
    except ImportError:
        pass
    with wave.open(path, "rb") as w:
        sr, ch, width, total = w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes()
        a = max(0, min(total, int(start_s * sr)))
        w.setpos(a)
        raw = w.readframes(max(0, min(total, int(stop_s * sr)) - a))
    if width == 3:
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        v = (b[:, 0].astype(np.int32) | (b[:, 1].astype(np.int32) << 8) | (b[:, 2].astype(np.int32) << 16))
        v = np.where(v >= 1 << 23, v - (1 << 24), v).astype(np.float32) / float(1 << 23)
    elif width == 1:
        v = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        dt = {2: "<i2", 4: "<i4"}[width]
        v = np.frombuffer(raw, dtype=dt).astype(np.float32) / float(1 << (8 * width - 1))
    return v.reshape(-1, ch), sr


def _resample(x, sr_in, sr_out):
    """Resamples a 1-D float signal from sr_in to sr_out.

    Uses scipy's polyphase resampler when available, otherwise an FFT resampler in numpy
    (fine for the short windows this module handles).
    Returns: float32 array of round(len(x) * sr_out / sr_in) samples.
    """
    if sr_in == sr_out:
        return x.astype(np.float32)
    n_out = int(round(len(x) * sr_out / sr_in))
    try:
        from math import gcd
        from scipy.signal import resample_poly
        g = gcd(int(sr_in), int(sr_out))
        y = resample_poly(x, sr_out // g, sr_in // g)
    except ImportError:
        X = np.fft.rfft(x)
        n_bins = n_out // 2 + 1
        Y = np.zeros(n_bins, dtype=complex)
        k = min(n_bins, len(X))
        Y[:k] = X[:k]
        y = np.fft.irfft(Y, n_out) * (n_out / max(1, len(x)))
    y = np.asarray(y, dtype=np.float32)
    if len(y) < n_out:
        y = np.pad(y, (0, n_out - len(y)))
    return y[:n_out]


def splice_centre(raw_path, info, processed_path, occurrences, out_raw_path, bleed="keep", duck_db=12.0,
                  margin_ms=60, fade_ms=40, pad_s=0.1):
    """Writes a copy of the multichannel PCM with the processed centre spliced into the changed windows.

    Args:
        raw_path: original track as raw s16le PCM (extract_native_pcm).
        info: probe_track dict (channels, sample_rate, channel_names).
        processed_path: processed centre WAV from VocalSwapAI.process_audio (any rate, mono or
            stereo; stereo is folded to mono by averaging, since both sides carry the same FC).
        occurrences: occurrences with final start/end; each gets occ["splice_window"] like _splice.
        out_raw_path: destination raw s16le PCM, same length, rate and channel count.
        bleed: "keep" leaves every channel except FC untouched; "duck" also attenuates FL/FR by
            duck_db inside each window (same crossfades), masking the original word bleeding
            into the front speakers.
        margin_ms, fade_ms: window margin and crossfade length, as in VocalSwapAI._splice.
        pad_s: extra processed audio read on each side of a window so resampling has no edge effects.
    Returns: dict with layout, centre channel, touched_channels, windows [[start_s, end_s], ...],
        bleed mode and duck_db. Samples outside the windows, and untouched channels inside them,
        are bit-identical to the input.
    """
    ch, sr = info["channels"], info["sample_rate"]
    names = info["channel_names"]
    fc = centre_index(info)
    frame_bytes = 2 * ch
    size = os.path.getsize(raw_path)
    if size % frame_bytes:
        raise ValueError(f"{raw_path}: size {size} is not a whole number of {ch}-channel frames")
    frames = size // frame_bytes
    shutil.copyfile(raw_path, out_raw_path)
    wins = splice_windows(frames * 1000 // sr, occurrences, margin_ms, fade_ms)
    fronts = [k for k, n in enumerate(names) if n in ("FL", "FR")] if bleed == "duck" else []
    if bleed == "duck" and not fronts:
        print("  [Surround] no FL/FR channels in this layout; nothing to duck")
    gain = 10.0 ** (-abs(duck_db) / 20.0)
    report = {"layout": info["channel_layout"], "channels": ch, "centre_channel": names[fc],
              "bleed": bleed, "duck_db": abs(duck_db) if fronts else 0.0, "windows": [],
              "touched_channels": []}
    if not wins or frames == 0:
        return report
    pcm = np.memmap(out_raw_path, dtype="<i2", mode="r+", shape=(frames, ch))
    f = fade_ms * sr // 1000
    for a_ms, b_ms, occs in wins:
        n0, n1 = a_ms * sr // 1000 - f, b_ms * sr // 1000 + f  # span incl. both crossfades
        n = n1 - n0
        t0 = n0 / sr
        y, psr = _read_wav(processed_path, max(0.0, t0 - pad_s), n1 / sr + pad_s)
        y = y.mean(axis=1)
        p0 = max(0, int(max(0.0, t0 - pad_s) * psr))
        y = _resample(y, psr, sr)
        off = int(round(n0 - p0 * sr / psr))
        seg = y[off:off + n] if off >= 0 else np.concatenate([np.zeros(-off, np.float32), y[:n + off]])
        if len(seg) < n:
            seg = np.pad(seg, (0, n - len(seg)))
        w = np.ones(n, dtype=np.float32)  # 0 = original, 1 = processed
        ramp = np.linspace(0.0, 1.0, f + 2, dtype=np.float32)[1:-1]
        w[:f], w[n - f:] = ramp, ramp[::-1]
        block = pcm[n0:n1].astype(np.float32)
        block[:, fc] = block[:, fc] * (1.0 - w) + seg * 32768.0 * w
        for k in fronts:
            block[:, k] *= 1.0 - w * (1.0 - gain)
        touched = [fc] + fronts
        pcm[n0:n1, touched] = np.clip(np.round(block[:, touched]), -32768, 32767).astype("<i2")
        report["windows"].append([a_ms / 1000.0, b_ms / 1000.0])
        for occ in occs:
            occ["splice_window"] = [a_ms / 1000.0, b_ms / 1000.0]
    pcm.flush()
    del pcm
    report["touched_channels"] = [names[fc]] + [names[k] for k in fronts]
    assert os.path.getsize(out_raw_path) == size
    print(f"  [Surround] {len(wins)} window(s) spliced; channels touched: {', '.join(report['touched_channels'])}; "
          f"all other channels bit-identical")
    return report


def read_dialnorm(video_path, index, codec):
    """Reads the dialogue-normalisation value of an AC-3 or E-AC-3 stream.

    Copies the first frames of the stream out with ffmpeg and parses the bitstream header.
    Args: media file, audio stream index, codec name ("ac3" or "eac3").
    Returns: dialnorm in dB as ffmpeg's -dialnorm expects (-31..-1), or None if unreadable.
    """
    if codec not in ("ac3", "eac3"):
        return None
    try:
        data = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", video_path, "-map", f"0:a:{index}",
                               "-c", "copy", "-t", "0.5", "-f", codec, "-"], capture_output=True, check=True,
                              timeout=120).stdout
    except Exception:
        return None
    pos = data.find(b"\x0b\x77")
    if pos < 0 or len(data) < pos + 8:
        return None
    bits = int.from_bytes(data[pos:pos + 8], "big")

    def take(start, n):
        """Returns n bits starting at bit `start` of the 64-bit header window."""
        return (bits >> (64 - start - n)) & ((1 << n) - 1)

    # bsid sits at bit 40 in both syntaxes, which is how the two are told apart.
    if take(40, 5) > 10:  # E-AC-3: strmtyp, substreamid, frmsiz, fscod, numblkscod, acmod, lfeon, bsid, dialnorm
        dn = take(45, 5)
    else:  # AC-3: crc1, fscod, frmsizecod, bsid, bsmod, acmod, [cmixlev], [surmixlev], [dsurmod], lfeon, dialnorm
        p = 40 + 5 + 3
        acmod = take(p, 3)
        p += 3
        if acmod & 1 and acmod != 1:
            p += 2
        if acmod & 4:
            p += 2
        if acmod == 2:
            p += 2
        p += 1
        dn = take(p, 5)
    return -dn if dn else -31


def plan_encoder(info):
    """Chooses how the edited surround track is re-encoded.

    AC-3 -> ac3 (448k..640k), E-AC-3 -> eac3 (640k..1536k), AAC -> aac (>= 384k for 5.1, >= 768k
    for 7.1, the source rate if higher, at most 256k per channel), FLAC/PCM -> the same lossless codec. DTS, TrueHD and anything else ffmpeg cannot encode
    reliably -> E-AC-3 640k. ffmpeg's AC-3/E-AC-3 encoders stop at 5.1 (and silently downmix
    anything wider), so a 7.1 track that would need them goes to AAC 7.1 768k instead.
    Args: probe_track dict.
    Returns: dict with encoder, bit_rate (int or None for lossless), codec_name of the result and
        note (str, empty when the original codec is kept).
    """
    codec, ch = info["codec_name"], info["channels"]
    src = info.get("bit_rate") or 0
    if codec in ("flac",) or (codec or "").startswith("pcm_"):
        return {"encoder": codec, "bit_rate": None, "codec_name": codec, "note": ""}
    if codec == "aac":
        return {"encoder": "aac", "bit_rate": min(max(src, AAC71_MIN if ch > 6 else AAC51_MIN), AAC_MAX_PER_CH * ch),
                "codec_name": "aac", "note": ""}
    if ch <= 6:
        if codec == "ac3":
            return {"encoder": "ac3", "bit_rate": min(max(src, AC3_MIN), AC3_MAX), "codec_name": "ac3", "note": ""}
        if codec == "eac3":
            return {"encoder": "eac3", "bit_rate": min(max(src, EAC3_MIN), EAC3_MAX), "codec_name": "eac3", "note": ""}
        why = ("ffmpeg's DTS encoder is experimental" if codec == "dts" else f"ffmpeg cannot re-encode {codec} reliably")
        return {"encoder": "eac3", "bit_rate": EAC3_MIN, "codec_name": "eac3",
                "note": f"{codec} re-encoded as E-AC-3 {EAC3_MIN // 1000}k ({why})"}
    return {"encoder": "aac", "bit_rate": AAC71_MIN, "codec_name": "aac",
            "note": f"{codec} {info['channel_layout']} re-encoded as AAC {AAC71_MIN // 1000}k "
                    f"(ffmpeg's AC-3/E-AC-3 encoders support at most 5.1)"}


DISPOSITION_FLAGS = ("default", "dub", "original", "comment", "forced", "hearing_impaired",
                     "visual_impaired", "clean_effects", "descriptions")


def _disposition_arg(disp):
    """Turns an ffprobe disposition dict into an ffmpeg -disposition value ("0" when none set)."""
    flags = [k for k in DISPOSITION_FLAGS if disp.get(k)]
    return "+".join(flags) if flags else "0"


def remux_replace_surround(video_path, raw_path, index, info, output_path):
    """Writes a copy of the media file where one surround audio track is replaced.

    Video, the other audio tracks, subtitles and attachments are stream-copied. The new track is
    read from raw s16le PCM, given the original channel layout and sample rate, encoded as
    plan_encoder decides, keeps its language, title and disposition, and (AC-3/E-AC-3 output)
    the original dialnorm when it could be read.
    Args: original media, raw PCM of the edited track, audio stream index, probe_track dict,
        output path.
    Returns: dict describing the encode (encoder, bit_rate, dialnorm, note).
    """
    plan = plan_encoder(info)
    n_audio = len(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream=index",
                                  "-of", "csv=p=0", video_path], capture_output=True, text=True,
                                 check=True).stdout.split())
    dispositions = []
    for k in range(n_audio):
        d = json.loads(subprocess.run(["ffprobe", "-v", "error", "-select_streams", f"a:{k}", "-show_entries",
                                       "stream_disposition", "-of", "json", video_path], capture_output=True,
                                      text=True, check=True).stdout).get("streams", [{}])
        dispositions.append(d[0].get("disposition", {}) if d else {})
    dialnorm = read_dialnorm(video_path, index, info["codec_name"]) if plan["codec_name"] in ("ac3", "eac3") else None
    layout = info["channel_layout"]
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", video_path,
           "-f", "s16le", "-ar", str(info["sample_rate"]), "-ac", str(info["channels"]), "-i", raw_path,
           "-filter_complex", f"[1:a]channelmap=channel_layout={layout}[edited]", "-map", "0:v?"]
    for k in range(n_audio):
        cmd += ["-map", "[edited]" if k == index else f"0:a:{k}"]
    cmd += ["-map", "0:s?", "-map", "0:t?", "-map_metadata", "0", "-c", "copy",
            f"-c:a:{index}", plan["encoder"], f"-ar:a:{index}", str(info["sample_rate"]),
            f"-ac:a:{index}", str(info["channels"])]
    if plan["bit_rate"]:
        cmd += [f"-b:a:{index}", str(plan["bit_rate"])]
    if dialnorm is not None:
        cmd += [f"-dialnorm:a:{index}", str(dialnorm)]
    for k in range(n_audio):
        cmd += [f"-disposition:a:{k}", _disposition_arg(dispositions[k])]
    for tag in ("language", "title"):
        if info.get(tag):
            cmd += [f"-metadata:s:a:{index}", f"{tag}={info[tag]}"]
    cmd += ["-cues_to_front", "1", output_path] if output_path.endswith(".mkv") else [output_path]
    print(f"Remuxing: replacing surround track {index} ({info['codec_name']} {layout}, {info['sample_rate']} Hz) "
          f"with {plan['encoder']}" + (f" {plan['bit_rate'] // 1000}k" if plan["bit_rate"] else "")
          + (f", dialnorm {dialnorm} dB" if dialnorm is not None else ""))
    if plan["note"]:
        print(f"  [Surround] NOTE: {plan['note']}")
    if info["codec_name"] in ("ac3", "eac3") and dialnorm is None:
        print("  [Surround] dialnorm of the original could not be read; encoder default (-31 dB) used")
    subprocess.run(cmd, check=True)
    return {"encoder": plan["encoder"], "bit_rate": plan["bit_rate"], "dialnorm": dialnorm, "note": plan["note"],
            "source_codec": info["codec_name"], "source_profile": info.get("profile")}


def add_to_report(report_path, surround_report):
    """Adds a "surround" section to the JSON report written by VocalSwapAI.process_audio.

    Args: report path (None: no-op) and the dict to store. The occurrences' splice windows set by
    splice_centre are not re-written here; they are in surround_report["windows"].
    """
    if not report_path or not os.path.exists(report_path):
        return
    with open(report_path) as f:
        data = json.load(f)
    data["surround"] = surround_report
    with open(report_path, "w") as f:
        json.dump(data, f, indent=1, default=str)
