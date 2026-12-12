"""Pure-Python tests for subs_edit and review (no AI stack needed; review/mux tests use ffmpeg if present)."""
import os
import shutil
import subprocess
import tempfile
import unittest

from subs_edit import edit_srt, parse_target_variants, parse_edit_spec, build_subtitle_output, probe_subtitle_streams
from review import export_review, describe_choice

SRT = "1\n00:00:01,000 --> 00:00:03,500\nHello <i>Bob</i>, BOB is here.\nbob?\n\n2\n00:01:00,250 --> 00:01:02,000\nOld Friend came by\n"


class SrtTests(unittest.TestCase):
    """Tests for edit_srt and helpers."""

    def test_case_and_tags_and_shift(self):
        """Case is preserved, tags survive, timestamps shift."""
        out, n = edit_srt(SRT, ["Bob"], "Max", offset_s=1.5)
        self.assertEqual(n, 3)
        self.assertIn("00:00:02,500 --> 00:00:05,000", out)
        self.assertIn("Hello <i>Max</i>, MAX is here.\nmax?", out)

    def test_phrase_and_tag_spanning(self):
        """Multi-word phrases match, including across a tag and a line break."""
        out, n = edit_srt(SRT.replace("Old Friend", "Old\nFriend"), ["old friend"], "new pal")
        self.assertEqual(n, 1)
        self.assertIn("New pal came by", out)
        out, n = edit_srt("1\n00:00:00,000 --> 00:00:01,000\n<i>old</i> friend\n", ["old friend"], "x")
        self.assertEqual(n, 1)

    def test_variants_bom_crlf_negative(self):
        """BOM and CRLF are preserved, offsets clamp at zero, and variants all match."""
        src = "﻿" + SRT.replace("\n", "\r\n")
        out, n = edit_srt(src, ["Robert", "Bob"], "Max", offset_s=-5)
        self.assertTrue(out.startswith("﻿1\r\n00:00:00,000 --> 00:00:00,000"))
        self.assertEqual(n, 3)

    def test_tag_attributes_untouched_and_word_boundary(self):
        """Words inside tags and inside longer words are not replaced."""
        out, n = edit_srt('1\n00:00:00,000 --> 00:00:01,000\n<font color="bob">Bobby</font> bob\n', ["bob"], "max")
        self.assertEqual(n, 1)
        self.assertIn('<font color="bob">Bobby</font> max', out)

    def test_phonetic(self):
        """Spelling variants are matched phonetically only when a threshold is given."""
        text = "1\n00:00:00,000 --> 00:00:01,000\nHola Felix y Phelix\n"
        self.assertEqual(edit_srt(text, ["Felix"], "Max")[1], 1)
        out, n = edit_srt(text, ["Felix"], "Max", phonetic_threshold=0.85)
        self.assertEqual(n, 2)
        self.assertIn("Hola Max y Max", out)

    def test_helpers(self):
        """Variant file parsing and spec parsing."""
        self.assertEqual(parse_target_variants("\n# c\n Bob \nRob\nBob\n"), ["Bob", "Rob"])
        self.assertEqual(parse_edit_spec("a.srt:spa:Full: dub"), ("a.srt", "spa", "Full: dub"))
        self.assertEqual(parse_edit_spec("a.srt"), ("a.srt", None, None))


@unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg missing")
class MediaTests(unittest.TestCase):
    """Tests that build tiny synthetic media with ffmpeg."""

    def setUp(self):
        """Creates a scratch folder."""
        self.d = tempfile.mkdtemp()

    def tearDown(self):
        """Removes the scratch folder."""
        shutil.rmtree(self.d, ignore_errors=True)

    def ff(self, *a):
        """Runs ffmpeg quietly."""
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", *a], check=True)

    def test_review_channels(self):
        """Clips and index are produced for mono, stereo and 5.1 input."""
        for layout in ("mono", "stereo", "5.1"):
            src = os.path.join(self.d, f"{layout}.wav")
            self.ff("-f", "lavfi", "-i", f"sine=d=6", "-af", f"aformat=channel_layouts={layout}", src)
            occ = [{"start": 2.0, "end": 2.5, "choice": 3}, {"start": 4, "end": 4.5, "choice": "silence (unverified)"},
                   {"start": 5, "end": 5.2, "choice": "original (unverified)"}]
            out = os.path.join(self.d, "rev_" + layout.replace(".", ""))
            idx = export_review(src, src, occ, out, clip_s=4)
            html = open(idx).read()
            self.assertIn("take 3", html)
            self.assertIn("muted", html)
            self.assertNotIn("http", html)
            self.assertTrue(os.path.exists(os.path.join(out, "occurrence_001_after.mp3")))
            self.assertFalse(os.path.exists(os.path.join(out, "occurrence_003_after.mp3")))
        self.assertEqual(describe_choice(None)[1], "changed")

    def test_embedded_and_external(self):
        """Embedded text subs are edited in place, external ones are added, bitmap would warn."""
        srt = os.path.join(self.d, "in.srt")
        open(srt, "w").write(SRT)
        src = os.path.join(self.d, "in.mkv")
        self.ff("-f", "lavfi", "-i", "color=c=black:s=64x64:d=3", "-f", "lavfi", "-i", "sine=d=3", "-i", srt,
                "-map", "0", "-map", "1", "-map", "2", "-c:v", "libx264", "-c:a", "aac", "-c:s", "srt",
                "-metadata:s:s:0", "language=eng", "-metadata:s:s:0", "title=Full", "-disposition:s:0", "default", src)
        ext = os.path.join(self.d, "ext.srt")
        open(ext, "w").write(SRT)
        out = os.path.join(self.d, "out.mkv")
        rep = build_subtitle_output(src, src, out, ["Bob"], "Max", os.path.join(self.d, "w"),
                                    external=[f"{ext}:spa:Extra"], edit_embedded=True)
        self.assertEqual([r["replacements"] for r in rep], [3, 3])
        st = probe_subtitle_streams(out)
        self.assertEqual([(s["language"], s["title"], s["default"]) for s in st], [("eng", "Full", True), ("spa", "Extra", False)])
        got = subprocess.run(["ffmpeg", "-v", "error", "-i", out, "-map", "0:s:0", "-f", "srt", "-"], capture_output=True, text=True).stdout
        self.assertIn("Max", got)
        self.assertNotIn("Bob", got)


if __name__ == "__main__":
    unittest.main()
