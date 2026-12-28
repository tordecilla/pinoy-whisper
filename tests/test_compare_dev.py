from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from compare_dev import LABELS, paired


class PairedTests(unittest.TestCase):
    def setUp(self):
        self.clips = [
            dict(id=lang, language=lang, speaker=lang+"1", reference="a b", hypothesis="a b")
            for lang in LABELS
        ]

    def test_controls_do_not_change_macro(self):
        other = [dict(r, hypothesis="" if r["language"] == "eng" else "a b") for r in self.clips]
        scores = paired(self.clips, other)
        self.assertEqual(scores["eng"]["wer_delta"], 1)
        self.assertEqual(scores["macro"]["wer_interval"], [0, 0])

    def test_paired_resampling_and_sign(self):
        self.clips.append(dict(id="bik2",language="bik",speaker="bik2",reference="a b",hypothesis=""))
        other = [dict(r,hypothesis="a b") for r in self.clips]
        scores = paired(self.clips,other)
        self.assertEqual(scores["bik"]["wer_delta"], -0.5)
        self.assertEqual(scores["macro"]["wer_delta"], -0.5/8)
        self.assertEqual(scores["bik"]["wer_interval"], [-1,0])
        self.assertEqual(paired(self.clips,self.clips)["bik"]["wer_interval"], [0,0])

    def test_reject_unmatched_inputs(self):
        with self.assertRaises(ValueError):
            paired(self.clips, self.clips[::-1])
        with self.assertRaises(ValueError):
            paired(self.clips, self.clips[:-1])
