"""Tests use artificial clip IDs, no private audio or network access."""
from collections import Counter
from pathlib import Path
import sys
import unittest
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from pilot_data import balanced_slice, draws, full_pass, manifest, quotas, text, update_bounds, restore_log
from scale_lora import choose, metrics
from score_asr import REGIONAL


class PilotDataTests(unittest.TestCase):
    def setUp(self):
        self.rows=[dict(id=f"{lang}-{i}", language=lang, speaker=str(i%4),
                        prompt_id=str(i), source=str(i%5)) for lang,n in (("fil",100),("war",25))
                   for i in range(n)]

    def test_equal_budget(self):
        for arm in ("a","b"):
            selected=draws(self.rows,arm,30)
            self.assertEqual(len(set(r["id"] for r in selected)),30)
            self.assertEqual(selected,draws(self.rows,arm,30))
        self.assertEqual(Counter(r["language"] for r in selected),{"fil":20,"war":10})

    def test_reject_repeats(self):
        with self.assertRaises(ValueError):
            quotas({"big":100,"small":1},40)

    def test_no_test_access(self):
        with self.assertRaises(ValueError):
            manifest("test")

    def test_slice(self):
        subset=balanced_slice(self.rows,4)
        self.assertEqual(len(set((r["language"],r["speaker"]) for r in subset)),8)

    def test_preserve_transcript(self):
        self.assertEqual(text({"reference":"  Pinoy\u2028English  na!  "}),"Pinoy English na!")

    def test_full_budget(self):
        for arm in ("a","b"):
            chosen=full_pass(self.rows,arm,12)
            self.assertEqual(len(chosen),len(self.rows))
            self.assertEqual(chosen,full_pass(self.rows,arm,12))
            self.assertNotEqual(chosen,full_pass(self.rows,arm,13))
            self.assertLessEqual(max(Counter(r["id"] for r in chosen).values()),1 if arm=="a" else 2)
        self.assertEqual(Counter(r["language"] for r in chosen),{"fil":83,"war":42})
        self.assertEqual(len(set(r["id"] for r in chosen)),83+25)

    def test_last_update(self):
        bounds=update_bounds(93870*3,3,2)
        self.assertEqual(len(bounds),8802)
        self.assertEqual(bounds[2933:2935],[(93856,93870),(93870,93902)])
        self.assertEqual(bounds[-1][1],93870*3)
        self.assertTrue(all(a[1]==b[0] for a,b in zip(bounds,bounds[1:])))
        with self.assertRaises(ValueError):
            update_bounds(93870*3,3,4)

    def test_resume_log(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"progress.jsonl"
            p.write_bytes(b'{"step":1}\n{"step":2}\n{"step":')
            restore_log(p,1)
            self.assertEqual(p.read_bytes(),b'{"step":1}\n')
            self.assertEqual(p.with_suffix(".interrupted.jsonl").read_bytes(),b'{"step":2}\n{"step":')
            with self.assertRaises(ValueError):
                restore_log(p,2)

    def test_decision(self):
        pilots={"a":dict(qualifies=True,wer=.42),"b":dict(qualifies=True,wer=.41)}
        self.assertEqual(choose(pilots,[-.02,-.001]),"full-b")
        self.assertEqual(choose(pilots,[-.02,.001]),"repeat-b")
        repeat=dict(name="ft-v1-repeat-b-256",wer=.45,qualifies=True)
        self.assertEqual(choose(pilots,[-.02,.001],repeat),"full-a")
        pilots["b"]["qualifies"]=False
        self.assertEqual(choose(pilots,[-.02,.001]),"full-a")
        pilots["a"]["qualifies"]=False
        with self.assertRaises(ValueError):
            choose(pilots,[-.02,.001])

    def test_limits(self):
        changes={k:dict(wer_delta=-.03) for k in (*REGIONAL,"fil","eng")}
        changes["macro"]=dict(baseline_wer=.5,candidate_wer=.39,wer_delta=-.11)
        record={"candidate_minus_baseline":changes,"turbo":{"runtime":{"speed":20}},
                "x":{"runtime":{"speed":18}}}
        self.assertTrue(metrics("x",record)["measured_targets_met"])
        for key,limit in [("eng",.02),("fil",.01),("war",.02)]:
            changes[key]["wer_delta"]=limit+.00001
            self.assertFalse(metrics("x",record)["qualifies"])
            changes[key]["wer_delta"]=limit
            self.assertTrue(metrics("x",record)["qualifies"])
        record["x"]["runtime"]["speed"]=17.99
        self.assertFalse(metrics("x",record)["qualifies"])
