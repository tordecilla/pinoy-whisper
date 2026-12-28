from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from final_eval import acceptance, join_references, locked
from prepare_dev import stable
from verify_export import checkpoint
from pilot_data import load


class FinalTests(unittest.TestCase):
    def test_numpy_decisions_are_json_booleans(self):
        with TemporaryDirectory() as d:
            path=Path(d)/"results.json"
            locked(path,{"good":np.float64(.15)<=.2,"bad":np.bool_(False)})
            self.assertIs(load(path)["good"],True)
            self.assertIs(load(path)["bad"],False)

    def test_lock(self):
        with TemporaryDirectory() as d:
            path=Path(d)/"protocol.json"
            locked(path,{"arm":"a"})
            locked(path,{"arm":"a"})
            with self.assertRaises(ValueError):
                locked(path,{"arm":"b"})

    def test_join(self):
        rows=[dict(id="item",prompt_id=stable("prompt/salita"),pcm_sha256="digest")]
        sample={"item":dict(reference="Salita!",pcm_sha256="digest")}
        self.assertEqual(join_references(rows,sample)[0]["reference"],"Salita!")
        self.assertNotIn("reference",rows[0])
        sample["item"]["reference"]="Iba"
        with self.assertRaises(ValueError):
            join_references(rows,sample)
        sample["item"].update(reference="Salita!",pcm_sha256="mismatch")
        with self.assertRaises(ValueError):
            join_references(rows,sample)

    def test_final_limits(self):
        summary=dict(turbo=dict(runtime=dict(speed=10)),candidate=dict(runtime=dict(speed=9)),
                     candidate_minus_baseline=dict(macro=dict(wer_delta=-.1,baseline_wer=.5),
                                                   eng=dict(wer_delta=.02),fil=dict(wer_delta=.01)))
        self.assertEqual(acceptance(summary,"candidate"),dict(regional=True,fil=True,eng=True,
                                                             speed=True,taglish=None))
        summary["candidate"]["runtime"]["speed"]=8.99
        self.assertFalse(acceptance(summary,"candidate")["speed"])

    def test_path(self):
        self.assertEqual(checkpoint("ft-v1-full-a-734").parts[-2:],("full-a","step-734"))
        self.assertEqual(checkpoint("ft-v1-b").parts[-2:],("b","step-256"))
        for name in ["../a","ft-v1-b-42","ft-v1-full-a"]:
            with self.assertRaises(ValueError):
                checkpoint(name)
