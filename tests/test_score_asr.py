import unittest

from scripts.score_asr import REGIONAL, normalize, score


def pair(uid, ref, hyp, language="ceb"):
    return dict(id=uid, reference=ref, hypothesis=hyp, language=language)


class TestScore(unittest.TestCase):
    def test_preserve_spelling(self):
        self.assertEqual(normalize(" NIÑO,   pag-ibig! Ako’y 1.25 "), "niño pag-ibig ako'y 1.25")
        self.assertEqual(normalize("nin\u0303o"), "niño")

    def test_pool_words_and_score_empty_output(self):
        rows = [pair("a", "maayong buntag sa inyong tanan", "maayong buntag sa inyo tanan"),
                pair("b", "Oo", "")]
        report = score(rows)
        self.assertIsNone(report["macro_wer"])
        result = report["languages"]["ceb"]["normalized"]
        self.assertEqual(result["wer"], 2 / 6)
        self.assertEqual(result["deletions"], 1)
        self.assertEqual(result["substitutions"], 1)

    def test_macro_excludes_controls(self):
        rows = [pair(lang, "abc", "abc", lang) for lang in REGIONAL]
        rows[0]["hypothesis"] = "ab"
        rows.append(pair("control", "one two", "", "eng"))
        report = score(rows)
        self.assertEqual(report["macro_wer"], 1 / 8)
        self.assertEqual(report["languages"]["bik"]["normalized"]["cer"], 1 / 3)

    def test_reject_incomplete_or_duplicate_data(self):
        one = pair("a", "oo", "oo")
        for rows in ([], [one, one], [pair("b", "...", "")], [pair("c", "oo", None)]):
            with self.assertRaises(ValueError):
                score(rows)
