import sys
from pathlib import Path
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from prepare_dev import read_sentence, prompt_split, stable


class TestSplit(unittest.TestCase):
    def test_prompt_eligibility(self):
        for lang, source in [("fil","TGL_Utt_News.txt"),("ilo","ILO_Lit_Set02.txt"),
                             ("ceb","CEBUtt_aaaaf.txt"),("bik","BCL_Utt_Letter.txt")]:
            self.assertTrue(read_sentence(lang,source))
        for lang, source in [("bik","EngSen.txt"),("ilo","TGL_Utt_News.txt"),
                             ("pam","KAP_Iso_Time.txt"),("ceb","CEB_Spo_01.txt"),
                             ("war","WAR_Spontaneous01.txt"),("eng","Random Digit")]:
            self.assertFalse(read_sentence(lang,source))

    def test_assignment(self):
        self.assertEqual(prompt_split("00000000"), "dev")
        self.assertEqual(prompt_split("00000001"), "test")
        self.assertEqual(prompt_split("0000000f"), "train")
        self.assertEqual(len(stable("prompt/text")),64)
