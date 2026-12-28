import unittest

from scripts.inspect_pld import log_rows


class TestLogRows(unittest.TestCase):
    def test_records(self):
        text = ('SessionID = "abc"\r\n'
                'demo.wav "Iso_Time.txt" "one\u2028two"\r\n'
                'NOT_RECORDED "news.txt" "skip"\r\n'
                'reply.wav "BCL_Spontaneous01.txt" "Question?"\r\n'
                'blank.wav "test.txt" "  "\r\n'
                'not a valid record')
        self.assertEqual(list(log_rows(text.encode("utf-8-sig"))), [
            ("other_label", "demo.wav"), ("not_recorded", None),
            ("spontaneous", "reply.wav"), ("empty_label", "blank.wav"), ("unparsed", None)
        ])
