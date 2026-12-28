import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from transcribe import MODEL_ID, REQUIRED, main, transcribe


class TranscribeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.audio = self.folder / "clip.wav"
        self.audio.touch()
        self.output = self.folder / "result.txt"
        self.args = [str(self.audio), "--output", str(self.output)]

    def test_hub_default_and_local_cuda(self):
        for name in REQUIRED:
            (self.folder / name).touch()
        for options, path, device, precision in [
            ([], MODEL_ID, "cpu", "int8"),
            (["--model", str(self.folder), "--device", "cuda"],
             str(self.folder.resolve()), "cuda", "float16"),
        ]:
            with self.subTest(device=device), patch.dict(sys.modules, {"faster_whisper": Mock()}), \
                    patch("transcribe.find_spec", return_value=None), redirect_stdout(StringIO()):
                constructor = sys.modules["faster_whisper"].WhisperModel
                constructor.return_value.transcribe.return_value = ([SimpleNamespace(text=" Maáyo!")], None)
                main(self.args + options)
                constructor.assert_called_once_with(path, device=device, compute_type=precision,
                                                    local_files_only=bool(options))
                self.assertEqual(self.output.read_text(encoding="utf8"), "Maáyo!\n")
                self.output.unlink()

    def test_missing_local_files_never_trigger_download(self):
        with patch("transcribe.load_model") as load, redirect_stderr(StringIO()):
            with self.assertRaises(SystemExit):
                main(self.args + ["--model", str(self.folder)])
            load.assert_not_called()

    def test_preserve_existing_output(self):
        self.output.write_text("original", encoding="utf8")
        with patch("transcribe.load_model") as load, redirect_stderr(StringIO()):
            with self.assertRaises(SystemExit):
                main(self.args)
            load.assert_not_called()
        self.assertEqual(self.output.read_text(encoding="utf8"), "original")

    def test_default_and_language_override(self):
        for label, expected in [("auto", None), ("tl", "tl"), ("en", "en")]:
            model = Mock()
            model.transcribe.return_value = (iter([SimpleNamespace(text=t) for t in
                                                   (" Maayong", " buntag!", " ")]), None)
            self.assertEqual(transcribe(model, Path("example.wav"), label), "Maayong buntag!")
            options = model.transcribe.call_args.kwargs
            self.assertEqual(options["language"], expected)
            self.assertEqual(options["task"], "transcribe")
            self.assertFalse(options["condition_on_previous_text"])
            self.assertTrue(options["without_timestamps"])
            self.assertEqual(options["temperature"], 0.0)

    def test_empty_audio(self):
        model = Mock()
        model.transcribe.return_value = (iter([]), None)
        self.assertEqual(transcribe(model, Path("example.wav"), "auto"), "")
