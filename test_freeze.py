"""No real data or models. Check failures before allowing any final evaluation."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import finalize


class FrozenTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.root = root
        quiet = patch("builtins.print")
        quiet.start()
        self.addCleanup(quiet.stop)
        for attr, value in {
            "ROOT": root,
            "FROZEN": root / "freeze",
            "STARTED": root / "start",
            "COMPLETE": root / "end",
        }.items():
            mock = patch.object(finalize, attr, value)
            mock.start()
            self.addCleanup(mock.stop)
        self.folder = root / "fictional"
        self.folder.mkdir()
        for i in range(5):
            (self.folder / f"seed{i}.txt").write_text(str(i))
        self.val = {
            "split": "val",
            "seeds": list(range(5)),
            "provenance": {},
            "models": {p.stem: finalize.digest(p) for p in self.folder.glob("*.txt")},
            "result": {"mrr": {f"seed{i}": 0.5 for i in range(5)}},
        }
        (self.folder / "validation.json").write_text(json.dumps(self.val))

    @patch("finalize.prepare")
    @patch("finalize.provenance", return_value={})
    @patch("finalize.lgb.Booster")
    def test_reject_tampering_and_repeat(self, _, __, prepare):
        finalize.freeze("fictional")
        expected = finalize.digest(finalize.FROZEN)
        with self.assertRaisesRegex(ValueError, "incorrect frozen"):
            finalize.final("incorrect")
        (self.folder / "seed3.txt").write_text("changed")
        with self.assertRaisesRegex(ValueError, "selected model changed"):
            finalize.final(expected)
        finalize.STARTED.touch()
        with self.assertRaisesRegex(ValueError, "already started"):
            finalize.final(expected)
        prepare.assert_not_called()

    @patch("finalize.prepare")
    def test_require_five(self, prepare):
        self.val["seeds"].pop()
        with self.assertRaisesRegex(ValueError, "five"):
            finalize.verify_frozen({"validation": self.val})
        prepare.assert_not_called()

    @patch("finalize.score")
    @patch("finalize.prepare")
    @patch("finalize.provenance", return_value={})
    @patch("finalize.lgb.Booster")
    def test_prefix_mismatch(self, _, __, prepare, score):
        (self.root / "val.days").write_bytes(b"old")
        (self.root / "test.days").write_bytes(b"new suffix")
        finalize.freeze("fictional")
        with self.assertRaisesRegex(ValueError, "history differs"):
            finalize.final(finalize.digest(finalize.FROZEN))
        prepare.assert_called_once_with("test")
        score.assert_not_called()
