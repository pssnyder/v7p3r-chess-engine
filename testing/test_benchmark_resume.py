"""Validate saved benchmark schedules before resuming games."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import chess

from performance_benchmark import load_results, main


class ResumeTests(unittest.TestCase):
    def test_prefix_and_invalid_saved_runs(self):
        candidate = Path("candidate")
        reference = Path("reference")
        games = [
            {"control": control, "game": index + 1, "candidate_white": index % 2 == 0,
             "result": "1/2-1/2"}
            for control in ("bullet", "blitz", "rapid")
            for index in range(20)
        ][:41]
        data = {"candidate": str(candidate.resolve()), "reference": str(reference.resolve()), "games": games}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "results.json"
            path.write_text(json.dumps(data), encoding="utf-8")
            self.assertEqual(load_results(path, candidate, reference, 20), games)
            with self.assertRaisesRegex(ValueError, "paths"):
                load_results(path, Path("other"), reference, 20)
            games[-1]["game"] = 2
            path.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "schedule prefix"):
                load_results(path, candidate, reference, 20)

    def test_resumed_game_records_replayable_opening(self):
        candidate = Path("candidate")
        reference = Path("reference")
        games = [
            {"control": control, "game": index + 1, "candidate_white": index % 2 == 0,
             "result": "1/2-1/2"}
            for control in ("bullet", "blitz", "rapid")
            for index in range(20)
        ][:59]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "results.json"
            path.write_text(json.dumps({
                "candidate": str(candidate.resolve()),
                "reference": str(reference.resolve()),
                "games": games,
            }), encoding="utf-8")
            arguments = ["benchmark", "--engine", str(candidate), "--reference", str(reference),
                         "--output", str(path), "--resume"]
            with patch("sys.argv", arguments), \
                    patch("chess.engine.SimpleEngine.popen_uci", return_value=MagicMock()), \
                    patch.object(chess.Board, "is_game_over", return_value=True):
                main()
            record = json.loads(path.read_text(encoding="utf-8"))["games"][-1]
            board = chess.Board()
            for move in record["moves"]:
                board.push_uci(move)
            self.assertEqual(len(record["moves"]), 8)
            self.assertEqual(board.fen(), record["final_fen"])


if __name__ == "__main__":
    unittest.main()
