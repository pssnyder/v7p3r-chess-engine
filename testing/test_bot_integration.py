"""Exercise the pinned lichess-bot UCI wrapper without connecting to Lichess."""

import argparse
import os
import sys
from pathlib import Path

import chess
import chess.engine
import yaml


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bot-src", type=Path, required=True)
    parser.add_argument("--engine", type=Path, required=True)
    args = parser.parse_args()

    sys.path.insert(0, str(args.bot_src.resolve()))
    from lib.config import Configuration, insert_default_values, process_block_list, validate_config
    from lib.engine_wrapper import create_engine

    config_path = Path(__file__).resolve().parent.parent / "lichess" / "config.csharp.example.yml"
    with config_path.open(encoding="utf-8") as stream:
        data = yaml.safe_load(stream)
    data["token"] = "fake_test_token"
    data["engine"]["dir"], data["engine"]["name"] = os.path.split(str(args.engine.resolve()))
    insert_default_values(data)
    process_block_list(data)
    validate_config(data)

    if data["challenge"]["variants"] != ["standard"] or data["challenge"]["concurrency"] != 2:
        raise AssertionError("Unexpected challenge configuration")
    if data["matchmaking"]["challenge_variant"] != "standard":
        raise AssertionError("Matchmaking must use standard chess")

    board = chess.Board("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1")
    with create_engine(Configuration(data)) as engine:
        for _ in range(4):
            result = engine.search(board, chess.engine.Limit(time=0.15), False, False, None)
            if result.move not in board.legal_moves:
                raise AssertionError("Engine returned an illegal move")
            board.push(result.move)
    print("PASS: pinned lichess-bot wrapper played four legal plies with the C# engine")


if __name__ == "__main__":
    main()
