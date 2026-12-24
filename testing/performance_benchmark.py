"""Run paired clock-controlled games against the archived Python reference."""

import argparse
import json
import random
import sys
import time
from pathlib import Path

import chess
import chess.engine


def load_results(path, candidate, reference, games_per_control):
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("candidate") != str(candidate.resolve()) or data.get("reference") != str(reference.resolve()):
        raise ValueError("Saved benchmark engine paths do not match this run.")
    results = data.get("games")
    if not isinstance(results, list) or len(results) > games_per_control * 3:
        raise ValueError("Saved benchmark game list is invalid.")
    schedule = [
        (control, index + 1, index % 2 == 0)
        for control in ("bullet", "blitz", "rapid")
        for index in range(games_per_control)
    ]
    for record, expected in zip(results, schedule):
        actual = (record.get("control"), record.get("game"), record.get("candidate_white"))
        if actual != expected or record.get("result") not in ("1-0", "0-1", "1/2-1/2", "*"):
            raise ValueError("Saved benchmark games are not a valid completed schedule prefix.")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--games-per-control", type=int, default=20)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.games_per_control < 20 or args.games_per_control % 2:
        parser.error("Use an even number of at least 20 games per control.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.resume:
        results = load_results(args.output, args.engine, args.reference, args.games_per_control)
        print(f"Resuming after {len(results)} recorded games.", flush=True)
    elif args.output.exists():
        parser.error("Output already exists; use --resume or a new output path.")
    else:
        results = []
    completed = {(record["control"], record["game"]) for record in results}
    rng = random.Random(183)
    openings = []
    for _ in range(args.games_per_control // 2):
        board = chess.Board()
        for _ in range(8):
            board.push(rng.choice(list(board.legal_moves)))
        openings.append(board)

    for label, base, increment in [("bullet", 60, 2), ("blitz", 300, 4), ("rapid", 900, 10)]:
        for index in range(args.games_per_control):
            if (label, index + 1) in completed:
                continue
            board = openings[index // 2].copy()
            candidate_color = index % 2 == 0
            clocks = {chess.WHITE: float(base), chess.BLACK: float(base)}
            record = {"control": label, "game": index + 1, "candidate_white": candidate_color}
            with chess.engine.SimpleEngine.popen_uci(str(args.engine.resolve())) as candidate, \
                    chess.engine.SimpleEngine.popen_uci(
                        [sys.executable, "-u", str(args.reference.resolve())]
                    ) as reference:
                reason = "completed"
                outcome = None
                while not board.is_game_over(claim_draw=True):
                    if board.ply() >= 600:
                        reason = "unresolved_move_limit"
                        break
                    color = board.turn
                    engine = candidate if color == candidate_color else reference
                    engine.timeout = 5
                    print(
                        f"{label} {index + 1} ply {board.ply() + 1}: "
                        f"{'candidate' if color == candidate_color else 'reference'} "
                        f"clock {clocks[color]:.1f}s",
                        flush=True,
                    )
                    started = time.monotonic()
                    try:
                        move = engine.play(
                            board, chess.engine.Limit(
                                white_clock=clocks[chess.WHITE], black_clock=clocks[chess.BLACK],
                                white_inc=increment, black_inc=increment,
                            ),
                        ).move
                    except (chess.engine.EngineError, TimeoutError) as error:
                        reason = type(error).__name__
                        outcome = "0-1" if color else "1-0"
                        record["failed_candidate"] = color == candidate_color
                        break
                    elapsed = time.monotonic() - started
                    clocks[color] -= elapsed
                    if clocks[color] < 0:
                        reason = "time_forfeit"
                        outcome = "0-1" if color else "1-0"
                        record["failed_candidate"] = color == candidate_color
                        break
                    if move not in board.legal_moves:
                        reason = "illegal_move"
                        outcome = "0-1" if color else "1-0"
                        record["failed_candidate"] = color == candidate_color
                        break
                    board.push(move)
                    clocks[color] += increment
                record.update(
                    result=outcome or board.result(claim_draw=True),
                    reason=reason, plies=board.ply(), final_fen=board.fen(),
                    moves=[move.uci() for move in board.move_stack],
                )
            results.append(record)
            temporary = args.output.with_suffix(args.output.suffix + ".tmp")
            temporary.write_text(json.dumps({
                "candidate": str(args.engine.resolve()),
                "reference": str(args.reference.resolve()),
                "games": results,
                "complete": len(results) == args.games_per_control * 3,
                "limitations": [
                    "No independent centipawn-loss or blunder analysis.",
                    "No two-game VM concurrency validation.",
                    "Unresolved games are not scored as draws.",
                    "Previously recorded games may not contain move histories.",
                ],
            }, indent=2), encoding="utf-8")
            temporary.replace(args.output)
            print(f"{label} {index + 1}: {record['result']} ({reason})", flush=True)


if __name__ == "__main__":
    main()
