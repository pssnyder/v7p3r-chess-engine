# C0BR4 v4 alignment

Version: 4.0.2-dev, unreleased. Migrated to the V7P3R repository as the
V7P3R Chess Engine - C0BR4 variant. Search parity is pending.

## Reference

The V7P3R deployment changelog identifies v18.3 as the strongest documented
historical candidate (110-day first run, 1722 peak, 1661 stable rating).
These historical ratings do not prove superiority in a controlled match.
The later deployment also suffered time forfeits; preserve its heuristics,
not its operational defects.

Use the tracked source snapshot at `archive/v7p3r-v18.3/src/`. It was copied
from commit `98706258b8bd093b144f11d286df8b9d31d9df7d`, directory
`lichess/engines/V7P3R_v18.3_20251229/src/`.
That commit's root source identifies as v18.2 and is NOT the selected archive.
Do not mix current Python dependencies into the reference.

## Implemented

The default transposition search and UCI `eval` use `ViperEvaluator`:

- Material: pawn 100, knight 300, bishop 325, rook 500, queen 900.
- Exact reference PSTs, with a1 at index zero and Black ranks mirrored.
- Endgame if neither side has a queen, or both sides have less than 800
  non-pawn/non-king material.
- Strategic terms only outside the endgame and from fullmove 10: open and
  semi-open rook files, king pawn shield, doubled pawns, passed pawns.
- Truncate `0.6 * PST + 0.4 * material + strategic` toward zero before applying
  the side-to-move sign.

The archived engine's default fast evaluation path adds no further terms.
Legacy Cobra evaluation classes and alternate search bots remain available,
but their extra terms are deliberately not mixed into default v4 evaluation.
This removes a source of confounding in the language comparison.

`eval` prints White-relative components and the side-to-move total.

## Validation

Build `src\C0BR4ChessEngine.csproj` in Release, then run with the project's
Python interpreter (python-chess is an existing requirement):

```powershell
python testing\test_v4_evaluation_parity.py `
  --engine src\bin\Release\net10.0\win-x64\C0BR4_v4.0.exe `
  --reference "archive\v7p3r-v18.3\src"
```

The test checks the reference evaluator SHA256, all usable piece/color/PST squares,
phase boundaries, asymmetric positions, deterministic legal playouts, mirrored
positions, both turns, individual components, and final scores. Synthetic
sparse inputs include kings to satisfy the FEN parser and test evaluation only,
not move legality. Pawns on promotion/back ranks are excluded.

## Remaining release blockers

- Search ordering, TT semantics, quiescence/check handling, repetition, mate
  distance and hard deadline enforcement have not been aligned.
- The perft placeholder has been replaced with legal recursive counting.
  Startpos through depth 4 and Kiwipete through depth 3 match known counts.
  Broader move-generation regression coverage remains necessary.
- The reference evaluation cache omits fullmove number although strategic
  evaluation depends on it. The C# port intentionally evaluates current phase
  directly; it does not reproduce that cache defect.
- The engine now targets .NET 10; complete Linux and release validation remains
  necessary for the new target.
- No production deployment, strength claim, or live comparison is approved by
  an evaluation parity result alone.

Pre-change source snapshot was hash-verified outside the repository. No
credentials, runtime configuration, active games, or VM state were included;
this is a local source freeze, not a live operational backup.

## Recorded results (2026-11-06)

Release build passed (existing .NET 6 EOL warning). All 7,832 oracle evaluations
matched material, PST, strategic, and total scores. UCI readiness and a non-book
depth-2 search passed. These checks do not establish search parity or strength.

## Search groundwork (2026-11-07)

Recursive deadline checks now abort incomplete iterations and preserve the last
completed result. Every search make/unmake pair restores the board in `finally`,
including quiescence. In v4.0.3-dev the default search also supports cooperative
UCI `stop`; alternate legacy search bots do not yet support cancellation.
Fixed `movetime` budgets now take precedence even with `depth`, and are not
increased by material multipliers. Full time-control alignment remains pending.
Deadline checks cannot preempt a single expensive
move-generation/evaluation operation.

Run `testing\test_v4_perft_deadline.ps1` after building to verify known perft
counts and board restoration following two interrupted 100ms searches.

## Quiescence groundwork (2026-11-26)

Default search now uses the reference's four-ply quiescence limit and searches
captures and quiet checks. Unlike the reference, it recognizes mate/stalemate
before static evaluation, searches every legal evasion while in check when
depth remains, and includes all promotions. En passant is treated as a capture.
These are intentional correctness deviations, not full search parity. At the
four-ply limit nonterminal positions, including checks, still receive a static
evaluation; mate-distance scoring, repetition and move-order parity remain open.

After building the engine, run
`dotnet run --project testing\quiescence\QuiescenceTests.csproj -c Release`
to check terminal positions, check evasions, tactical selection and restoration.
The test harness and engine both target .NET 10.

## Workflow review and preliminary measurements (2026-11-27)

Release blockers and investigation priorities:

- The default search now responds to UCI `stop`, but cancellation and deadlines
  cannot interrupt a single operation. Move ordering tests checks for each move
  without a deadline check, so a long individual operation can still overrun.
- At the quiescence depth limit a checked nonterminal position receives a
  static evaluation without an evasion; this remains a horizon defect.
- Board draw handling does not include repetition or insufficient material.
  Search does not yet reproduce reference draw handling.
- The position validation diagnostic compares the current board with the
  pre-move snapshot, so it can report a valid move history as invalid.
- The transposition table clears the entire cache at capacity; its use of a
  position hash also requires correctness checks for state-dependent values.
- Move generation copies and tests positions for each pseudo-legal move;
  quiescence and move ordering independently make/unmake moves to find checks.
  These are optimization candidates, not demonstrated bottlenecks: profile
  before restructuring or trading away correctness.
- A 1ms requested budget produces a 1ms search budget. Setup and move generation
  can still exceed that, and the engine may return its fallback move.

The expanded perft regression tests startpos (depth 5: 4865609), Kiwipete
(depth 4: 4085603), the rook/pawn endgame (depth 4: 43238), a castling/promotion
position (depth 3: 9467), and a promotion/tactical position (depth 3: 62379).
On 2026-12-14, these baselines and the deadline, board-restoration and UCI stop
checks passed on the Windows v4.0.3-dev candidate. These counts do not prove
complete move-generation correctness or validate the deployed Linux binary.

Exploratory fixed-depth search, three fresh processes per engine, same machine
and FEN `8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1`, depth 3:

| Engine | Main nodes | Q nodes | Reported time, ms | Best move |
|---|---:|---:|---:|---|
| C0BR4 v3.3 | 484 | 512 | 64, 66, 66 | b4f4 |
| C0BR4 v4.0.2-dev | 398 | 986 | 36, 34, 38 | b4f4 |

Executable SHA256: v3.3
`DF9C383C28E0329B2064B3D0FEC94A28E250D87B9C102E8E3CD67991DB817180`;
v4 `8D9D1EE200A5750BE491AFE40326F93C98C57C138DB67C66B61B9685E263E4ED`.
Both finished depth 3, with opening-book lookup bypassed for this position.
Times are self-reported, include first-search overhead, and are not a controlled
performance benchmark. Main and quiescence counts are separate; different
search and evaluation algorithms mean neither count is equivalent work.
One position and three samples cannot establish speed or playing strength.
The pinned Python reference was not measured in this exploratory comparison;
its node-count semantics and protocol behavior need separate validation.
