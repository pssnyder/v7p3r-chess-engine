# Engine testing framework proposal

Status: staged plan approved; command-line interface first. The product owner
selected the separate `Chess Engine Playground/engine-tester-v2` directory for
the new application, with no branch, repository initialization or engine freeze.

On 2026-12-17, the first UCI smoke-test CLI was implemented and exercised against
the Windows v4.0.3-dev candidate. Startup, readiness, stop/legal move and clean
exit passed. Its opt-in mate-in-one and five perft cases also passed on that
candidate; nine framework tests passed. These initial checks are not a complete
position suite or a release-readiness assessment.

On 2026-12-22, a read-only deterministic puzzle-sequence pretest was added.
The Windows v4.0.3-dev candidate passed UCI, mate-in-one and five perft checks,
and matched all 15 selected published puzzle lines (34 solver positions) with
one second requested per position. Five puzzles came from each 1200-1399,
1400-1599 and 1600-1799 rating band. The 13 framework tests passed. This small,
ID-ordered sample is not representative and does not establish a puzzle or
game Elo, independent move quality, Linux behavior, or release readiness.

## Goal

Build a straightforward application that runs repeatable tests against UCI
engines and produces an evidence-based readiness report. Preserve V7P3R's
current play; psychological or opponent-time-pressure strategies are future
research, not engine changes in this project.

The desired playing profile is strong material and positional play, reasonable
safety, and room for varied, human-like play. Report objective chess quality
and diversity separately: an unconventional move is not automatically a
mistake or an advantage.

## Existing material and playground reassessment

- `testing/performance_benchmark.py`: paired openings, reversed colors, clock
  handling and resumable results. Its existing results must be preserved; its
  original 41 games have no move histories and engine fingerprints were not
  captured, so they cannot supply complete analysis or verified provenance.
- `testing/test_v4_perft_deadline.ps1`: reference perft positions, stop,
  readiness, and board restoration. UCI perft is not standardized, so an engine
  without that extension must be reported as unsupported, not failed.
- `testing/test_blunder_positions.py` and its data: historical failure cases
  to review for legal positions, valid expected moves, and provenance before
  including them.
- `analytics/pgn_annotator.py`: an example of move analysis, but it contains a
  hardcoded analyzer path and averages only positive losses. Its results cannot
  be assumed to implement the proposed CPL metric without verification.
- Other existing tournament, timeout, parity and analytics tools should be
  assessed for reusable ideas and validated tests rather than copied blindly.
  An adjacent V7P3R Chess AI workspace lists a `stockfish.exe`; its identity
  and suitability have not yet been verified.
- The playground's `chess-strength-analyzer` has a real PGN parser, Stockfish
  wrapper, performance calculator and insight generator. Its documented web
  dashboard and other components must not be assumed implemented. Its parser
  substitutes the current date for unknown dates, and its analyzer can return
  empty or zero-valued results on errors. Its accuracy formula is explicitly a
  rough approximation. Reuse concepts only after verifying behavior; never
  silently convert missing data or failed analysis into successful scores.
- The playground's `engine-metrics` has PGN and JSON source contracts, historical
  game directories, analysis results and dashboard/reporting work. Its source
  catalog describes tournament and Lichess records and a puzzle database, but
  its volumes and database claims are historical and have not been verified.
  Adopt compatible identifiers and source provenance where practical without
  requiring BigQuery, cloud services or the old dashboard for local testing.
- The playground has `external_engines` directories for Stockfish, Chatfish and
  Codebullet. Treat these as candidate tools or opponents, not calibrated Elo
  references; verify executables, licensing, UCI support and configurations
  before use. Historical PGNs can support retrospective baselines when their
  engine version, rating pool and time control are established.
- `pgn_quick_metrics.py` illustrates lightweight outcome, opening and annotated
  evaluation summaries. Its average game length counts plies while labeling
  them moves, and its parsing tolerates malformed evaluations silently. Reuse
  the reporting ideas, not those assumptions.
- The archived `chess-puzzle-challenger` describes a UCI puzzle CLI, theme and
  difficulty filters, database import, JSON results and visualization. Review
  its actual solver, puzzle schema and scoring before reuse; its README credits
  Lichess for the puzzle set. Preserve dataset licensing and provenance.
- The archived `automated_battle_framework` describes configurable engine
  commands, challenge types, session results and a live terminal dashboard.
  Those are useful interface and reporting ideas, but its README's feature
  claims have not been independently validated.
- The archived `gauntlet_testing` code models opponent metadata and result
  records for Tiny Chess Bot Challenge entries. Its tournament ranks are not
  calibrated game Elo ratings, and competition bots may require a separate
  adapter and licensing review before use.
- The now-accessible `engine-tester` contains a `tournament_manager.py`, a
  universal puzzle analyzer, perft and diagnostic utilities, a challenger
  application, and an existing readiness-oriented tester. The puzzle database
  is present as a roughly 1 GB SQLite file; its actual puzzle count, license
  and suitability have not been independently verified.
- The universal puzzle analyzer provides sequence-based scoring, theme and
  difficulty grouping, checkpoints, and Stockfish top-five comparisons.
  Its estimated rating uses statistics of solved/high-accuracy puzzles, not
  verified Elo calibration. Its checkpoint and sequence semantics need tests
  before reuse, and puzzle solutions must not be reduced to the first move.
- The tournament manager supplies useful ideas for opponent configurations,
  opening sets, parallel games and per-color statistics. Its current game code
  converts exceptions and a move limit to draws, sends the moving side's clock
  as both clocks, and starts from assumed ratings. Do not reuse those behaviors
  for release evidence; preserve errors and unresolved games explicitly.
- The existing comprehensive tester provides a useful report shape, but its
  depth, move-time and time-pressure values are placeholders. Missing blunder
  data can remain zero, and its readiness logic can pass four of five checks.
  These outcomes are not suitable as production-readiness evidence.
- The challenger's documentation describes a graphical engine selection,
  game display and PGN recording. Verify actual implementation before adopting
  it; it should be assessed as an optional interface, not assumed necessary for
  the initial local runner.
- The legacy regression tester extracts positions from historical losses for
  comparisons, while the weakness diagnostic records candidate moves, search
  depth, nodes, themes and reference analysis. These are useful provenance and
  debugging ideas. However, the diagnostic depends on V7P3R-specific internals
  and missing scores can default to zero; internals must be optional and
  missing information must remain unknown.
- The legacy profiler uses Python's `cProfile` and directly imports an older
  Python engine, so it is not a universal UCI profiler. UCI-reported time,
  depth and nodes can be a portable baseline, with language-specific profiling
  as an explicit optional adapter.
- The archived puzzle solver actually aggregates results by theme and
  200-point puzzle-rating band. Its database query's move-limit implementation
  is labeled a simplification, so filtering behavior needs validation before
  reuse. The archived battle framework implements asynchronous UCI
  communication and structured challenge results; deeper correctness and
  lifecycle tests are still required.

This reassessment is a targeted source review, not a validation of every
playground tool or a claim that the historical results are reproducible.

## Proposed first usable version

1. Provide a command-line application with an explicit engine command and
   argument list, working directory and UCI options. Support native Windows
   executables, Python scripts through a specified interpreter, and published
   C# engines through their executable or `dotnet`. Linux executables require a
   compatible Linux host; remote execution is a later opt-in capability, not
   automatic cross-platform execution. Consider explicit Windows batch-wrapper
   support with safe argument handling. Require UCI compatibility.
2. Discover engine identity and supported UCI options. Run handshake,
   `isready`, legal-move, stop, process-exit, deadline and representative
   position tests. Detect supported optional capabilities rather than assuming
   every engine supplies them.
3. Offer quick and extended profiles for curated tactical, material, positional,
   endgame, safety and historical-regression positions. Include mate and draw
   edge cases, time management, perft when supported, and repeatable speed
   measurements. Adaptive scheduling can run targeted follow-ups after failures;
   record all skipped or unsupported checks and the reason.
4. Run paired, color-balanced games at explicit time controls against
   configurable opponents. Save complete PGNs and termination details, resource
   settings, engine and analyzer versions/fingerprints, opening seed, and
   reproducible configuration. Resume only after validating identity and
   schedule; do not score unfinished games as draws.
5. Analyze recorded moves with a separately configured UCI analyzer. Specify
   analyzer version, search budget, perspective, mate handling, blunder
   threshold and CPL denominator, and distinguish opening moves from tested
   engine moves. Display sample size and missing data rather than manufacturing
   estimates.
6. Produce a human-readable report and machine-readable results with pass,
   fail, unsupported and insufficient-evidence states. Separate correctness,
   speed, knowledge, game performance and debugging evidence. Include
   confidence intervals and breakdowns by opponent, color and time control
   where statistically appropriate.
7. Test the framework itself using controlled fake UCI engines for crashes,
   hangs, illegal moves, missing capabilities and normal operation. Verify
   representative real-engine integration without accessing production secrets
   or starting the Lichess service.

## Rating interpretation

- Desired puzzle signal: 1600+; desired longer-control game signal: 1500+;
  minimum: 1400. Preserve the previous bot's reported ratings (1378 bullet,
  1422 blitz, 1511 rapid, 1560 classical) as context, not as calibrated
  opponent ratings for a new experiment.
- Puzzle ratings and game ratings measure different populations and are not
  interchangeable. Report accuracy by puzzle rating band and dataset source;
  only produce a puzzle-rating estimate when a documented, appropriate
  calibration supports one.
- An absolute game Elo estimate requires opponents anchored to a named rating
  pool, time control and conditions. Otherwise report score, relative Elo
  difference with uncertainty, and an unverified absolute rating. Do not equate
  relative tournament results with Lichess rating.
- A minimum rating target is not a pass unless the selected evidence and
  uncertainty policy justify it. Small or biased samples remain insufficient.

## Safety and release boundaries

Engine commands execute local programs: run only user-selected trusted binaries,
limit resources and duration, and avoid passing secrets to child processes.
Store generated reports and PGNs outside tracked source by default, with
explicit output paths and no silent overwrite. Keep existing test data and
historical deployment records intact.

This framework does not deploy or start the bot. Existing release gates,
including regression, benchmark, validation and explicit product-owner
approval, remain in effect. The framework must report unavailable evidence
honestly rather than replacing those gates with a new score.

## Proposed delivery sequence

1. Agree on interface, first-stage scope and backup/version-control preparation.
2. Implement a minimal UCI runner and critical-behavior checks with focused
   tests; demonstrate it on the current candidate.
3. Add curated position/perft profiles and readiness reporting.
4. Add reproducible paired matches, PGN recording and independent analysis.
5. Add historical-PGN import compatible with the metrics source contracts,
   calibrated rating evidence and VM concurrency validation once reliable
   opponents, datasets and execution environment are selected.

Each stage should preserve existing engine behavior, document results and
limitations, and be validated before the next stage.
