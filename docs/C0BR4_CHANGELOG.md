# Changelog

## [4.0.2-dev] - 2026-11-26

### Changed
- Bound quiescence to four plies like the v18.3 reference; search quiet checks,
  en passant and promotions, and all legal evasions when checked.
- Recognize checkmate and stalemate at the quiescence horizon.

### Rationale
- Unbounded capture search misses checks and check evasions; the reference also
  evaluates terminal positions and permits stand-pat in check. These deliberate
  deviations address correctness while retaining its finite search depth.

### Testing
- Release build, quiescence tests and perft/deadline regression passed.
- Search parity, mate-distance scoring and game-strength validation remain open.

## [4.0.1-dev] - 2026-11-22

### Fixed
- Honor fixed UCI movetime as a search budget, including when depth is supplied;
  bypass material scaling and remove the 100ms minimum. Reserve up to 50ms,
  with a minimum 1ms search budget.

### Rationale
- A budget larger than the requested movetime can cause time forfeits and
  makes fixed-time comparisons unreliable.

### Testing
- Release build and perft/deadline regression passed. Search setup, book lookup,
  and a single evaluation or move generation can still exceed tiny deadlines.
  Quiescence and full time-control parity remain pending.

## Development update - 2026-11-07

- Replaced the perft placeholder with recursive legal move counting and
  exception-safe board restoration. Built-in startpos checks now assert counts.
- Added recursive search deadline checks; incomplete iterations retain the last
  completed result and unwind all board mutations, rather than overshoot until
  the next iterative-deepening boundary.
- Release build passed; startpos depth 4 = 197281, Kiwipete depth 3 = 97862.
  Two interrupted searches retained Kiwipete depth-2 count 2039 afterward.
- Added a repeatable PowerShell regression for these cases. Full search parity,
  UCI stop, and the time manager's existing 100ms minimum remain pending.

## [4.0.0-dev] - 2026-11-06

### Changed

- Default transposition search and UCI evaluation use the pinned V7P3R v18.3
  fast evaluation path, including exact material/PST weighting and phase gates.
- Candidate assembly and UCI identity now identify v4 development explicitly.
- Legacy evaluation helpers and alternate search bots remain available.

### Rationale

Separate language/runtime performance from heuristic differences. Extra Cobra
evaluation terms must not silently affect a purported V7P3R twin.

### Validation

- Release build succeeded with zero errors; existing .NET 6 EOL warning remains.
- 7,832 Python-oracle cases matched all components and final evaluation scores.
- UCI identity and readiness passed. A non-book depth-2 search returned
  `a1a8` in the rook-versus-pawns smoke position.
- Editor checks reported no errors in the new evaluator or parity test.

### Known limitations

Search parity, complete move-generation regression testing, performance matches,
and live deployment are pending. The existing `perft 3` command returned 20
nodes rather than the standard 8,902; that smoke check is NOT a passed perft
regression. Investigate the existing command/core before strength testing.

Earlier release history remains in README, CHECKLIST, docs, and Git history;
this new changelog does not reconstruct unverified historical entries.
