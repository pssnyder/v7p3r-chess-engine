# Changelog

Historical V7P3R bot deployment records remain in
[lichess/CHANGELOG.md](lichess/CHANGELOG.md). Migrated Cobra development
history is retained in [docs/C0BR4_CHANGELOG.md](docs/C0BR4_CHANGELOG.md).

## V7P3R Chess Engine - C0BR4 variant 4.0.2-dev - 2026-11-27

### Added

- Migrated the current C0BR4 v4 C# candidate and its focused tests into `src`
  and `testing`, preserving its historical namespace and executable name.
- Preserved the pinned V7P3R v18.3 Python deployment source in `archive` for
  reproducible behavioral comparisons.
- Updated the candidate UCI identity to the V7P3R C0BR4 variant.

### Rationale

Consolidate future engine development in the V7P3R repository without losing
the Python reference or conflating an experimental candidate with production.

### Validation

- Windows Release build succeeded with the existing .NET 6 end-of-support
  warning; quiescence, five-position perft and deadline regressions passed.
- All 7,832 reference-evaluation parity cases passed.
- Linux packaging, full regression suite, 50-game benchmark, time-control
  validation, user validation and deployment are pending.

### Known limitations

Search parity and UCI stop remain incomplete; see
[alignment notes](docs/C0BR4_V4_ALIGNMENT.md). Original Python source remains
in `src` temporarily for existing call sites and has not been retired.
