# Changelog

Historical V7P3R bot deployment records remain in
[lichess/CHANGELOG.md](lichess/CHANGELOG.md). Migrated Cobra development
history is retained in [docs/C0BR4_CHANGELOG.md](docs/C0BR4_CHANGELOG.md).

## Repository housekeeping - 2026-12-24

- Archived the final Python v18.6.3 source outside primary `src/`, made the
  immutable v18.3 reference a tracked source snapshot, and moved v19-era
  experiments plus obsolete Python/Docker deployment scripts to a labeled
  historical area. Primary `src/` and `testing/` now focus on the C# engine and
  current bot/security checks.
- Removed duplicate historical deployment packages and executables from the
  active `lichess/engines/` checkout. Git history and the external repository
  ZIP remain the rollback record; no remote history was rewritten.
- Tightened ignore rules for build outputs, databases, models, native binaries
  and package archives. Existing Git LFS pointers are now limited to three
  small historical documents; old large LFS objects remain in published
  history until a separately approved history-rewrite operation.
- Verified the cleaned C# baseline: Release build, perft/deadline,
  quiescence, 7,832 evaluation parity cases, benchmark-resume and secret
  handling checks passed.
- Documented long-horizon Git maintenance in
  `docs/REPOSITORY_HOUSEKEEPING_PLAN.md`: ordinary `git gc` is safe only after
  integrity and backup checks, while filter-repo/LFS migration is a coordinated
  history rewrite and was intentionally deferred.

## Live deployment correction - 2026-12-24

- Restored the previously tested Linux C# C0BR4 variant v4.0.3-dev artifact
  after the initial activation mistakenly deployed Python v18.6.3. No engine
  source, version, search or evaluation behavior was changed.
- Restored the existing token-free C# bot configuration: humans and bots,
  rated/casual standard chess, historical bullet-through-classical clock
  limits, two games with one per opponent, automatic rated standard
  matchmaking and completed-game PGN recording.
- Overnight no-play evidence was explicit bot rejection (`accept_bot: false`)
  and a missing modes list causing challenge validation errors. Authentication
  and an active service had been incorrectly treated as sufficient validation.
- Restored Secret Manager startup and the existing restricted systemd unit;
  retained root-only rollback configuration/service copies. No IAM expansion,
  VM resize or shared cloud infrastructure changes were made.
- Linux checks passed: artifact hash matched the documented candidate, UCI
  readiness, startpos perft depth 3 (8,902 nodes), four legal client-mediated
  plies, ten challenge acceptance/rejection cases, and expected BOT account
  authentication. Two real games started with C# processes and actual moves;
  the incoming 3+2 Flower-Queen game completed by resignation (0-1) and its local
  PGN was verified. The enabled service had zero restarts during observation.
  No strength parity or cost improvement is claimed.
- Documented the owner's shift to rapid, reversible live learning about
  infrastructure, reliability and cost while preserving engine intelligence.
  Chess risk is acceptable; credentials and unrelated GCP projects stay protected.

## Unreleased - Release guidance

- Made tournament sizes, performance thresholds, release tests, and tags
  optional guidance rather than deployment gates. This keeps the project
  owner-directed and supports learning through iteration while preserving
  truthful test reporting and protection of unrelated GCP resources.

## Unreleased - Secret Manager startup - 2026-11-29

- The non-playing VM authentication check passed under the dedicated Linux bot
  user: Secret Manager retrieval succeeded and Lichess confirmed `v7p3r_bot`,
  BOT status and `bot:play` permission. No games or bot service were started.
- Added sanitized authentication checks and four fake-credential unit tests,
  covering account, scope, retrieval failure and HTTP authentication failure.
- Added `scripts/install_lichess_bot.sh` for a first staging installation from
  public files. It pins the bot source, creates an isolated Python environment,
  checks configuration and UCI, and installs but does not activate the service.
  Bash syntax passed; VM installation and end-to-end validation are not yet run.
  Existing installations are refused rather than overwritten. A failed initial
  installation may leave partial files requiring review before another attempt.
- Staging installation completed on `v7p3r-bot-vm`: pinned client and Python
  environment installed, config and engine smoke checks passed, and the systemd
  unit validated. The unit is loaded, disabled and inactive. No real secret
  was retrieved; authentication and production release gates remain pending.
- Disabled the obsolete PowerShell and shell deployment entry points because
  they bundled a token-bearing configuration and reported skipped checks as
  successful. The replacement deployment workflow remains incomplete.
- Added a Linux startup wrapper that retrieves the Lichess token at runtime
  and passes it through the client-supported environment variable, rather than
  placing it in a deployment package or configuration file.
- Fake-secret container checks passed for successful startup, invalid token
  format and retrieval failure. Real credentials, VM service installation and
  bot authentication have not been tested.
- Added a token-free C# bot config and service definition for the candidate
  deployment. These are not installed; local Syzygy is disabled until table
  files are provisioned and tested.
- The pinned lichess-bot client's UCI wrapper played four legal plies against
  the Windows C# engine in an offline integration test with a fake token.
  This does not verify VM service startup or Lichess authentication.
- The reference benchmark recorded 41 games before its runner disappeared:
  bullet 11W/7D/2L, blitz 13W/7D/0L, rapid 0W/0D/1L from the C# perspective.
  No recorded abnormal terminations; 19 rapid games remain. The runner now
  validates saved schedules before resuming and writes results atomically.
  Centipawn-loss/blunder and VM concurrency gates remain untested.

## V7P3R Chess Engine - C0BR4 variant 4.0.3-dev - 2026-11-29

### Fixed

- Process UCI commands while the default transposition search runs and cancel
  that search on `stop` or `quit`, retaining the last completed result.

### Rationale

- A synchronous command loop could not respond to a GUI's stop request during
  search, risking time forfeits and protocol stalls.

### Validation

- Windows Release build, quiescence, perft/deadline and interactive UCI
  readiness/stop/position regressions passed. The Linux x64 build passed UCI
  and start-position perft smoke checks. All 7,832 evaluator parity cases
  passed against the pinned Python reference. Full regression, complete Linux
  release validation, engine benchmarks and live validation remain outstanding.
- Cancellation is cooperative and cannot interrupt a single expensive operation;
  alternate legacy search bots do not yet support cancellation.

## Unreleased - .NET 10 runtime migration - 2026-11-29

### Changed

- Retargeted the C# engine and its focused test paths from unsupported .NET 6
  to .NET 10 without intentionally changing engine behavior.

### Rationale

- Use a supported runtime for the Linux deployment candidate.

### Validation

- Windows Release build, quiescence and five-position perft/deadline regressions
  passed. The Linux x64 publish passed a Docker UCI and start-position perft
  smoke test. Evaluator parity and full release validation remain outstanding.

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
