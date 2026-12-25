# Engine consolidation and controlled comparison

## Owner-directed live iteration and deployment correction (2026-12-24)

The Python engine's learning goals are complete. The current goal is to run
the C# replacement and learn how infrastructure, configuration, runtime and
operational code affect performance and cost without changing the engine's
underlying intelligence or established personality. A higher Elo ceiling is
not the objective. Preserve search and evaluation during operational tuning.

Prefer small, reversible changes and live games over prolonged speculative
pre-checks. Chess losses and imperfect experiments are acceptable learning
outcomes. Protect credentials, basic VM security and unrelated GCP projects;
low chess risk does not waive those boundaries. Measure always-on reliability,
resource use and actual costs, and record findings without claiming unmeasured
parity. The owner decides release readiness. Earlier statements in this
document making benchmark counts, ratings, tags or regression thresholds
mandatory gates are historical and superseded by this direction.

### Discovery and immediate correction plan

- The live service is online but rejects bot challenges because `accept_bot`
  is false. Its missing `challenge.modes` list also raises a TypeError.
  A green service status and successful authentication did not establish play.
- The December 24 activation incorrectly deployed Python v18.6.3. Those games
  would not measure the C# conversion. The preserved C# binary exists at
  `/opt/v7p3r/engine.backup.c0br4/C0BR4_v4.0`, with SHA256
  `54668384d890870760fbf4d04da9b3aa5e8ebaeff5f51a4d76205a46959112dc`,
  matching the previously documented Linux candidate.
- Recover historical challenge settings from Git and compare with the existing
  token-free C# configuration. Restore the C# executable, not a Python wrapper;
  do not change engine algorithms or represent evaluation parity as strength
  parity. Keep the Python lichess-bot client: the client language is independent
  of the UCI engine language.
- Preserve protected runtime configuration and the previous engine before the
  switch. Confirm the owner's branch/rollback/freeze preference. Validate the
  actual Linux executable and challenge acceptance using the installed client.
- Restore the intended bullet-through-classical spread, opponent policy and
  game PGN recording. Verify service health, an accepted challenge and actual
  moves; report any remaining observation gaps explicitly.
- Keep changes within the dedicated bot VM/project. Do not expand IAM, resize
  the VM or modify shared infrastructure as part of this correction.

### Correction executed and observed

The owner approved the current branch, protected live config/service copies,
no new commit or full freeze, and restoration of the existing C# candidate
policy including automatic standard rated matchmaking.

At 15:40 UTC the documented C# Linux executable was restored with the
token-free candidate configuration and original restricted systemd unit.
Secret Manager authentication, UCI readiness, perft depth 3 (8,902 nodes),
four legal plies through the pinned client and ten challenge-policy cases
passed. The service is enabled and had zero restarts during observation.
No engine source or algorithm was modified.

At 15:56 UTC the client accepted an incoming rated 3+2 challenge from
Flower-Queen: [game bvGf4TcQ](https://lichess.org/bvGf4TcQ). A single manual
rated standard 5+3 verification challenge also started:
[game lL22DaHj](https://lichess.org/lL22DaHj) against chengine_rookery.
Two live processes executed `/opt/v7p3r/engine/C0BR4_v4.0`, and public PGNs
confirmed actual moves in both games. The temporary challenge helper's
response parser failed after the successful API request; no duplicate request
was made, and the game was independently verified in service logs and PGN.

The working Python configuration is Git-ignored, so Git provided the
historical upstream template, not the private deployed policy. The preserved
working file and existing C# candidate agree on incoming clock limits, modes
and opponents. The installed client's 30-minute idle matchmaking interval is
preserved; old comments describing seconds are incorrect.

These observations establish live C# play, not equal strength or improved
cost. At two active games, service memory was approximately 437 MiB; this is
one observation, not a peak or a concurrency benchmark. The Flower-Queen game
completed at approximately 15:59 UTC, a normal 0-1 result by resignation,
not an abandoned game or time forfeit. Its local opponent-grouped PGN was
verified (2,696 bytes), establishing the completed-game collection path.
The second game continued and another incoming blitz challenge was accepted.
Longer-run reliability and comparative performance still require observation. The
[operations guide](../lichess/DEPLOYMENT_GUIDE.md) records the deployment,
rollback/stop procedure and evidence to collect next.

## Revised migration and bot plan (2026-11-27)

### Functional regression revision proposal (2026-12-23)

The product owner requests functional pre-deployment testing and post-play
performance analysis. Before implementation, review a single regression
entry point that runs existing UCI, perft/deadline, quiescence, evaluator
parity, bot integration and secret-handling tests; add focused coverage for
uncovered functional paths. It must report failures and unavailable checks
explicitly and must not start live games or access a real token. Keep
performance evidence and its methodology separate from functional results.

The current mandatory production requirements still require the existing
regression, performance, tag and user-validation gates. A new functional
runner does not waive them. Security audit findings should be reviewed and
remediation approved before changing VM configuration or restarting services.

### Functional launch checks (2026-12-23)

- The product owner requested a launch-and-learn approach and prioritizes
  functional checks over predicting playing strength.
- The staged VM service was loaded, inactive and disabled. Its engine hash
  remained `54668384d890870760fbf4d04da9b3aa5e8ebaeff5f51a4d76205a46959112dc`.
  The non-playing authentication check passed for `v7p3r_bot` with BOT status
  and `bot:play`; no games were started.
- Windows perft/deadline, UCI stop, quiescence, 7,832 evaluator parity cases,
  the four authentication unit tests and the pinned bot wrapper's four-ply
  integration check passed. These checks do not prove all functional paths.
- The saved benchmark contains 60 completed games, 20 per control, with move
  histories for 19. Independent CPL and blunder analysis and a complete
  regression suite remain outstanding. The release tag is absent. The
  repository's production gates have not been established as satisfied; the
  staged service was not started.

### Launch readiness and feedback (2026-12-13)

- The user considers the 41 completed games sufficient for their initial
  evaluation and wants a launch-and-learn approach. The repository's required
  production gates nevertheless remain unmet: at least 50 benchmark games,
  20 games per bullet, blitz and rapid control, all regression checks, CPL
  below 150, at most 6 blunders/game, under 10% time forfeits, and at least
  48% wins against the baseline. Do not equate 75.6% match score with win rate.
- The 41-game record contains results and final positions but not move lists.
  CPL and blunders cannot be reconstructed reliably from it. Future games
  must retain PGNs and be analyzed by a pinned independent engine with a
  documented analysis depth/time, score perspective, mate handling, blunder
  threshold and per-move aggregation. Report missing analysis as missing.
- The VM was checked on 2026-12-13: running, service loaded but disabled and
  inactive, root disk 17 GB available. The installed engine SHA-256 is
  `54668384d890870760fbf4d04da9b3aa5e8ebaeff5f51a4d76205a46959112dc`.
  Two simultaneous one-second UCI searches each returned a best move. This is
  a smoke check, not two-game time-control, memory or forfeit validation.
- A further offline VM probe started two engine processes concurrently for one
  Kiwipete position at each requested starting clock. Both returned legal moves:
  bullet 1+2 in 2.70/2.71 seconds, blitz 5+4 in 8.67/8.67 seconds, and rapid
  15+10 in 24.52/24.52 seconds (including process startup). This is one move per
  process, not complete games, resource profiling, or evidence that two real
  concurrent games meet their clocks throughout.
- Before activation: verify current authentication without exposing the token,
  complete the required tests and independent game analysis, verify the tested
  artifact, record rollback/stop steps, create the release tag after approval,
  and complete user validation. The current installer is first-install only,
  not a tested automated upgrade or rollback.
- After approved activation: verify account connectivity and first five games,
  inspect service health and errors, time usage and time forfeits, disk and
  memory, and costs. Preserve game PGNs privately. Compare win/draw/loss,
  time-control and color slices, CPL and blunders against the baseline with
  sample sizes and uncertainty; review daily initially and over the intended
  month. Stop matchmaking/service and investigate critical errors, repeated
  forfeits, invalid moves or resource exhaustion; retain logs and PGNs.
  Do not advertise missing observations as passing results.

### Secret Manager status (2026-11-29)

- The C# candidate is now `4.0.3-dev`. Its default transposition search handles
  UCI stop cooperatively; Windows quiescence, perft/deadline and interactive
  readiness/stop/position checks passed. All 7,832 evaluator parity cases
  passed against the pinned Python reference. The Linux x64 build passed a Docker UCI
  and perft smoke test (SHA-256
  `54668384d890870760fbf4d04da9b3aa5e8ebaeff5f51a4d76205a46959112dc`).
  Legacy alternative search bots do not yet support cancellation, and
  individual operations can still overrun.
- The user set up Secret Manager. Read-only checks confirm that its API is
  enabled, `lichess-bot-token` has an enabled version, and the dedicated VM
  service account has a secret-level `roles/secretmanager.secretAccessor`
  binding. The secret payload and token validity were not checked.
- The staging VM reports `RUNNING`. `scripts/start_lichess_bot.sh` retrieves
  the secret at startup and supplies `LICHESS_BOT_TOKEN` to lichess-bot without
  writing a token-bearing config. Its fake-secret success, invalid-token and
  retrieval-failure tests pass in an isolated Linux container. No real secret
  was accessed, and the wrapper is not installed or validated on the VM.
- Upstream lichess-bot commit `a31b965a8eda79f3a8ec76b49ef9349fbf6c63bd`
  identifies itself as version 2026.11.22.1 and requires Python 3.11. Its config
  loader supports `LICHESS_BOT_TOKEN` and redacts the token from its config
  logging; the entry point supports `--config`. This is a candidate pin, not
  yet an installed or fully tested client. The token exists in the bot process
  environment and may be inherited by child processes, so the bot must run as
  a dedicated unprivileged user with restricted process and filesystem access.
- Bot installation, service configuration, authentication and live testing
  remain outstanding. A token-free C# bot config and a systemd unit are staged
  locally but are not installed; the unit needs real systemd validation. The
  candidate config keeps standard chess, two games and the prior time controls.
  The pinned client's config loader accepted it with a fake environment token
  and mocked engine path on Windows; that is not a VM or full-client test.
  Local Syzygy is disabled because no tables have been provisioned; restoring
  that optional feature requires table files and validation. Upstream interprets
  `matchmaking.challenge_timeout` as minutes, despite the old config's seconds
  comment; the candidate preserves the old numeric value pending policy review.
  The existing deployment script remains unsafe and must not be used.
- The engine and quiescence harness now target .NET 10. A Windows Release
  build, quiescence regression and five-position perft/deadline test passed.
  The published Linux x64 artifact passed Docker UCI and start-position perft
  depth 4; SHA-256
  `cb09a89b55119327eb28542b2d67ff181baa533b542144ed6ee036a1ee7705ca`.
  Full Linux artifact validation remains outstanding.
- The documented release commands `testing/regression_suite.py` and
  `testing/performance_benchmark.py` are absent. Equivalent release-gate
  coverage and the required benchmark games have not yet been established.

### Secure deployment implementation proposal (2026-11-28)

Status: approved for preparation and testing on 2026-11-28. The user reported
that a newly issued bot-play token is in the external file and declined a new
engine freeze. This extends the agreed deployment phase; it does not waive
production release gates.

1. Replace the legacy PowerShell entry point's unsafe packaging behavior.
   Validate inputs and provide a dry run that does not read or transfer the
   token, change the VM, or claim tests have passed. Publish the tested Linux
   engine separately from credentials and record its hash and provenance.
2. Pin and verify a compatible lichess-bot release and its configuration. Use
   a dedicated unprivileged Linux bot user, a private runtime configuration
   with restrictive permissions, and a service that is installed disabled
   until release approval. Preserve standard-only play and the approved
   settings, subject to two-game capacity testing.
3. Read the external token only when explicitly deploying credentials. Validate
   the expected input format without printing it; transfer separately through
   IAP to a restricted staging location. Avoid command-line secrets, logs,
   archives, Git, and token-bearing diagnostic output. Atomically install the
   private runtime configuration, retain a protected previous version where one
   exists, and report failures without exposing secret contents.
4. Test using disposable fake credentials and isolated local fixtures first,
   including malformed input, permissions, failed transfer and rollback. Validate
   UCI and service configuration on the VM without starting live games. A
   separate authenticated check must report only status and expected account
   identity, never credentials or response headers. Investigate the observed
   unauthenticated HTTP 403 rather than assuming it was caused by the token.
5. Start the bot only after search, Linux, time-control, concurrency, regression,
   benchmark and user-validation gates pass and the user approves production
   activation. Record actual outcomes and rollback instructions.

No new branch was previously requested; existing Git history and the private
Cobra snapshot remain available. Ask whether an engine freeze is desired before
implementation; a source snapshot is not a VM or game-record backup.

### Staging VM status (2026-11-28)

- With user approval, created `v7p3r-bot-vm` in `us-central1-a` in
  `v7p3r-lichess-bot`: Debian 12, e2-micro, 20 GB standard persistent boot
  disk, ephemeral external IPv4, and Secure Boot, vTPM and integrity monitoring.
  The VM is running and incurs charges; the total monthly cost remains unknown.
- Enabled the IAP API and created dedicated service account `v7p3r-bot-vm`
  with no project roles assigned as part of this setup. The VM has the
  `cloud-platform` OAuth scope; IAM and inherited policies still determine its
  effective access. Instance metadata enables OS Login and blocks project SSH
  keys. An initially malformed metadata value was corrected and verified.
- Created VM-tagged ingress rules: allow IAP TCP 22 from `35.235.240.0/20`
  at priority 800; deny all IPv4 ingress at priority 900. Effective firewall
  output shows these ahead of the existing default rules. Existing shared rules
  and Cloud Run were not changed. The VM has no configured external IPv6.
- IAP SSH returned the VM hostname, the root filesystem reports 20 GB, and
  ICU 72 is installed. An outbound HTTPS request to `https://lichess.org/`
  reached a server but returned HTTP 403; bot connectivity is **not verified**
  and that response must be investigated without exposing the token.
- A subsequent unauthenticated request to `/api/account` returned HTTP 401,
  confirming HTTPS access to that API endpoint but not token validity or bot
  authentication. The earlier 403 cannot be attributed to an expired token.
- No engine, lichess-bot, or token was deployed and no live games were started.
  Search correctness, runtime migration, deployment automation, concurrency,
  release gates and cost validation remain outstanding.

### Provisioning preparation (2026-11-28)

- The user requested a VM in `v7p3r-lichess-bot`. A fresh instance listing
  returned no instances. The local gcloud default project is different, so all
  project operations must explicitly specify `v7p3r-lichess-bot`.
- `e2-micro` is available in `us-central1-a` with 2 shared vCPUs and 1 GiB
  RAM. Suitability for two simultaneous games remains untested.
- Default-network ingress includes unrestricted SSH and RDP rules. A targeted
  IAP allow alone does not override them. An alternative to disabling shared
  rules is a bot-tagged deny for public ingress at a lower priority number than
  existing allows, with a higher-precedence bot-tagged allow for IAP SSH.
  Effective hierarchical and VPC firewall policy still needs verification.
- Egress design, exact costs and free-tier eligibility need confirmation before
  creating billable resources. The current request to provision a VM does not
  waive the release gates for bringing the bot online.
- The user selected `e2-micro` and an external IP for outbound access. Google
  lists in-use standard VM external IPv4 at $0.005/hour: approximately
  $3.60-$3.72 for 30-31 days, before any eligible free allowance. An eligible
  `us-central1` e2-micro and up to 30 GB-months of standard persistent disk
  may be covered by shared free-tier allowances. Actual billing-account usage,
  egress, logs, storage, other workloads, and effective pricing remain unknown;
  this is not a complete monthly estimate or a $10 guarantee. Sources:
  [external IP pricing](https://cloud.google.com/vpc/network-pricing#ipaddress)
  and [free-tier limits](https://cloud.google.com/free/docs/free-cloud-features).
- The `default` subnet exists in `us-central1`. No enabled IAP API or
  project-level OS Login value was returned by the checks; effective policies
  and the operator's required access remain to be verified.

### Read-only project inventory (2026-11-28)

- User selected IAP SSH, requested review before project-wide firewall changes,
  and set a target below $10/month. Budget alerts do not impose a hard cap.
- `v7p3r-lichess-bot` is active and billing is enabled. Compute instance,
  persistent disk, reserved address, and snapshot lists returned no entries.
  Two storage buckets remain, including an analytics bucket. Empty Compute
  lists do not establish that the project has no other chargeable resources.
- The default network has enabled ingress rules allowing SSH and RDP from
  `0.0.0.0/0` without target restrictions. Two additional public SSH rules
  target legacy production/test tags; a public port 8080 rule targets a labs
  tag. These rules apply to matching future instances; no instance was found.
- Compute API is enabled. A filtered enabled-service query returned no IAP or
  Secret Manager entries. Firewall, IAM, service enablement, budgets, and other
  resources were not modified. IAM role bindings, bucket access controls, billing
  charges, token status, and effective organization policies remain unverified.
- Further inspection found a ready Cloud Run service, `v7p3r-backend`, using
  the default Compute service account. That account has project-wide Storage
  Admin and Storage Object Viewer. Do not remove its existing roles or change
  its identity without separately investigating and validating the backend.
- Both existing storage buckets use uniform bucket-level access; public access
  prevention is inherited, not explicitly enforced. Their bucket IAM listings
  showed no `allUsers` or `allAuthenticatedUsers` grants. Effective inherited
  organization policy, inherited project grants, object history, and public
  exposure through other services were not comprehensively audited.
- No project metadata values for `enable-oslogin`, `enable-oslogin-2fa`, or
  `block-project-ssh-keys` were returned. This does not establish effective
  organization policy or the settings of any future instance.
- No Compute forwarding rules, routers, snapshots, or us-central1 scheduler jobs
  were listed. This is not a full inventory of all regions or cloud products.
- The default network has auto-created subnets; Private Google Access is off.
  IAP can reach a VM without a public IP, but lichess-bot needs outbound Internet
  access. Compare a public outbound IP with blocked public ingress against
  Cloud NAT costs before deciding; IAP alone does not provide Internet egress.

Proposed network changes, **not yet approved or executed**:

1. Establish an IAP-only ingress rule scoped to the bot VM tag, TCP 22, source
   `35.235.240.0/20`, and confirm IAP and OS Login permissions before deployment.
2. Plan to disable `default-allow-ssh`, `default-allow-rdp`, and the two
   `allow-ssh-lichess-*` public SSH rules after reviewing dependencies and
   obtaining explicit approval. The default SSH/RDP rules apply to all instances
   on the default network, so an IAP allow rule alone does not prevent public
   ingress when a VM has an external IP. Preserve rollback instructions.
3. Review the separately tagged labs HTTP rule and existing Cloud Run backend
   before touching them. No rules or service accounts have been altered.
4. Attach a dedicated bot service account with only verified necessary roles;
   do not reuse the broadly privileged Compute default service account.

References: [Google IAP TCP forwarding](https://cloud.google.com/iap/docs/using-tcp-forwarding)
and [Google Cloud Free Tier](https://cloud.google.com/free/docs/free-cloud-features).
Compute, public IP/NAT, disk, egress, storage, existing Cloud Run usage and
logging must be priced together using the actual billing account and region.
No substantiated monthly estimate or free-tier eligibility has been established.
- Release metadata records no Linux validation, no full regression pass, and
  zero benchmark games. The candidate still has documented UCI stop and draw
  handling issues and previously targeted unsupported .NET 6. These are production blockers,
  not reasons to claim that the bot is ready.

Before provisioning, propose an access model with restricted SSH (prefer IAP
tunneling without a public SSH rule if supported by project policy), a dedicated
least-privilege service account, protected runtime credentials, encrypted
persistent records, pinned dependencies, and a tested rollback. Review existing
network rules and their consumers before changing them; disabling a project-wide
rule can affect future or non-VM workloads. Verify exact permissions and costs
before enabling services or creating billable infrastructure.

This section supersedes the older dual-live-bot plan below. Status: approved;
local migration in progress. The user has
retired both old VMs; their current state has not been independently verified.

**Approved 2026-11-27:** local migration, verified private snapshot, existing
branches, V7P3R play settings with two concurrent games and standard chess
only, and identity "V7P3R Chess Engine - C0BR4 variant version 4.0."
Read-only GCP inventory is permitted. Provisioning and deployment remain gated.
Snapshot of 11 uncommitted Cobra files was verified at
`C0BR4 Chess Engine/engine-freezes/migration-v4-20261127-201011`.
Initial C# source, tests, and v18.3 reference archive have been copied with
hash checks. Existing Python root source remains in place during migration so
dependent scripts are not broken; its eventual archival is not yet complete.
Windows Release build, quiescence, perft/deadline, and 7,832 reference
evaluation parity cases passed after migration. .NET 6 is out of support.

The Cobra repository was clean at commit
`8241fd893f2af22fee47786d133d1343b4dea88a` when checked later on 2026-11-27.
All 50 active C# source/project files are present here; the UCI and project
metadata differences are the intended V7P3R identity changes. The historical
[v3.4 deployment report](C0BR4_v3.4_DEPLOYMENT_REPORT.md) was also preserved:
it records time forfeits and concurrent-game overload, relevant to the requested
two-game configuration. Those observations require fresh validation on the new
engine and VM. Historical Cobra binaries and other documents remain in the
original local repository and were not migrated; retain it as an offline archive
until their preservation and benchmark needs have been decided.

### Agreed direction

- Make this repository the sole active engine project; move the current Cobra
  v4 working tree, including its uncommitted changes, into this repository.
- Retain the Python V7P3R reference in a clearly labelled repository archive.
  Keep history intact; do not rewrite it as part of this migration.
- Use `v7p3r_bot` with one new VM in the existing V7P3R GCP project. The C#
  engine remains a UCI subprocess of the Python lichess-bot application.
- Use automated local PowerShell deployment, an external private token, and a
  tested rollback. Complete existing release gates before starting the bot.
- Archive the Cobra GitHub repository only after migration and user approval.

### Current evidence and policy conflicts

- Cobra is on `main` with uncommitted v4.0.2-dev changes. Preserve all modified
  and untracked source/tests/docs before migrating. A prior source freeze
  predates these changes and is not sufficient by itself.
- Current V7P3R `src/` is Python; its local config names `v7p3r_uci.py`.
  Cobra targets .NET 6, which is unsupported. Evaluate .NET 10 LTS and test
  the target Linux architecture before packaging; do not silently change engine
  behavior or imply a runtime upgrade is validated.
- The local V7P3R bot config accepts standard bullet through classical, rated
  and casual, with two concurrent games and automated matchmaking. Its outgoing
  matchmaking lists Chess960 even though incoming variants list only standard.
- The local Cobra config is standard/classical only, rated, one concurrent game,
  and disables automatic matchmaking. Both set ponder off and 1500ms overhead.
  These are local files, not proof of the last deployed configuration.
- Their differences require a deliberate policy decision. In particular,
  do not enable Chess960 merely because one configuration lists it: verify
  engine and bot support first. Test concurrency against VM capacity.
- The existing deployment script skips validation, has an obsolete local path,
  and puts token-bearing config into its staging package. It is not approved
  for use unchanged. Inspect both scripts and their call sites before replacing
  or refactoring them.

### .NET 10 evaluation

- With SDK 10.0.301, an explicit `net10.0` restore and Windows Release build
  succeeded without warnings. The resulting executable passed the UCI handshake,
  start-position perft depth 3 (8,902 nodes), and the existing five-position
  perft/deadline and board-restoration script.
- An explicit Linux x64 restore followed by a self-contained Release-Linux
  publish produced a binary (SHA-256
  `82577a50930d9710a2544b6a2e330deecb3d8ee951a570b1363f8a5898ad743b`).
  On 2026-11-28, that binary passed the UCI handshake and the five-position
  perft, deadline, and board-restoration checks in a network-isolated Linux
  amd64 Docker container using the locally available `tensorflow/tensorflow`
  image (image ID `sha256:f325279f01a3e742a1285d8d736b7e600f72ccf8b55cc19ee0a90b8cbfce4c7a`).
  This is not validation on the eventual VM or a complete release test.
- The same binary failed to start in the local CUDA Ubuntu base image because
  ICU was absent. Self-contained publishing does not eliminate all native OS
  dependencies; verify ICU and other runtime dependencies on the target VM.
  At the time, the project still targeted .NET 6; the later migration is
  recorded in the Secret Manager status section above.
- Evaluator parity, quiescence, full regression, and concurrency tests remain
  to be run against the .NET 10 candidate. Search and deployment blockers and
  all production gates remain in effect.

### Proposed phases

1. **Preserve and inventory.** Record both repository commits, hash and preserve
   the complete Cobra uncommitted source/test/doc state, and check for secrets.
   The existing source freeze is not an operational VM backup. Enumerate Python
   reference dependencies and public-safe Cobra source, documentation and tests;
   preserve existing history, LFS assets and local files. Do not copy binaries,
   caches, credentials, private configs or game records into public Git.
2. **Migrate locally.** Place the current active C# project in `src/`, move the
   Python engine and needed reference dependencies into a labelled tracked
   archive, and migrate relevant Cobra documentation and tests. Update path
   references, build instructions, UCI identity, lineage, changelog, and the
   authoritative deployment history without removing historical entries.
   Keep the archived Python reference runnable for regression and rollback.
   Decide namespaces and version identity before modifying code.
3. **Validate locally.** Build supported Windows and Linux targets; run UCI
   handshake, legal moves, existing evaluation parity, quiescence/perft/deadline
   regressions and complete historical regression tests. Resolve identified
   UCI stop, time-management and draw-handling blockers before live play.
   Compare the Python reference and C# candidate using controlled paired
   openings, reversed colors and time controls. Existing release gates require
   100% regression success, at least 50 benchmark games, specified acceptance
   criteria, time-control validation, and user validation. Record results
   honestly; throughput alone is not a strength comparison.
4. **Create an explicit release artifact.** Publish a self-contained Linux
   binary for the selected VM architecture, with source commit, version, hashes,
   dependency and build metadata. Test that exact artifact. Keep binaries and
   generated packages out of ordinary Git and Git LFS unless explicitly chosen.
5. **Harden local deployment.** Implement dry-run, staging, UCI/health checks,
   backup, atomic activation and rollback; surface every failed/skipped test.
   Never package or log tokens. Transfer the token separately through a secure
   approved mechanism into a restricted runtime secret file; generate runtime
   config privately, protect access, and preserve the previous secret on failed
   deployment. Verify the bot client version supports the selected config.
6. **Provision only after approval.** Inventory the correct GCP project,
   billing, network, service account, storage, and remaining resources read-only.
   Propose an e2-micro as the lowest-cost candidate to test, not a guarantee of
   adequate performance. If latency, memory, or CPU are insufficient at the
   approved concurrency, size up. Validate region/free-tier eligibility and
   estimate VM, disk, IP, network, logging, backups, and remaining resource
   costs with current pricing before requesting a budget and provisioning.
   A free-tier allowance is conditional and is not a guarantee of zero cost.
7. **Production and retirement.** After gates and explicit deployment approval,
   provision the single VM, install/pin the supported lichess-bot runtime,
   deploy the tested C# artifact, verify UCI and bot connectivity, and monitor
   initial games. Preserve rollback artifacts, records, and Git histories.
   Request separate explicit approval before archiving the Cobra GitHub repo or
   deleting any GCP resources. Confirm the old bot account stays intact.

### Security and operational invariants

- Keep live OAuth tokens outside both repositories, release packages, logs, and
  snapshots. Revocation/rotation is separate from changing the current tree:
  Git history and previously published objects can retain exposed credentials.
- Use the existing V7P3R token only if still valid and approved; never request
  its value in chat. Cobra token rotation is unnecessary for a retired account
  unless it remains active; revoke exposed credentials independently.
- Do not assume remote state, SSH identity, pricing, project permissions, or
  existing backups. Do not mutate cloud resources or make an account online
  during preparation. Lichess-bot continues to require a Python runtime even
  when the chess engine is C#.
- Preserve the configured game records and include them in a separate,
  user-approved backup policy. An engine binary rollback alone does not restore
  credentials, bot configuration, games, or VM resources.

### Decisions before implementation

Approve this migration plan and the pre-change preservation procedure. Choose
whether to preserve the dirty Cobra state as a reviewed commit or a verified
private snapshot; the user previously preferred no new feature branches. Decide
the initial bot policy where the two old configs conflict and approve the
engine naming/version convention. Provisioning, spending, production deployment,
and Cobra repository archival each require subsequent separate approval.

---

Status: staged plan approved; public-safe Cobra cleanup committed as dd67e04.
Archived v18.3 reference and evaluation-first implementation approved 2026-11-06.
The evaluation port is implemented; search alignment and release gates remain.

## Reference selection (2026-11-06)

Recommend the archived **v18.3.0 deployment source**, not today's root source,
as the behavioral reference. The deployment changelog records a 110-day first
run, a 1722 peak, and 1661 stable rating. These are historical observations,
not proof that it beats every later version in a controlled match.

Recover the reference from `archive/v7p3r-v18.3/src/`. This snapshot was
copied from commit `98706258b8bd093b144f11d286df8b9d31d9df7d`, historical
directory `lichess/engines/V7P3R_v18.3_20251229/src/`.
Do NOT use that commit's root `src/`: its engine header and UCI identity still
say v18.2. The archived engine and UCI Git blobs match the local archive;
the fast evaluator also matches the commit's root evaluator.

Reference SHA256 fingerprints:

| File | SHA256 |
|---|---|
| v7p3r.py | 3A41C478DB7ED96AB30856EB95052AF4C080FE6A2DD293F180384DDB49E9E2AD |
| v7p3r_fast_evaluator.py | AF554D64D6E9482F03740409A69E50182379EAE1113F98FF585F1CC2B04ACE35 |
| v7p3r_uci.py | 025FAABB78D6196BE8DABD7358AEDE81BEB0F2A67C7924595649E528D3D6B265 |

Use the complete archived source directory for dependencies, not a mixture
of current and historical Python modules. Preserve it unchanged.

Reasons not to choose alternatives automatically:

- v18.4 was rolled back for declining results.
- v18.3's second deployment had a documented 37.5% time-forfeit rate (3/8).
  Timing/dead-code failures must not be blindly reproduced in C#.
- v18.5 strips overhead, but this changelog provides no corresponding results.
- v18.6.3 is marked deploying/test without a completed performance record.
- The changelog's active-version fields conflict and its last-updated date
  predates some entries. It cannot establish current production identity.
- The success-analysis document has a peak-date inconsistency and discusses
  v18.4 aspiration windows; do not infer v18.3 behavior from those examples.

### First Cobra v4 implementation slice

Continue in the existing Cobra branch and root source, as requested. No new
branch, reset, deployment, or automatic commit is needed.

1. Establish build and UCI baselines before edits.
2. Port the archived fast evaluator's material values, exact PST orientation,
   phase predicates, and strategic terms, plus engine-level adjustments on
   the active evaluation path. Do not retain extra Cobra terms invisibly:
   this would compare different heuristics rather than language implementations.
3. Add deterministic component and total-score parity fixtures covering both
   sides to move, opening/middlegame/endgame boundaries, and asymmetric positions.
4. Update Cobra identity/version and development documentation for
   `4.0.0` as an unreleased candidate; do not claim a finished twin or release.
5. After evaluation parity, align search incrementally: ordering, TT semantics,
   quiescence/check handling, mate distance, repetition, and deadline enforcement.
   Existing Cobra search checks time only between iterations; resolve this before
   timed live matches. Preserve board state on search interruption.
6. Document intentional corrections separately from literal parity. Run
   fixed-depth and equal-time matches only after the relevant checks pass.

Approval requested: selected archived v18.3 reference and evaluation-first
implementation slice. Existing history and the cleanup commit remain the
rollback points; no additional engine freeze unless requested.

Approval received with a requested freeze. No existing freeze utility was found.
A hash-verified source-only snapshot was created outside both repositories at
`C0BR4 Chess Engine/engine-freezes/pre-v4-20261106-082249`.
Runtime credentials, active games, and VM state were not copied.

First-slice result: Cobra Release build passed; 7,832 Python-oracle evaluations
matched each component and total. Default search and UCI eval use the new
evaluator. Search parity is not complete. Existing UCI `perft 3` returned 20
instead of 8,902, recorded as an unresolved release blocker, not a passed check.

## Goal

Realign Cobra v4 with a pinned V7P3R reference, validate both locally, then
operate both bots for 7-14 days. Select one engine backend for `v7p3r_bot`.
Retire the `c0br4_bot` service after explicit approval, preserving its source,
builds, and rollback configuration. Do not delete the Lichess account.

Neither language choice nor nodes per second establishes playing strength.
The comparison must measure playing strength, reliability, and resource use.

## Verified local starting point

- V7P3R is on `main` with no worktree changes at inspection.
- The V7P3R source header identifies v18.6.3 as a test build. This is not
  evidence of the engine version currently running in production.
- The root `deployment_log.json` required by repository instructions is absent.
- The PowerShell deployment script uses a legacy local destination, skips
  validation while reporting it as passed, and leaves production upload manual.
  It reads an external token but also copies a token-bearing configuration into
  its staging package. Do not use this as a verified release process yet.
- Cobra is on `lichess-classical-v3.4`; its project declares version 3.4.0
  and targets .NET 6. Generated historical build files are modified and some
  tracked deployment files are deleted. Preserve these changes before cleanup.
- Both `dotnet` and `gcloud` are available locally. Cloud authentication,
  actual VM topology, running versions, capacity, and service health remain
  unverified.

## Phase 1: preservation and read-only inventory

1. Use dedicated feature branches in both repositories if approved.
2. Record commit IDs and preserve uncommitted Cobra changes separately; history
   does not preserve uncommitted edits. Do not reset or discard the worktree.
3. Offer the existing engine-freeze procedure before changes. Locate and inspect
   it before running it; never put credentials in a tracked snapshot.
4. Inspect existing match tooling before adding another harness.
5. Inventory cloud instances, containers, engine paths, service configuration,
   resource limits, and running UCI identities using read-only commands.
   Never print token values or unfiltered secret-bearing configuration.
6. Reconcile deployed versions with source before choosing the reference.

## Phase 2: reproducible and secret-safe local operation

- Repair the existing deployment entry point rather than add competing scripts.
- Separate source-only engine packages from private runtime credentials.
  Never bundle credentials into release archives or public build artifacts.
- Require explicit engine/backend, version, destination, and validation status.
- Add a local validation/dry-run mode with no cloud mutations.
- Record source commit, package hash, runtime, UCI identity, and test results.
  Failed or skipped checks must never be reported as passed.
- Test UCI readiness, legal moves, search deadline handling, process exit,
  failure reporting, and rollback selection before deployment.
- Establish the required deployment log without inventing historical entries.
- Keep old engines locally. Ignore rules alone do not untrack existing files:
  review any index cleanup and preserve the local copies.

## Phase 3: Cobra v4 alignment

- Pin V7P3R behavior from the selected reference, not historical feature claims.
- Map evaluation terms, score perspective, phase calculation, move ordering,
  transposition bounds, quiescence/check handling, repetition, mate scoring,
  principal variation, and time control operation by operation.
- Port incrementally, preserving Cobra's verified board/move-generation core.
- Require matching-position evaluation and fixed-depth search checks, with
  documented tie-breaking differences, before calling the engines twins.
- Compare both equal-work search behavior and equal-time playing strength.
  Different speed naturally produces different depth at equal time.
- Update Cobra version references and change documentation for v4 candidates.
  Keep the V7P3R reference unchanged unless a separately approved fix is needed.

## Phase 4: local acceptance and live trial

- Pass the repository regression and release gates before production changes.
- Use paired openings with colors reversed, identical time controls, equal
  resource budgets, and controlled book settings in local matches.
- Run at least 50 games, with color and time-control coverage; preserve PGNs,
  failures, exact versions, settings, and elapsed/resource measurements.
- Only then deploy approved candidates with private per-account credentials,
  a tested rollback path, and verified UCI/service readiness.
- Start the 7-14 day observation window after both candidates are healthy.
  Pin versions throughout; restart the window after material engine changes.
- Use scheduled direct challenges with concurrency limits and backoff.
  Do not interrupt active games or overwhelm shared VM resources.
- Treat public rating changes as supporting evidence, not a controlled result:
  opponent mix and account rating history differ.
- Report wins/draws/losses, uncertainty, time forfeits, illegal moves, crashes,
  move latency, CPU, peak memory, and actual infrastructure cost.
- Inconclusive results extend testing; do not automatically declare a winner.

## Phase 5: consolidation

After user approval of the evidence:

1. Configure `v7p3r_bot` to launch the winning UCI backend.
2. Verify account identity, engine identity, readiness, and initial games.
3. Drain active games and disable `c0br4_bot` auto-restart/challenge scheduling.
4. Stop only its identified service/container. Do not stop a shared VM.
5. Decommission a dedicated VM only after verifying no other workloads depend
   on it and receiving explicit approval. A stopped container alone does not
   eliminate the cost of a running VM.
6. Preserve private rollback assets and both public source histories.

## Approval boundary

Approve branch/rollback preparation and optional engine freeze first.
Implementation proceeds locally after that feedback. Cloud deployments,
paid resource creation, service shutdown, and account/token changes require
separate explicit approval. No live services have been changed by this plan.
