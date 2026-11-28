# Engine consolidation and controlled comparison

## Revised migration and bot plan (2026-11-27)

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
  handling issues and targets unsupported .NET 6. These are production blockers,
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
  The project still targets .NET 6 by default; these were command-line
  evaluations, not a runtime migration.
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

Recover the reference from commit
`98706258b8bd093b144f11d286df8b9d31d9df7d`, directory
`lichess/engines/V7P3R_v18.3_20251229/src/`.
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
