# Repository housekeeping plan

## Goal

Make `main` describe the current C# engine clearly while preserving the final
Python implementation as a deliberate historical reference. Reduce local Git
overhead and prevent future generated artifacts from being committed. Do not
rewrite engine behavior, VM configuration, live results or published history
as part of this housekeeping.

## Audit on 2026-12-24

- The current branch is `main`, with 564 commits and 511 tracked files.
- The worktree is approximately 370 MB.
- The `.git` directory is approximately 1.09 GB:
  - the active pack is about 445 MB;
  - loose objects are about 37 MB;
  - 12 garbage objects/files total about 525 MB;
  - Git reports abandoned `.git/objects/pack/tmp_pack_*` files.
- The largest current tracked files are old deployment executables in
  `lichess/engines/` (about 8.2 MB each), not C# source.
- Generated `.NET` `bin/` and `obj/` files exist locally but are ignored.
- Current `src/` mixes C# production code with the final Python v18.6.3 files.
- `testing/` mixes active C#/bot tests with version-specific Python v19-era
  diagnostics, profiles and experiments.
- Historical database/model/executable paths appear in older history, even
  though many are absent from the current tree. Changing `.gitignore` does not
  remove those blobs from Git.

## Proposed reversible phases

### 1. Establish a clean baseline

Commit the existing C# live-deployment documentation separately from cleanup.
Create a cleanup branch from that commit. Do not amend or rewrite existing
commits. The owner's external repository ZIP is the initial safety copy.

### 2. Finalize Python source history

Keep `archive/v7p3r-v18.3/` because C# parity tests intentionally use its
unchanged evaluator as a behavioral reference. Create a final
`archive/v7p3r-v18.6.3/` snapshot from the current tracked Python source and
document its role as the final Python production implementation. Move, rather
than silently delete, the Python files out of `src/`.

`src/` should then contain C# sources, the project file and C#-specific
diagnostics only. Remove or archive `src/test_safety.py`, because test files
belong in `testing/`.

### 3. Separate active tests from historical experiments

Retain the tests that validate the current C# engine, UCI integration,
authentication, startup, evaluator parity, perft/deadline and quiescence.
Move Python v19-specific diagnostics, one-off profiles and stale tuning
experiments into a clearly documented Python-history area, or remove them from
the main checkout with Git retaining their history. Do not delete a test until
its references and intended replacement are checked.

### 4. Tighten storage rules

Update `.gitignore` and repository documentation to exclude:

- build outputs and self-contained published executables;
- Python and test caches;
- package archives and local source bundles;
- databases, PGNs, downloaded puzzle/model data and analytics results;
- private deployment/runtime copies and credentials.

Keep the small, source-level configuration examples and reference source that
active tests require. Add narrow exceptions instead of unignoring broad
directories.

Gitignore rules affect future files only. Removing already tracked artifacts
requires a reviewed `git rm --cached` step after any external backup is
confirmed.

### 5. Safe local Git maintenance

First verify references and the external backup. Then run repository integrity
checks and ordinary maintenance. `git gc` may reclaim unreachable objects and
the 525 MB of garbage reported in this audit, but that unreachable content
cannot subsequently be recovered from the local repository after pruning.
This is a local maintenance operation; it does not shrink remote history.

Recommended learning sequence:

1. Use `git fsck --full` before pruning.
2. Use `git reflog` to understand recovery windows.
3. Prefer `git gc` after a durable backup, not manual deletion in `.git`.
4. Use `git maintenance start` for scheduled optimization.
5. Measure again with `git count-objects -vH` and `git fsck --full`.

### 6. Optional history reduction, only as a separate decision

Do not perform `git filter-repo`, filter-branch, force-push, or blanket LFS
migration during ordinary cleanup. Removing historical database/model/binary
blobs from all revisions can shrink shared repository storage, but it rewrites
commit IDs and requires coordination with every clone, branch, tag and CI
consumer. Git LFS also does not automatically reduce blobs already in normal
history.

If long-term remote storage or clone speed remains unacceptable after phases
1-5, produce a separate inventory and a dry-run rewrite plan. That plan must
identify preserved refs, the filter rules, backup clone, mirror destination,
force-push scope and collaborator recovery steps before execution.

## Validation

After each phase:

- build the C# engine for Windows and Linux;
- run the active C# UCI/perft/quiescence/integration tests;
- run the secret-handling tests;
- confirm no token-bearing or generated runtime files are staged;
- use `git diff --cached --stat` and an explicit review before committing;
- retain game collection and the live VM unchanged.

## Executed on 2026-12-24

The owner approved a dedicated `housekeeping/csharp-focus-2026` branch, no
history rewrite, an external ZIP backup, and irreversible pruning of the
reported unreachable local Git garbage. Integrity checking found no corruption;
it listed 128 unreachable records. The ZIP at
`../v7p3r-chess-engine_20261224.zip` was confirmed at 172,774,318 bytes.

Commit `f8d0df27` created the final Python boundary:

- tracked `archive/v7p3r-v18.3/` for evaluator parity;
- archived the final v18.6.3 implementation;
- moved Python v19 experiments and old deployment scripts;
- removed duplicate versioned deployment executables/source packages from the
  current `lichess/engines/` checkout;
- left active C# and bot/security tests in `testing/`.

Post-move validation passed for the Windows Release build, five-position
perft/deadline checks, quiescence, all 7,832 evaluator cases and six Python
benchmark/secret unit tests. No engine algorithm or project version changed.

After the final cleanup commit, run local maintenance and record actual
before/after values:

```powershell
git fsck --full
git gc --prune=now
git count-objects -vH
git fsck --full
```

Do not remove the current branch/reflog references for this maintenance.
Remote history and Git LFS billing are unchanged by `git gc`; reclaiming remote
historical objects requires a separately approved history rewrite.

### Maintenance result

Post-commit `git fsck --full` passed. Ordinary `git gc --prune=now` reduced
the repository database from 1,091,245,174 bytes to 968,102,260 bytes, but
reported one exact orphan with no pack index:

`pack-3e931c599c718feda1d7b8fecaaba2cd4a5a1d70.pack`

The file was 462,995,382 bytes, SHA256
`55433BF817EF398EA00B3BCB3F989B0CEF62B9914437F938E58499488C6054ED`. It was not
readable by Git and could not serve reachable history. With the owner's
approved garbage-pruning scope and a successful integrity check, that exact
file was removed. No wildcard or broad `.git` deletion was used.

Final `git fsck --full` passed. The database is 505,106,878 bytes, down
586,138,296 bytes (about 559 MiB or 53.7%) from the immediately pre-maintenance
measurement. Final object accounting reports one 448.05 MiB pack, zero loose
objects and zero garbage. Published history was not rewritten, and the remote
Git/LFS objects are unaffected.

## Decisions required before implementation

- Create a dedicated cleanup branch, or keep all changes on `main`.
- Permit irreversible removal of the reported unreachable local Git garbage.
- Keep Python v18.6.3 as an archived tracked source snapshot.
- Move historical Python-only tests out of `testing/`, rather than merely
  leaving them untouched.
- Defer history rewriting and LFS migration to a separately approved phase.
