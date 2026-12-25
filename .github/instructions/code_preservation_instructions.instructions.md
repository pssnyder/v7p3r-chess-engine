---
applyTo: '**'
---
Coding standards, domain knowledge, and preferences that AI should follow.

When updating code files, be cautious not to remove functional code that is needed in order for files to run.
You're aim with code updates, enhancements, and even refactors should be to preserve existing functionality.
Unless instructed to remove features, all code should return the same outputs and function the same when you are done.

## Version History Preservation
- The active engine is C#. Read its version from `src/C0BR4ChessEngine.csproj`
  and the UCI identity in `src/C0BR4ChessEngine/UCI/UCIEngine.cs`.
- Preserve version lineage in file headers or focused documentation where it
  already exists.
- Keep Python source in `archive/` unchanged; it is a behavioral reference and
  final historical implementation, not the active engine.
- Maintain CHANGELOG.md entries for historical record - NEVER delete old entries
- Consult tracked deployment docs and Git history for rollback context. A
  `deployment_log.json` is not currently authoritative unless restored and
  explicitly documented.
- Document WHY changes were made, not just WHAT changed (rationale in CHANGELOG)

## Regression Prevention
- Before removing or changing evaluation code, check CHANGELOG.md for historical context
- Review deployment history for similar rollbacks and known failure patterns
- Consult the consolidation and alignment notes before major engine changes
- If previous version had a feature, preserve it unless explicitly instructed to remove