# Retired deployment package directory

Versioned Python deployment packages no longer belong in the active checkout.
Their history remains available in Git, while the selected evaluator
reference and final Python implementation are tracked under:

- `archive/v7p3r-v18.3/`
- `archive/v7p3r-v18.6.3/`

This directory is ignored except for this explanation and deliberately
contains no executables, archives or duplicate source snapshots. Build the
current C# executable from `src/C0BR4ChessEngine.csproj`; do not revive the
historical Python/Docker deployment workflow from Git without reviewing the
current systemd deployment guide.
