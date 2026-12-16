# Evidence and Reproducibility

`tools/drift/run-drift.sh` allocates a fresh `.drift-work/run.*` directory per
invocation after verifying the CLI digest and vendored bridge checksums.
Resolved views, the mutant plan, proof shards, native output, toolchain/commit
metadata, and exit code remain retained on success or failure. Never mix shards
across invocations or reuse stale evidence from earlier commits.

For authenticated DRIFT CLI installation, verify the upstream release signature
and trust root, then write the verified **executable** SHA-256 as one hex digest
in `tools/drift/cli.sha256`. This digest is platform-specific; never derive it
from an unverified download.

`bash tools/drift/run-drift.sh pilot` runs the local gate;
`bash tools/drift/run-drift.sh release` requests the explicit upstream release
phase. Neither establishes trusted workflow provenance or independently
observed acceptance by itself. Missing required evidence is a blocker, never a
waiver.

## Current Contract Status

`.drift/config.toml` and all 5 contracts in `.drift/contracts/tensor-*.toml`
(55 cases total) use schema `0.3` with the vendored MIT V bridge in
`tools/drift/bridges/drift_v/` (`make bridge-provenance`). Three unchanged
contracts (`tensor-core`, `tensor-ops`, `tensor-dlpack`) remain owner-approved
and green; the two updated `v0.2.0` contracts (`tensor-quantized`,
`tensor-quantized-packed`) have all bound proof tests passing locally under both
TCC (`make drift-gate`) and GCC AVX2 (`make drift-gate-gcc`) and await explicit
owner `drift approve` before release qualification. Protected upstream
CI workflows and owner-authenticated CLI digests (`tools/drift/cli.sha256`)
remain governed by `docs/governance.md`.
