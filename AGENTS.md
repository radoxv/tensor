# Agent guide

`radoxv/tensor` — Phase 06 V library (compiler pin: `.v-version` / `tools/v-commit`).
Support both default GC and `-gc none`.
Allowed external runtime dependencies: strictly `radoxv/base`, `radoxv/memory`,
and `radoxv/kernels` (plus transitive `radoxv/collections` if declared in `v.mod`).

## Read only what the change needs

1. Start with the target module (`tensor` root files or `quantized/`) and nearby tests.
   When DRIFT is active, use `drift recall query` to locate the relevant seam.
   Do not bulk-read `docs/` or all contracts.
2. Public API → `docs/api-design.md` and `docs/modules/tensor.md` or `docs/modules/quantized.md`.
3. Manual memory (`-gc none`), view lifetimes, or DLPack ownership → `docs/ownership-lifetime.md`.
4. Covered behaviour → only the affected `.drift/contracts/<id>.toml` and the DRIFT skill.
5. V compiler or `vlib` bugs → follow the [upstream V guide](https://github.com/radoxv/.github/blob/main/docs/upstream-v.md).

## Hard invariants

- Keep imports strictly acyclic (`tensor.quantized -> tensor -> {kernels, memory, base}`);
  never import `drift_v`, `vlib/log`, `os`, or lateral/higher repositories in production.
  Run `make check-imports`.
- Fail closed on `.unset` enum policies, zero-value structs (`Shape{}`, `TensorLayout{}`,
  `Tensor{}`, `TensorView{}`, `DLPackCapsule{}`, `Scale{}`, `QuantParams{}`,
  `QuantizedTensor{}`, `PackedWeights{}`), overflow, out-of-bounds strides, and non-finite
  inputs under `.reject`. Preserve error atomicity on mutating operations.
- Keep `unsafe` confined to pointer views, backing buffer interop, and DLPack C-ABI
  export/import. Make every owning type's `destroy()` idempotent under `-gc none`.
  Set `V_C_ERROR_BUG_REPORT_DISABLED=1` for all V checks.
- Never weaken checks or oracles. Preserve negative cases and failing seeds; report missing
  or blocked evidence. Never fabricate observations or reuse stale evidence.
- Never run `drift approve` on the owner's behalf. Never edit trust roots or workflows
  without explicit owner approval.
- Update `CHANGELOG.md` under `## [Unreleased]` or use the `skip-changelog` label.
  On green code PRs, consider a [Countergreen](https://github.com/rad-ox/countergreen)
  test-adequacy review before merge and an [Assertide](https://github.com/rad-ox/assertide)
  evidence-bound check on completion/release handoffs.

## Verify

- `make check-imports`, `make check-docs`, `make ext-probe`, `make fmt`, `make vet`,
  `make test`, `make lsan`, `make lint`, `make drift-check`, `make drift-gate`,
  `make bridge-provenance`; `make check` runs all together.
- Start with checks closest to the change; report exactly what passed, failed, or was not run.
