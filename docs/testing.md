# Verification and Testing Strategy

`radoxv/tensor` validates correctness, memory safety, and contract compliance
through layered, non-overlapping gates.

## Verification Layers

| Layer | Command | What it proves and its limits |
| --- | --- | --- |
| Import DAG | `make check-imports` | Enforces strictly acyclic imports (`tensor.quantized -> tensor -> {kernels, memory, base}`), allowed `v.mod` dependencies, and zero production `drift_v`/`log`/`os` imports |
| Docs & Quick Start | `make check-docs` | Enforces `v.mod`/`tensor.version` parity, `.v-version`/`vlint.toml` parity, DRIFT contract/case counts, module docs coverage, internal link integrity, and compiles README Quick Start under `-W -gc none -check` |
| External Consumer | `make ext-probe` | Compiles and runs an external consumer outside the repo importing `tensor` and `tensor.quantized` under both default GC and `-gc none` |
| Formatting & Vet | `make fmt`, `make vet` | Enforces canonical `v fmt` and zero `v vet` diagnostics across **all** `.v` files including `*_test.v` and `examples/` |
| Native Unit, Boundary & Law Suites | `make test` | Runs all `*_test.v` suites and public examples: negative strides, overflow, zero-sized/scalar shapes, aliasing, budget exhaustion, DLPack C-ABI & single-consumption, quantization rounding/calibration/packing/CRC32C/dot overflow, plus seeded law suites against independent widened oracles |
| Manual Memory Sanitizers | `make lsan` | Compiles and executes every `*_test.v` binary and every `examples/*/main.v` directly under `-gc none` + GCC ASan/LSan/UBSan (`detect_leaks=1`, `exitcode=23`) verifying 0 leaks and 0 UB |
| Semantic Lint | `make lint` | Runs `vlint check-config` and full-tree `vlint --config vlint.toml .` with 0 diagnostics |
| DRIFT Contracts & Mutants | `make drift-check`, `make drift-gate`, `make bridge-provenance` | Validates `.drift/` schema/bindings, executes `tools/drift/tests/` under `-W -gc none` against the SHA-256-verified `drift_v` bridge, and runs `drift gate` with contract-mutant discrimination |

## Oracle & Seed Discipline

- **Independent oracles:** law and differential tests compute expected values
  via explicit widened multi-index loops, independent `i128`/widened `i64`
  arithmetic, or explicit `unpack` + scalar matmul — never by reusing SUT
  stride coalescing, packing, or fast-path kernels.
- **Pinned seeds:** randomized shape/stride/quantization property suites use
  deterministic seeded `kernels.random` generators with fixed seeds recorded in
  test code so counterexamples are reproducible across runs and platforms.
- **No false greens:** negative tests assert exact stable `errors.code_of(err)`
  and `errors.category_of(err)` values and verify destination state is
  bit-for-bit unchanged on error-atomic failures.
- **Countergreen review:** before publishing a green release, run a Countergreen
  test-adequacy pass over changed lines to identify surviving plausible bugs or
  missing boundary assertions.

## ThreadSanitizer (`make tsan` / `make check-ci`)

- `make tsan` compiles and executes `tensor_test.v ops_test.v quantized/quantized_test.v` under `-gc none -cc gcc -fsanitize=thread` (with `setarch "$(uname -m)" -R` and `TSAN_OPTIONS=halt_on_error=1:second_deadlock_stack=1`) exercising concurrent `spawn` workers with `0` data races.
- `make check-ci` runs `make check` followed by `make tsan` (matching Linux CI `run_tsan: true`).
