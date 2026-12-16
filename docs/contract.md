# Behaviour Contracts and DRIFT Assurance

DRIFT schema `0.3` is the sole authoritative source for approved behavioural
contracts (pinned CLI version in `tools/drift/cli-version` and upstream
revision in `tools/drift/revision`). `README.md` and `docs/modules/*.md`
explain the API; they never override approved contracts.

## Contract Plan (5 Contracts / 55 Cases)

All 5 contracts use the typed `tensor-api@1` profile
(`.drift/profiles/tensor-api@1.toml`), where:
- `when.*` specifies deterministic scenarios and inputs;
- `then.ok`, `then.int_output`, `then.int_secondary`, `then.int_tertiary`,
  `then.float_output`, `then.float_secondary`, `then.bool_output`,
  `then.bool_secondary`, `then.text_output`, and `then.items` capture expected
  observations;
- `then.error_code` records the stable decimal error code as text (`""` on
  success) and `then.category` records the canonical `base.errors.Code` name —
  never fragile diagnostic prose.

| Contract file | Surface | Code binding | Core verified properties |
| --- | --- | --- | --- |
| `.drift/contracts/tensor-core.toml` | `tensor.core` | `tensor.v`, `shape.v`, `layout.v`, `view.v`, `tensor_test.v`, `tensor_laws_test.v` | NumPy broadcasting, checked shape overflow, zero-value fail-closed, negative strides & flip bounds, transpose/axis validation, zero-copy `reshape_view` vs `reshape_copy`, mutable self-overlap rejection, scalar/zero-sized lifecycle, `base.resources.Budget` limits |
| `.drift/contracts/tensor-ops.toml` | `tensor.ops` | `ops.v`, `ops_test.v` | Strided and contiguous `sum_f64`, `sum_compensated_f64`, `dot_f64`, broadcast `add_into_f64` with overlap atomicity, `scale_into_f64`, strict FMA `axpy_into_f64`, strided error-atomic `matmul_into_f64`, `sum_i64` overflow policies |
| `.drift/contracts/tensor-dlpack.toml` | `tensor.dlpack` | `dlpack.v`, `dlpack_test.v` | C-ABI `DLTensor` layout & `DType`/`Device` mapping, borrowed export with non-zero offset & negative stride, O(1) owning move (`into_dlpack`) invalidating source, single-consumption enforcement, `consume_into_tensor` error atomicity, `strides == nil` compact C-order import, unaligned `byte_offset` rejection, non-CPU device rejection |
| `.drift/contracts/tensor-quantized.toml` | `tensor.quantized` | `quantized/quantized.v`, `quantized/calibration.v`, `quantized/quantized_test.v` | Positive finite scale & reciprocal check, zero-point domain, `.unset` & zero-value fail-closed, symmetric `i8` & affine `u8` quantize/dequantize rounding modes, per-channel axis scaling, absmax/minmax/percentile/mse_grid/histogram_mse/histogram_kl calibration with measured error & explicit `min_scale` |
| `.drift/contracts/tensor-quantized-packed.toml` | `tensor.quantized.packed` | `quantized/pack.v`, `quantized/dot.v`, `quantized/dot_i8_simd.h`, `quantized/quantized_laws_test.v` | Versioned CRC32C-checked `q8_0_v1` & `q4_0_v1` packing/wire round-trip & corruption rejection, widening `checked_i32`/`checked_i64`/`saturating_i32` dot overflow & prefix-overflow control, contiguous/strided `dot_i8_view`, affine zero-point dot & error-atomic packed GEMV |

## Governance Rules

- `.drift/config.toml` and all 5 contracts in `.drift/contracts/tensor-*.toml`
  require explicit owner approval before release qualification.
- **Owner-only approval:** agents never execute `drift approve` on behalf of
  the owner, never fabricate `tools/drift/cli.sha256`, and never synthesize
  event shards or receipts.
- **No production dependency on DRIFT:** `tools/check_imports.py` fails if any
  production source imports `drift_v`.
- `verified` covers only declared predicates under the pinned bridge protocol;
  `killed` measures contract-mutant sensitivity, not implementation mutation
  score. See `docs/governance.md` and `docs/evidence.md`.
