# tensor

[![CI](https://github.com/radoxv/tensor/actions/workflows/ci.yml/badge.svg)](https://github.com/radoxv/tensor/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![GitHub Sponsors](https://img.shields.io/badge/Sponsor-rad--ox-ea4aaa?logo=githubsponsors)](https://github.com/sponsors/rad-ox)

Explicit-policy typed tensors, checked strided views, DLPack C-ABI
interoperability, and blockwise quantization for **V**.

- Separate mechanism from policy: memory layout (`MemoryOrder`), element type
  (`DType`), device descriptor (`Device`), floating-point evaluation
  (`kernels.FpMode`), NaN handling (`kernels.NanPolicy`), integer overflow
  (`kernels.OverflowPolicy`), view aliasing (`memory.AliasPolicy`),
  quantization scheme, rounding, calibration floor, packing format, and
  accumulator overflow (`AccumPolicy`) are always explicit. Unset enums and
  zero-value structs fail closed.
- Built on lower ecosystem layers without redefining buffers or scalar kernels:
  [`radoxv/base`](https://github.com/radoxv/base),
  [`radoxv/memory`](https://github.com/radoxv/memory), and
  [`radoxv/kernels`](https://github.com/radoxv/kernels) are the sole runtime
  dependencies (Phase 06 acyclic DAG).
- Supports default GC and `-gc none` (with ASan/LSan/UBSan 0-leak verification
  via `make lsan`). Owning containers expose idempotent `destroy()`; views and
  layouts are non-owning stack values with zero heap allocations.

## Installation

Add `tensor` and its runtime dependencies to your `v.mod`:

```v
Module {
	name: 'my_app'
	version: '0.1.0'
	dependencies: [
		'https://github.com/radoxv/tensor',
		'https://github.com/radoxv/kernels',
		'https://github.com/radoxv/memory',
		'https://github.com/radoxv/base',
	]
}
```

## Quick Start

Create a 2D tensor, inspect a zero-copy transposed view, compute a strict
reduction, and quantize into a validated symmetric INT8 tensor.

```v
module main

import base.errors
import tensor
import tensor.quantized

fn run() ! {
	shape := tensor.shape_2d(2, 3)!
	mut t := tensor.full[f64](shape, 2.0, .row_major)!
	defer {
		t.destroy()
	}

	view := t.as_view()!
	tr := view.transpose_2d()!
	assert tr.shape().dim(0)! == 3
	assert tr.shape().dim(1)! == 2
	assert tensor.sum_f64(view, .strict, .reject)! == 12.0

	scale := quantized.new_scale(0.5, 0, .i8, .symmetric)!
	mut params := quantized.per_tensor_params(scale)!
	defer {
		params.destroy()
	}
	scheme := quantized.symmetric_i8_scheme(.nearest_even, .reject)!
	mut qt := quantized.quantize_f64(view, &params, scheme)!
	defer {
		qt.destroy()
	}
	assert qt.numel() == 6
	assert qt.at_raw_i64(0)! == 4
}

fn main() {
	run() or {
		errors.destroy_error(err)
		eprintln('tensor quick start failed')
		exit(1)
	}
}
```

See the runnable examples in [`examples/basic/`](examples/basic/) (strided
views, broadcasting, matmul, DLPack) and
[`examples/quantized/`](examples/quantized/) (calibration, blockwise packing,
quantized dot and GEMV).

## Modules

| Module | Import | Use it for |
| --- | --- | --- |
| [Tensor](docs/modules/tensor.md) | `import tensor` | `DType`, `Device`, `Shape` broadcasting, checked signed-stride `TensorLayout`, zero-copy `TensorView[T]`/`TensorMutView[T]` (`transpose`, `slice_axis`, `flip_axis`, `reshape_view`, `broadcast_to`), `Tensor[T]` (with optional `base.resources.Budget`), DLPack v1.0 C-ABI interop, and strided `f64`/`i64` ops delegating to `kernels` |
| [Quantized](docs/modules/quantized.md) | `import tensor.quantized` | Positive-scale `Scale`/`QuantParams`, per-tensor and per-channel `QuantizedTensor`, measured-error `Calibration`, CRC32C-checked versioned `PackedWeights` (`q8_0_v1`, `q4_0_v1`), and overflow-controlled `QuantizedDot` / packed GEMV |

## Documentation

- [Architecture and import DAG](docs/architecture.md) · [API design](docs/api-design.md)
- [Ownership, lifetime, and `-gc none` safety](docs/ownership-lifetime.md) · [Mathematical laws](docs/laws.md)
- [DRIFT contracts](docs/contract.md) · [Testing](docs/testing.md) · [Governance](docs/governance.md) · [Evidence](docs/evidence.md)
- [Release checklist](docs/release.md)

## Scope and Non-Guarantees

- CPU host execution only in `v0.1.0`. Non-CPU `DeviceType` tags (`.cuda`,
  `.vulkan`, `.metal`, `.rocm`, `.opencl`, `.webgpu`) exist solely as typed
  DLPack metadata descriptors (`new_device`, `to_dlpack`/`device_from_dlpack`);
  CPU import and compute fail closed with `err_unsupported_device`.
- DLPack v1.0 C-ABI (`DLManagedTensorVersioned`) layout and field offsets are
  verified on 64-bit little-endian targets (Linux x86-64 / Windows x64); 32-bit
  C-ABI targets are unsupported in `v0.1.0`.
- V does not provide compile-time borrow checking. View lifetime safety,
  non-aliasing of externally borrowed slices, and single-owner `destroy()`
  under `-gc none` are documented runtime contracts verified by ASan/LSan/UBSan
  and tests, not static compiler proofs.
- No hidden fallback copies (`reshape_view` fails closed when a zero-copy
  representation is impossible; use explicit `reshape_copy`) and no hidden
  default quantization floors or rounding modes.

## Verification & Development

Pinned toolchain, lint policy, dependency versions, and DRIFT metadata live in
[`.v-version`](.v-version), [`tools/v-commit`](tools/v-commit),
[`vlint.toml`](vlint.toml), [`.github/workflows/ci.yml`](.github/workflows/ci.yml)
(`v_deps`), and [`tools/drift/cli-version`](tools/drift/cli-version)
(5 contracts / 52 cases). Install `radoxv/base`, `radoxv/memory`, and
`radoxv/kernels` in `~/.vmodules` or check them out as siblings under the same
parent directory.

```sh
make check   # imports, docs and Quick Start, external probe, fmt, vet, tests,
             # ASan/LSan/UBSan, lint, DRIFT with mutants, bridge provenance
make package # reproducible source archive and SHA256SUMS in .build/dist
```

[Organization CI](https://github.com/radoxv/.github) runs documentation checks,
native Linux and Windows tests, external consumer probes, and Linux sanitizer
and lint checks. `make lsan` compiles and runs every native test file and
example under `-gc none` with ASan/LSan/UBSan. The local DRIFT gate is
separate from ordinary CI; see [governance](docs/governance.md) and
[evidence](docs/evidence.md).

## Community & Support

- [Contributing](https://github.com/radoxv/.github/blob/main/CONTRIBUTING.md) · [Code of Conduct](https://github.com/radoxv/.github/blob/main/CODE_OF_CONDUCT.md)
- [Support](https://github.com/radoxv/.github/blob/main/SUPPORT.md) · [Security reporting](.github/SECURITY.md) · [Changelog](CHANGELOG.md)
- Sponsor development on GitHub Sponsors: [rad-ox](https://github.com/sponsors/rad-ox)

Released under the [MIT License](LICENSE).
