# tensor

[![CI](https://img.shields.io/github/actions/workflow/status/radoxv/tensor/ci.yml?branch=main&label=CI&style=flat-square)](https://github.com/radoxv/tensor/actions/workflows/ci.yml)
![V 0.5.3](https://img.shields.io/badge/V-0.5.3-5D87BF?style=flat-square)
[![License: MIT](https://img.shields.io/badge/license-MIT-455A64?style=flat-square)](LICENSE)
[![Sponsor](https://img.shields.io/badge/sponsor-rad--ox-EA4AAA?style=flat-square&logo=githubsponsors)](https://github.com/sponsors/rad-ox)

Typed N-dimensional tensors, strided zero-copy views, DLPack v1.0 C-ABI
interop, and blockwise quantization for V.

- **Checked views and no hidden copies:** `TensorView[T]` and `TensorMutView[T]` are stack values with checked signed strides; `reshape_view` returns an error instead of silently copying when a strided view is impossible.
- **Explicit numeric settings:** layout order, `DType`, floating-point mode, NaN/overflow handling, rounding, and quantization schemes are passed by the caller.
- **Small dependency graph:** depends only on `base`, `memory`, and `kernels`; builds with default GC or `-gc none` (Linux CI checks 0 leaks under ASan/LSan/UBSan).

## Installation

Add `tensor` and its direct dependencies to your `v.mod` (exact tested refs live in [`.github/workflows/ci.yml`](.github/workflows/ci.yml)):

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

For verified multi-module installation from pinned release tarballs, see the
[organization distribution guide](https://github.com/radoxv/.github/blob/main/README.md#ecosystem-bill-of-materials-bom-and-clean-room-smoke-test)
([`ecosystem/versions.json`](https://github.com/radoxv/.github/blob/main/ecosystem/versions.json)
and [`tools/bootstrap_vmodules.py`](https://github.com/radoxv/.github/blob/main/tools/bootstrap_vmodules.py)).

## Quick Start

Create a 2D tensor, transpose it as a zero-copy view, sum its elements, and
quantize it to symmetric INT8:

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
	assert tr.shape().dim(0)! == 3 && tr.shape().dim(1)! == 2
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
	assert qt.numel() == 6 && qt.at_raw_i64(0)! == 4
}

fn main() {
	run() or {
		errors.destroy_error(err)
		eprintln('tensor quick start failed')
		exit(1)
	}
}
```

See [`examples/basic/`](examples/basic/) (views, broadcasting, matmul, DLPack)
and [`examples/quantized/`](examples/quantized/) (calibration, blockwise
packing, quantized dot/GEMV), both verified leak-free with `make lsan`.

## Modules

| Module | Import | Summary |
| :--- | :--- | :--- |
| [Tensor](docs/modules/tensor.md) | `import tensor` | `DType`, `Device`, `Shape` broadcasting, `TensorLayout`, `TensorView[T]`/`TensorMutView[T]`, `Tensor[T]`, DLPack v1.0 C-ABI, strided ops |
| [Quantized](docs/modules/quantized.md) | `import tensor.quantized` | `Scale`/`QuantParams`, `QuantizedTensor`, measured-error & histogram calibration (`CalibrationReport`), CRC32C `PackedWeights` (`q8_0_v1`, `q4_0_v1`), widening `i8` dot (`dot_i8_raw`/`dot_i8_view`) and packed GEMV |

## Scope & Limits

- **CPU execution only in `v0.2.0`:** non-CPU `DeviceType` tags (`.cuda`, `.vulkan`, `.metal`, `.rocm`, `.opencl`, `.webgpu`) exist as typed DLPack descriptors; CPU compute rejects them with `err_unsupported_device`.
- **64-bit little-endian DLPack ABI:** `DLManagedTensorVersioned` layouts are verified on Linux x86-64 and Windows x64; 32-bit C-ABI targets are unsupported in `v0.2.0`.
- **Runtime view lifetimes:** V has no compile-time borrow checker; view lifetimes and single-owner `destroy()` are runtime contracts checked by tests and sanitizers.

## Documentation

- [Architecture & Import DAG](docs/architecture.md) · [API Design](docs/api-design.md)
- [Ownership & Lifetime (`-gc none`)](docs/ownership-lifetime.md) · [Mathematical Laws](docs/laws.md)
- [Behaviour Contracts (DRIFT)](docs/contract.md) · [Testing](docs/testing.md) · [Governance](docs/governance.md) · [Evidence](docs/evidence.md) · [Release Checklist](docs/release.md)

## Verification & Development

Pins live in [`.v-version`](.v-version), [`tools/v-commit`](tools/v-commit),
[`vlint.toml`](vlint.toml), [`tools/drift/cli-version`](tools/drift/cli-version),
and [`.github/workflows/ci.yml`](.github/workflows/ci.yml) (5 contracts / 55
cases). Install `base`, `memory`, and `kernels` in
`~/.vmodules` or as sibling checkouts.

```sh
V_C_ERROR_BUG_REPORT_DISABLED=1 make check   # full local verification gate
make package                                  # reproducible source archive and SHA256SUMS in .build/dist
```

<details>
<summary>Individual verification targets</summary>

`make check-imports`, `make check-docs`, `make ext-probe`, `make fmt`, `make vet`, `make test`, `make lsan`, `make tsan`, `make check-ci`, `make lint`, `make drift-check`, `make drift-gate`, and `make bridge-provenance`.

</details>

Shared CI in [`radoxv/.github`](https://github.com/radoxv/.github) runs docs
checks, native Linux/Windows tests, Linux ASan/LSan/UBSan checks, `vlint`, and
DRIFT schema validation. The mutation-backed DRIFT gate runs locally and on
protected releases.

## Community & Support

- [Contributing](https://github.com/radoxv/.github/blob/main/CONTRIBUTING.md) · [Code of Conduct](https://github.com/radoxv/.github/blob/main/CODE_OF_CONDUCT.md)
- [Support](https://github.com/radoxv/.github/blob/main/SUPPORT.md) · [Security reporting](.github/SECURITY.md) · [Changelog](CHANGELOG.md)
- Sponsor development on GitHub Sponsors: [rad-ox](https://github.com/sponsors/rad-ox)

## License

MIT — see [`LICENSE`](LICENSE).
