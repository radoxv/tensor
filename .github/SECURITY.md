# Security Policy

## Supported Versions

| Version | Supported |
| --- | --- |
| Latest release (`0.1.x`) | Yes |

## Reporting a Vulnerability

Do not disclose vulnerabilities in public issues, discussions, or pull requests.
Use [GitHub Private Vulnerability Reporting](https://github.com/radoxv/tensor/security/advisories/new).

Include the affected version, OS and architecture, V version (`v version`),
a minimal reproduction, and the impact and conditions needed to trigger it.

## Security Model and Verification

- **Minimal acyclic dependencies.** `tensor` and `tensor.quantized` depend
  exclusively on `radoxv/base`, `radoxv/memory`, `radoxv/kernels`, pinned V
  `vlib` (`.v-version`), and platform C ABI, enforced by
  `python3 tools/check_imports.py`.
- **Fail-closed defaults and bounds verification.** Zero-value structs, `.unset`
  policy enums, shape product and stride overflows, negative-stride
  out-of-bounds views, self-overlapping mutable views, non-CPU devices on CPU
  operations, non-positive or reciprocal-overflow quantization scales, and
  corrupt/truncated/CRC32C-invalid `PackedWeights` payloads fail closed.
- **Untrusted DLPack and packed-weight boundary.** `unsafe_view_from_dlpack`
  and `unsafe_adopt_dlpack` check C-ABI version, dtype, device, ndim, shape,
  stride bounds, `byte_offset` divisibility, and effective alignment against
  caller-provided `storage_elems` (measured from `dl_tensor.data` byte 0);
  `decode_packed` validates magic, version, format, block size, canonical tail
  padding, positive f32 block scales, and CRC32C before exposing payload data.
- **Manual-memory safety.** `make lsan` verifies 0 leaks/ASan/UBSan findings
  under `-gc none`, and `make lint` runs the `vlint.toml` policy with 0
  diagnostics.
- **Offline verification.** The Makefile exports
  `V_C_ERROR_BUG_REPORT_DISABLED=1` so V compiler checks do not send compile
  snippets externally. `make bridge-provenance` checks the vendored MIT DRIFT V
  bridge against `tools/drift/bridges/drift_v/PROVENANCE.sha256`.

See [`docs/release.md`](../docs/release.md) and [`docs/governance.md`](../docs/governance.md)
for release and repository controls.
