SHELL := /bin/bash
.SHELLFLAGS := -eu -o pipefail -c
export V_C_ERROR_BUG_REPORT_DISABLED := 1

# Verified compiler baseline is pinned in .v-version and tools/v-commit.
# If bootstrapping a local compiler archive under .toolchain/v, verify its
# SHA-256 before extraction and remove .toolchain/v/AGENTS.md after unzipping.
V ?= $(or $(wildcard .toolchain/v/v),$(shell command -v v))
VLINT ?= $(shell command -v vlint)
DRIFT ?= $(shell command -v drift)
VERSION := $(shell sed -n "s/^[[:space:]]*version: '\(.*\)'[[:space:]]*$$/\1/p" v.mod)
EPOCH := $(shell git log -1 --format=%ct 2>/dev/null || date +%s)
OUT ?= .build/dist
BIN ?=
MODULE_DIRS := quantized
FMT_TARGETS := $(wildcard *.v) $(MODULE_DIRS) examples
VMOD_ROOT := $(CURDIR)/.build/vmodules
VMODULES_PATH := $(VMOD_ROOT):$(shell dirname '$(CURDIR)'):$(HOME)/.vmodules

COVERAGE_FILES := dlpack.v layout.v ops.v quantized/calibration.v quantized/dot.v \
	quantized/pack.v quantized/quantized.v shape.v tensor.v view.v

.PHONY: vmod-shim test coverage test-gcc fmt vet lsan tsan check-ci lint check-imports check-docs ext-probe drift-check drift-gate drift-gate-gcc bridge-provenance check package clean

vmod-shim:
	@mkdir -p '$(VMOD_ROOT)'
	@ln -sfn '$(CURDIR)' '$(VMOD_ROOT)/tensor'

test: vmod-shim
	V='$(V)' VMODULES='$(VMODULES_PATH)' python3 tools/test.py

coverage: vmod-shim
	rm -rf -- .build/cover
	mkdir -p .build/cover
	VMODULES='$(VMODULES_PATH)' '$(V)' -coverage .build/cover test ./*_test.v $(MODULE_DIRS)
	'$(V)' cover --json .build/cover/report.json .build/cover
	@set --; for file in $(COVERAGE_FILES); do \
		path=$$(realpath -e -- "$$file") || exit 1; set -- "$$@" --expect "$$path"; \
	done; python3 tools/check_v_coverage.py .build/cover/report.json --fail-under 55 "$$@"

test-gcc: vmod-shim
	V='$(V)' VMODULES='$(VMODULES_PATH)' VFLAGS='-cc gcc -cflags "-O2 -ffp-contract=off"' python3 tools/test.py

fmt:
	'$(V)' fmt -verify $(FMT_TARGETS)

vet: vmod-shim
	V='$(V)' VMODULES='$(VMODULES_PATH)' python3 tools/test.py --vet-only

# Compile and run every module test binary AND public example directly under
# -gc none + ASan/LSan/UBSan to verify 0 leaks without instrumenting vtest.
lsan: vmod-shim
	@mkdir -p .build/lsan
	@mapfile -t test_files < <(find . -maxdepth 2 \( -name '*_test.v' \) ! -path './tools/*' ! -path './.build/*' ! -path './.vendor/*' | sed 's|^\./||' | sort); \
	if [ "$${#test_files[@]}" -eq 0 ]; then echo "no *_test.v files found" >&2; exit 1; fi; \
	for f in "$${test_files[@]}"; do \
		slug="$${f%.v}"; \
		slug="$${slug//\//_}"; \
		out=".build/lsan/$$slug"; \
		echo "[lsan] $$f"; \
		VMODULES='$(VMODULES_PATH)' '$(V)' -nocache -skip-running -gc none -cc gcc -cflags '-O0 -fno-wrapv -fsanitize=address,leak,undefined' -o "$$out" "$$f"; \
		ASAN_OPTIONS=detect_leaks=1:halt_on_error=1:allocator_may_return_null=1 LSAN_OPTIONS=exitcode=23 \
		UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 "$$out"; \
	done
	@shopt -s nullglob; examples=(examples/*/main.v); \
	if [ "$${#examples[@]}" -eq 0 ]; then echo "no examples/*/main.v files found" >&2; exit 1; fi; \
	for f in "$${examples[@]}"; do \
		dir="$${f%/main.v}"; \
		out=".build/lsan/$${dir//\//_}"; \
		echo "[lsan] $$f"; \
		VMODULES='$(VMODULES_PATH)' '$(V)' -nocache -gc none -cc gcc -cflags '-O0 -fno-wrapv -fsanitize=address,leak,undefined' -o "$$out" "$$dir"; \
		ASAN_OPTIONS=detect_leaks=1:halt_on_error=1:allocator_may_return_null=1 LSAN_OPTIONS=exitcode=23 \
		UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 "$$out" >/dev/null; \
	done


TSAN_TESTS := tensor_test.v ops_test.v quantized/quantized_test.v

tsan: vmod-shim
	@mkdir -p .build/tsan
	@for f in $(TSAN_TESTS); do \
		slug="$${f%.v}"; \
		out=".build/tsan/$${slug//\//_}"; \
		echo "[tsan] $$f"; \
		VMODULES='$(VMODULES_PATH)' '$(V)' -nocache -skip-running -gc none -cc gcc -cflags '-O1 -g -fno-omit-frame-pointer -fsanitize=thread' -o "$$out" "$$f"; \
		TSAN_OPTIONS=halt_on_error=1:second_deadlock_stack=1:allocator_may_return_null=1 setarch "$$(uname -m)" -R "$$out"; \
	done

# Verify an external VMODULES consumer can import, compile, and run tensor + tensor.quantized
# alongside lower layers under both default GC and -gc none.
ext-probe: vmod-shim
	@tmp=$$(mktemp -d); \
	trap 'rm -rf "$$tmp"' EXIT; \
	printf 'module main\nimport base.errors\nimport memory\nimport kernels\nimport tensor\nimport tensor.quantized\nfn probe() ! {\n\tassert tensor.version == \x27$(VERSION)\x27\n\ts := tensor.shape_2d(2, 3)!\n\tmut t := tensor.zeros[f64](s, .row_major)!\n\tdefer { t.destroy() }\n\tv := t.as_view()!\n\ttr := v.transpose_2d()!\n\tassert tr.shape().dim(0)! == 3 && tr.shape().dim(1)! == 2\n\tassert tensor.sum_f64(v, .strict, .reject)! == 0.0\n\tsc := quantized.new_scale(0.5, 0, .i8, .symmetric)!\n\tmut params := quantized.per_tensor_params(sc)!\n\tdefer { params.destroy() }\n\tscheme := quantized.symmetric_i8_scheme(.nearest_even, .reject)!\n\tmut qt := quantized.quantize_f64(v, &params, scheme)!\n\tdefer { qt.destroy() }\n\tassert qt.numel() == 6\n\ti8_arr := [i8(-128), 127, -128, 127]\n\tdefer { unsafe { i8_arr.free() } }\n\tmut ti8 := tensor.from_slice[i8](i8_arr, tensor.shape_1d(4)!, .row_major)!\n\tdefer { ti8.destroy() }\n\tassert quantized.dot_i8_view(ti8.as_view()!, ti8.as_view()!, .checked_i64)!.raw_accum == 65026\n\tcal_s := [-2.0, -0.5, 0.0, 0.5, 2.0]\n\tdefer { unsafe { cal_s.free() } }\n\tcal_sc, _ := quantized.calibrate_f64(cal_s, quantized.CalibrationConfig{ method: .histogram_mse, scheme: scheme, min_scale: 0.001, grid_steps: 16, num_bins: 32 })!\n\tassert cal_sc.is_valid()\n\t_ = memory.version\n\t_ = kernels.version\n}\nfn main() {\n\tprobe() or {\n\t\terrors.destroy_error(err)\n\t\teprintln(\x27ext-probe failed\x27)\n\t\texit(1)\n\t}\n}\n' > "$$tmp/ext_probe.v"; \
	(cd "$$tmp" && VMODULES='$(VMODULES_PATH)' '$(V)' -W run ext_probe.v && VMODULES='$(VMODULES_PATH)' '$(V)' -W -gc none run ext_probe.v && if command -v gcc >/dev/null 2>&1; then VMODULES='$(VMODULES_PATH)' '$(V)' -W -gc none -cc gcc run ext_probe.v; fi)

lint:
	@test -n '$(VLINT)' || { echo 'vlint not found in PATH' >&2; exit 2; }
	'$(VLINT)' check-config --config vlint.toml .
	'$(VLINT)' --config vlint.toml --fail-on-warn --check-suppressions .

check-imports:
	python3 tools/check_imports.py

check-docs: vmod-shim
	V='$(V)' VMODULES='$(VMODULES_PATH)' python3 tools/check_docs.py --check-snippets

drift-check:
	@test -n '$(DRIFT)' || { echo 'drift not found in PATH' >&2; exit 2; }
	'$(DRIFT)' check .drift

drift-gate: vmod-shim bridge-provenance
	@test -n '$(DRIFT)' || { echo 'drift not found in PATH' >&2; exit 2; }
	@rm -rf .build/events .build/mut-events .build/resolved
	@mkdir -p .build/resolved .build/events .build/mut-events
	'$(DRIFT)' show .drift/contracts --as json --out .build/resolved >/dev/null
	'$(DRIFT)' mutants .drift/contracts --out .build/mutants.json >/dev/null
	VJOBS=1 VMODULES='$(VMODULES_PATH):$(CURDIR)/tools/drift/bridges' DRIFT_CLI='$(DRIFT)' \
		DRIFT_RESOLVED=.build/resolved DRIFT_EVENTS=.build/events \
		DRIFT_MUTANTS=.build/mutants.json DRIFT_MUTATION_EVENTS=.build/mut-events \
		'$(V)' -W -gc none test tools/drift/tests
	'$(DRIFT)' gate .drift/contracts --events .build/events \
		--mutants .build/mutants.json --mutation-events .build/mut-events --explain

drift-gate-gcc: vmod-shim bridge-provenance
	@test -n '$(DRIFT)' || { echo 'drift not found in PATH' >&2; exit 2; }
	@rm -rf .build/events .build/mut-events .build/resolved
	@mkdir -p .build/resolved .build/events .build/mut-events
	'$(DRIFT)' show .drift/contracts --as json --out .build/resolved >/dev/null
	'$(DRIFT)' mutants .drift/contracts --out .build/mutants.json >/dev/null
	VJOBS=1 VMODULES='$(VMODULES_PATH):$(CURDIR)/tools/drift/bridges' DRIFT_CLI='$(DRIFT)' \
		DRIFT_RESOLVED=.build/resolved DRIFT_EVENTS=.build/events \
		DRIFT_MUTANTS=.build/mutants.json DRIFT_MUTATION_EVENTS=.build/mut-events \
		'$(V)' -W -gc none -cc gcc -cflags '-O2 -ffp-contract=off' test tools/drift/tests
	'$(DRIFT)' gate .drift/contracts --events .build/events \
		--mutants .build/mutants.json --mutation-events .build/mut-events --explain

bridge-provenance:
	sha256sum -c --quiet tools/drift/bridges/drift_v/PROVENANCE.sha256

check: check-imports check-docs ext-probe fmt vet test lsan lint drift-check drift-gate bridge-provenance

check-ci: check tsan

package:
	tools/package.sh tensor '$(VERSION)' '$(EPOCH)' '$(OUT)' $(if $(BIN),'$(BIN)')

clean:
	rm -rf .build dist
