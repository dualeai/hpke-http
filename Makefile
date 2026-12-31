PYTHON_DIR := python
TYPESCRIPT_DIR := typescript
ARTIFACT_DIR ?= artifacts
# These versions follow the manifest or the lock file that the build uses. The recipes that use one fail if it is empty.
# jq reads JSON and yq (mikefarah, version 4) reads TOML. The GitHub runner images have both.
PYTHON_VERSION ?= $(shell yq -p toml -o tsv '.project.requires-python | sub("^>=", "")' $(PYTHON_DIR)/pyproject.toml)
NPM_VERSION = $(shell jq -r '.packageManager | ltrimstr("npm@")' $(TYPESCRIPT_DIR)/package.json)
WASM_BINDGEN_VERSION = $(shell yq -p toml -o tsv '.dependencies.wasm-bindgen | sub("^=", "")' $(TYPESCRIPT_DIR)/native/Cargo.toml)
MATURIN_VERSION = $(shell yq -p toml -o tsv '.package[] | select(.name == "maturin") | "v" + .version' $(PYTHON_DIR)/uv.lock)
CODSPEED_VERSION = $(shell yq -p toml -o tsv '.dev-dependencies[] | select(.package == "codspeed-divan-compat") | .version | sub("^=", "")' rust/hpke-http/Cargo.toml)
# Stop with an error if a version that a recipe needs was not found.
need = $(if $($(1)),,$(error $(1) not found: check the manifest that it comes from))
ZIGBUILD_VERSION ?= 0.25.0
EXPECTED_VERSION ?=
CARGO_PACKAGE_FLAGS ?=
PYTHON_BUILD_FLAGS ?=
PYTHON_WHEEL_OUT ?= $(ARTIFACT_DIR)/python
PYTHON_WHEEL_INPUT ?= $(ARTIFACT_DIR)/python/*.whl
PYTHON_SMOKE_DIR ?= .artifact-smoke/python
NPM_SMOKE_DIR ?= .artifact-smoke/npm
PLATFORM_WHEEL_DIR ?= dist
PLATFORM_PYTHON ?= python
# GitHub Actions sets CI=true. Local Python commands may update uv.lock.
UV_RUN_FLAGS ?= $(if $(filter true 1,$(CI)),--frozen --all-extras,--all-extras)

PYTHON_WHEEL_ARGS = --release --locked --compatibility pypi --out $(PYTHON_WHEEL_OUT) \
	--manifest-path $(PYTHON_DIR)/native/Cargo.toml

.PHONY: \
	benchmark-python benchmark-rust benchmark-typescript build \
	build-benchmark-rust build-python build-rust build-typescript \
	check-python-package install install-ci install-ci-npm install-deps \
	install-benchmark-python install-codspeed install-deps-python \
	install-deps-python-ci install-deps-typescript \
	install-wasm-bindgen install-zigbuild lint \
	package package-python-sdist package-python-wheel package-rust \
	package-typescript print-maturin-version print-python-wheel-args set-version \
	smoke-python-platform-wheel smoke-python-sdist smoke-python-wheel \
	smoke-typescript test test-func \
	test-python test-rust test-static test-typescript upgrade

# Write the version of the pushed tag, such as v6.0.0, into the packages. The repository holds 0.1.0.
# maturin takes the Python version from Cargo.toml.
set-version:
	echo "$$GITHUB_REF_NAME" | grep -Eqx 'v(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)'
	perl -pi -e 's/^version = "0\.1\.0"$$/version = "$(GITHUB_REF_NAME:v%=%)"/' Cargo.toml
	grep -qx 'version = "$(GITHUB_REF_NAME:v%=%)"' Cargo.toml
	cargo update --workspace
	npm --prefix $(TYPESCRIPT_DIR) version --no-git-tag-version $(GITHUB_REF_NAME:v%=%)

install: install-deps build-python

install-deps: install-deps-python install-deps-typescript

install-deps-python:
	uv sync --project $(PYTHON_DIR) --all-extras

install-deps-python-ci:
	uv sync --project $(PYTHON_DIR) --frozen --all-extras

install-benchmark-python:
	uv sync --project $(PYTHON_DIR) --frozen --extra dev --extra httpx2 --extra fastapi

install-deps-typescript:
	npm ci --prefix $(TYPESCRIPT_DIR) --ignore-scripts

install-wasm-bindgen:
	$(call need,WASM_BINDGEN_VERSION)
	cargo install wasm-bindgen-cli --version $(WASM_BINDGEN_VERSION) --locked

install-codspeed:
	$(call need,CODSPEED_VERSION)
	cargo install cargo-codspeed --version $(CODSPEED_VERSION) --locked

install-zigbuild:
	cargo install cargo-zigbuild --version $(ZIGBUILD_VERSION) --locked

install-ci-npm:
	$(call need,NPM_VERSION)
	npm install --global "npm@$(NPM_VERSION)"

install-ci: install-wasm-bindgen install-deps-python-ci install-ci-npm install-deps-typescript

upgrade:
	uv lock --project $(PYTHON_DIR) --upgrade --refresh

build: build-rust build-python build-typescript

build-rust:
	cargo build --locked --package hpke-http --all-targets

build-python:
	uv run --project $(PYTHON_DIR) $(UV_RUN_FLAGS) maturin develop \
		$(PYTHON_BUILD_FLAGS) --locked \
		--manifest-path $(PYTHON_DIR)/native/Cargo.toml

build-typescript:
	npm --prefix $(TYPESCRIPT_DIR) run build

build-benchmark-rust: install-codspeed
	cargo codspeed build -p hpke-http -m simulation -m memory

benchmark-rust:
	cargo codspeed run -p hpke-http

benchmark-python:
	uv run --project $(PYTHON_DIR) --frozen --no-sync pytest \
		$(PYTHON_DIR)/benchmarks/ --codspeed -q -o addopts=

benchmark-typescript:
	npm --prefix $(TYPESCRIPT_DIR) run benchmark

test: test-rust test-python test-typescript

test-rust:
	cargo fmt --all -- --check
	cargo clippy --locked --workspace --all-targets -- -D warnings
	cargo test --locked --workspace --all-targets
	cargo test --locked --doc --package hpke-http
	RUSTDOCFLAGS="-D warnings" cargo doc --locked --no-deps --package hpke-http

test-python: test-static test-func

test-static:
	cd $(PYTHON_DIR) && uv run $(UV_RUN_FLAGS) ruff format --check .
	cd $(PYTHON_DIR) && uv run $(UV_RUN_FLAGS) ruff check .
	cd $(PYTHON_DIR) && uv run $(UV_RUN_FLAGS) pyright .
	cd $(PYTHON_DIR) && uv run $(UV_RUN_FLAGS) -m vulture .

test-func: build-python
	cd $(PYTHON_DIR) && uv run $(UV_RUN_FLAGS) pytest tests/

test-typescript: build-typescript
	npm --prefix $(TYPESCRIPT_DIR) test

package: package-rust package-python-wheel package-python-sdist package-typescript

package-rust:
	cargo package --locked $(CARGO_PACKAGE_FLAGS) --package hpke-http

print-python-wheel-args:
	@printf '%s\n' '$(strip $(PYTHON_WHEEL_ARGS))'

print-maturin-version:
	$(call need,MATURIN_VERSION)
	@printf '%s\n' '$(MATURIN_VERSION)'

package-python-wheel:
	mkdir -p "$(PYTHON_WHEEL_OUT)"
	uv run --project $(PYTHON_DIR) $(UV_RUN_FLAGS) maturin build $(PYTHON_WHEEL_ARGS)

package-python-sdist:
	mkdir -p "$(ARTIFACT_DIR)/python"
	uv run --project $(PYTHON_DIR) $(UV_RUN_FLAGS) maturin sdist \
		--manifest-path $(PYTHON_DIR)/native/Cargo.toml \
		--out $(ARTIFACT_DIR)/python

check-python-package:
	uv run --project $(PYTHON_DIR) $(UV_RUN_FLAGS) twine check $(ARTIFACT_DIR)/python/*

package-typescript:
	mkdir -p "$(ARTIFACT_DIR)/npm"
	cd $(TYPESCRIPT_DIR) && npm pack --pack-destination "$(abspath $(ARTIFACT_DIR)/npm)"

smoke-python-wheel:
	$(call need,PYTHON_VERSION)
	uv venv --clear $(PYTHON_SMOKE_DIR) --python "$(PYTHON_VERSION)"
	@set -- $(PYTHON_WHEEL_INPUT); test "$$#" -eq 1 && \
		uv pip install --python $(PYTHON_SMOKE_DIR)/bin/python \
		"$$1[fastapi,aiohttp,httpx2]"
	$(PYTHON_SMOKE_DIR)/bin/python $(PYTHON_DIR)/tests/artifact_smoke.py $(if $(EXPECTED_VERSION),"$(EXPECTED_VERSION)")

smoke-python-platform-wheel:
	$(PLATFORM_PYTHON) -c "import pathlib; wheels = list(pathlib.Path('$(PLATFORM_WHEEL_DIR)').glob('*.whl')); assert len(wheels) == 1, f'expected one wheel, got {len(wheels)}'"
	$(PLATFORM_PYTHON) -m pip install --disable-pip-version-check "$(wildcard $(PLATFORM_WHEEL_DIR)/*.whl)[fastapi,aiohttp,httpx2]"
	$(PLATFORM_PYTHON) $(PYTHON_DIR)/tests/artifact_smoke.py $(if $(EXPECTED_VERSION),"$(EXPECTED_VERSION)")

smoke-python-sdist:
	$(call need,PYTHON_VERSION)
	$(call need,MATURIN_VERSION)
	uv venv --clear .artifact-smoke/python-sdist --python "$(PYTHON_VERSION)"
	uv pip install --python .artifact-smoke/python-sdist/bin/python \
		"maturin==$(patsubst v%,%,$(MATURIN_VERSION))"
	@set -- $(ARTIFACT_DIR)/python/*.tar.gz; test "$$#" -eq 1 && \
		uv pip install --python .artifact-smoke/python-sdist/bin/python \
		--no-build-isolation --no-cache "$$1[fastapi,aiohttp,httpx2]"
	.artifact-smoke/python-sdist/bin/python \
		$(PYTHON_DIR)/tests/artifact_smoke.py $(if $(EXPECTED_VERSION),"$(EXPECTED_VERSION)")

# The npm file has no add-on. Use the one of the last build.
smoke-typescript:
	@set -- $(ARTIFACT_DIR)/npm/*.tgz; test "$$#" -eq 1 && test -f "$$1"
	mkdir -p $(NPM_SMOKE_DIR)
	cd $(NPM_SMOKE_DIR) && \
		npm init --yes >/dev/null && \
		npm install --ignore-scripts --no-audit --no-fund \
			"$(abspath $(ARTIFACT_DIR)/npm)"/*.tgz && \
		cp "$(abspath $(TYPESCRIPT_DIR)/test/artifact-smoke.mjs)" \
			"$(abspath $(TYPESCRIPT_DIR)/test/whole-request.mjs)" \
			"$(abspath rust/hpke-http/tests/vectors/key-discovery-v4.json)" . && \
		test -f node_modules/@dualeai/hpke-http/_native/index.d.ts && \
		cp "$(abspath $(TYPESCRIPT_DIR))"/_native/*.node node_modules/@dualeai/hpke-http/_native/ && \
		$(if $(EXPECTED_VERSION),EXPECTED_VERSION="$(EXPECTED_VERSION)" )node artifact-smoke.mjs
	node $(TYPESCRIPT_DIR)/test/vite-artifact-smoke.mjs "$(abspath $(ARTIFACT_DIR)/npm)"/*.tgz

lint:
	cd $(PYTHON_DIR) && uv run ruff format .
	cd $(PYTHON_DIR) && uv run ruff check --fix .
