# Licensed to the Apache Software Foundation (ASF) under one
# or more contributor license agreements.  See the NOTICE file
# distributed with this work for additional information
# regarding copyright ownership.  The ASF licenses this file
# to you under the Apache License, Version 2.0 (the
# "License"); you may not use this file except in compliance
# with the License.  You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing,
# software distributed under the License is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
# KIND, either express or implied.  See the License for the
# specific language governing permissions and limitations
# under the License.

.EXPORT_ALL_VARIABLES:

build:
	cargo build --all-targets --all-features --workspace

check-fmt:
	cargo  fmt --all -- --check

check-clippy:
	cargo  clippy --all-targets --all-features --workspace -- -D warnings

install-cargo-machete:
	cargo install cargo-machete@0.7.0

cargo-machete: install-cargo-machete
	cargo machete

install-cargo-nextest:
	cargo install --locked cargo-nextest

nextest: install-cargo-nextest
	cargo nextest run --all-targets --all-features --workspace

install-taplo-cli:
	cargo install taplo-cli@0.9.3 --locked

fix-toml: install-taplo-cli
	taplo fmt

check-toml: install-taplo-cli
	taplo check

check-agent-artifacts:
	./scripts/check_agent_artifacts.sh

check-comment-blocks:
	./scripts/check_comment_blocks.sh

check-matrix-anchors:
	./scripts/check_matrix_anchors.sh

check-rust-file-size:
	python3 -B -m unittest scripts/check_rust_file_size_test.py
	./scripts/check_rust_file_size.sh

check-lock-align-script:
	python3 -B -m unittest scripts/align_lock_to_consumer_test.py

# The scheduled Java-interop regression net (dev/java-interop/, discovered dynamically).
# Full set — what .github/workflows/nightly_interop.yml runs. Needs mvn + JDK 11 + cargo
# (hard-fails if absent, never skips). See scripts/run_interop_suites.sh for the contract.
interop:
	./scripts/run_interop_suites.sh

# Sabotage battery on the driver mechanics only (fake suites, seconds, no mvn/java run).
interop-selftest:
	./scripts/run_interop_suites.sh --selftest

NIGHTLY_VERSION := $(shell awk -F'"' '/^channel/ {print $$2}' rust-toolchain.toml)
MSRV_VERSION    := $(shell awk -F'"' '/^rust-version/ {print $$2}' Cargo.toml)

check-msrv:
	cargo +$(MSRV_VERSION) check --workspace

check: check-fmt check-clippy check-toml cargo-machete check-agent-artifacts \
	check-matrix-anchors check-comment-blocks check-rust-file-size check-lock-align-script

doc-test:
	cargo test --no-fail-fast --doc --all-features --workspace

unit-test: doc-test
	cargo test --no-fail-fast --lib --all-features --workspace

test: docker-up
	@trap '$(MAKE) docker-down' EXIT; \
	$(MAKE) nextest

clean:
	cargo clean

install-mdbook:
	cargo install mdbook@0.4.36

site: install-mdbook
	cd website && mdbook serve

# Docker targets for integration tests
docker-up:
	docker compose -f dev/docker-compose.yaml up -d --build --wait --remove-orphans

docker-down:
	docker compose -f dev/docker-compose.yaml down -v --remove-orphans --timeout 0

docker-logs:
	docker compose -f dev/docker-compose.yaml logs -f
