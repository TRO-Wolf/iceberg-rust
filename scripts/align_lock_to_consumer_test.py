#!/usr/bin/env python3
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

import json
import os
import stat
import subprocess
import sys
import tempfile
import tomllib
import unittest
from pathlib import Path
from unittest.mock import patch

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))

from align_lock_to_consumer import (
    AlignmentError,
    Aligner,
    classify,
    compat_bucket,
    pick_target,
    settle_target,
    version_key,
)

SCRIPT = SCRIPTS / "align_lock_to_consumer.py"
REGISTRY = "registry+https://github.com/rust-lang/crates.io-index"

STUB = r'''
import json, os, sys, tomllib

def write(path, packages):
    out = ["version = 4", ""]
    for package in packages:
        out.append("[[package]]")
        out.append(f'name = "{package["name"]}"')
        out.append(f'version = "{package["version"]}"')
        if "source" in package:
            out.append(f'source = "{package["source"]}"')
        out.append("")
    open(path, "w").write("\n".join(out))

scenario = json.load(open(os.environ["ALIGN_STUB_SCENARIO"]))
args = sys.argv[1:]
if "fail" in scenario:
    sys.stderr.write(scenario["fail"])
    sys.exit(101)
lock = os.path.join(os.getcwd(), "Cargo.lock")
packages = tomllib.load(open(lock, "rb"))["package"]
specs = [args[i + 1] for i, arg in enumerate(args) if arg == "--package"]
if "--precise" in args:
    target = args[args.index("--precise") + 1]
    name, old = specs[0].split("@")
    if f"{name}@{target}" in scenario.get("conflicts", []):
        sys.stderr.write(f"error: failed to select a version for the requirement `{name} = \"=x\"`\n")
        sys.exit(101)
    moves = {name: (old, target)}
    for other, version in scenario.get("collateral", {}).get(f"{name}@{target}", {}).items():
        current = next(p["version"] for p in packages if p["name"] == other)
        moves[other] = (current, version)
else:
    if scenario.get("joint_conflict"):
        sys.stderr.write("error: failed to select a version for `js-sys`.\n")
        sys.exit(101)
    moves = {}
    for spec in specs:
        name, old = spec.split("@")
        moves[name] = (old, scenario["joint_latest"][name])
for package in packages:
    move = moves.get(package["name"])
    if move and package["version"] == move[0]:
        package["version"] = move[1]
write(lock, packages)
'''


def lock_text(packages):
    lines = ["version = 4", "", "[[package]]", 'name = "workspace-member"', 'version = "0.1.0"', ""]
    for name, version in packages:
        lines += ["[[package]]", f'name = "{name}"', f'version = "{version}"', f'source = "{REGISTRY}"', ""]
    return "\n".join(lines)


def locked_versions(path):
    with open(path, "rb") as handle:
        packages = tomllib.load(handle)["package"]
    return {(p["name"], p["version"]) for p in packages if p.get("source", "").startswith("registry+")}


class StubbedCargoRun:
    def __init__(self, test, fork, consumer, scenario):
        self.directory = tempfile.TemporaryDirectory()
        test.addCleanup(self.directory.cleanup)
        root = Path(self.directory.name)
        self.workspace = root / "workspace"
        self.workspace.mkdir()
        self.lock = self.workspace / "Cargo.lock"
        self.lock.write_text(lock_text(fork))
        self.consumer = root / "consumer.Cargo.lock"
        self.consumer.write_text(consumer if isinstance(consumer, str) else lock_text(consumer))
        bin_dir = root / "bin"
        bin_dir.mkdir()
        cargo = bin_dir / "cargo"
        cargo.write_text(f"#!{sys.executable}\n{STUB}")
        cargo.chmod(cargo.stat().st_mode | stat.S_IEXEC)
        scenario_path = root / "scenario.json"
        scenario_path.write_text(json.dumps(scenario))
        self.env = {
            **os.environ,
            "PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}",
            "ALIGN_STUB_SCENARIO": str(scenario_path),
        }

    def run(self):
        result = subprocess.run(
            [sys.executable, "-I", str(SCRIPT), "--consumer-lock", str(self.consumer), "--workspace", str(self.workspace)],
            env=self.env,
            capture_output=True,
            text=True,
        )
        return result.returncode, result.stdout + result.stderr


class CargoFailureHandlingTests(unittest.TestCase):
    def test_cargo_failure_that_is_not_a_resolver_conflict_fails_the_run(self):
        run = StubbedCargoRun(
            self,
            [("serde", "1.0.200")],
            [("serde", "1.0.228")],
            {"fail": "error: failed to query replaced source registry `crates-io`\n"},
        )
        code, output = run.run()
        self.assertNotEqual(0, code, output)
        self.assertIn("ERROR", output)
        self.assertEqual({("serde", "1.0.200")}, locked_versions(run.lock))

    def test_resolver_conflict_is_a_refusal_and_does_not_fail_the_run(self):
        run = StubbedCargoRun(
            self,
            [("thrift", "0.17.0")],
            [("thrift", "0.23.0")],
            {"conflicts": ["thrift@0.23.0"]},
        )
        code, output = run.run()
        self.assertEqual(0, code, output)
        self.assertIn("STILL-REFUSED thrift 0.17.0 (consumer 0.23.0)", output)

    def test_consumer_lock_with_no_packages_fails_the_run(self):
        run = StubbedCargoRun(self, [("serde", "1.0.200")], "version = 4\n", {})
        code, output = run.run()
        self.assertNotEqual(0, code, output)
        self.assertIn("shares no registry packages", output)

    def test_consumer_lock_sharing_no_registry_package_fails_the_run(self):
        run = StubbedCargoRun(self, [("serde", "1.0.200")], [("tokio", "1.40.0")], {})
        code, output = run.run()
        self.assertNotEqual(0, code, output)


class AlignmentOutcomeTests(unittest.TestCase):
    def test_raise_moves_a_package_to_the_exact_consumer_version(self):
        run = StubbedCargoRun(self, [("url", "2.5.8")], [("url", "2.5.9")], {})
        code, output = run.run()
        self.assertEqual(0, code, output)
        self.assertEqual({("url", "2.5.9")}, locked_versions(run.lock))
        self.assertIn("ALIGNED  [raise] url 2.5.8 -> 2.5.9", output)

    def test_consumer_behind_the_fork_is_reported_as_fork_ahead(self):
        run = StubbedCargoRun(
            self,
            [("serde_json", "1.0.154"), ("url", "2.5.9")],
            [("serde_json", "1.0.140"), ("url", "2.5.4")],
            {},
        )
        code, output = run.run()
        self.assertEqual(0, code, output)
        self.assertIn("FORK-AHEAD serde_json 1.0.154 (consumer 1.0.140)", output)
        self.assertIn("FORK-AHEAD url 2.5.9 (consumer 2.5.4)", output)
        self.assertEqual({("serde_json", "1.0.154"), ("url", "2.5.9")}, locked_versions(run.lock))

    def test_group_that_overshoots_the_consumer_is_restored_and_never_reported_aligned(self):
        run = StubbedCargoRun(
            self,
            [("js-sys", "0.3.103"), ("wasm-bindgen", "0.2.126")],
            [("js-sys", "0.3.105"), ("wasm-bindgen", "0.2.128")],
            {
                "conflicts": ["js-sys@0.3.105", "wasm-bindgen@0.2.128"],
                "joint_latest": {"js-sys": "0.3.107", "wasm-bindgen": "0.2.130"},
            },
        )
        code, output = run.run()
        self.assertEqual(0, code, output)
        self.assertNotIn("ALIGNED  [group]", output)
        self.assertIn("GROUP-UNREACHED", output)
        self.assertEqual({("js-sys", "0.3.103"), ("wasm-bindgen", "0.2.126")}, locked_versions(run.lock))
        self.assertIn("STILL-REFUSED js-sys 0.3.103 (consumer 0.3.105)", output)
        self.assertIn("STILL-REFUSED wasm-bindgen 0.2.126 (consumer 0.2.128)", output)

    def test_group_that_lands_on_the_consumer_versions_is_aligned(self):
        run = StubbedCargoRun(
            self,
            [("js-sys", "0.3.103"), ("wasm-bindgen", "0.2.126")],
            [("js-sys", "0.3.107"), ("wasm-bindgen", "0.2.130")],
            {
                "conflicts": ["js-sys@0.3.107", "wasm-bindgen@0.2.130"],
                "joint_latest": {"js-sys": "0.3.107", "wasm-bindgen": "0.2.130"},
            },
        )
        code, output = run.run()
        self.assertEqual(0, code, output)
        self.assertIn("ALIGNED  [group] js-sys 0.3.103 -> 0.3.107", output)
        self.assertIn("ALIGNED  [group] wasm-bindgen 0.2.126 -> 0.2.130", output)
        self.assertEqual({("js-sys", "0.3.107"), ("wasm-bindgen", "0.2.130")}, locked_versions(run.lock))
        self.assertNotIn("STILL-REFUSED", output)

    def test_group_resolver_conflict_keeps_the_fork_versions(self):
        run = StubbedCargoRun(
            self,
            [("js-sys", "0.3.103"), ("wasm-bindgen", "0.2.126")],
            [("js-sys", "0.3.107"), ("wasm-bindgen", "0.2.130")],
            {"conflicts": ["js-sys@0.3.107", "wasm-bindgen@0.2.130"], "joint_conflict": True},
        )
        code, output = run.run()
        self.assertEqual(0, code, output)
        self.assertNotIn("ALIGNED", output)
        self.assertEqual({("js-sys", "0.3.103"), ("wasm-bindgen", "0.2.126")}, locked_versions(run.lock))

    def test_settle_moves_a_collateral_overshoot_back_to_the_consumer_version(self):
        run = StubbedCargoRun(
            self,
            [("aws-runtime", "1.9.1"), ("aws-sigv4", "1.5.1")],
            [("aws-runtime", "1.10.2"), ("aws-sigv4", "1.6.4")],
            {"collateral": {"aws-runtime@1.10.2": {"aws-sigv4": "1.6.6"}}},
        )
        code, output = run.run()
        self.assertEqual(0, code, output)
        self.assertIn("ALIGNED  [settle] aws-sigv4 1.6.6 -> 1.6.4", output)
        self.assertEqual({("aws-runtime", "1.10.2"), ("aws-sigv4", "1.6.4")}, locked_versions(run.lock))
        self.assertNotIn("OFF-CONSUMER", output)

    def test_transient_refusal_is_not_reported_as_a_final_refusal(self):
        run = StubbedCargoRun(
            self,
            [("icu_collections", "2.2.0"), ("icu_normalizer", "2.2.0")],
            [("icu_collections", "2.4.0"), ("icu_normalizer", "2.4.0")],
            {
                "conflicts": ["icu_collections@2.4.0"],
                "collateral": {"icu_normalizer@2.4.0": {"icu_collections": "2.4.0"}},
            },
        )
        code, output = run.run()
        self.assertEqual(0, code, output)
        self.assertIn("REFUSED  [raise] icu_collections 2.2.0 -> 2.4.0", output)
        self.assertNotIn("STILL-REFUSED", output)
        self.assertIn("matched=2", output)


class PureFunctionTests(unittest.TestCase):
    def test_compat_bucket_follows_cargo_caret_rules(self):
        self.assertEqual((1,), compat_bucket("1.2.3"))
        self.assertEqual((0, 3), compat_bucket("0.3.1"))
        self.assertEqual((0, 0, 4), compat_bucket("0.0.4"))
        self.assertEqual((2,), compat_bucket("2.1.2+zstd.1.5.7"))

    def test_version_key_orders_prerelease_below_release_and_rejects_garbage(self):
        self.assertLess(version_key("1.0.0-rc.1"), version_key("1.0.0"))
        self.assertLess(version_key("0.13.3"), version_key("0.13.4"))
        with self.assertRaises(AlignmentError):
            version_key("not-a-version")

    def test_pick_target_prefers_the_highest_same_bucket_consumer_version(self):
        self.assertEqual("0.13.4", pick_target("0.13.3", {"0.13.4", "0.14.3"}))

    def test_pick_target_never_downgrades(self):
        self.assertIsNone(pick_target("1.0.154", {"1.0.140"}))
        self.assertIsNone(pick_target("1.0.0", {"1.0.0"}))

    def test_pick_target_crosses_a_bucket_only_when_the_consumer_left_the_old_bucket(self):
        self.assertEqual("0.23.0", pick_target("0.17.0", {"0.23.0"}))
        self.assertIsNone(pick_target("0.17.0", {"0.17.0", "0.23.0"}))

    def test_settle_target_moves_an_overshoot_down_to_the_consumer(self):
        self.assertEqual("2.1.2+zstd.1.5.7", settle_target("2.2.0+zstd.1.6.0", {"2.1.2+zstd.1.5.7"}, {"2.0.16+zstd.1.5.7"}))

    def test_settle_target_never_goes_below_the_fork_original(self):
        self.assertIsNone(settle_target("1.6.6", {"1.5.0"}, {"1.5.1"}))
        self.assertIsNone(settle_target("1.6.6", {"1.5.1"}, {"1.5.1"}))

    def test_settle_target_ignores_matched_and_foreign_bucket_versions(self):
        self.assertIsNone(settle_target("1.6.4", {"1.6.4"}, {"1.5.1"}))
        self.assertIsNone(settle_target("0.9.5", {"0.5.18"}, {"0.9.1"}))

    def test_settle_target_allows_any_consumer_version_for_a_newly_added_line(self):
        self.assertEqual("0.14.3", settle_target("0.14.5", {"0.14.3"}, {"0.13.3"}))

    def test_classify_names_every_final_state(self):
        final = {
            "a": {"1.0.1"},
            "b": {"1.0.0"},
            "c": {"0.17.0"},
            "d": {"0.9.5"},
            "e": {"1.0.9"},
            "f": {"4.1.0"},
            "g": {"5.4.2"},
        }
        consumer = {"a": {"1.0.1"}, "b": {"1.0.3"}, "c": {"0.23.0"}, "d": {"0.5.18"}, "e": {"1.0.2"}, "f": {"3.0.4"}}
        initial = {"a": {"1.0.0"}, "b": {"1.0.0"}, "c": {"0.17.0"}, "d": {"0.9.1"}, "e": {"1.0.9"}, "f": {"4.1.0"}, "g": {"5.4.1"}}
        states = classify(final, consumer, initial)
        self.assertEqual(["a"], [s["name"] for s in states["matched"]])
        self.assertEqual(["b", "c"], [s["name"] for s in states["still_refused"]])
        self.assertEqual(["d", "g"], [s["name"] for s in states["off_consumer"]])
        self.assertEqual(["e"], [s["name"] for s in states["fork_ahead"]])
        self.assertEqual(["f"], [s["name"] for s in states["fork_only"]])

    def test_raise_phase_that_never_stabilises_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            (workspace / "Cargo.lock").write_text(lock_text([("serde", "1.0.200")]))
            consumer = workspace / "consumer.lock"
            consumer.write_text(lock_text([("serde", "1.0.228")]))
            aligner = Aligner(workspace, consumer)
            with patch.object(Aligner, "raise_pass", return_value=True):
                with self.assertRaises(AlignmentError):
                    aligner.raise_until_stable()


if __name__ == "__main__":
    unittest.main()
