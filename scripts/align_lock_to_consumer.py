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

import argparse
import json
import re
import subprocess
import sys
import tomllib
from pathlib import Path

SETTLE_PASS_LIMIT = 8
VERSION_RE = re.compile(r"^(\d+)\.(\d+)\.(\d+)(?:-([0-9A-Za-z.-]+))?(?:\+[0-9A-Za-z.-]+)?$")


def version_key(version):
    match = VERSION_RE.match(version)
    if match is None:
        raise ValueError(f"unparsable version {version!r}")
    major, minor, patch, pre = match.groups()
    return (int(major), int(minor), int(patch), 0 if pre else 1, pre or "")


def compat_bucket(version):
    major, minor, patch = version_key(version)[:3]
    if major > 0:
        return (major,)
    if minor > 0:
        return (0, minor)
    return (0, 0, patch)


def load_lock(lock_path):
    with open(lock_path, "rb") as handle:
        return tomllib.load(handle).get("package", [])


def registry_packages(lock_path):
    packages = {}
    for package in load_lock(lock_path):
        if package.get("source", "").startswith("registry+"):
            packages.setdefault(package["name"], set()).add(package["version"])
    return packages


def dependency_depths(lock_path):
    edges = {}
    for package in load_lock(lock_path):
        deps = edges.setdefault(package["name"], set())
        deps.update(dep.split()[0] for dep in package.get("dependencies", []))
    depth = dict.fromkeys(edges, 0)
    for _ in range(len(edges)):
        changed = False
        for name, deps in edges.items():
            candidate = 1 + max((depth.get(dep, 0) for dep in deps), default=-1)
            if candidate > depth[name] and candidate <= len(edges):
                depth[name] = candidate
                changed = True
        if not changed:
            break
    return depth


def pick_target(old, consumer_versions):
    newer = [v for v in consumer_versions if version_key(v) > version_key(old)]
    if not newer:
        return None
    same = [v for v in newer if compat_bucket(v) == compat_bucket(old)]
    if same:
        return max(same, key=version_key)
    if any(compat_bucket(v) == compat_bucket(old) for v in consumer_versions):
        return None
    return max(newer, key=version_key)


def settle_target(current, consumer_versions, initial_versions):
    same = [v for v in consumer_versions if compat_bucket(v) == compat_bucket(current)]
    if not same:
        return None
    target = max(same, key=version_key)
    floor = [v for v in initial_versions if compat_bucket(v) == compat_bucket(current)]
    if target == current or (floor and version_key(target) <= version_key(max(floor, key=version_key))):
        return None
    return target


def refusal_reason(stderr):
    lines = [line.strip() for line in stderr.splitlines() if line.strip()]
    start = next((i for i, line in enumerate(lines) if line.startswith("error")), 0)
    return " | ".join(lines[start : start + 6])[:600]


def run_cargo_update(workspace, args):
    result = subprocess.run(
        ["cargo", "update", *args],
        cwd=workspace,
        capture_output=True,
        text=True,
    )
    return result.returncode == 0, refusal_reason(result.stderr)


class Aligner:
    def __init__(self, workspace, consumer_lock):
        self.workspace = workspace
        self.lock_path = workspace / "Cargo.lock"
        self.consumer = registry_packages(consumer_lock)
        self.initial = registry_packages(self.lock_path)
        self.aligned = []
        self.refusals = {}

    def precise(self, name, old, target, phase):
        if old not in registry_packages(self.lock_path).get(name, set()):
            return False
        ok, reason = run_cargo_update(
            self.workspace, ["--package", f"{name}@{old}", "--precise", target]
        )
        if ok:
            self.refusals.pop((name, old, target), None)
            self.aligned.append({"name": name, "old": old, "new": target, "phase": phase})
            print(f"ALIGNED  [{phase}] {name} {old} -> {target}", flush=True)
            return True
        self.refusals[(name, old, target)] = reason
        print(f"REFUSED  [{phase}] {name} {old} -> {target}: {reason}", flush=True)
        return False

    def raise_pass(self):
        current = registry_packages(self.lock_path)
        depth = dependency_depths(self.lock_path)
        candidates = sorted(
            (
                (depth.get(name, 0), name, old, pick_target(old, self.consumer[name]))
                for name in current
                if name in self.consumer
                for old in current[name]
            ),
            key=lambda item: (item[0], item[1], version_key(item[2])),
        )
        progress = False
        for _, name, old, target in candidates:
            if target is not None and self.precise(name, old, target, "raise"):
                progress = True
        return progress

    def group_pass(self):
        current = registry_packages(self.lock_path)
        group = sorted(
            (name, old)
            for (name, old, target) in self.refusals
            if old in current.get(name, set()) and compat_bucket(old) == compat_bucket(target)
        )
        if not group:
            return False
        args = [arg for name, old in group for arg in ("--package", f"{name}@{old}")]
        ok, reason = run_cargo_update(self.workspace, args)
        names = ", ".join(f"{name}@{old}" for name, old in group)
        if not ok:
            print(f"GROUP-REFUSED {names}: {reason}", flush=True)
            return False
        after = registry_packages(self.lock_path)
        moved = False
        for name, old in group:
            for new in sorted(after.get(name, set()) - current.get(name, set()), key=version_key):
                if compat_bucket(new) == compat_bucket(old):
                    self.refusals = {
                        key: value
                        for key, value in self.refusals.items()
                        if key[:2] != (name, old)
                    }
                    self.aligned.append({"name": name, "old": old, "new": new, "phase": "group"})
                    print(f"ALIGNED  [group] {name} {old} -> {new}", flush=True)
                    moved = True
        return moved

    def settle_pass(self):
        current = registry_packages(self.lock_path)
        progress = False
        for name in sorted(current):
            for version in sorted(current[name], key=version_key):
                if version in self.consumer.get(name, set()):
                    continue
                target = settle_target(
                    version, self.consumer.get(name, set()), self.initial.get(name, set())
                )
                if target is None or (name, version, target) in self.refusals:
                    continue
                if self.precise(name, version, target, "settle"):
                    progress = True
        return progress

    def run(self):
        while self.raise_pass():
            pass
        if self.group_pass():
            while self.raise_pass():
                pass
        for _ in range(SETTLE_PASS_LIMIT):
            if not self.settle_pass():
                break
        return self.report()

    def report(self):
        final = registry_packages(self.lock_path)
        refused = [
            {"name": name, "old": old, "new": new, "reason": reason}
            for (name, old, new), reason in sorted(self.refusals.items())
            if old in final.get(name, set())
        ]
        off_consumer = []
        for name in sorted(set(self.initial) | set(final)):
            before, after = self.initial.get(name, set()), final.get(name, set())
            for version in sorted(after - before, key=version_key):
                if version not in self.consumer.get(name, set()):
                    off_consumer.append({"name": name, "version": version, "before": sorted(before)})
                    print(f"OFF-CONSUMER {name} {version} (was {sorted(before)})", flush=True)
        for item in refused:
            print(f"STILL-REFUSED {item['name']} {item['old']} -> {item['new']}", flush=True)
        return {"aligned": self.aligned, "refused": refused, "off_consumer": off_consumer}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--consumer-lock", required=True, type=Path)
    parser.add_argument("--workspace", default=Path("."), type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    report = Aligner(args.workspace.resolve(), args.consumer_lock).run()
    print(
        f"SUMMARY  aligned={len(report['aligned'])} refused={len(report['refused'])} "
        f"off_consumer={len(report['off_consumer'])}",
        flush=True,
    )
    if args.report:
        args.report.write_text(json.dumps(report, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
