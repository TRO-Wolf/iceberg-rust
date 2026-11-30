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

RAISE_PASS_LIMIT = 32
SETTLE_PASS_LIMIT = 8
RESOLVER_CONFLICT = "failed to select a version"
VERSION_RE = re.compile(r"^(\d+)\.(\d+)\.(\d+)(?:-([0-9A-Za-z.-]+))?(?:\+[0-9A-Za-z.-]+)?$")


class AlignmentError(Exception):
    pass


def version_key(version):
    match = VERSION_RE.match(version)
    if match is None:
        raise AlignmentError(f"unparsable version {version!r}")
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


def same_bucket(version, versions):
    return [v for v in versions if compat_bucket(v) == compat_bucket(version)]


def pick_target(old, consumer_versions):
    newer = [v for v in consumer_versions if version_key(v) > version_key(old)]
    if not newer:
        return None
    same = same_bucket(old, newer)
    if same:
        return max(same, key=version_key)
    if same_bucket(old, consumer_versions):
        return None
    return max(newer, key=version_key)


def settle_target(current, consumer_versions, initial_versions):
    same = same_bucket(current, consumer_versions)
    if not same:
        return None
    target = max(same, key=version_key)
    floor = same_bucket(current, initial_versions)
    if target == current or (floor and version_key(target) <= version_key(max(floor, key=version_key))):
        return None
    return target


def classify(final, consumer, initial):
    states = {"matched": [], "still_refused": [], "off_consumer": [], "fork_ahead": [], "fork_only": []}
    for name in sorted(set(final) & set(consumer)):
        for version in sorted(final[name], key=version_key):
            entry = {"name": name, "version": version}
            if version in consumer[name]:
                states["matched"].append(entry)
                continue
            moved = version not in initial.get(name, set())
            same = same_bucket(version, consumer[name])
            newer = [v for v in consumer[name] if version_key(v) > version_key(version)]
            if same and version_key(max(same, key=version_key)) > version_key(version):
                states["still_refused"].append({**entry, "consumer": max(same, key=version_key)})
            elif not same and newer:
                states["still_refused"].append({**entry, "consumer": max(newer, key=version_key)})
            elif moved:
                states["off_consumer"].append({**entry, "consumer": sorted(consumer[name], key=version_key)})
            elif same:
                states["fork_ahead"].append({**entry, "consumer": max(same, key=version_key)})
            else:
                states["fork_only"].append({**entry, "consumer": sorted(consumer[name], key=version_key)})
    for name in sorted(set(final) - set(consumer)):
        for version in sorted(final[name] - initial.get(name, set()), key=version_key):
            states["off_consumer"].append({"name": name, "version": version, "consumer": []})
    return states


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
    if result.returncode == 0:
        return True, ""
    reason = refusal_reason(result.stderr)
    if RESOLVER_CONFLICT in result.stderr:
        return False, reason
    raise AlignmentError(f"cargo update {' '.join(args)} failed without a resolver conflict: {reason}")


class Aligner:
    def __init__(self, workspace, consumer_lock):
        self.workspace = workspace
        self.lock_path = workspace / "Cargo.lock"
        self.consumer = registry_packages(consumer_lock)
        self.initial = registry_packages(self.lock_path)
        self.aligned = []
        self.refusals = {}
        shared = set(self.consumer) & set(self.initial)
        if not shared:
            raise AlignmentError("the consumer lock shares no registry packages with the fork lock")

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

    def raise_until_stable(self):
        for _ in range(RAISE_PASS_LIMIT):
            if not self.raise_pass():
                return
        raise AlignmentError(f"raise phase still moving after {RAISE_PASS_LIMIT} passes")

    def group_pass(self):
        current = registry_packages(self.lock_path)
        group = sorted(
            (name, old, target)
            for (name, old, target) in self.refusals
            if old in current.get(name, set()) and compat_bucket(old) == compat_bucket(target)
        )
        if not group:
            return False
        members = ", ".join(f"{name}@{old}" for name, old, _ in group)
        saved = self.lock_path.read_bytes()
        args = [arg for name, old, _ in group for arg in ("--package", f"{name}@{old}")]
        ok, reason = run_cargo_update(self.workspace, args)
        if ok:
            for name, old, target in group:
                moved = same_bucket(old, registry_packages(self.lock_path).get(name, set()))
                for version in moved:
                    if version != target:
                        run_cargo_update(
                            self.workspace, ["--package", f"{name}@{version}", "--precise", target]
                        )
        after = registry_packages(self.lock_path)
        landed = ok and all(target in after.get(name, set()) for name, _, target in group)
        if not landed:
            self.lock_path.write_bytes(saved)
            print(f"GROUP-UNREACHED {members}: kept the fork's versions. {reason}", flush=True)
            return False
        for name, old, target in group:
            self.refusals.pop((name, old, target), None)
            self.aligned.append({"name": name, "old": old, "new": target, "phase": "group"})
            print(f"ALIGNED  [group] {name} {old} -> {target}", flush=True)
        return True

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
        self.raise_until_stable()
        if self.group_pass():
            self.raise_until_stable()
        for _ in range(SETTLE_PASS_LIMIT):
            if not self.settle_pass():
                break
        return self.report()

    def report(self):
        final = registry_packages(self.lock_path)
        states = classify(final, self.consumer, self.initial)
        for item in states["still_refused"]:
            print(f"STILL-REFUSED {item['name']} {item['version']} (consumer {item['consumer']})", flush=True)
        for item in states["off_consumer"]:
            print(f"OFF-CONSUMER {item['name']} {item['version']} (consumer {item['consumer']})", flush=True)
        for item in states["fork_ahead"]:
            print(f"FORK-AHEAD {item['name']} {item['version']} (consumer {item['consumer']})", flush=True)
        for item in states["fork_only"]:
            print(f"FORK-ONLY {item['name']} {item['version']} (consumer {item['consumer']})", flush=True)
        return {"aligned": self.aligned, **states}


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--consumer-lock", required=True, type=Path)
    parser.add_argument("--workspace", default=Path("."), type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args(argv)
    try:
        report = Aligner(args.workspace.resolve(), args.consumer_lock).run()
    except AlignmentError as error:
        print(f"ERROR {error}", flush=True)
        return 2
    print(
        f"SUMMARY  aligned={len(report['aligned'])} matched={len(report['matched'])} "
        f"still_refused={len(report['still_refused'])} off_consumer={len(report['off_consumer'])} "
        f"fork_ahead={len(report['fork_ahead'])} fork_only={len(report['fork_only'])}",
        flush=True,
    )
    if args.report:
        args.report.write_text(json.dumps(report, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
