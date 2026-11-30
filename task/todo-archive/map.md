<!--
  ~ Licensed to the Apache Software Foundation (ASF) under one
  ~ or more contributor license agreements.  See the NOTICE file
  ~ distributed with this work for additional information
  ~ regarding copyright ownership.  The ASF licenses this file
  ~ to you under the Apache License, Version 2.0 (the
  ~ "License"); you may not use this file except in compliance
  ~ with the License.  You may obtain a copy of the License at
  ~
  ~   http://www.apache.org/licenses/LICENSE-2.0
  ~
  ~ Unless required by applicable law or agreed to in writing,
  ~ software distributed under the License is distributed on an
  ~ "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
  ~ KIND, either express or implied.  See the License for the
  ~ specific language governing permissions and limitations
  ~ under the License.
-->

# `task/todo-archive/` — map

## Purpose

Verbatim archive of **completed-increment narratives** moved out of [`../todo.md`](../todo.md) by the
todo-archival pass (procedure: [compaction/SKILL.md](../../.agents/skills/compaction/SKILL.md) §Todo
Archival). One file per Roadmap phase. **Not session-start reading** — the live `todo.md` is the plan;
these are the shipped history, read on demand (a Carried-forward pointer routes you here, or you are
reconstructing why a shipped increment did what it did).

## Contents

| File | Covers |
|---|---|
| [2026-09_v3-production-engine-asks.md](2026-09_v3-production-engine-asks.md) | **2026-09-01 → 09-21 (pass-scoped).** The V3 production work plan units PR-1 … PR-7 (#251–#258); the DV container-close and maintenance series F-6b / F-6c / F-8 / F-16r / F-16 residue 2 / F-18 … F-26 / R91 (#245–#267); F-RDF-EVO-1 (#272); F-REWRITE-SIZE-1 remediation and F-S3ROOT-1 (#280/#281); F-GLUE-REPLACE-1 (#282); the RePark engine asks F-PROMOTE-READ-1 … F-STAGE-ONLY-2 (#285–#341, incl. F-TRANSFORM-ARROW-TYPES-1 #315 and F-BRANCH-SCHEMA-1 #324); the hasIds reader bug (fixed later by #379). Added by archival pass 7 (2026-11-29). |
| [2026-08_audit-inspect-partitioning-v3.md](2026-08_audit-inspect-partitioning-v3.md) | **2026-08-08 → 08-31 (pass-scoped).** The 2026-08 audit-hardening bundle (#191) and U3 midpoint row-group selection (#190); the FW / FB inspect units (#192–#199); PT-0, F-1 and the conductor-16 partitioning unification (#200–#206); the `RewritePositionDeleteFiles` size gate (#207–#213); F-7 U1 / U3 and the R166 interop leg (#225–#227); the 1,000-line Rust file gate (#230); F-16 + F-7, F-9 + F-15, F-14, F-17 (#232–#237); the SEPMO move (#240); F-6 (#244); the engine-agreed queue. Added by archival pass 7 (2026-11-29). |
| [2026-07_audit-hardening-engine-trust.md](2026-07_audit-hardening-engine-trust.md) | **2026-07-01 → 07-26 (pass-scoped).** The engine-first era: commit-outcome taxonomy (#144) + the 07-01 review follow-ups; the 07-09 overnight and 07-10 audit-tier-1 Mode-B bundles; SEPMO canon v2.2; the 07-15/16/17 remediation arc (replace-table atomicity #149, R158 battery #150, BUG-002 scan wiring #154, G1/G2/G3 type-string parity #155–#157); the 07-17 overnight block (A-units; B/C/E lifted to Carried-forward) + the 07-18 follow-ups bundle (#162); the POST-D1 groups (#170/#171); the back-to-goal block (PartitionExpr honest-children #172, engine-trust bundle #173); the 2026-07-26 SEPMO v2.3 re-bind (#175) + post-D1/POST-BUNDLE planning narratives; the 07-10 zero-width transform hardening. Added by archival pass 6 (2026-07-26). |
| [2026-06_charter-8hour-blocks.md](2026-06_charter-8hour-blocks.md) | **2026-06-13 → 06-19 (pass-scoped).** The superseded near-full-parity queue (multi-spec / geometry / encryption lifted to Carried-forward); the conflict-validation + multi-spec charter and post-charter maintenance surface; 8-hour-plan Blocks 2–10 (BatchScan, RewriteTablePath, Avro read+write, TypeUtil, ORC read, events/listeners) + the roadmap check; the OverwriteFiles C1 DONE unit; the three 2026-06-13 LANDED sections (RewriteFiles delete-ADD surface, `caseSensitive`, `deleteFromRowFilter`). Added by archival pass 6 (2026-07-26). |
| [2026-06_wave6-wave7.md](2026-06_wave6-wave7.md) | **Waves 6–7 (PRs #43–#47; pass-scoped).** Wave 6 — the I increments (I1 theta-blob interop, I2 view-metadata interop, I3 data-level WAP interop, all LANDED) + the O increments (O1 MemoryCatalog optimistic-concurrency CAS, O2 partition-stats incremental+exotic-type residue, O3 divergence burn-down — type-name case / sort-order bind / manifest-list order / map-value avro naming, incl. its O3 REVIEWER sub-section); Wave 7 — the R increments (R1 SQL-catalog base-location CAS + doctest fixes, R2 partition-stats interop chain extension incl. UUID, R3 partition-stats time/fixed/binary exotic-type interop + 7b fail-closed). Added by archival pass 5 (2026-06-13). |
| [2026-06_wave5.md](2026-06_wave5.md) | **Wave 5 (PRs #39–#41; pass-scoped).** U views (U1 layer + U2 SQL/REST CRUD), Z interop chains (Z1 staged-WAP, Z2 multi-spec, Z3 partition-stats), Y theta/Alpha (Y1 crate, Y2 action + the family STOP-finding, Y3 Alpha port). Added by archival pass 4 (2026-06-12). |
| [2026-06_wave3-wave4-overnight.md](2026-06_wave3-wave4-overnight.md) | **Waves 3–4 + the 2026-06-12 overnight session (PRs #25–#37; pass-scoped, not phase-filed — deviation documented in the header).** Multi-spec writes + constants-map activation + removeRows; ExpireSnapshots B1/B2 + the A3 interop chain; DeleteOrphanFiles A1/A2; the variant arc (B1/B2 read+write, F1 schema-type entry, F2 shredding overlay); Wave-4 O1 (FastAppend carry fix) / O2 (RewriteDataFiles) / O3 (RemoveDanglingDeleteFiles); the S1–S3 Sonnet interop arc + W1–W3 data-level fixtures C–G + the spec-id comparator groundwork; overnight V1 (stage_only) / V2 (WAP dedup) / X1–X2 (ComputePartitionStats); the pass-2 doc-pass records; the superseded wave-charter planning section. Added by archival pass 3 (2026-06-12). |
| [2026-06_ops-hardening.md](2026-06_ops-hardening.md) | **Meta-sprints (not phase work).** Increment D status de-triplication + the operational-hardening & Opus-handoff sprint plan (2026-06-09/10). Deliberately not phase-filed (deviation documented in the file header). Added by archival pass 2 (2026-06-11), which also appended to the three phase files: phase2 +9 sections (the write-engine completion arc, the DV arc, the overnight plan + morning report, Arc F cherrypick, E1, E2, the OverwriteFiles branch-A increment, the superseded RewriteManifests sketch), phase1 +2 (Arc G + the closed carried-forward items), phase3 +1 (readable_metrics interop). |
| [phase1.md](phase1.md) | **Phase 1 — Spec & metadata completeness.** Schema evolution (`UpdateSchema`), partition evolution (`UpdatePartitionSpec`), snapshot management (`ManageSnapshots`), column defaults, and the spec-mandated default-to-0 read-robustness increments (10/11). |
| [phase2.md](phase2.md) | **Phase 2 — Write engine.** The first write increment + `DeleteFiles` / `OverwriteFiles` / `ReplacePartitions` / `RewriteFiles` / `RowDelta` actions, the `PositionDeleteFileWriter`, and the concurrent-commit conflict-validation cluster (incl. `validateFilesExist` / `validateDataFilesExist` and the write-validation PR #9 remnants). |
| [phase3.md](phase3.md) | **Phase 3 — Scan parity.** Inspection-table set (`files`/`entries`/`history`/`partitions`/`all_*` + `readable_metrics`), `ResidualEvaluator` + scan-wiring, the conflict-validation sequence done in the Phase-3 window, scan-metrics emission (`ScanReport`/`MetricsReporter`), and inspection / scan-planning / scan-execution interop. |
| [roadmap-narratives-2026-06.md](roadmap-narratives-2026-06.md) | **The complete pre-de-triplication `Roadmap.md`** (2026-06-10, sprint increment D), archived verbatim — every per-increment narrative paragraph the Roadmap used to carry. The live Roadmap is now plan-only; statuses live in the GAP_MATRIX. |

## I want to...

| ...find | go to |
|---|---|
| the current plan / open work | [`../todo.md`](../todo.md) — the live file (not here) |
| why a shipped write action behaves as it does | [phase2.md](phase2.md) (grep the action name) |
| the residual / inspection / interop increment notes | [phase3.md](phase3.md) |
| the schema/partition/snapshot evolution increment notes | [phase1.md](phase1.md) |
| a 2026-09 unit (PR-1 … PR-7, F-18 … F-26, a RePark `F-…-1` engine ask) | [2026-09_v3-production-engine-asks.md](2026-09_v3-production-engine-asks.md) (grep the unit id) |
| a 2026-08 unit (FW / FB / PT, the RPDF size gate, F-7 U1 / U3, F-14 … F-17) | [2026-08_audit-inspect-partitioning-v3.md](2026-08_audit-inspect-partitioning-v3.md) (grep the unit id) |
| the archival procedure / how to run the next pass | [compaction/SKILL.md](../../.agents/skills/compaction/SKILL.md) §Todo Archival |

## Pointers

- **Up:** [`../todo.md`](../todo.md) (live plan), [`../lessons.md`](../lessons.md) (lessons; its own
  archive is [`../lessons-archive/`](../lessons-archive/)).
- **Related:** [`../../docs/parity/GAP_MATRIX.md`](../../docs/parity/GAP_MATRIX.md) (capability status —
  the source of truth for what is done), [`../../Roadmap.md`](../../Roadmap.md) (phase plan).

## Archival log

- **2026-11-29** (pass 7 — size trigger, live `todo.md` was 2,143 lines with 62 stale ACTIVE
  headers; owner-approved the same day): 81 `## ` / 0 `### ` pre-pass — 4 `## ` kept live (the
  POST-BUNDLE QUEUE, whose QC item is still open on `main`; the 2026-07-01 queue the Roadmap names as
  the priority home; Carried-forward; Archived-narratives), 77 archived (27 →
  [2026-08_audit-inspect-partitioning-v3.md](2026-08_audit-inspect-partitioning-v3.md),
  50 → [2026-09_v3-production-engine-asks.md](2026-09_v3-production-engine-asks.md)); every
  archived unit's PR is on `main`. 4 items lifted into Carried-forward (the F-16 residue-2 ruling;
  RPDF follow-ups R-13 and the bare `row 134` citations; the R166 residues), plus one non-fork
  pointer to the RePark-side hand-offs. The R136 "DV-aware remainder" box is not lifted: row R136
  now names its own residues, so the row is its one home. The how-to-use block, displaced below the R91 section
  by later inserts, moved back to the intro; the pass-6 log block that had drifted into the U3
  section's tail is archived with it. Live `todo.md` → 242 lines.
- **2026-07-26** (pass 6 — size trigger, live `todo.md` was 2,012 lines; run by the RePark workstream
  under the hub concurrency-protocol claim of the same date): 38 `## ` / 0 `### ` pre-pass — 3 `## `
  kept live (the POST-BUNDLE QUEUE, the 2026-07-01 open queue reconciled in place with two explicit
  dated flips — item 1 = merged #144, item 5 = nightly live on `main` — and Archived-narratives),
  35 archived (17 → [2026-07_audit-hardening-engine-trust.md](2026-07_audit-hardening-engine-trust.md),
  18 → [2026-06_charter-8hour-blocks.md](2026-06_charter-8hour-blocks.md)); 7 buried open items
  lifted into Carried-forward (B/C/E of the 07-17 overnight list — status caveat recorded there;
  multi-spec write interop + its MERGING-path wiring gap; geometry/geography; parked encryption).
  Live `todo.md` → 181 lines.
- **2026-06-13** (pass 5 — Wave-6/Wave-7 union, live `todo.md` was 466 lines): archived the nine spent
  Wave-6 + Wave-7 increment narratives → [2026-06_wave6-wave7.md](2026-06_wave6-wave7.md). 12 `## ` /
  1 `### ` pre-pass — 3 `## ` kept live (the refreshed open queue, Carried-forward, Archived-narratives),
  9 `## ` + 1 `### ` archived (R1/R2/R3, I1/I2/I3, O1/O2/O3 incl. the O3 REVIEWER sub-section). The
  ACTIVE open queue was refreshed in place to the 2026-06-13 re-audit (ranked next-work; statuses link
  to GAP_MATRIX). Live `todo.md` → 96 lines.
- **2026-06-09** (size trigger — live `todo.md` was 4,344 lines): first todo-archival pass. 18 `## ` /
  42 `### ` sections — 1 `## ` kept live (the hardening sprint), 17 archived (phase1 1, phase2 4,
  phase3 12); 2 genuinely-open Phase-1 follow-ups lifted into the live "Carried-forward open items"
  section. Live `todo.md` → 137 lines.

## Debug

### Known failure modes

| Symptom | Likely cause | First check |
|---|---|---|
| A heading seems missing after a pass | a section assigned to no destination, or hand-copied | re-run the conservation check (`grep -c '^## '` / `'^### '` across the live file + all archives vs the pre-pass file); they must reconcile with no duplicates |
| A `[ ]` item looks "lost" | it was stale (superseded) and archived with its section, not surfaced as live | grep the phase archive for the item; if its work shipped under a renumbered `[x]` increment, it is correctly archived, not lost |
| The live file is growing again | new completed narratives accumulating since the last pass | run the next pass when `todo.md` passes the size trigger (~500 lines) — see [compaction/SKILL.md](../../.agents/skills/compaction/SKILL.md) §Todo Archival |

### First checks

- The conservation invariant: every pre-pass `## `/`### ` heading exists in exactly one of {live file, one archive}. The split is scripted (Python over heading boundaries) precisely so this holds.
- Archives are append-closed: a new pass creates a NEW per-phase grouping or appends a dated block; it never silently rewrites an existing archived narrative.

### Escalate to

[compaction/SKILL.md](../../.agents/skills/compaction/SKILL.md) §Todo Archival (the procedure + done gate),
then [`../../CLAUDE.md`](../../CLAUDE.md) (precedence).
