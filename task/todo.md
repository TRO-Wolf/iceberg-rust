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

# Plan / Todo

The current plan for in-flight work. The operating manuals
([SEPMO](../.agents/skills/sepmo/SKILL.md) and the
[engineering method](../.agents/skills/engineering-method/SKILL.md)) require this file to be written
**before** any non-trivial change and kept current as work proceeds.


How to use it (see the manuals' §1):

- Write a 3–7 bullet plan here before writing code.
- Flip `[ ]` → `[x]` as items complete; add a one-sentence "what changed and why" per step.
- Add indented sub-bullets when a step reveals unexpected complexity.
- Leave an `Outcome:` / `Done:` note when the work lands.

---

## POST-BUNDLE QUEUE (2026-07-26, signed off) — D7 order + D8 toHumanString approval

Spec: [post-bundle-queue-2026-07-26-brief.md](post-bundle-queue-2026-07-26-brief.md). Signed
order: QA (R117 cross-task over-delete) → Unit 3 breaking → QB (writer path bounds) → H7-S2 →
H7-P1, with QC (R161-completion toHumanString parity, format-visible, D8-APPROVED) alongside
Unit 3. Mode A per-unit PRs; SEPMO v2.3 duties. Context at signing: nightly interop FULLY GREEN
(scan-plan arc live-proven); all review branches pruned; main `a08a0957`.

- [x] **QA — per-task DeleteFilter scope** (S1 read correctness; branch
      `fix/delete-filter-per-task-scope`): scope delete APPLICATION to `task.deletes()`
      Java-exact while keeping load caching; RED-first the recorded category=b repro (id 30
      resurrects correctly); eq-delete path checked same-class; R117 🟡→✅ IF this was the sole
      blocker (Actor adjudicates; anchors gate).
      **MERGED #176 (`14921e78`) 2026-07-26**, content-verified R4 (per-task resolve +
      contribution install on main; R117 cell reads ✅). AC converged cycle 1, zero S1/S2 (2 S3
      residues: eq KEYSET fast-path pin coverage; theoretical claim-key namespace collision).
      Java-exact shape: per-SOURCE contribution maps (load-once preserved; G8 claim/notify/
      `Failed` machinery byte-untouched) + per-task application over `task.deletes()` with a
      per-(file, claims) memo; the defect's unattributed path-keyed API REMOVED, `reader.rs`
      unchanged. Eq-deletes PROVEN not-same-class (pinned + mutation-proven); DVs covered.
      Interop crosstask leg added (id 30 survives == Java `{10,30,40,60}`). Lib 2977.
- [x] **Unit 3 — breaking** (`PartitionKey::new -> Result` + `CurrentFileStatus`): live
      main already returns `Result` and uses empty/zero status sentinels. This unit pins
      never-started + post-close `CurrentFileStatus` and names the breaking surface for
      RoadMapSync.
- [ ] **QC — toHumanString parity** (D8-approved, format-visible; FIXED/BINARY hex→base64 +
      Unknown taxonomy + identity(float/double)): alongside Unit 3; format-stability attestation.
- [x] **QB — delete-writer file_path bounds** (fork file-scoped deletes must self-identify;
      parquet-rs 64-byte stat truncation; investigate-first, STOP on any Cargo.toml need).
      **MERGED #184 (`7e26c2a0`) 2026-08-03**, content-verified R4. Landed with BUG-001 (the
      evolved-spec partition stamp) as one PR — both legs of position-delete attachment were
      broken simultaneously and each masked the other. No Cargo.toml need materialised
      (`set_statistics_truncate_length` was already on the pinned parquet). R113 stays 🟡 (owes
      the Java-read interop leg on the evolved-DROP shape); R117 note added.
- [x] **H7-S2** COW streaming. Merged #189 (2026-08-07). `copy_on_write_*` no longer `try_collect`.
- [x] **H7-P1** DML pushdown (prune only; `NOT`-over-dropped-conjunct footgun is a precondition).
      Iceberg scan uses `with_file_prune_only`; exact `WHERE` stays a DataFusion `PhysicalExpr`.
      Nested partial AND no longer converts (so `NOT` cannot invert a dropped conjunct).

**Queue state 2026-08-05.** Since signing, the line has also absorbed: QD/QE (#178/#179, the two
RePark filings — manifest schema tolerance + s3tables replace), the ledger archive (#177), interop
weekly cadence (#180), perf waves A–E (#181), the 07-31 slate (#182), the FK1–FK5 MoR perf campaign
(#183), the V0 DF 52→54 churn map (#185), and the **DF 54.1 / arrow 58.4 family bump re-cut
(#187)** — which moved MSRV 1.92 → 1.94 and toolchain to nightly-2026-03-05.

**Remaining in signed order: QC alongside (Unit 3 pins land with this unit).**

Two things now owed that were not at signing:

1. **RoadMapSync comms for MSRV 1.92 → 1.94 and the DF/arrow/parquet floors** (#187). Downstream-
   visible; RePark must see this before its next repin. Unit 3's own RoadMapSync warning
   (`PartitionKey::new -> Result` + `CurrentFileStatus`) should go out in the same message.
2. **RePark is still pinned at `b009ac15`** — the tip of the superseded pre-recut df54 branch,
   which predates BUG-001 (#184) and the FK campaign (#183). That branch was deleted 2026-08-05;
   the pinned commit is preserved by tag `archive/df54-family-bump-b009ac15` so the pin stays
   reachable. **Retire that tag once RePark repins to main.** Repin target: `3f63a6c7` (#187).

## ACTIVE (2026-07-01): Engine-first closeout — re-ranked open queue

Supersedes the 2026-06-13 queue below. **One home for PRIORITY: this list** (the Roadmap's
re-anchor carries a "Priority home" pointer here; do not grow ranked lists elsewhere). Re-ranked
after the 2026-07-01 review pass, which reconciled the old queue (most items had landed) and
surfaced two new items. Statuses live ONLY in
[docs/parity/GAP_MATRIX.md](../docs/parity/GAP_MATRIX.md).

- [x] **1. Commit-outcome taxonomy (`CommitStateUnknown`)** — DONE, merged #144 (2026-07-08);
      narrative archived in
      [todo-archive/2026-07_audit-hardening-engine-trust.md](todo-archive/2026-07_audit-hardening-engine-trust.md).
      *(Reconciled 2026-07-26, archival pass 6 — the box was never flipped.)* Was: NEW, GAP_MATRIX row R157. An
      unknown-outcome `ErrorKind` (or flag) honored by the retry gate + sent-vs-unsent
      transport-error classification in the Glue / S3 Tables / REST / SQL catalogs +
      surfaced-no-retry-no-cleanup semantics matching Java + mock-catalog tests. Buildable
      WITHOUT AWS creds. Slots ahead of CDC: the named consumer commits continuously against
      S3 Tables, whose service-side maintenance ALSO commits concurrently — an ambiguous outcome
      today risks a duplicate commit (see the row cell). The credentialed conformance slice
      stays with item 6.
- [ ] **2. CDC row-level changelog** (re-anchor item 2) — **RE-CHARACTERIZED 2026-07-31 (G3
      ledger):** mostly **parity-correct as-is**. `ChangelogOperation::UpdateBefore` /
      `UpdateAfter` are declared for API parity (`scan/task.rs`) but are **never emitted by the
      core planner** — Java 1.10.0 `BaseIncrementalChangelogScan` only produces INSERT/DELETE
      task kinds; collapsing delete+insert into update pairs is an **engine-side** step (Spark
      `ChangelogIterator`), not owed by `iceberg-core`/`iceberg-api`. Residual (if any engine
      pull) is accepting ranges that carry row-level DELETE manifests
      (`IncrementalChangelogScan` is whole-data-file-level today) — engine-gated, not a
      library correctness hole.
- [ ] **3. ORC/Avro DATA-read residue** (re-anchor item 3) — footer codec / nested + V3 types /
      the Avro `timestamptz` mapping — pull only if the engine queries non-parquet tables.
- [ ] **4. ENGINE_CONTRACT.md recipes → NORMATIVE** — bytecode/oracle-verify the
      isolation-level → validation table (DRAFT landed 2026-07-01,
      [docs/ENGINE_CONTRACT.md](../docs/ENGINE_CONTRACT.md)) against Java 1.10.0
      `SparkWrite` / `SparkCopyOnWriteOperation` / `SparkPositionDeltaWrite`, one interop
      conflict scenario per cell.
- [x] **5. Nightly interop CI** — DONE: the Nightly Interop workflow runs the suites on `main`
      on a schedule and is fully green as of 2026-07-26 (scan-plan arc live proof landed).
      *(Reconciled 2026-07-26, archival pass 6 — the box was never flipped.)* Was: run the
      `dev/java-interop/` suites on a schedule. The oracle is
      the model-tier equalizer only if it runs unprompted; this is the cheap 80% of Phase 7.
- [ ] **6. Real-catalog hardening (credentialed)** — Glue + S3 Tables conflict/retry conformance
      + item 1's real-catalog classification slice; scheduled with the user (needs AWS creds).

**In-flight (off-matrix, user-gated — staged work, not ranked above): H7 DML
streaming/pushdown** on the DataFusion reference impl (scope converged 2026-06-30; engine-first
hardening of the #124 DML loop, flips no matrix row). **H7-S1** (MoR DELETE/UPDATE streaming) landed #140.
**H7-S2** (COW streaming) landed #189.
**H7-P1** (pushdown pruning) landed: Iceberg `with_file_prune_only` on DELETE/UPDATE;
exact `WHERE` stays the DataFusion filter. Nested partial AND is not converted.

PULL-BASED / DEMOTED: unchanged from the Roadmap re-anchor — link, do not restate.

## Carried-forward open items (detail in todo-archive/)

Lifted verbatim from archived narratives by archival pass 6 (2026-07-26). Status caveat for the
three 07-17 audit units below: **no merged PR names them** (sibling unit D from the same list
shipped as #159), but they were never explicitly closed either — verify against the code /
GAP_MATRIX before starting one. Full context:
[todo-archive/2026-07_audit-hardening-engine-trust.md](todo-archive/2026-07_audit-hardening-engine-trust.md)
(the "OVERNIGHT BLOCK (2026-07-17)" section) and
[todo-archive/2026-06_charter-8hour-blocks.md](todo-archive/2026-06_charter-8hour-blocks.md)
(the "SUPERSEDED 2026-07-01" queue + "BLOCK 10").

- [x] **B (OO max): MoR eq-delete panic/hang** — **LANDED** (reconciled 2026-07-31 G3). Cite
      `caching_delete_file_loader.rs` (`equality_ids: None` → `DataInvalid`, not unwrap) and
      `delete_filter.rs` (oneshot sender-drop → terminal `Failed` + `notify_waiters`). Merged
      with the 07-18 audit bundle (#160 / follow-ons); content-verified on main.
- [x] **C (OO max): predicate serde arity validation (SAF-004)** — **LANDED** (reconciled
      2026-07-31 G3). Custom `Deserialize` on Unary/Binary/Set validates op/arity at the wire
      boundary; visitor dispatch returns typed `Err` instead of `panic!`. Pins in
      `expr/predicate.rs` `serde_arity_pins`.
- [x] **E (OO max): typed error kinds** — **LANDED** (reconciled 2026-07-31 G3). SQL helpers
      (`no_such_*` / `*_already_exists_*`) emit typed kinds; HMS thrift mappers in
      `crates/catalog/hms/src/error.rs` + call-site wiring in `catalog.rs` map
      `NoSuchObjectException` / `AlreadyExistsException` (and drop-namespace not-empty) to
      `NamespaceNotFound` / `TableNotFound` / `NamespaceAlreadyExists` / `TableAlreadyExists` /
      `NamespaceNotEmpty`. Config: empty required fields → `DataInvalid`; malformed/
      unresolvable address and missing StorageFactory → `Unexpected`. Unit G3
      (`fix/hms-typed-error-kinds`) closed the ledger + residual config pins; mapper unit
      tests offline.
- [ ] **2. Multi-spec write interop** — STILL OPEN (reconciled 2026-07-01; citations corrected
      same day). TWO distinct residues: (a) the manifest-merge LAYOUT gap —
      `MergeManifestProcess` is not routed into the non-append merging actions (the `RowDelta`
      row, currently row R106 — the old "row 94" pointer was dead); (b) the writer-layer spec
      threading — `DataFileWriter`/`DeletionVectorWriter` stamp the table default spec (row R110)
      — plus the multi-spec-DATA interop slices on the merging actions (one slice landed: #69,
      multi-spec RowDelta DELETE-commit); `fast_append` multi-spec is ✅ (Z2 — the template).
- [ ] **Multi-spec MERGING-path wiring gap** — the companion detail of item 2(a) above: route
      `MergeManifestProcess` into the non-append merging actions. The RE-CHARACTERIZED
      2026-06-16 narrative (what is already ported vs the real gap) is in the "BLOCK 10"
      section of the 2026-06 archive — read it before scoping; the earlier framing was a
      phantom bug.
- [ ] **4. geometry / geography types** — HALF DONE (reconciled 2026-07-01): `unknown` landed ✅
      2026-06-17 (interop-proven); geometry/geography remain ❌ and are DEMOTED to opportunistic
      by the 2026-06-21 engine-first re-anchor (a query engine does not pull them).
- [ ] **7. [PARKED] encryption** — reconciled 2026-07-01: the Glue / S3Tables VIEWS half is
      RESOLVED as parity-correct-unsupported (rows R126/R127, verified 2026-06-17 — NOT owed);
      encryption remains ❌ and is DEMOTED to opportunistic by the engine-first re-anchor. The
      credentialed real-catalog hardening piece moved to the 2026-07-01 queue (item 6).

Lifted by archival pass 7 (2026-11-29). Full context:
[todo-archive/2026-08_audit-inspect-partitioning-v3.md](todo-archive/2026-08_audit-inspect-partitioning-v3.md) and
[todo-archive/2026-09_v3-production-engine-asks.md](todo-archive/2026-09_v3-production-engine-asks.md).

- [ ] **F-16 residue 2 — owner RULING owed:** whether to land the Java interop runner and raise
      `SUITE_FLOOR_DEFAULT` for a unit with no fix. Its ledger still says "Ruling requested" and
      no such runner exists. → 2026-09 archive, "F-16 residue 2" section.
- [ ] **R-13 — inverted position-delete sequence direction** in `transaction/rewrite_files.rs`
      (module doc, `add_delete_file` / `add_delete_file_with_sequence_number` rustdocs, the
      negative-seq guard and its `DataInvalid` message): a higher stamp over-applies and a lower
      one resurrects, not the reverse. Still inverted on `main` 2026-11-29. Bounded doc unit.
      → 2026-08 archive, "`RewritePositionDeleteFiles` size-based admission gate" section.
- [ ] **Bare "GAP_MATRIX row 134" citations** in `crates/iceberg/tests/map.md` (the
      `interop_rewrite_pos_deletes.rs` row) and `dev/java-interop/map.md` (the
      `run-interop-rewrite-pos-deletes.sh` row): the intended row is R136; use the `row R136`
      anchor form. Still present 2026-11-29. → same section.
- [ ] **F-7 remaining — row R136 DV-aware remainder.** Verify before starting: F-24 (#266) and
      F-RPD-COMMITS-1 (#304) landed after this box was written, and row R136 names its own
      residues. → 2026-08 archive, "QUEUED (2026-08-25): engine-agreed order" section.
- [ ] **R166 residues (1) and (2)** — the ORC stored-`_row_id` arm has no oracle; the ranged-split
      refusal is reachable through the public `PartitionWork` seam. Status on row R166. → same
      section.
- [ ] **RePark-side hand-offs (consumer-owned; NOT verified by this pass)** from F-RDF-EVO-1,
      F-16 residue 2, F-18, F-19 + F-20, F-21, F-22, F-23, F-24, F-25 and F-26: RePark repins and
      registry-row closures. The fork half of each merged (#259–#267, #272); the state lives in
      RePark's registry. → 2026-09 archive, each unit's section.

## Archived increment narratives

Completed-increment narratives moved verbatim out of this file (see [the compaction skill](../.agents/skills/compaction/SKILL.md)
§Todo Archival). Not session-start reading — grep/open on demand.

- [todo-archive/phase1.md](todo-archive/phase1.md) — Phase 1 spec & metadata completeness (schema /
  partition / snapshot evolution + spec-read robustness).
- [todo-archive/phase2.md](todo-archive/phase2.md) — Phase 2 write engine (write actions + the
  concurrent-commit conflict-validation cluster, incl. the merged write-validation PR #9).
- [todo-archive/phase3.md](todo-archive/phase3.md) — Phase 3 scan parity (residual evaluation,
  inspection tables, scan-metrics emission, and inspection / scan-execution interop).
- [todo-archive/2026-06_ops-hardening.md](todo-archive/2026-06_ops-hardening.md) — the doc-infrastructure / hardening meta-sprints (not phase work).
- [todo-archive/2026-06_wave3-wave4-overnight.md](todo-archive/2026-06_wave3-wave4-overnight.md) — Waves 3–4 + the overnight session (PRs #25–#37; pass-scoped).
- [todo-archive/2026-06_wave5.md](todo-archive/2026-06_wave5.md) — Wave 5 (PRs #39–#41; pass-scoped).
- [todo-archive/2026-06_wave6-wave7.md](todo-archive/2026-06_wave6-wave7.md) — Waves 6–7 (PRs #43–#47; pass-scoped): the I1/I2/I3 interop increments + O1/O2/O3 + R1/R2/R3.
- [todo-archive/2026-07_audit-hardening-engine-trust.md](todo-archive/2026-07_audit-hardening-engine-trust.md)
  — the 2026-07-01 → 07-26 audit / hardening / engine-trust era (pass 6).
- [todo-archive/2026-06_charter-8hour-blocks.md](todo-archive/2026-06_charter-8hour-blocks.md)
  — the 2026-06-13 → 06-19 charter / 8-hour blocks / superseded queue (pass 6).
- [todo-archive/2026-08_audit-inspect-partitioning-v3.md](todo-archive/2026-08_audit-inspect-partitioning-v3.md)
  — the 2026-08-08 → 08-31 audit-hardening / inspect / partitioning / V3 DV era (pass 7).
- [todo-archive/2026-09_v3-production-engine-asks.md](todo-archive/2026-09_v3-production-engine-asks.md)
  — the 2026-09-01 → 09-21 V3 production units and RePark engine asks (pass 7).
- Pass log (passes 1–7): [todo-archive/map.md](todo-archive/map.md) §Archival log.
- Index: [todo-archive/map.md](todo-archive/map.md).
