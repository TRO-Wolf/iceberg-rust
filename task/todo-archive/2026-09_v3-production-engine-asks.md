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

# Todo archive — V3 production units and RePark engine asks (archival pass 7)

Increment plans and outcomes moved verbatim out of [../todo.md](../todo.md) by todo-archival
pass 7 (2026-11-29). Covers the sections dated 2026-09-01 → 2026-09-21, in their original order;
the two headed `2026-10-XX` merged on 2026-09-19 (#315) and 2026-09-20 (#324). Pass-scoped, not
phase-filed, as in passes 3–6. Every unit here merged to `main`; the pass-7 commit message lists
the PR per section. Genuinely-open items are ALSO lifted to the live file's Carried-forward
section (the sanctioned overlap); every other unticked box was stale-audited at pass time. The
R91 section ends where its own text ends: the how-to-use block that followed it belonged to the
intro and stayed live. Not session-start reading.

---

## ACTIVE (2026-09-21): F-STAGE-ONLY-2 — thread stage_only and snapshot_properties from IcebergTableProvider to every DML commit

Ledger: SLICE F-STAGE-ONLY-2 section in
[`f-stage-only-1-ledger.md`](f-stage-only-1-ledger.md). Branch
`feat/f-stage-only-2` off fork `main`
(`3f5a9289cffecd82c9ed2ea53187d9b6eb8f3a6d`, the squashed F-STAGE-ONLY-1
commit); it now contains fork main
`97f9b8a32226e03e21bec053ce39f3ec9cb10771` through merge
`0c2386b0d90aa7205722eccbc1b4e2f14ed0a227`. `with_stage_only(bool)` and
`with_snapshot_properties(HashMap<String, String>)` on the provider,
threaded through `IcebergCommitExec` like `commit_branch`, applied to the
Append and Overwrite actions; `InsertOp::Replace`, `delete_from` /
`update` deliberately unthreaded (see ledger).

- [x] SLICE 1 — thread `stage_only` (provider field/default/builder/hand-on,
      exec field/default/builder/hand-on/local copy, both action arms).
      `4f7a05fc727623efd55603f2a00ff10f4b1cca72`
- [x] SLICE 2 — unit pins (`commit_stage_only_tests.rs`, 4 pins) + fixture
      sharing. `a831ccd6e95a2d7ee467cce465ea3c733df85c00`
- [x] SLICE 3 — end-to-end pins (`tests/stage_only.rs`, 6 pins) + tests map
      row. `ca9e7e47f0fab21e4768cb9886ee5f757d32a1c4`
- [x] SLICE 4 — flip self-check per arm (append: 2 red/4 unit, 6 red/6
      end-to-end; overwrite: 1 red/4 unit, 2 red/2 overwrite-filtered),
      restored green
- [x] SLICE 5 — gates (datafusion suite + core lib + clippy + fmt +
      comment-ban + typos + file-size, all exit 0), ledger slice, this plan
- [x] SLICE 6 — round 2: thread `snapshot_properties` (provider
      field/default/builder/hand-on, exec field/default/builder/hand-on,
      merge into the exec-stamped map on both arms with
      `OPERATION_ID_PROP` precedence for the exec stamp).
      `81c8e86f38f9369c9ced51dc4a9dfa16a87a8b35`
- [x] SLICE 7 — round-2 unit pins
      (`commit_snapshot_properties_tests.rs`, 7 pins: default, both arms,
      both precedence arms, stage_only composition).
      `8a57a60843ee2d48d4e1e896e5b8252ff4ee16ba`
- [x] SLICE 8 — round-2 end-to-end pins (`tests/stage_only.rs`, 4 pins)
      + tests map row. `bb4ef734c7dcd519af90ee6be74a38be9ab263ed`
- [x] SLICE 9 — round-2 per-arm mutation self-check (merge-drop per arm:
      append 3 red/7 unit + 3 red/10 end-to-end, overwrite 2 red/7 unit +
      1 red/10 end-to-end; precedence-flip per arm: append 1 red/7 unit +
      1 red/10 end-to-end, overwrite 1 red/7 unit + 0 red/10 end-to-end;
      counts measured in round 3, see ledger), restored green
- [x] SLICE 10 — round-2 gates (the six-gate run in SLICE 11 covers the
      round-2 code, all exit 0) + merge of fork main
      `97f9b8a32226e03e21bec053ce39f3ec9cb10771` (one slice file,
      `table/mod.rs`, changed only inside `metadata_table()`).
      `0c2386b0d90aa7205722eccbc1b4e2f14ed0a227`
- [x] SLICE 11 — round 3 class A: `refreshed()` carry-through pins
      (`table/tests.rs`, 2 pins) + four-knob mutation self-check (each
      knob 1 red/2 on the carry pin; defaults pin green), restored
      green, + the six gates at the class-A commit, all exit 0.
      `c0d7af35bd98976c6dfd518362aba3a132bc1689`
- [x] SLICE 12 — round 3 class B: ledger slice + this plan brought to
      round 2 and class A (prose only; this entry).
      `b579c4eb473554464e240ab5289f36eaa514048b`
- [x] SLICE 13 — round 4 class A: `from_planning_load` default pin
      (`table/tests.rs`, 1 pin) + four-knob mutation self-check (each
      knob reds the new pin: stage_only 35 red/401,
      snapshot_properties 1 red/401, commit_branch 20 red/401,
      output_spec_id 1 red/401; restored green, `loaded.rs` diff
      empty) + the six gates at the class-A commit, all exit 0;
      class B: ledger slice + this plan.
      `a22ee54cd9a5fc62d6906d090ec503ce610204e3`


## ACTIVE (2026-09-20): F-STAGE-ONLY-1 — staged (WAP) commits on every write action + the publish primitive

Ledger: [`f-stage-only-1-ledger.md`](f-stage-only-1-ledger.md). Branch
`feat/f-stage-only-1` off fork `main`. RePark IPI-05: Java `stageOnly()` on the
write's snapshot producer adds a snapshot with `wap.id` and moves no ref;
`cherrypick_snapshot` / `publish_changes` publish it. `FastAppendAction` and
`DeleteFilesAction` already stage; `CherryPickAction` already publishes.

- [x] SLICE 1 — `stage_only()` on merge_append / overwrite_files / replace_partitions /
      row_delta (field + ctor + `.with_stage_only` producer chain; builders live in
      `publish_changes.rs`, the `to_branch.rs` pattern, because the three capped
      files only get field/ctor/chain lines back-filled by blank-line reclamation);
      `stage_only_tests.rs` pins (staged snapshot exists with `wap.id`, `main` ref
      unmoved, main read unchanged, staged snapshot readable by id). `df5ad0a49`
- [x] SLICE 2 — `staged_snapshot_for_wap_id(&TableMetadata, &str) -> Result<SnapshotRef>`:
      Java `PublishChangesProcedure` lookup (unknown → "Cannot apply unknown WAP ID
      '<id>'", >1 → "Cannot apply non-unique WAP ID. Found multiple snapshots with WAP
      ID '<id>'"); a unique already-published match returns `Ok` (ruling Q-26d-2) and
      the duplicate check lives in `CherryPickAction::validate_wap_publish`; pins found /
      unknown / non-unique / already-published-returns-Ok.
      `7fa2daa6ba44973cba2d8af6f8263358d6941f31`
- [x] SLICE 3 — `PublishChangesAction` + `Transaction::publish_changes(wap_id)` =
      lookup + `CherryPickAction` delegation; pins: FF publish moves main keeping
      `wap.id`, replay publish stamps `source-snapshot-id` + `published-wap-id` with
      the staged data, unknown id error, double-publish error, V3 first-row-id
      reassigned at publish (Java `MergingSnapshotProducer` suppress + fresh range).
      `3ccf88623`
- [x] SLICE 4 — mutations (round 1, 14 pins then): stage flag ignored in merge_append →
      1 red / 14 (merge_append pin); duplicate check bypassed in the lookup → 1 red / 14
      (already-published pin; `publish_changes_twice` stayed green — cherry-pick's
      own `validate_wap_publish` catches it, Java's shape too). Restored → 14/14 then;
      the suite is now 29 pins (12 in `stage_only_tests.rs` + 17 in
      `stage_only_publish_tests.rs`), all green.
- [x] SLICE 5 — gates (`cargo fmt --all`, `cargo clippy -p iceberg --all-targets --
      -D warnings`, filtered tests, `bash scripts/check_rust_file_size.sh`,
      comment-ban), ledger complete, `map.md` updated


## ACTIVE (2026-09-19): F-METRICS-CONFIG-1 — Java's table metrics config, everywhere the fork writes

Ledger: [`f-metrics-config-1-ledger.md`](f-metrics-config-1-ledger.md). Branch
`fix/f-metrics-config-1` off fork `main` (`43fcd243`). Defect: `write.metadata.metrics.*`
table properties are ignored by the fork's own Parquet writers (compaction rewrites
`metrics.default=none` files WITH full bounds).

- [x] MEASURE: Java 1.11.0 bytecode (`from`/`forTable`/`forPositionDelete`/
      `limitFieldIds`/`getProjectedIds`/`orderPreservingSortedColumns`/
      `ParquetMetrics$MetricsVisitor`), production `ParquetWriterBuilder` inventory
      (8 live sites + 1 dead helper; three brief-named files are test-only), oracle
      cells extracted, fork replay measured (field-8 list/map divergence)
- [x] RED-FIRST pins: 12 oracle cells (six maps vs Spark, keys + bound bytes) +
      `rewrite_data_files` none-cell e2e + position-delete overlay pin — 11 red /
      3 green guards on `from_properties`/`for_position_delete` stubs
- [x] IMPLEMENT: `MetricsConfig::for_table` / `for_position_delete_table` +
      list/map-descendant drop; wire all 6 iceberg-crate production sites.
      14/14 pins green
- [x] MUTATION (drop promotion / drop limit / drop rewrite wiring → 2+1+1 pins red,
      all reverted) + gates: fmt, workspace clippy `-D warnings`, `make check` green,
      `parquet_writer.rs` ceiling 3390 → 3346, comment-ban `hits=0`, typos;
      `metrics` 172, `parquet_writer` 28, `maintenance::` 402 all green
- [x] ROUND 2: comment-gate hit fixed (moved comment deleted, `e9db23c4`); scope
      correction — DataFusion writers ARE fork code: `write.rs`/`row_lineage.rs` →
      `for_table`, `delete_position_deletes.rs` → `for_position_delete_table`
      (`7b562926`); INSERT none-metrics pin red-first `fd71d001`, mutation → red,
      reverted; `physical_plan` 203/203, comment-ban `hits=0`
- [x] ROUND 3: L-002 — `for_table`/`for_position_delete_table`/`from_properties`
      return `Result`, typed `DataInvalid` on unparsable max-inferred (Java
      `propertyAsInt` → `Integer.parseInt`, bytecode-verified), negatives →
      limit 0; error threaded through all nine sites. Perf R-01..R-05:
      `MetricsByFieldId` per build (name lookups gone), `stats_eligible`
      precomputed, `Arc<MetricsConfig>` (no per-file clones), `for_table`
      hoisted, count-only `projected_field_count`; `parquet_writer.rs` 3343,
      ceiling lowered. L-001 five wiring pins (row_lineage,
      delete_position_deletes, partition_key_audit, rewrite_table_path —
      `write_position_delete_content` now returns `DataFile`,
      rewrite_position_delete_files); L-005 `row.*` overlay kill. Six mutations
      → named pins red, all reverted. Gates: `metrics` 177, `maintenance::`
      421, `parquet_writer` 28, `physical_plan` 205, `make check` green,
      comment-ban `hits=0`, size 532 clean
- [ ] handback.json


## DONE (2026-09-19): F-DANGLING-DV-COMMIT-1 — every merging commit drops the DVs of the data files it removes

Ledger: [`f-dangling-dv-commit-1-ledger.md`](f-dangling-dv-commit-1-ledger.md). Branch
`fix/f-dangling-dv-commit-1` off fork `main` (`587d3592`). Consumer: the #301
verification-critic gap — Java 1.11.0 `MergingSnapshotProducer.apply` L994-5 calls
`deleteFilterManager.removeDanglingDeletesFor(filesToBeDeleted)` so a data-file-removing
commit drops its DVs; the fork only dropped them inside `RewriteDataFiles`.

- [x] RED: `maintenance/dangling_dv_commit_tests.rs` — 5 drop cells (delete_files /
      overwrite_files / replace_partitions / row_delta / rewrite_files) + 5 controls
      (no-DV removal, fast append, merge append, row-delta adds-only, parquet position
      delete; the sibling-blob control is structural — the surviving entry must be the
      sibling blob) + `physical_plan/dangling_dv_delete_tests.rs` e2e v3 COW DELETE cell.
      5 red / 5 green iceberg, 1 red datafusion. `2c8bb888`
- [x] FIX: `manifest_filter.rs::is_dangling_dv` inside `process_deletes` — a Puffin DV
      whose `referenced_data_file` names a removed data file is `hits.expire`d per entry;
      op set is `drops_old_delete_files` (FastAppend + RewriteManifests excluded); the
      `test_..._rewritten_away` pin flipped to assert the drop. `9bcf2375`
- [x] MUTATION: full fix-file revert → 6 red (5 cells + e2e), all controls green;
      restore → green; revert uncommitted
- [x] Ledger + this entry + map.md updates (transaction / maintenance / physical_plan)
- [x] Gates: fmt, clippy `-D warnings`, size checker, comment-ban `hits=0`
- [x] Round 2 perf (`4f2902d0`): R-01 borrowed `&str` path match (bounds helper only when
      `referenced_data_file` is None), R-03 `RemovalTargets::data_paths` reused (no second
      owned set), R-04 three entry scans folded to one pass, R-02 delete-manifest load+scan
      on `buffer_unordered(8)` with indexed reassembly — rewrites stay sequential for
      `manifest_counter`; round-1 mutation rerun → 6 red / controls green, identical
      signatures
- [x] Round 3 (V-01 order pin): `test_dangling_dv_delete_manifest_order_survives_concurrent_loads`
      — 3 delete manifests (128-blob first, 2 single) all rewritten; committed order pinned
      to sequential. Mutation: completion-order push unobservable on local fs (in-issue-order
      arrival); `reverse()` arm red, restore green
- [x] Round 4 (fork CI red): `build_snapshot_delete_indexes` in `scan/incremental.rs` — a
      `Deleted` delete-manifest entry attributed to the snapshot being planned routes to
      `existing` (Java `DeletedDataFileScanTask.existingDeletes` = deletes live when the file
      was removed = parent delete set); earlier tombstones still skipped. Pin unchanged —
      it was already Java's answer. `8d1a5299`. Mutation rerun → 7 red / 12 (5 drop cells +
      order pin + e2e), controls green; `scan::incremental` 32, `scan::` 250, `inspect::` 135,
      datafusion `metadata` 6 all green

## ACTIVE (2026-09-19): F-RPD-COMMITS-1 — `rewrite_position_delete_files` commits once and keeps file scope, as Java does

Ledger: [`f-rpd-commits-1-ledger.md`](f-rpd-commits-1-ledger.md). Branch `fix/f-rpd-commits-1`
off fork `main` (`50350e33`). Consumer: RePark registry row ICE-RDF-RPD-COMMITS-1 — the
run-23a RPD oracle (Spark 4.1.2 + Iceberg 1.11.0) answers 8 rewritten / 8 added file-scoped
outputs in ONE `replace` snapshot; the fork compacted to 2 partition-scoped files over 2
commits.

- [x] MEASURE + RED: `rewrite_position_delete_files_commits_tests.rs` — oracle-shape cells
      for `rewrite_all` / `min_input_files(1)` / baseline / partial-progress controls /
      dangling positions / partition granularity; stale per-bin-commit tests moved to the
      Java contract. 9 red / 91 green. `ac9a53a1`
- [x] FIX: staged `rewrite_bin` + batched `commit_bins` in new `commit_path` submodule —
      one `replace` for all bins by default, `plan_commit_batches` drives partial-progress
      batches; `write.delete.granularity` (default file) splits outputs per referenced
      path; live-path filtering drops dangling positions; failed bins abort the whole
      non-partial run with output cleanup. `8e7fde35`
- [x] Mutation: `per_commit = 1` → 9 cells red; dangling-retain + per-path split removed
      → 7 cells red; restore → 100/100 green; reverts not committed.
- [x] Ledger + this entry; `cargo fmt --all`, clippy `-D warnings`, size checker green
      (tests-file legacy ceiling lowered 4716 → 4608).
- [x] ROUND 3 (rebased onto fork `main` `e3eef24f`, #301/#302 merged): L-001 re-pin of
      the #301 residue cell `test_seq_gc_residue_rpd_then_rdf_reaches_zero_delete_files`
      — four stale `2`s to Spark's `16` (16 file-scoped deletes → 16 file-scoped outputs
      in one commit, seq GC retires all 16 after RDF). `0408b0f7`
- [x] Perf (round 3): R-01 `rewrite_bin` takes the bin by value and moves `DataFile`s
      into `pending` (no clones); R-02 live paths collected flat then keyed only for
      delete-bearing partitions (`Arc<str>`); R-03 `GroupWriteFactory` built once per
      bin — no per-path `TableMetadata` clone, shared file-name counter; R-04 known
      bound recorded (in-memory sort vs Java spill), `sort_unstable` applied.
- [x] Mutations rerun on the rebased head: A (`per_commit = 1`) 91/9 failed; B (retain
      + split removed) 93/7 failed; restored 100/100. Suites added to the gate:
      `seq_gc` 12, `cow_bytes` 8, `rewrite_data_files` 110 — all green; fmt, clippy,
      size checker, comment-ban `hits=0`.

## ACTIVE (2026-09-18): F-RDF-GRANULARITY-1 — rewrite output is planned per read split

Ledger: [`f-rdf-granularity-1-ledger.md`](f-rdf-granularity-1-ledger.md). Branch
`fix/f-rdf-granularity-1` off fork `main`. Consumer: RePark row ICE-RDF-GRANULARITY-1 —
Spark 4.1.2 + Iceberg 1.11.0 writes each group's output per Java read-split task
(`inputSplitSize` + `TableScanUtil.planTaskGroups`, open cost 0, lookback 10); the fork
streamed one writer chain per group at the plain target.

- [x] step 0 measured (printed by the red cell): fork-written files are 8 × 1,694 B
      (Spark's were ≈1,153 B); Java-on-those-sizes answers 8 / 8 / 8+3 commits —
      `max_group_size` and `partial_progress` were already Java's count on fork files;
      only `target_small` diverged (2 vs 8)
- [x] red cells (`34dea9bb`): E2E `target_small` cell computes the formula's count on
      the measured sizes (RED `left: 2, right: 8`); planner-level synthetic cell pins
      Spark's 1,153 B ⇒ 2 tasks/partition; control pins 1 task at the default target.
      New tests went into `rewrite_data_files_options_tests.rs` (819 → 878/1000) and
      `rewrite_data_files_plan_tests.rs` (77 → 142/1000), no new `mod` lines
- [x] fix (`d635ccf9`): `plan_read_tasks` reuses `scan::bin_pack::PackingIterator`
      (lookback 10, largestBinFirst, `weight(0)`); `write_compacted_files` takes
      `&ResolvedConfig`, writes each read task's rows through its own writer chain at
      `writeMaxFileSize`; sort+stamp, router bound, lineage, deletes unchanged;
      `rewrite_data_files.rs` 2449 → 2440, ceiling lowered
- [x] mutation: fix files restored to `34dea9bb` → E2E cell red with the identical
      signature; restored → 99/99 `rewrite_data_files` green, revert uncommitted
- [x] ledger + todo entry (`7c4b45db`); gates below; rebased onto fork main `9f36da97`,
      pushed as fork #302
- [x] Round 2 perf R-01/R-02 (`9cf50d1b`): `ArrowReader` footer map now
      `Arc<HashMap>`; `write_compacted_files` builds ONE reader per group and
      `reader.clone().read()`s each read task — footer map Arc-shared (O(1) clone),
      `CachingDeleteFileLoader` cache shared across tasks. New sibling test file
      `rewrite_data_files_delete_loader_tests.rs` (`mod` line added) counts
      `Storage::reader(delete path)` — 4 read tasks, 1 partition-scoped eq delete ⇒
      exactly 1 load, rows conserved; mutation (per-task builder) → `left: 4, right: 1`
- [x] Round 2 logic L-001 (`9ff89f5d`): planner cells pin `expected_output_files` on
      all nine review cases + 17_500→8 (the actual `>`/`>=` discriminator — 3500's
      else-branch also yields 2, so it cannot redden that mutation; ledger §8.3) and
      `input_split_size` on two strictly unclamped inputs; mutation `>`→`>=` →
      `expected_output_files(17500)` red `left: 9, right: 8`
- [x] Round 2 ledger §8 + L-002 recorded as P3 residual (rewrite path uses default
      lookback 10, not `read.split.planning-lookback`); gates green, 102/102
- prognosis: all three RePark xfails stay — on RePark-written ≈1,694 B files the fork
      now answers Java's 8/8/8+3, still ≠ Spark's 4/4/4+2 measured on Spark-written
      ≈1,153 B files; residual is writer file size, not planning
- [x] Round 3 — cross-PR failure after rebase onto #301 (`29ea7f6d`, HEAD `e9ce779f`):
      7 of 8 `cow_bytes` cells red on `added_data_files_count` (the named dangling cell
      AND its twin — the brief's "twin still passes" premise did not hold on the tree).
      Step-0 instrumentation (reverted): 8 × 2,104 B files, delete 1,777 B, resolved
      target 2,104 / min 1,578 / max 3,787 / writeMax 2,945; group input 8,416 ⇒
      `expectedOutputFiles` 4 ⇒ `inputSplitSize` 2,945; task weight = length + delete
      bytes (Java `sizeBytes()`, BaseFileScanTask.java:65) ⇒ 4 read tasks per group.
      Java answers 8/8, 4, 1 on this shape ⇒ #301 pins were stale one-output-per-group
      expectations ⇒ re-pin (`044ca7ee`), no planner change; `remove_dangling_deletes`
      does not touch planning (post-commit GC only). Ledger §9; gates: cow_bytes 8/8,
      rewrite_data_files 110/110, seq_gc 12/12, remove_dangling 24/24, fmt, clippy,
      file-size

## ACTIVE (2026-09-18): F-RDF-COW-BYTES-1 — a data rewrite keeps a position delete that still applies, as Java does

Ledger: [`f-rdf-cow-bytes-1-ledger.md`](f-rdf-cow-bytes-1-ledger.md). Branch
`fix/f-rdf-cow-bytes-1` off fork `main`. Consumer: RePark rows ICE-RDF-COW-BYTES-1 +
ICE-RDF-DANGLE-2 (one defect — the dropped file-scoped parquet delete inflates the
vanished-byte sum). Fix: both referenced-path removal arms restricted to
`is_deletion_vector` (Puffin) per Java `ManifestFilterManager.isDanglingDV`/`ContentFileUtil.isDV`; non-DV
file-scoped deletes with a live reference are kept, dead ones fall to the partition
min-seq rule.

- [x] Step 0 measurement incl. MERGE-based Spark probe (4 file-scoped parquet deletes
      over rewritten files KEPT, `removed 0` — refutes the f16 reclaim inference);
      ledger committed `66299118`
- [x] Step 1 red: `rewrite_data_files_cow_bytes_tests.rs` (8 cells, 5 red pre-fix)
      `194503d4`
- [x] Step 2 fix + 6 f16-inference pins re-pinned to the Spark keep (none deleted);
      `remove_dangling_delete_files.rs` 1804→1798 ceiling lowered; `5e7455f2`
- [x] Step 3 mutation: fix reverted → exactly the 5 file-scoped cells red (1 vs 0),
      3 controls green; restored 8/8; revert not committed
- [x] Step 4 ledger + todo + map.md; gates: `cow_bytes` 8/8, `rewrite_data_files`
      104/104, `remove_dangling` 23/23, `rewrite_position_delete` 93/93, fmt, clippy
      `-D warnings`, file-size, comment-blocks, artifacts, anchors
- [x] Round 4 (claude-opus-5): port of Java `dropDeleteFilesOlderThan` on the merging
      commit path (`transaction/snapshot/manifest_filter.rs`; `FastAppend` +
      `RewriteManifests` opt out). Red `c7c45299` (`delete_file_seq_gc_tests.rs`, 6 red /
      5 green), fix `b273d097` (3 pins re-examined: 1 re-pinned to Java, 2 fixtures kept
      their assertions), R-02/R-04/nits `47d767d8`, mutation ×3 in the ledger
- [x] `removeDanglingDeletesFor` on every merging commit shipped as
      F-DANGLING-DV-COMMIT-1 (see its ledger); R-03 (RPD packing dead file-scoped
      deletes) remains open

## ACTIVE (2026-09-18): F-ROWID-ORDER-1 — INSERT commits data files in ascending partition order

Ledger: [`f-rowid-order-1-ledger.md`](f-rowid-order-1-ledger.md). Branch `fix/f-rowid-order-1`
off fork `main`. Consumer: RePark rating row C-3 / V3-02 (registry V3-COV-3).

- [x] RED: `insert_row_id_order.rs` — five real-SQL cells over a four-partition `MemTable` on a
      multi-thread runtime, 20 fresh v3 tables each; the SELECT / overwrite / eight-partition
      cells red at run 0 pre-fix. `1920c8833`
- [x] FIX: `IcebergWriteExec` emits `write_partition_index`; `IcebergCommitExec` stable-sorts
      the collected list by `ascending_partition_order` then that index — writer order within
      one input partition, then input partition index. `01b1a2f4`
- [x] Mutation: revert → the same three cells red on assertion; restore → 5/5 green; revert not
      committed.
- [x] Ledger + this entry; `typos .`, `cargo fmt --all --check`, clippy, size checker green.
- [x] ROUND 2 (Grok remediations): `85f4492a` pins the tie-break — an unequal-count (10/20/30/40)
      unpartitioned cell goes red on assertion when only `.then_with(index)` is dropped;
      `0840f0e5` deletes the stale one-column `IcebergWriteExec` docs and builds the index
      column via `UInt64Array::from_value`.
- [x] L-002 correction: Spark does NOT commit files in partition-value order — run-23a measured
      hash-distribution commits in shuffle-task order (`z, x, m, a, q, b, c, d` at 8
      categories), an engine detail a table-format library cannot reproduce. The fork's rule is
      deterministic — ascending partition value, then input partition index — and equals
      Spark's answer on the three-value `a`/`b`/`c` shape only because hash order coincided
      with lexical order there. This is not "Spark's rule".

## ACTIVE (2026-09-19): F-LIST-NULL-ACCESSOR-1 — `IS NULL` / `IS NOT NULL` on list, map, struct columns

Ledger: [`f-list-null-accessor-1-ledger.md`](f-list-null-accessor-1-ledger.md). Branch
`fix/f-list-null-accessor-1` off fork `main` (`9e67e000`). Consumer: RePark DML on
nested columns — `WHERE xs IS NULL` failed with `Accessor for Field xs not found`
(#295 logic critic).

- [x] red cells: 9 e2e in new `physical_plan/list_null_tests.rs` (4 shapes × v2/v3 ×
      CoW/MoR × DELETE/UPDATE/SELECT, exact surviving ids vs the run-23a list-null
      oracle) + 8 conversion cells in `expr_to_predicate_tests.rs` (`17d990a7`)
- [x] fix (choice a): `term_binds_soundly` mirrors `Reference::bind` — field +
      accessor — for `Unary`/`Binary`/`Set` terms in `predicate_binds_soundly`
      (`9b409719`); container null tests drop to residual evaluation
- [x] mutation: revert `expr_to_predicate.rs` → all 14 cells red; restore → 29 green
- [x] ledger + todo entry + `physical_plan/map.md` row
- [x] Round 2 (Grok P3s): Binary/Set arm pins on accessorless leaf names
      (`xs.element`, `m.value`, `m.key`) — each arm reverted alone reds its own
      cell only (`f6e89406`); real-SQL `xs.a IS NULL` → `[2, 3]` residual cell;
      ledger §8 corrected (synthetic `Column("s.a")` is a conversion-level
      control, not a pushed SQL term); R-01 whole-`And` drop recorded as known P3

## ACTIVE (2026-09-18): F-RP-SUMMARY-USER-1 — caller's `replace-partitions` summary value wins

Ledger: [`f-rp-summary-user-1-ledger.md`](f-rp-summary-user-1-ledger.md). Branch
`fix/f-rp-summary-user-1` off fork `main` `9e67e000`. Consumer: RePark measured
(run 22b, PySpark 4.1.2 + Iceberg 1.11.0) that a caller-set `replace-partitions`
snapshot property lands verbatim in Java — the fork overwrote it with `"true"`.

- [x] red cells (`77d8870d`): four summary-prop cells appended to the existing
      `replace_partitions_extracted.rs` module (no `mod` line; the source file held
      its exact 2801 ceiling); only the caller-`"false"` cell red
- [x] fix (`75cde964`): `commit` layers the marker under the caller's map via
      `entry().or_insert_with`; stale setter doc deleted under the comment ban
      (`#[allow(missing_docs)]`); file 2801 → 2800, legacy ceiling lowered to match
- [x] mutation: `insert`-overwrite revert → (a) red with the identical signature;
      restored, 4/4 green, revert uncommitted
- [x] audit: `cherry_pick.rs` `is_replace_partitions` treats caller-`"false"`
      exactly as Java `propertyAsBoolean` does (non-replace path); oracles copy the
      value verbatim. Named residual: the gate is case-sensitive `== "true"` vs
      Java's case-insensitive `parseBoolean` — pre-existing, widened in
      reachability, follow-up candidate (ledger §8)
- [x] ledger + todo entry; gates below

Round 2 (same lane): the residual folded in — round 1 makes caller values
reachable, so the gate must read them the way Java does.

- [x] red cells (`7de9ab5a`): `cherry_pick_case_insensitive.rs` beside the
      cherry-pick tests — `"TRUE"` staged marker must replay like `"true"`;
      `" true"` (leading space) pins the non-replace path (parseBoolean does not
      trim). `mod` line paid for by the semantics-preserving
      `map→is_some_and` collapse; file at exact 2106 ceiling
- [x] fix (`ce36f58a`): `value == "true"` → `eq_ignore_ascii_case("true")`, the
      fork's `propertyAsBoolean` idiom; 27/27 cherry_pick tests green
- [x] mutation: `eq_ignore_ascii_case` revert → (a) red with the identical
      rejection signature; restored, both green, revert uncommitted
- [x] ledger Round 2 section (residual → fixed) + todo entry; gates below

## ACTIVE (2026-09-18): F-SHED-295 — relocated code sheds its comments

Ledger: [`f-shed-295-ledger.md`](f-shed-295-ledger.md). Branch `fix/f-shed-295` off fork `main`.
Owner ruling 2026-09-18: comments do not travel with moved code.

- [x] 203 comment lines carried by #294 and #295 into new files deleted; no code token changed
- [x] comment gate over `8477b249..HEAD` reports 0; `iceberg-datafusion` and `data_file_writer` tests

## ACTIVE (2026-09-17): F-FORK-ASKS-22A — three RePark fork asks (hour on ns, COW UPDATE sort+stamp, binpack sort+stamp)

Ledger: [`f-fork-asks-22a-ledger.md`](f-fork-asks-22a-ledger.md). Branch `fix/fork-asks-22a` off
fork `main`. Consumer: RePark fork asks — nanosecond hour transform, DML rewrite sort+stamp,
binpack sort+stamp (Spark 4.1.2 measured answers).

- [x] F-TSNS-HOUR-1: `Hour::transform` accepts `Timestamp(Nanosecond, _)` arrays via
      `hour_timestamp_nano`/`div_euclid`; `Hour::unsupported` dedupe kept `temporal.rs` under its
      legacy ceiling (2796→2792). Red→green `test_hour_transform_accepts_nanosecond_timestamp_arrays`;
      mutation red→restored green. `52bb9f387` / `9aba4ebe5`
- [x] F-COW-UPDATE-STAMP-1: shared `StreamingDataFileWriter` computes `write_sort_plan` lazily,
      buffers only when a real sort key exists, sorts via arrow lexsort at `finish()`, and stamps
      `with_sort_order_id` (0 for unsorted). COW UPDATE + COW DELETE survivors + MoR UPDATE new
      rows covered; `cow_memory_bound` still green. `b4851f80b` / `7e945ef4b`
- [x] F-RDF-SORT-STAMP-1: `rewrite_sort_plan` mirrors `write_sort_plan` on plain arrow (nested
      paths, transform fields, canonical NaN, direction/null order); group concat →
      `lexsort_to_indices` → `take_record_batch` → unchanged writer/router/roller path; every
      file stamped incl. `0` unsorted. 96/96 maintenance tests. `165760ab0` / `3ffe3b92e`
- [x] Mutation proof all three asks (revert impl file → red cells red → restore → green); reverts
      not committed
- [x] Ledger + todo entry; gates below

## ACTIVE (2026-09-18): F-LIST-INSERT-1 nested Arrow field relabel on writes

Ledger: [`f-list-insert-1-ledger.md`](f-list-insert-1-ledger.md). Branch `fix/list-insert-1`.
Consumer: RePark ARRAY-column inserts (`writeTo().append()`, `insertInto`, `saveAsTable(append)`,
SQL INSERT) all failed on `RecordBatch::try_new` nested-label mismatch.

- [x] red cells: `unstamped_nested_fields_are_relabelled_to_iceberg_types`,
      `incompatible_nested_data_is_data_invalid`,
      `data_file_writer_stamps_nested_field_ids_in_parquet_footer` (red committed `3f090a8eb`)
- [x] fix: `relabel_column` metadata-only nested rebuild in `write_defaults.rs` + deep-equality
      borrowed fast path (`1db44546e`); 168 writer tests green
- [x] mutation: full revert → all 3 red; fast-path-only revert → 2 unit cells red (d green by
      construction — idless batch can't reach the borrowed path); restored green
- [x] ledger + todo entry + writer `try_new` audit

Round 2 (same lane): SQL `INSERT … VALUES` still failed — the stamped `TableProvider::schema()`
was feeding DataFusion's `insert_to_plan`/`Values` exec, not the writer.

- [x] red e2e cells in `evo_schema_dml.rs` (`6b11d0dd9`): `INSERT … VALUES` into list /
      `list<struct>` / `map<string,list<int>>` columns through a real `SessionContext` +
      `IcebergTableProvider`, incl. multi-row, NULL row, null element; footer leaf ids pinned
- [x] fix: `IcebergTableProvider::schema()` returns `strip_metadata_from_schema` output; the
      internal stamped schema still feeds the write path (`63a907d82`)
- [x] mutation: revert `schema()` to stamped → both cells red with the two measured failure
      modes; restored green
- [x] Grok R-01..R-04 remediation (`74d6b23ec`): UTC-alias timestamps layout-compatible via
      `is_utc_time_zone`; view/dictionary leaves cast via `arrow_cast`; per-writer cached target
      Arrow schema; relaxed borrowed-path equality; `build_unchecked` under the layout proof +
      `disallowed_nulls` (unsafe justified in the ledger)
- [x] `project_batch` audit: write path but equality-delete projection is primitive-only — the
      nested-mismatch class cannot fire; recorded in the ledger

Round 3 (same lane): Grok logic-critic P2s — `disallowed_nulls` ignored the parent mask for
List/LargeList/Map, and `IcebergStaticTableProvider::schema()` still advertised the stamped
schema.

- [x] red cells (`418bf0032`): `null_elements_inside_null_parent_rows_are_accepted`,
      `null_elements_outside_the_sliced_offsets_are_accepted`,
      `insert_values_into_a_static_provider_fails_on_write_not_planning`
- [x] fix (`50bb3843f`): `disallowed_nulls` builds a used-range validity mask over non-null
      parent rows for every container; static provider `schema()` strips metadata like the
      catalog provider (stamped schema kept for `scan`); `test_schema_of_created_table` +
      `test_schema_of_created_external_table_sql` re-pinned to the stripped schema
- [x] mutation: each fix reverted alone → its cells red with the measured signatures; restored
      green
- [x] ledger Round 3 section + residue note (`DELETE … WHERE xs IS NULL` on a list column,
      `expr/term.rs` accessor gap, pre-existing)

Round 4 (same lane): the fully-stripped `schema()` broke DataFusion's physical/logical check —
five `insert_distribution` cells red on the rebased head.

- [x] red cell (`88da55f8e`): `select_and_insert_select_across_catalog_tables_agree_on_the_advertised_schema`
      — `SELECT *` / `SELECT max(id)` (the aggregate routes through the check) / `INSERT INTO
      t2 SELECT * FROM t` across two catalog tables with a list column
- [x] fix (`89f8f9ac0`): approach A — providers keep top-level `PARQUET:field_id`, strip nested
      field metadata; `IcebergTableScan` keeps the stamped `conform_schema` for field-id
      binding/evolution and emits nested-stripped batches; conform block moved verbatim to
      `physical_plan/conform.rs` (size gate), `scan.rs` ceiling 1851 → 1598
- [x] mutation: fix reverted alone → the five distribution cells + the e2e cell red with the
      measured signature; restored green
- [x] ledger Round 4 section + `physical_plan/map.md` row


## ACTIVE (2026-09-17): F-ICE-RESIDUES-21B fork-residue lane, five closures vs Java 1.10.0

Ledger: [`f-ice-residues-21b-ledger.md`](f-ice-residues-21b-ledger.md). Run 21b residue items on
`fix/ice-residues-21b` (cut off `8fb44a39`). Consumer: RePark round-21b residue closures.

- [x] I-1 F-HADOOP-VN-REPLACE-1: staged replace on a `vN` base stages `v(N+1)` via
      `with_next_version` + `write_commit_metadata` exclusive create; `with_next_version_fresh_id`
      deleted. Red→green: staged_table_version_tests + hadoop_version_commit. `f91b1287`
- [x] I-2 F-CHERRYPICK-WAP-ORDER-1: `validate_wap_publish` runs at dispatch inside `plan` for
      APPEND/replace-partitions (RP after parent check), before fast-forward — Java
      `CherryPickOperation.cherrypick` builder-time order. Red→green, 23/23. `83584125`
- [x] I-3 F-UPDATE-SCHEMA-SAME-1: structurally equal schema update emits zero updates +
      `do_commit` skips `catalog.update_table` on empty updates (Java `ops.commit` `base ==
      metadata`); fixed `is_same_schema` order-sensitive HashSet-iterator `eq` on
      identifier-field ids. Red→green, `tests/hadoop_version_commit.rs::update_schema_noop` 6 pins. `f0ea7e9b`
- [x] I-4 Q-20b-C: `rollback_to_time` walk already Java-exact (strict `<`, current ancestry);
      residual gap closed — snapshotless table now fails with Java's
      "no valid snapshot older than" (empty ancestry), not the missing-current message.
      Red→green, interop pin added. `d3979d80`
- [x] I-5 R-01: `cached_plan` — `validate`/`commit` share one `plan` keyed on base
      `Arc<TableMetadata>` identity; re-plans on any rebuilt base. 23/23 identical
      before/after. `a7849bf5`
- [x] I-6 ledger + `todo.md` entry + GAP_MATRIX R94/R98/R110/R158/R167 dated sentences
- [x] I-7 gates: `cargo test -p iceberg --lib` 3762/0 fail, the three interop tests
      + the three lane tests all green, workspace clippy `-D warnings` (both
      feature flavors) clean, `fmt --check`, taplo/machete/artifacts/anchors/
      comment-blocks/file-size all clean, `git log`/`status`/Rule-1 grep
      verified → `handback.json` written
- [x] Round 2 (mechanical rejection fix): the 6 schema no-op pins folded into
      `tests/hadoop_version_commit.rs::update_schema_noop`, the new file deleted
      (comment-ban gate), ` (#292)` stripped from every subject. `5ac429a8`
- [x] Round 3 (Grok reviews — logic NEEDS_REMEDIATION, perf PASS+2×P2):
      L-001 deterministic `is_same_schema` set pins + schema-id reuse (`e2524fb5`);
      L-002+L-004 staged replace publishes exactly `v(N+1)` via
      `apply_locally_in_place` + gzip-base pin (`e4ce33a2`); R-01 `Arc<CherryPickPlan>`
      cache + R-02 empty-apply early return + L-003 cache-consume pin (`3d143992`);
      ledger/Q2 ruled final
- [x] Round 4 (verification critic — one P2): V-001 — `apply_locally_in_place`'s
      `write_to` clobbered a live `v(N+1)` before the CAS; Java-shaped fix defers
      the Hadoop stage write to `commit` (probe for early conflict, exclusive
      create once with final bytes). Red pin `a3c06a8c`, fix `436e7bde`

## ACTIVE (2026-09-17): F-OCC-SCOPED-1 filter-scoped conflict detection and retry-on-rebase (fork half)

Ledger: [`f-occ-scoped-1-ledger.md`](f-occ-scoped-1-ledger.md). Rating V2-20a: a serializable
MERGE aborts on any concurrent append because the conflict test is metrics-only (no partition
projection), so a partition filter can never exclude a disjoint file. Fix:
`first_conflicting_file` moves to `transaction/snapshot/conflict_filter.rs` and gates each
concurrent file on its own spec partition projection before metrics. Retry-on-rebase,
Java retry defaults, and never-retry-unknown were already ported. Consumer: RePark DML-5
(run 20a, RePark half passes the MERGE/UPDATE/DELETE target filters).

- [x] C-001 commit-path map + Java rule (ledger §§1–3; no Java sources on box, rule from
      class/method names + documented contract)
- [x] C-002 red first: 16 fault-injected pins in `transaction/occ_scoped_tests.rs`
      (wired from `action.rs`: `mod.rs` sits on its 1948-line ceiling); 4 partition cases red
- [x] C-003 fix + green: 16 passed; mutation A (metrics-only) 4 red of 15; mutation B
      (no-retry) unkillable sequentially → added fail-first retry pin, B 1 red of 16
- [x] C-004 gates + commit: `iceberg --lib` 3731 passed; datafusion lib 228 passed +
      32 integration targets 264 passed; clippy clean both crates; fmt/typos/size/
      comment-blocks/artifacts/anchors green; no GAP_MATRIX flip
- [x] C-005 RePark hand-back `/tmp/oc-worker/ja-occ/handback-1.md` + `handback.json`
- [x] Round 2 (PR #291 reviews): `rewrite_not` before bind (L-001) + 8 new pins (NOT ×3,
      truncate, older-spec, promotion ×2, unknown-spec) + per-spec evaluator cache (perf P2);
      strict-swap mutation 2 red of 23; `iceberg --lib` 3749 passed; all gates green

## ACTIVE (2026-09-17): F-EVO-SCAN-1 scans and DataFusion UPDATE after ADD / RENAME COLUMN

Ledger: [`f-evo-scan-1-ledger.md`](f-evo-scan-1-ledger.md). After `ADD COLUMN` or
`RENAME COLUMN` with no write since, the unpinned scan bound current names against the
snapshot schema (loud refusal; silent wrong values on a name swap), and the DataFusion
UPDATE/DELETE execs did the same through their pinned scan. Consumer: RePark
ICE-EVO-DML-1 residual UPDATE red (run 20a).

- [x] C-001..C-004 red first: 4 pins in `scan/evo_scan_tests.rs`, 3 of 4 red on base
- [x] C-005 red first: 12 pins in `tests/evo_schema_dml.rs`, 10 of 12 red on base
- [x] Fix + green: unpinned scan binds the current schema, pinned keeps the snapshot
      schema, new `project_current_schema()` for the DML seams; 4 + 12 green
- [x] Mutation: build-bind revert reds 3, each DML seam revert reds its own 5
- [x] C-006 gates + docs commit
- [x] Round 2 (critic-289): L-001 `use_ref("main")` no-op red (3 pins) then fix;
      L-002 discriminating C-004 pins + tag hardening, `if false` mutation reds 4
- [x] Round 2 gates + docs commit

## ACTIVE (2026-09-16): F-PROMOTE-READ-1 manifest values read under the promoted type

Ledger: [`f-promote-read-1-ledger.md`](f-promote-read-1-ledger.md). After a legal type
promotion the fork compared manifest bounds and partition tuples written under the old type
against current-schema literals: range and `IN` scans silently dropped pre-promotion files,
promoted identity partition sources failed loud, cross-era equality deletes and
`ReplacePartitions` silently kept old rows. Consumer: RePark ICE-PROMOTE-READ-1 (run 19a).

- [x] C-001..C-008 red first: 10 pins in `spec/promotion_tests.rs`, 10 of 10 red on base
- [x] C-001..C-008 fix + green: `spec/promotion.rs` helpers, line-neutral seams; two existing
      pins narrowed from an `int` literal to a string literal (the legal promotion no longer refuses)
- [x] C-009 gates + commit: `iceberg --lib` 3687 passed, clippy clean, 7 of 7 seam mutations red
- [x] C-010 DataFusion UPDATE/DELETE on a single-era promoted table: 4 pins red on `7e027cca`,
      `physical_plan/promotion.rs` `widened_batch`, 4 green, revert mutation red

## ACTIVE (2026-09-14): F-GLUE-REPLACE-1 Glue staged replace publish (row R158, gap G-1)

Ledger: [`f-glue-replace-1-ledger.md`](f-glue-replace-1-ledger.md). `GlueCatalog` inherited the
`publish_replace_table` default (`FeatureUnsupported`), breaking every `CREATE OR REPLACE TABLE … AS`
on an existing Glue table. Fix: version-id CAS through the `GlueCommitTransport` `UpdateTable` seam
with staged-metadata read-validation before the send; `begin_replace` now continues the base
pointer's metadata-file version (N → N+1) when it parses.

- [x] C-001..C-005 red first: 8 pins in `replace_publish_tests.rs`, all red on `FeatureUnsupported`
- [x] C-001..C-005 fix + green: `catalog/replace_publish.rs` + trait delegate; `mod tests` extracted
      to `catalog/tests.rs` (catalog.rs ceiling 1212 → 1087)
- [x] C-006 D-3 measured and landed: N → N+1 continuation pinned (`staged_table_version_tests.rs`),
      `iceberg --lib` green; staged_table.rs stays at its 1229 ceiling
- [x] C-007 docs: GAP_MATRIX R158 + ENGINE_CONTRACT §8a + both map.md files
- [x] C-008 gates + commit
- [x] Round 2 audit P1: Hadoop-named base pointer (`vN.metadata.json`) under plain
      `with_next_version` kept `id: None` — concurrent staged replaces collided on one
      `v(N+1)` file. `MetadataLocation::with_next_version_fresh_id` (pub(crate), fresh uuid
      always) + one-line `begin_replace` call-site change; collision pin red→green;
      R158 residue (2) + map wording updated.
- [x] Round 3 critic (Grok 4.6): L-001/L-002 closed — scripted transport records the
      last `GlueUpdateTableCall` (`last_call()` → version_id + TableInput parameters);
      pins prove `version_id == Some("v0")`/`None` and
      `metadata_location`/`previous_metadata_location` wires (M1/M6 red-proven).
      Named residues for later units: (a) `i32::MAX` base version wraps to an
      unparsable name — next replace restarts at `00000-<uuid>`, no overwrite;
      (b) `publish_replace_table(table, None)` is a blind replace by trait contract
      (staged commit always passes `Some`); (c) replace/update_table rebuild the
      Glue `TableInput` and drop Glue-only parameters (Java `persistGlueTable`
      overlays onto the live map — pre-existing Glue residue).

## ACTIVE (2026-09-06): F-RDF-EVO-1 rewrite_data_files after schema evolution (row R135)

Owner defect: after `ADD COLUMN` + `ADD PARTITION FIELD` with no later write, rewrite fails with
`batch_columns: 7, expected_columns: 8` from `partition_value_calculator.rs`. Mechanism: scan tasks
plan under the snapshot-pinned old schema while the calculator/writer build on the current schema.
Fix: the compaction read path re-points each task at the current schema with the full current
projection, so the Arrow reader evolves every file's batches (NULL-fill/omit/rename/promote) before
the splitter and writer see them. No GAP_MATRIX status change; no interop runner (no flip).

- [x] C-001 red: 9 tests — 6 RED on partitioned legs (add+spec width 3v4, add-only, drop width 3v2, rename z-vs-zz, promote Int32-vs-Int64, v3-DV width 5v6); 3 unpartitioned legs green pre-fix as controls
- [x] C-002 fix: re-point compaction read tasks at the current schema in `rewrite_data_files_write.rs`
- [x] C-003 green + mutation: 9 green; M1 6/9 red, M2 6/9, M3 5/9; rename-unpartitioned pure control
- [x] C-005 commit leg (Spark-oracle-driven): promoting a partition source then rewriting fails in `construct_partition_summaries` (`value is not compatible with type`); Spark 4.1.2 succeeds 6→1 and writes LONG-typed manifests, so the fork coerces old tuples via `PrimitiveLiteral::promote_to` (int→long, float→double; `writer.rs` line-neutral at 1056/1058). Test `promote_partition_source_int_to_long_rewrites_old_files` + `promote_to` unit test. M4 1/10 red (commit revert), M5 7/10 red (read revert).
- [x] C-004 gates + map.md lockstep + commit: resume session re-ran red (7 red / 3 controls green on stashed fix) and green (10/10) itself; made the `writer.rs` leg line-neutral (promotion folds into the existing `let-else`, ceiling holds at 1058); `make check`, clippy `-D warnings`, maintenance battery 332/332, `typos` all green
- [ ] RePark lane: reproduce + Spark oracle + pins + registry + ledger (see brief step 1/3)

## ACTIVE (2026-09-04): F-26 in-tree MoR v3 DELETE/UPDATE hands known_partitions to the DV close (row R114)

Ledger: [`f26-known-partitions-in-tree-ledger.md`](f26-known-partitions-in-tree-ledger.md). Row R114.

- [x] C-001 red: counting-Storage pins on the in-tree DataFusion MoR v3 DELETE/UPDATE path (48 data manifests, one row from the oldest file, close reads `== 0`; red at 48)
- [x] C-002 fix: the delete plan scans once for batches plus the per-path `(spec_id, partition)` map and passes it as `known_partitions`; no new manifest walk; `live_data_file_partitions` untouched; outcomes identical
- [x] C-003 pins + mutation: the two new pins; partial-map control still walks (`== 48`, outcome identical); end-to-end threading pins on empty `data_sequence_numbers`; production-empty-map mutation 2 red of 5, helper-ignore mutation 4 red of 5; F-17/F-18/F-21/F-23/F-25 batteries + F-18/F-21 interop runners green
- [x] C-004 measure: sibling `measure_mor_delete_close_at_8_48_192` (close reads/opens/wall at 8/48/192 before/after, three runs, medians in the ledger; 192: 192 reads at 685 ms → 0 reads at 10 ms, opens 0)
- [x] C-005 docs: GAP_MATRIX R114 F-26 note; this entry; `map.md` lockstep; ledger
- [ ] RePark: no repin needed unless RePark's own map is partial (the in-tree map is now complete by construction; a partial RePark map still walks only the missed paths per F-23 r2)

## ACTIVE (2026-09-04): F-24 v3 parquet-to-DV arm honours min-input-files (row R136)

Ledger: [`f24-rewrite-pos-deletes-floor-ledger.md`](f24-rewrite-pos-deletes-floor-ledger.md). Row R136.

- [x] C-001 red: three below-floor cells (2, 1, partition-scoped covering 2 files) asserting four zeros with live parquet; 3 red of 3
- [x] C-002 fix: v3 arm groups admitted legacy deletes by `(spec, partition)` through shared candidate/pack/group predicates; `rewrite_all` ported (both arms); gate-declined deletes join the shadow closure; collided v3 pins repinned (`min_input_files(2)` / `rewrite_all(true)`); GEN V3 pair topped to 5 per partition; u3/M3 via `rewrite_all(true)`
- [x] C-003 pins + mutation: 5-file control converts to 5 DVs with second-run zeros; lone-file bypass; admitted-shadows-declined refusal; drop-gate 4 red of 91; drop-bypass 12 red of 91 (partition/spec pin hardened after an 11-red run); battery 91 green; `run-interop-rewrite-pos-deletes.sh` green
- [x] C-004 docs: GAP_MATRIX R136 F-24 note (V-1 retired); this entry; maintenance `map.md`; ledger
- [ ] RePark: repin closes `B-MOR-3-FLOOR-1`
## ACTIVE (2026-09-04): F-25 fresh-DV validation early exit on row-delta commit (row R114)

Ledger: [`f25-fresh-dv-early-exit-ledger.md`](f25-fresh-dv-early-exit-ledger.md). Row R114.

- [x] C-001 red: counting-Storage pins on the row-delta commit path (192 data manifests, DV for the newest file, `== 1` latent and non-latent; red at 192)
- [x] C-002 fix: `validate_fresh_dvs_only` walks newest-first, one load before buffering `DV_IO_CONCURRENCY`, stops once every `added_dvs` key is found; never-found keys keep the full walk
- [x] C-003 pins + mutation: oldest-manifest and unknown-key full-walk controls, malformed-DV pin unchanged; remove-the-stop mutation 2 red of 6; F-17/F-18/F-21/F-23 suites + F-18/F-21 interop runners green
- [x] C-004 measure: sibling `measure_commit_at_8_48_192_data_manifests` (close + commit opens and wall at 8/48/192, three runs, medians in the ledger; 192: commit 726 ms → 44 ms, opens 192 → 1)
- [x] C-005 docs: row R114, this entry, `map.md` lockstep, ledger
- [ ] RePark: RP-10 repins; registry row `PERF-DVCLOSE-STMT-1` → FIXED. Commit-door validation now costs one data-manifest GET for the usual single-DV statement.

## ACTIVE (2026-09-03): F-23 conditional data-manifest walk on DV container close (row R114)

Ledger: [`f23-conditional-data-walk-ledger.md`](f23-conditional-data-walk-ledger.md). Row R114.

- [x] C-001: skip `collect_live_data_files` when `pending_legacy` is empty and `known_partitions` covers every touched path; `data_sequence_numbers` total on the legacy arm, else only the paths the map missed (r2)
- [x] C-002: walk stops once every wanted path is found (`wanted.len()` on a buffered stream)
- [x] C-003: before/after at 8/48/192 data manifests, three runs, in the ledger
- [x] C-004: GAP_MATRIX R114, this entry, `map.md` lockstep, ledger
- [x] Round 2 (Rust perf review): first data manifest alone then a buffered tail (an ordered buffer of 8 issued 8 GETs for a one-manifest hit on a store that is not ready on the first poll); no-legacy arm wants only the paths `known_partitions` missed; exact `== 1` early-exit pin plus two latent-store pins; borrowed manifest entries
- [x] `iceberg-datafusion` MoR V3 DELETE/UPDATE: resolve partitions in the delete plan and hand them to `write_deletion_vectors` as `known_partitions`, so the skip fires in tree (F-26 [`f26-known-partitions-in-tree-ledger.md`](f26-known-partitions-in-tree-ledger.md); carried from the scan tasks, not `live_data_file_partitions`)
- [ ] RePark: keep supplying `known_partitions`; F-26: the in-tree MoR DELETE/UPDATE plans now supply it too from their scan tasks, so the skip fires in tree as well as via RePark. `data_sequence_numbers` is empty on the pure-DV complete-map path, and on the no-legacy arm it carries only the paths the map missed.

## ACTIVE (2026-09-03): F-22 one-pass legacy scan on DV container close (row R114)

Ledger: [`f22-legacy-scan-one-pass-ledger.md`](f22-legacy-scan-one-pass-ledger.md). Row R114.

- [x] C-001: `collect_delete_index` on the same delete-manifest pass returns live non-Puffin position deletes; `DvContainerClose::legacy_deletes` + `data_sequence_numbers`; optional pre-loaded `ManifestList`
- [x] C-002: `load_legacy_positions` projects `pos` (plus `file_path` when not file-scoped)
- [x] C-003: DataFusion `write_deletion_vectors` uses close (no second walk)
- [x] C-004: manifest-read pin (once with and without legacy); projected-read pin (bytes < file size); wall at 8/192 recorded in the ledger
- [x] C-005: GAP_MATRIX R114, this entry, `map.md` lockstep, ledger
- [x] Round 2: load-once `load_legacy_positions_by_path`; one data-manifest walk; sequences with a supplied partition map; list-read pin; partition/bounds pins; overlay; Arc merge; sort after extend; Option seq
- [x] Round 3: `load_legacy_positions` is a lookup; one-read pin; F-18 ZERO clause corrected; F-21 `load_position_deletes_by_path` removed; sort `legacy_deletes`/`touched`; `partition_matches` in `finalize_legacy`; pos-only name-fallback pin
- [x] Round 4: pos-only mask leaf identity; hashed `by_partition.get`; one load-bearing sort in `finalize_legacy`; reverse-alpha grouping so the order pin is red every run
- [ ] RePark: delete `legacy_deletes.rs` own walk; consume `DvContainerClose::legacy_deletes` + `load_legacy_positions_by_path` once per delete file, then `load_legacy_positions` for a path lookup. F-23: `data_sequence_numbers` is empty when `pending_legacy` is empty and `known_partitions` covers every touched path — keep supplying that map (the skip sink). `Option<&ManifestList>` is for RePark.

## ACTIVE (2026-09-02): F-21 legacy parquet position-delete merge into DV (row R114) — DataFusion V3 DV now merges file-scoped parquet deletes (Java BaseDVFileWriter.loadPreviousDeletes) and keeps partition-scoped live (Spark-equal)

Ledger: [`f21-legacy-delete-merge-ledger.md`](f21-legacy-delete-merge-ledger.md). Row R114.

- [x] C-001 red: V2 MoR + file-scoped parquet delete (id 2) upgraded to V3, DELETE id 3 refused before IO, green after (DV rc 2, parquet 0)
- [x] C-002 merge: file-scoped via `referenced_data_file_location` (field or equal file_path bounds) loaded by reserved ids filtered to the data file, only `delete_seq >= data_seq`, union once via `DVFileWriter::with_previous_deletes`, removed in same RowDelta; partition-scoped merged per-file but kept live
- [x] C-003 pins: base cell, two file-scoped parquet on one data file (DV rc 3), UPDATE, untouched-file control, partition-scoped merge-and-keep (DV rc 2 + parquet 1), sequence-number not-apply (warehouse parquet); 6 tests; Java interop `run-interop-f21-legacy-delete-merge.sh` (2 fixtures, 3 sabotages red). Mutations recorded in the ledger as N red of 6.
- [x] C-004 docs: row R114, `task/todo.md`, `map.md` lockstep, ledger, `SUITE_FLOOR_DEFAULT` 64 -> 65
- [x] Round 3: load-once merge, door pins, C2/C3 re-measured, R114 rewrite, ceiling `row_delta.rs` 6385→6366
- [x] Round 4: two-file-scoped cache pin (M6 1 red of 6), own §4b timings, banned docs, rename, warehouse sequence parquet, door seq pin, partition Java fixture (FIXTURE_COUNT=2), assert messages, ceiling `integration_datafusion_test.rs` 6877→6874
- [x] Round 5: re-measure mutations of 6; regenerate Files changed from `2e9b5b591..HEAD`; C-003 6 tests / 2 fixtures / 3 sabotages; `verifyPartition` format-version 3 guard; drop measure-test elapsed asserts
- [ ] RePark: close `V3-UPGRADE-DV-PLAIN-1`, keep `V3-UPGRADE-DV-PART-1`

## ACTIVE (2026-09-02): F-19 + F-20 — retire DELETE-side files-exist broadening, drop sibling rewrite, drain FanoutWriter in partition order

Ledger: [`f19-f20-fanout-order-ledger.md`](f19-f20-fanout-order-ledger.md). Rows R114, R115, R135.

- [x] C-001 red: F-19a `delete_allows_concurrent_replace_of_untouched_sibling` failed with `missing data files` on sibling B; F-20 unit `[1,3,0,2,4]` vs `[0,1,2,3,4]` and DataFusion run 0 `[4,0,3,1,2]`.
- [x] C-002: `retained_references` deleted; files-exist is replacement blobs only; `rewrite_siblings_for_dropped_references` deleted; `FanoutWriter::close` sorts by ascending partition value.
- [x] C-003: `shared_puffin_dv` 20 passed / 3 ignored; sibling-in-same-puffin pin green; mutations recorded in the ledger; F-18 Java interop re-run.
- [x] C-004: rows R114 / R115 / R135 / R136, this entry, `map.md` lockstep, ledger.
- [ ] RePark: repin unit RP-8 `F-v3-10-partition-file-order` closes; registry `V3-FILEORDER-1` gains "fork INSERT path now ascending too".

## ACTIVE (2026-09-02): F-18 deletion-vector container close — Spark-equal layout, lazy walk (row R114)

Ledger: [`f18-dv-container-close-ledger.md`](f18-dv-container-close-ledger.md). Row R114.

- [x] C-001 red: `shared_puffin_dv/container.rs::touched_blob_moves_and_the_sibling_entry_stays_put` failed on base d4ef080ac (sibling entry moved container), green after.
- [x] C-002 Spark-equal close: DELETE-file removal keyed by the Java `DeleteFileSet` triple; only the touched blob is rewritten; the sibling entry is untouched. T5 re-aimed — one statement writes ONE Puffin.
- [x] C-003 lazy walk, PINNED by a counting `Storage`: without a partition map each data manifest is read exactly once. F-22 reversed the supplied-map ZERO-read so sequence numbers always fill; F-23 restored the skip when `pending_legacy` is empty and `known_partitions` covers every touched path. Round 2 added `with_previous_deletes` for the touched blob, the untargeted-manifest early-out, the caller-supplied partition map, and the borrowed streaming manifest reads.
- [x] C-004 measured: 64-blob later DELETE rewrote 19,830 B before, 388 B after (16 blobs 5,006 -> 388); six single-row `DELETE` statements at 8/64/192 live data files 850/922/1152 ms before, 731/841/1138 ms after (debug, same clone).
- [x] C-005 interop: `dev/java-interop/run-interop-f18-dv-sibling-close.sh` PASSED with its sabotage leg red; `SUITE_FLOOR_DEFAULT` 63 -> 64.
- [x] C-006 docs: row R114, this entry, `map.md` lockstep, ledger.
- [x] RULED: the F-17 `DELETE`-side skip-delete divergence and `rewrite_siblings_for_dropped_references` both retire in unit F-19, not here.
- [ ] RePark: re-aim the shared-Puffin cell in `crates/repark-spark/src/tests/v3e4.rs`, registry row `V3-DV-1`, repin unit RP-7.

## ACTIVE (2026-09-02): F-16 residue 2 — partition-scoped delete ratio (RePark RDF-1); HALT, premise refuted

Ledger: [`f16-residue-2-partition-scoped-ratio-ledger.md`](f16-residue-2-partition-scoped-ratio-ledger.md). Row R135. Evidence and pins only; no product code changed.

- [x] C-001 decode: `tooHighDeleteRatio` filters `ContentFileUtil.isFileScoped`, maps `ContentFile.recordCount`, threshold 0.3, delete-file threshold `Integer.MAX_VALUE` — IDENTICAL in iceberg-core 1.10.0 and the Spark 4.1 runtime 1.11.0, and the fork matches.
- [x] C-001 route: Spark reclaims MW-7 through the BOUNDS leg of `ContentFileUtil.referencedDataFile`, because `MetricsConfig.forPositionDelete` forces `file_path` to `Full` and `SparkFileWriterFactory` applies it. Not the v3 DV path, not `tooManyDeletes`, not `remove-dangling-deletes`.
- [x] C-002 REFUTED: the MW-7 red could not be reproduced. The fork already rewrites the file and drops the delete (rewritten=1, removed_delete_files_count=1, zero live deletes).
- [x] C-003 REFUTED: no behavior change is correct here. Reading a partition-scoped delete's contents to attribute rows would rewrite files Java leaves alone.
- [x] C-004 pins: two MW-7 pins, five mutations (4-red-of-5 and 1-red-of-5); F-16r's no-resurrection pin re-run green.
- [x] C-005 docs: row R135, this ledger, `map.md` lockstep.
- [ ] RULING: whether to land the Java interop runner and raise `SUITE_FLOOR_DEFAULT` 63 -> 64 for a unit with no fix.
- [ ] RePark: check whether the MW-7 delete file it wrote carries EQUAL exact `file_path` bounds before retiring RDF-1.

Outcome: HALT. The registry premise is refuted with measurements on both engines; the proven behavior is pinned.

## ACTIVE (2026-09-02): PR-7 production evidence closeout (C-007; verifies C-001 through C-006)

Ledger: [`pr7-production-evidence-closeout-ledger.md`](pr7-production-evidence-closeout-ledger.md). Plan: `task/iceberg-v3-production-work-plan-2026-09-01.md` section 4 PR-7 and section 10. Evidence and documents only; no product code changed.

- [x] Re-run gates 1 to 5 alone on the merged tree: `typos .` 0, `make check` 0, `make check-msrv` 0, `cargo build -p iceberg --no-default-features` 0, `cargo deny check advisories` 0.
- [x] Gate 6 recorded RED at exit 100 with the 26 Docker-backed failures named; the non-Docker leg is 4606 passed, 3 skipped, exit 0.
- [x] Gate 7: the seven targeted interop suites plus `run-interop-pr5a-catalog-commit-decode.sh`, every fixture count read from the runner's own output (3, 5, 2, 9, 9, 4+6, 1+7, 12 needles).
- [x] Gate 8 recorded as the owner-run prerequisite with its exact command; gate 9 named as RePark's.
- [x] Clause table C-001 to C-007 with PR, matrix row, population, mutation counts and interop fixture count; CI-only exceptions enumerated; open findings rolled up (three open, all S3).
- [x] Re-audited rows R107, R109, R110, R114, R135, R136, R157, R166 and R168 against `fb0cacfa8`. No status changed; every cell carries a dated re-audit stamp naming its residue.
- [x] Plan section 10 marked per statement with evidence, plus a dated Fork closeout paragraph.

Outcome: the seven mandatory units are merged and their evidence is re-run and recorded. The production claim is NOT made: it waits on the owner running gate 8 and on RePark completing gate 9, and the bundle-scope Critic follows this PR. Docker `make test` legs excused.

## ACTIVE (2026-09-01): PR-3 V3 row-DML lineage (rows R114, R166)

Ledger: [`pr3-row-dml-lineage-ledger.md`](pr3-row-dml-lineage-ledger.md). Plan `task/iceberg-v3-production-work-plan-2026-09-01.md` section 4 / 11.2, clause C-003 and F-rp3-c7.

- [x] Decode Java 1.10.0 `ManifestListWriter$V3Writer.prepare`, `ManifestWriter`, `SnapshotProducer.apply`, `Delegates.suppressFirstRowId`. Diagnosis confirmed: unassigned V3 data manifests advance by added+existing.
- [x] MoR UPDATE projects `_row_id` / `_last_updated_sequence_number`, attaches original row id, writes null last-updated.
- [x] `next-row-id` is Java `+= existing+added` on unassigned DATA (layout-dependent). F-rp3-c7 sequential-COW mismatch was a two-file Spark-seed artefact.
- [x] Required tests (one MoR UPDATE, sequential, partitioned, shared Puffin, conflict, sequential COW DELETE/UPDATE, V2 control) plus mutations 3/5, 3/5, 3/5, 2/2.
- [x] Interop `run-interop-mor-update-lineage.sh`, 2 fixtures. Reverse Java MoR UPDATE not in iceberg-core 1.10.0.
- [x] `make check` + `cargo test -p iceberg --locked` + `cargo test -p iceberg-datafusion --locked`. Docker `make test` legs excused.
- [x] Critic S1–S3: per-file mixed-manifest recovery; RePark recipe absolute `{0,2}` / `next-row-id` 5; Java COW oracle absolute; runner narrative moved to `dev/java-interop/map.md`.
- [x] Delta critic: Spark 1.11 seven-sequence table; mixed probe; `unassigned_row_count` on `ManifestFile`; C-007 restated as Spark fidelity.
- [x] Followup-3: revert allocation override; pin single-file Spark sequences; C-007 is the Java algorithm.

Outcome: MoR UPDATE keeps `_row_id`. COW `next-row-id` is Java `+= existing+added` at matched layout. Interop 2 fixtures (Java reads fork `next_row_id`). Docker `make test` legs excused.
## ACTIVE (2026-09-01): PR-5A catalog commit-outcome conformance (rows R110, R157)

Ledger: [`pr5a-catalog-commit-outcomes-ledger.md`](pr5a-catalog-commit-outcomes-ledger.md). Plan clause C-005 / section 11.1. Cite plan as `task/iceberg-v3-production-work-plan-2026-09-01.md`.

- [x] Narrow Glue and S3 Tables commit-transport seams with test constructors (stop-before-send, discard-success, modeled service).
- [x] Offline proofs per shared `update_table` path for the seven commit classes: never-sent, maybe-sent, accepted-then-lost, reconcile success, reconcile exhaustion, metadata-only unknown, no blind retry.
- [x] One CAS/conflict rebase test per catalog; one terminal authorization test per catalog.
- [x] Phase A Java decode (`GlueTableOperations.doCommit` / REST commit handlers). No `S3TablesTableOperations` in iceberg-aws 1.10.0.
- [x] Credentialed runner under `dev/` (not executed here). GAP_MATRIX rows record offline evidence; credentialed cells pending.
- [x] Mutations, javap decode (12 needles), maps, ledger, `make check` + crate tests.

Outcome: seams and offline proofs land. Credentialed execution is the orchestrator's next step. Docker `make test` legs excused.
## ACTIVE (2026-09-01): PR-2 partition-safe RewriteDataFiles (row R135, C-001)

Ledger: [`pr2-partition-safe-rewrite-ledger.md`](pr2-partition-safe-rewrite-ledger.md). Plan: `task/iceberg-v3-production-work-plan-2026-09-01.md`.

- [x] Keep planner grouping; route rewrite output through `RecordBatchPartitionSplitter` + bounded LRU router.
- [x] `max_open_partition_writers` default 64, reject zero before write.
- [x] Remove `group_partition_tuple` as an output source.
- [x] Evolution-class tests, bound/eviction tests, V3 lineage, delete-class tests.
- [x] Interop `run-interop-evolved-spec-rewrite.sh` (D1 / D2 / V3).
- [x] GAP_MATRIX row R135, maps, mutations, `make check` + `cargo test -p iceberg --locked`. Docker legs excused.
## ACTIVE (2026-09-01): PR-1 REPLACE record-count invariant (row R107 / C-002)

Ledger: [`pr1-replace-invariant-ledger.md`](pr1-replace-invariant-ledger.md). Plan: `task/iceberg-v3-production-work-plan-2026-09-01.md` PR-1.

- [x] Decode Java `SnapshotProducer.apply` 1.10.0 offsets 311-364 (`added-records` / `deleted-records`, `propertyAsLong` absent=0).
- [x] Shared-layer guard after summary, before manifest IO; `DataInvalid` when added > deleted.
- [x] Pins: invalid 3→5 (no new avro, pointer unchanged); equal 3→3; shrink 5→3; RewriteManifests missing keys; conflict-then-retry (retried attempt refuses).
- [x] Mutations 1/1/1/1 red out of 1; restore + green re-run. Critic S2 retry pin rewritten.
- [x] Interop `run-interop-replace-invariant.sh` (3 fixtures); GAP_MATRIX row R107; maps; suite floor 56.

Outcome: Shared producer refuses added-records > deleted-records before manifest IO. Five unit pins green. Mutations 1/1/1/1 red out of 1. Interop 3/3 fixtures. Docker `make test` legs excused.
## ACTIVE (2026-09-01): PR-6A branch read/commit interop (row R168, C-006)

Ledger: [`pr6a-branch-interop-ledger.md`](pr6a-branch-interop-ledger.md). Plan: `task/iceberg-v3-production-work-plan-2026-09-01.md` PR-6A.

- [x] Decode Java 1.10.0 `SnapshotProducer.targetBranch` / `SnapshotUtil.latestSnapshot` / `SnapshotScan.useRef` / tag refusal.
- [x] Java oracle `generate-interop-branch-dml` + `emit-branch-meta` + `verify-interop-branch-dml` (4 fixtures).
- [x] Runner `run-interop-branch-dml.sh` (six-step + sabotage). `SUITE_FLOOR_DEFAULT` 55→56.
- [x] Rust `interop_branch_dml.rs`: offline Direction-1 + env GEN/D1. V3 MoR DV close at scanned snapshot.
- [x] Nine required cases both directions including main vs branch file sets on every row-asserting verify. Mutations 3 red out of 3 plus file-set sabotage B. Row R168 ✅.
- [x] `make check` 0; `cargo test -p iceberg --locked` 0; `cargo test -p iceberg-datafusion --locked` 0. Docker `make test` legs excused.

Outcome: PR-6A landed. Java/Rust branch DML interop both directions. Every row-asserting verify pins main vs branch data-file sets. V3 MoR on a named branch closes DVs at the scanned snapshot. Row R168 ✅.
## ACTIVE (2026-09-01): PR-6B V3 MoR UPDATE lineage on a branch — Java interop cell (row R168)

Ledger: [`pr6b-mor-branch-lineage-ledger.md`](pr6b-mor-branch-lineage-ledger.md). Closes the cell PR-6A named as residue: merge-on-read UPDATE **lineage columns** on a diverged branch, both directions.

- [x] Decode iceberg-data 1.10.0 `IcebergGenerics$ScanBuilder`: no `useRef`; `project(Schema)` and `useSnapshot(long)` both fold into the same `TableScan`, so the lineage projection survives the branch-head pin.
- [x] Java fixture: one V3 merge-on-read table, `main` rows 1/2/3, `createBranch("b")`, `newAppend().toBranch("b")` rows 10/11. Java records its own seed lineage `1=0=1 2=1=1 3=2=1 10=3=2 11=4=2`, main file set, main snapshot id and `next-row-id` 5.
- [x] Rust GEN: two MoR UPDATE statements of id 10 through `IcebergTableProvider::with_commit_branch("b")`.
- [x] Java verify: branch head keeps `_row_id` 3, sequence 2 → 3 → 4, unmatched rows unchanged, `main` rows / ref / current snapshot / file set untouched, `next-row-id` 5 → 6 → 7 (a table counter: one added row per UPDATE), cross-checked against live Spark 4.1.2 + Iceberg 1.11.0 at the same layout.
- [x] Runner `dev/java-interop/run-interop-mor-branch-lineage.sh` (six steps, prerequisites hard-fail, 1 fixture asserted, 5 GEN artifacts asserted, sabotage fail-closed). `SUITE_FLOOR_DEFAULT` 56 → 58.
- [x] Mutations 12 red out of 12 (4 Rust, 8 Java-verify one-knob bends).
- [x] GAP_MATRIX row R168, maps, ledger.
- [x] Rebased onto fork `main` (PR-6A's `close_touched_dv_containers_at` is now in, so the branch UPDATE commits).
- [x] Re-pinned `next-row-id` after PR-3's final form dropped the rewrite-aware allocation: it is a table counter and advances by each UPDATE's one added row (5 → 6 → 7), so the `main` invariants are its snapshot, ref, file set and lineage — not its counter. Java re-derives the arithmetic from its own seed instead of trusting the Rust pin.
- [x] Cross-checked one full sequence against live Spark 4.1.2 + Iceberg 1.11.0 at the same layout: seed branch `(1,0,1) (2,1,1) (3,2,1) (10,3,2) (11,4,2)`, UPDATE 1 → id 10 seq 3, UPDATE 2 → id 10 seq 4, `next-row-id` 3 → 5 → 6 → 7, `main` unchanged. Every number matches the fork.

Outcome: `bash dev/java-interop/run-interop-mor-branch-lineage.sh` passes both directions with the sabotage RED, `cargo test -p iceberg-datafusion --locked --test interop_mor_branch_lineage` is green, and `make check` is exit 0. Mutations 14 red out of 14. Docker `make test` legs excused.
## ACTIVE (2026-09-01): PR-4 V3 upgrade and maintenance interop (rows R109, R114, R135, R136, R166)

Ledger: [`pr4-v3-upgrade-maintenance-interop-ledger.md`](pr4-v3-upgrade-maintenance-interop-ledger.md). Plan: `task/iceberg-v3-production-work-plan-2026-09-01.md` section 4 PR-4, clause C-004 and the PR-4 part of C-007.

- [x] Decode Java 1.10.0 `TableMetadata.upgradeToFormatVersion` / `TableMetadata$Builder.upgradeFormatVersion` (never touches `nextRowId`), `deletes.BaseDVFileWriter`, `data.BaseDeleteLoader.loadPositionDeletes`, `PositionDeleteIndex.forEach`, the 4-argument `RewriteFiles.rewriteFiles`.
- [x] Upgrade matrix, four cells: Java V2 upgraded by Rust; Rust V2 upgraded by Java; Java V2 with a parquet position delete converted by Rust then merge-on-read UPDATE; Rust V2 with a parquet position delete converted by Java. All four PASS both directions.
- [x] Maintenance matrix, five actions over a Java V2 seed upgraded to V3: `RewriteDataFiles` current spec, `RewriteDataFiles` after spec evolution, `RewritePositionDeleteFiles` converting legacy parquet deletes to DVs, `RewriteManifests` with data and delete manifests, `ExpireSnapshots`. All five PASS; Java re-reads every stage.
- [x] `RewriteManifests` row-id conservation: the per-file range map and `next_row_id` are unchanged and Java confirms every live range ends at or below `next_row_id`.
- [x] Runners `run-interop-v3-upgrade.sh` and `run-interop-v3-maintenance.sh`, 9 fixtures each, six sabotages total. `SUITE_FLOOR_DEFAULT` 56 to 60.
- [x] Mutations one knob at a time on the delete-conversion arm, manifest row-id inheritance, the computed row-id base, the stored row-id preference and the rewrite lineage carry.
- [x] GAP_MATRIX rows R109, R114, R135, R136, R166 record only what this unit proves. R109 keeps ✅ and loses its named strict-bar gap; R114 and R135 stay 🟡 on their existing residues; R136 and R166 keep ✅.
- [x] `make check`, `cargo test -p iceberg -p iceberg-datafusion --locked`, both interop runners. Docker legs of `make test` excused (no Docker in this environment).
- [x] Re-pin after the PR-3 final rebase (2026-09-01): PR-3's reverted rewrite-aware allocation restores the plain-Iceberg rule, so every stage now pins `next_row_id` absolutely (12, 30, 42 and 12, 12, 24, 24) plus the rule as an identity. The seed partitions were made symmetric at six rows each so the `RewriteDataFiles` bin order cannot move the pins. New `confirm-interop-v3-maintenance` step: Java runs `clusterBy` and the per-partition `rewriteFiles` itself and agrees with Rust at 24 and 30, so ordinary clustering advancing the counter is not a fork divergence.
- [x] Independent Critic pass: PASS with three S3 pin-adequacy findings, all landed. Java now compares the `m0` and `m1` live data-file path sets with a fifth `no-op-rewrite` sabotage; every action stage asserts the committing snapshot's operation; the `m4` range check asserts a six-entry map first.

Outcome: composed V3 upgrade and maintenance interop is proven against Java 1.10.0 in both directions. No product code changed.

## ACTIVE (2026-09-01): PR-3 V3 row-DML lineage (rows R114, R166)

Ledger: [`pr3-row-dml-lineage-ledger.md`](pr3-row-dml-lineage-ledger.md). Plan `task/iceberg-v3-production-work-plan-2026-09-01.md` section 4 / 11.2, clause C-003 and F-rp3-c7.

- [x] Decode Java 1.10.0 `ManifestListWriter$V3Writer.prepare`, `ManifestWriter`, `SnapshotProducer.apply`, `Delegates.suppressFirstRowId`. Diagnosis confirmed: unassigned V3 data manifests advance by added+existing.
- [x] MoR UPDATE projects `_row_id` / `_last_updated_sequence_number`, attaches original row id, writes null last-updated.
- [x] Rewrite-aware allocation: stored `_row_id` files do not move `next-row-id`.
- [x] Required tests (one MoR UPDATE, sequential, partitioned, shared Puffin, conflict, sequential COW DELETE/UPDATE, V2 control) plus mutations 3/5, 3/5, 3/5, 2/2.
- [x] Interop `run-interop-mor-update-lineage.sh`, 2 fixtures. Reverse Java MoR UPDATE not in iceberg-core 1.10.0.
- [x] `make check` + `cargo test -p iceberg --locked` + `cargo test -p iceberg-datafusion --locked`. Docker `make test` legs excused.
- [x] Critic S1–S3: per-file mixed-manifest recovery; RePark recipe absolute `{0,2}` / `next-row-id` 5; Java COW oracle absolute; runner narrative moved to `dev/java-interop/map.md`.

Outcome: MoR UPDATE keeps `_row_id` and advances last-updated. RePark sequential COW DELETE ends at `_row_id` {0,2} and `next-row-id` 5. Interop 2 fixtures. Docker `make test` legs excused.

## ACTIVE (2026-09-01): F-6c branch-following reads (row R168)

Ledger: [`f6c-branch-following-reads-ledger.md`](f6c-branch-following-reads-ledger.md). Completes F-6b: `with_commit_branch` now scopes scans as well as commits.

- [x] Resolve the named-ref snapshot at every DataFusion scan (provider `scan`, CoW/MoR DELETE/UPDATE). Missing ref errors (Java `useRef`); INSERT without a target scan still creates the branch (F-6b).
- [x] Arm `validate_from_snapshot` with the same scan snapshot id (drop the F-6b skip-when-branch-set). Re-pin diverged serializable INSERT OVERWRITE.
- [x] CoW/MoR live-file walks follow the scanned snapshot, not `current_snapshot()` (main).
- [x] Pins: diverged SELECT/DELETE/INSERT-SELECT; default path; missing-ref scan vs DML vs INSERT; schema field-id bind; OCC scan==validate-from.
- [x] GAP_MATRIX row R168, ledger, map.md, `make check` + `cargo test -p iceberg -p iceberg-datafusion --locked`.

Outcome: `with_commit_branch` scans the named-ref head as well as committing onto it. Missing-ref SELECT/DELETE error; INSERT VALUES still creates. Schema follows IcebergTableScan field-id bind. `make check` and `cargo test -p iceberg -p iceberg-datafusion --locked` green. Docker `make test` legs excused.

## ACTIVE (2026-09-01): F-16r delete-ratio residue (row R135)

Ledger: [`f16r-delete-ratio-residue-ledger.md`](f16r-delete-ratio-residue-ledger.md).

- [x] Reproduce: v2 MOR, one in-band data file, 100% parquet position deletes, `RewriteDataFiles` defaults.
- [x] Name the mechanism: scan-task `isFileScoped` dropped equal `file_path` bounds.
- [x] Count bounds-derived file-scoped deletes in `tooHighDeleteRatio`; drop those parquet deletes on rewrite.
- [x] Pins: 100% dead → zero delete files; 20% parquet is a no-op; 2500-row in-band shape.
- [x] GAP_MATRIX row R135, maintenance/scan map.md, ledger note for the engine pin.

Outcome: Bounds-only file-scoped parquet position deletes fire
`tooHighDeleteRatio` and leave with the rewritten data file. 100%-dead
in-band pin ends at zero delete files. 20% parquet is a no-op. Row R135
updated. `make check` and `cargo test -p iceberg --locked` green. Docker
`make test` legs excused.

## ACTIVE (2026-09-01): F-8 metadata-table projection + table_names synthesis

Ledger: [`f8-metadata-table-projection-ledger.md`](f8-metadata-table-projection-ledger.md). GAP_MATRIX rows R169, R170.

- [x] Honor `projection` in `IcebergMetadataTableProvider::scan` / `IcebergMetadataScan` (subset, reorder, empty).
- [x] Stop synthesizing `$` names in `table_names`; keep `table` / `table_exist` resolution.
- [x] Pins beside the providers; update listing snapshots / `show_tables.slt`.
- [x] File and close GAP_MATRIX rows R169 and R170. Maps + ledger.
- [x] `make check` + `cargo test -p iceberg-datafusion --locked`. Docker legs excused.

Outcome: metadata-table `scan` honors projection (subset, reorder, empty). `table_names` lists catalog entries only; `$`-name resolution is unchanged. Rows R169 and R170 ✅.

## ACTIVE (2026-09-01): R91 parquet write refuses `unknown` loud

Ledger: [`r91-unknown-parquet-loud-ledger.md`](r91-unknown-parquet-loud-ledger.md). GAP_MATRIX row R91.

- [x] Reproduce silent `DataFileWriter::write` of a Null/`unknown` column (red leg).
- [x] Refuse at `ParquetWriterBuilder::build` with `FeatureUnsupported` naming the type and column.
- [x] Pin refusal + a neighbouring write/read of a legitimate batch in the same test module.
- [x] Enumerate parquet write doors (data / eq-delete / pos-delete / rolling) in the ledger.
- [x] Restate GAP_MATRIX row R91. Run `make check` and `cargo test -p iceberg --locked`.

Outcome: Parquet write of Iceberg `unknown` is `FeatureUnsupported` at
`ParquetWriterBuilder::build`. Red-leg at `33be9a0f4` was silent commit of an
unreadable Null column. Pins in `data_file_writer.rs` and
`parquet_writer_unsupported_tests.rs`. Row R91 is 🟡. `make check` and
`cargo test -p iceberg --locked` green. Docker `make test` legs excused.

## ACTIVE (2026-09-01): F-6b DataFusion commit target (row R168)

- [x] Enumerate every snapshot-producing DataFusion commit site; store a provider-level branch.
- [x] Wire `to_branch` at INSERT INTO, INSERT OVERWRITE, CoW/MoR DELETE, CoW/MoR UPDATE.
- [x] Pins: default=`main`, named branch, missing ref, tag, each DML site.
- [x] Extend GAP_MATRIX row R168; unit gate + commit.

Outcome: `IcebergTableProvider::with_commit_branch` reaches all six DataFusion snapshot-producing DML sites. Default remains `main`. Pins in `tests/commit_branch.rs`.

## F-REWRITE-SIZE-1 remediation — fuse decision-pass footers into the rewrite scan (2026-09-13)

Branch `fix/f-rewrite-size-1`, base `224b4a4e3`. Review `/tmp/oc-worker/grok-rev-frs2/report.md`:
decision pass reads each input's footer (512 KiB prefetch = whole small file) and the scan reads it
again; `try_collect` retains all N metas WITH column/offset indexes; wide-file decision fetch is
524 288 B for a KiB-scale footer.

- [x] Red-first pins: counting `Storage`/`FileRead` harness; `rewrite_fetches_each_input_footer_once`
      (end==size reads per file == 1, no overlapping ranges); unit pins — decision footers carry no
      indexes and stay bounded to the group (200 files), wide-file decision fetch == footer_len + 8.
      RED on base: 0..18267 fetched twice; column index retained; fetched=524 288 for a 37 654 B footer.
- [x] Fuse: `input_parquet_metadata` returns (path, footer) with hint = FOOTER_SIZE and Skip index
      policies; `dictionary_fallback_columns` folds per-meta into the column-decision map and retains
      `HashMap<Arc<str>, Arc<ParquetMetaData>>` keyed by path; `ArrowReaderBuilder` carries
      `prefetched_parquet_metadata` → `open_parquet_file` builds `ArrowReaderMetadata` from the
      retained footer (`ParquetMetaDataReader::new_with_metadata` + `load_page_index` under the same
      index policies `get_metadata` used) — no second footer fetch.
- [x] Re-measure: 206-file rewrite wall 22.97 s (base 22.81 s same machine — localfs wall-neutral),
      tail fetches 2 → 1 per file, fetched ~17 011 B/file vs 2 × file_size, wide-file decision bytes
      524 288 → 37 662; ~25× less metadata I/O at the 2 000-file extrapolation.
- [x] Ledger C-009/C-010/C-011 + gates; commit with TRO-Wolf identity + trailer; handback.json.

## F-S3ROOT-1 step 1 — a bare-bucket S3 location is the bucket root (2026-09-12)

Branch `fix/f-s3root-1`, base `9e3522e31`. Ledger `task/f-s3root-1-ledger.md`.
An S3 Tables table whose `location` is the bare table bucket (`s3://<id>--table-s3`,
no slash) fails before listing: `s3_relative_path` strips only `scheme://bucket/`,
so `create_operator` refuses. Java's `S3URI` treats `s3://bucket` as the bucket
root (empty key).

- [x] C-001 parser pins, red first: every alias, `s3://b` and `s3://b/` -> `Some("")`;
      `s3://bx` and `s3://b-other/...` -> `None`; keys still strip byte-exactly.
      `create_operator` pins the same at the storage seam.
- [x] Fix: shared whole-host resolver `scheme_relative_path` in `utils.rs`;
      `s3_relative_path` delegates. Identical bare-bucket defect fixed in the GCS
      (`gs://b`) and OSS (`oss://b`) arms, each with its own pin; azdls already
      resolves its filesystem root (pin proves it). `list` gains the missing `/`
      when neither base nor entry carries one.
- [x] C-002 MinIO pin: `list("s3://bucket1")` == `list("s3://bucket1/")`.
- [x] C-003 MinIO pin: `DeleteOrphanFiles` over a bucket-root table finds the
      planted orphan, spares reachable files; nested control table exact set.
- [x] Gates (units + compile of the MinIO suite; Docker excused), ledger, commit
      with TRO-Wolf identity + trailer, `handback.json`.

## F-TRANSFORM-ARROW-TYPES-1 — every transform over every Arrow string/binary layout (2026-10-XX)

Branch `fix/f-transform-arrow-types-1`, ledger `task/f-transform-arrow-types-1-ledger.md`.
RePark `truncate(1, b)` INSERT fails: `FeatureUnsupported => Unsupported data type for truncate
transform: LargeBinary`. RePark/DataFusion hand LargeBinary/LargeUtf8 and may hand
BinaryView/Utf8View; transform code handles only Binary/Utf8 in places.

- [ ] Step 1 ledger: per-transform x per-layout acceptance matrix (array path, literal path,
      partition-value/writer path, projection/pruning path) + run-24d binary-transform oracle
      cells + per-row Java murmur3 buckets. Commit.
- [ ] Step 2 red-first pins: `transform/f_transform_arrow_types_1_tests.rs` (oracle cells for
      Binary/LargeBinary/BinaryView + Utf8/LargeUtf8/Utf8View, literal + projection pins,
      FixedSizeBinary-truncate rejection) and `arrow/f_transform_arrow_types_1_tests.rs`
      (calculator canonicalization, splitter partitions, memory-catalog partitioned fast-append
      write -> scan `b = X'0102'` -> id 3, v2+v3). Record RED. Commit.
- [ ] Step 3 fix: truncate arms LargeBinary/BinaryView/Utf8View + literal Binary arm; bucket arms
      BinaryView/Utf8View; calculator canonicalizes transform output to partition arrow type
      (cast only on mismatch); value.rs accessor view arms; extract bucket/truncate test mods
      to `*_tests.rs` (file-size ceilings, comments deleted in the move); widen DF
      `data_type_is_write_compatible` for same-family string/binary layouts. Commit.
- [ ] Step 4 mutation (one knob at a time, arithmetic recorded) + gates (comment-ban, fmt,
      clippy -p iceberg and -p iceberg-datafusion, size checker, typos, filtered tests only);
      ledger PROVEN/OPEN; handback.json; echo.

## F-BRANCH-SCHEMA-1 — a branch read projects the table's current schema (2026-10-XX)

Branch `fix/f-branch-schema-1`, ledger `task/f-branch-schema-1-ledger.md`.
RePark IPI-07: Spark reads a branch with the table's current schema; a tag or snapshot id keeps
the snapshot's. The static provider had no ref constructor and bound everything to the snapshot
schema.

- [x] Step 1 ledger + RED: `table/branch_schema_tests.rs` against the snapshot-schema path
      (16 red showing wrong columns, 11 control pins green). Commit.
- [x] Step 2 fix: `Table::snapshot_ref`, `try_new_from_table_ref`, `project_current_schema`
      threaded through plan/bindings/predicates/build_table_scan; writable provider's
      `with_commit_branch` read follows the same rule. Commit 970cff9f.
- [x] Step 3 pins: unknown ref, position-delete branch, partitioned table, writable-provider
      branch read (commit 52355f49); mutation legs (branch→snapshot schema, tag→current
      schema, drop predicate binding) all reddened the right pins and reverted green.
- [x] Step 4 gates green (fmt, clippy, filtered tests, size checker, typos, comment-ban);
      ledger complete + final commit; handback.json; echo.
- [x] Round 2 (PR #324 critic): L-01 fixed — `try_new_from_table` and the writable provider's
      non-branch read set `project_current_schema: true`; RED pins first
      (`bs_current_rename_{static,factory}`), mutation re-proved (`bs_current_rename_writable`,
      `bs_current_drop_static`, `bs_current_widen_static` audited). Commit 587bbbb9.
- [x] Round 2 L-02 — `bs_add_version` repointed at the core `use_ref("b0") +
      project_current_schema()` entry point so the branch-ref surface has an independent pin.
      Commit 587bbbb9; ledger findings table e7e28ab7.

## BUG: the Arrow reader decides `hasIds` from the FIRST field only (found 2026-09-20)

Found while closing F-ADD-FILES-1 round 2 (logic critic L-002); NOT fixed there.

`crates/iceberg/src/arrow/reader.rs:476-481` computes `missing_field_ids` from
`fields().iter().next()` alone. Java `ParquetSchemaUtil.hasIds` is a recursive ANY over every field
at every depth (`javap` on `ParquetSchemaUtil$HasIds`, recorded in
`task/f-add-files-1-ledger.md` §9 L-002). The two disagree for a parquet file whose FIRST top-level
column carries no field id while some later (or nested) field does: Java takes the file's own ids
and prunes the rest, the fork applies the name mapping ON TOP of the embedded ids and the scan
fails with `DataInvalid => Found duplicate 'field.id' N. Field ids must be unique.` — the table
becomes unreadable, measured end to end.

`add_files` now REFUSES such a source (ledger D-17), so this action cannot create one. A table
migrated by another writer still can.

- [ ] Red-first pin in the scan tests: a mixed-id parquet file registered by hand, scanned.
- [ ] Fix: `missing_field_ids` = NO field at any depth carries an id (Java `hasIds` negated),
      and check the Branch-1 path prunes the id-less columns as `convertAndPrune` does.
- [ ] Mutation + gates + GAP_MATRIX row if one owns the read path's id resolution.

## F-S3-FIXTURE-RACE-1 — the bucket-root listing test no longer races its neighbours (2026-09-20)

`crates/storage/opendal/tests/file_io_s3_test.rs::test_file_io_s3_list_bucket_root` asserted that a listing of
`s3://bucket1` and a listing of `s3://bucket1/` hold the SAME set. The two listings are two round trips against a
bucket every other test in the file writes into, so a neighbour's write between them makes the sets differ; run 24d
lost a 27-minute CI cycle to exactly that (fork PR #309's first attempt). The re-prefix assertion and both
"contains my own file" assertions are unchanged; only the set equality is now restricted to this test's own tag,
which is what the listing contract it pins is about.

- [x] Restrict the two sets to the test's own prefix.

## F-RESIDUAL-NESTED-NAME-1 — the residual of a nested predicate kept only the leaf name (2026-09-20)

Found while measuring `IS NULL` on container columns (run 25d, fork #326). `unbound_reference` in
`expr/visitors/residual_evaluator.rs` rebuilt the unbound reference from `reference.field().name` — the LEAF name —
instead of the bound reference's full column name. On a table holding both a top-level `category` and a nested
`st.category`, the residual of `st.category IS NULL` came back as `category IS NULL`, which rebinds to the top-level
required column and folds to `AlwaysFalse`: the scan then returns no rows where Spark returns the matching ones. The
fix is the column name the bound reference already carries; the pin is
`a_nested_residual_keeps_its_full_column_name`, red on the old line ("category IS NULL" against "st.category IS NULL").

- [x] Fix + red-first pin.

## F-CHANGELOG-READER-1 — an Arrow reader for `ChangelogScanTask` (RePark IPI-22, run 26c)

The planner half has been here since 2026-06-08 (GAP_MATRIX R123) but nothing read a
`ChangelogScanTask`, so the three reserved change columns were defined and never emitted.

- [x] `arrow/changelog_reader.rs` — `ChangelogReader` over the ordinary `ArrowReader`, plus the
      public `changelog_arrow_schema` / `changelog_arrow_fields`.
- [x] Red-first pins in `arrow/changelog_reader_tests.rs`: the per-task commit snapshot id (NOT
      the scan's `to` id), a deleted data file reading as DELETE rows, and the reserved field ids.
- [x] Ledger `task/f-changelog-reader-1-ledger.md`; GAP_MATRIX R123 amended.
- [ ] Not in scope: reading `ChangelogTaskKind::DeletedRows` (still opt-in, still unread — Iceberg
      1.11.0's `ChangelogRowReader` has no such path), and UPDATE_BEFORE/UPDATE_AFTER pairing
      (Spark-side, `ChangelogIterator`).
