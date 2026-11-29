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

# F-INSERT-OPERATION-ID-1 — the INSERT operation id reaches the caller

Branch `fix/insert-operation-id`, cut from fork main `b6e578dc4` (the RePark pin).
RePark card COMMIT-UNKNOWN-OPERATION-ID-1. Contract home: ENGINE_CONTRACT §8, bullet "The
INSERT operation id". Matrix: row R157 is the library taxonomy; its status does not change, and
it already points engine-side guidance at §8, so no matrix edit.

## The defect

`IcebergCommitExec::execute` minted `engine.operation-id`, moved it into the snapshot-properties
map, and mapped every commit error with plain `to_datafusion_error`. The id never left the exec.
A plain INSERT with an unknown outcome reached RePark with `operation_id = None`, so RePark could
reconcile only by snapshot-set difference, which is sound only for a single writer. A stream
dropped after the request was sent returns no error at all, so an id carried only on the error
cannot help that case: the caller must know the id before the commit starts.

## Design

### Error context

`commit_error(error, id)` adds the id to the `iceberg::Error` with
`with_context("engine.operation-id", id)` and wraps it with `to_datafusion_error`. The wrapper
stays `DataFusionError::External(Box<iceberg::Error>)`; `kind()`, `retryable()` and the message
do not change. Only `Display` gains the `context: { engine.operation-id: … }` segment. A
downstream classifier that downcasts to `iceberg::Error` and reads `kind()` sees exactly what it
saw before. Rejected alternative: a crate-local wrapper error type, or `DataFusionError::Context`.
Both change what a downstream downcast or `match` finds, and the R157 classification must not
move.

The core crate had no context accessor, so `iceberg::Error::context_value(key)` is added (first
entry wins; additive). `iceberg_datafusion::commit_operation_id(&DataFusionError)` walks the
`std::error::Error::source()` chain and returns the id from the first `iceberg::Error` that
carries it. The walk is iterative and the chain is finite by
ownership, so no depth bound is needed.

Sites: the `.apply(tx)` and `.commit(catalog)` results in both the Append and the Overwrite arm,
and the catalog load inside the reuse check. `InsertOp::Replace` never commits.
`overwrite_isolation_level` is a table-property parse before any commit and keeps its plain
error.

### Caller-supplied id

Shape: `IcebergOperationId` as a DataFusion `SessionConfig` extension, read from the
`TaskContext` in `IcebergCommitExec::execute`. Precedent: `DataFileCommitOrder` is the same kind
of extension on the same exec.

Why this shape and not a provider or exec builder: the provider is long-lived. A caller that
registers one provider, or one `IcebergCatalogProvider`, plans many statements from it, so a
provider-level id would stamp one id on every statement. That is the same reason SLICE 6 of
F-STAGE-ONLY-2 lets the exec-minted id win over a caller `engine.operation-id` in
`with_snapshot_properties`: that map lives on the provider and is copied into every plan. The exec
is `pub(crate)` and is reached only through DataFusion planning, so an exec builder is not
reachable by a caller. A `TaskContext` is built per execution, so per-statement supply is the
natural use: build the plan, then execute it under
`TaskContext::from(&ctx.state()).with_session_config(ctx.copied_config().with_extension(id))`.
SLICE 6's precedence is unchanged: the snapshot-properties map still cannot set the id
(`test_supplied_id_is_stamped_and_carried_on_unknown_error` passes a forged map value and pins
that the extension wins and the forged value is absent).

`IcebergOperationId::try_new` refuses an empty or whitespace-only id (`DataInvalid`). With no
extension the exec mints a UUID per execution, as before. The id is computed once per execution,
outside the transaction, so the refresh and re-apply loop reuses it.

### Uniqueness contract

The caller owns uniqueness: one id per statement execution, never stored on a shared
`SessionContext` config. The exec adds a backstop in two places:

1. Before it runs the input plan, it checks the plan-time table metadata. The commonest replay
   (a stored id reused) refuses here without writing data files
   (`test_supplied_id_already_in_history_is_refused` pins that the input never executes).
2. Before it builds the transaction, it loads the table from the catalog and checks again.

Each check refuses a supplied id that already appears in the `engine.operation-id` of any
snapshot in that metadata, staged snapshots included. Nothing is sent to the catalog.

Refusal shape (Critic S2-1, round 2): an `iceberg::Error` of kind `PreconditionFailed`, not
retryable, wrapped in `DataFusionError::External`, with `OperationIdReused` (`operation_id()`,
`snapshot_id()`) as its source. It carries NO `engine.operation-id` context, and
`commit_operation_id` returns `None` for it. Reason: the marked snapshot always belongs to another
statement. A resolver that maps "error carries id" to "search summaries" would find that snapshot
and report an uncommitted statement as landed, and a classifier that treats a kind-less error as
maybe-landed would do the same. A definite-failure kind and no id close both paths. The caller
supplied the id, so it loses nothing. Round 1 returned a bare `OperationIdReused` and the reader
returned its id; both are gone.

When the id lands only after planning (a frozen plan), check 2 refuses and the data files the
input already wrote become orphans, as for any failed commit.

Decision: the fresh-load check runs once, and is not re-run on the transaction's refresh and
retry path.

- Not the plan-time table only. A plan frozen before statement S1 lands and executed after it
  sees no S1 snapshot in its plan-time metadata
  (`test_supplied_id_landed_after_planning_is_refused` pins this).
- The fresh load is used only for the check. The transaction still starts from the plan-time
  table, because `Transaction::new(&table)` fixes the OCC starting snapshot that the §5
  overwrite validations read. Re-basing it on the fresh load would skip validating commits that
  landed between planning and execution.
- Not on every refresh. A per-attempt check needs a validation hook inside `Transaction::do_commit`
  (the `TransactionAction` trait is `pub(crate)` in the core crate), which means a new core action
  surface. What it would add is limited to a second statement with the same id landing in the
  short gap between the exec's load and the transaction's own refresh, or between two CAS
  attempts. That is two concurrent statements sharing an id. No client-side check closes that
  class: an in-flight statement with an unknown outcome can land after any check. The check
  exists for the sequential-replay bug (an id stored and reused), which the fresh load catches.
- Cost: one extra `load_table` per execution, only when an id is supplied. The plan-time check
  reads metadata already in memory. The minted path does neither.
- Not detected: an id on an expired snapshot, and an id whose earlier statement had an unknown
  outcome and lands after the check. §8 says so.

## Symmetry sweep

`grep -rn 'OPERATION_ID_PROP\|operation-id\|operation_id' crates/` finds the stamp only in
`physical_plan/commit.rs` and its tests (plus the Docker S5/S8 integration tests that read it).
The other DataFusion write doors are the four `Transaction::new` commits in
`physical_plan/delete.rs` (CoW DELETE, MoR DELETE, CoW UPDATE, MoR UPDATE; `update.rs` commits
through them). None stamps an id, so none has the id-dropping defect, and this unit adds none.
Reported gap: a DELETE or UPDATE with an unknown outcome has no marker; §8 says so. The core
crate stamps no operation id.

## Catalog-level sibling: draft PR #303

Draft fork PR #303 (`feat/f-glue-fault-seam-1`, Glue crate only, not merged) adds the id at the
catalog level. `crates/catalog/glue/src/commit_transport.rs` `with_operation_id_context` adds
`with_context("engine.operation-id", id)` to a Glue `CommitStateUnknown` error, once for each id
it reads from the summaries of the snapshots that the commit adds
(`GLUE_COMMIT_OPERATION_ID_PROP = "engine.operation-id"`).

How the two compose:

- One key. Both use `engine.operation-id` (`OPERATION_ID_PROP` here). Both store it as
  `iceberg::Error` context, so one recipe reads both: `commit_operation_id(&err)`, or
  `context_value("engine.operation-id")` on the downcast error.
- No duplicate entry. For an INSERT, Glue reads the id from the snapshot that this exec stamped,
  so it is the same id. `commit_error` adds the context only when
  `context_value("engine.operation-id")` is not already that id
  (`test_catalog_tagged_id_is_not_added_twice` pins one entry when the catalog error already
  carries it; the lost-reply pins check one entry when it does not).
- Coverage differs. #303 tags only Glue unknown outcomes, at any caller (not only DataFusion).
  This unit tags every error from `IcebergCommitExec`, on every catalog and every kind.
- Residue: if a catalog error ever carried a DIFFERENT first id (a commit that adds several
  snapshots), this exec appends its own entry and `context_value` returns the catalog's first
  entry. An INSERT adds one snapshot, so the case does not occur today.

## Pins

All in `crates/integrations/datafusion/src/physical_plan/commit_operation_id_tests.rs` (wired
from `commit.rs`), plus one core pin. The scripted catalog wraps the memory catalog:
`LandThenLoseReply` applies the update and then answers `CommitStateUnknown`;
`LoseRequest` answers `CommitStateUnknown` without applying; `LoseRequestTagged` does the same
with `engine.operation-id = tagged-op` already on the error; `RejectFirstRetryable` answers a
retryable `CatalogCommitConflicts` once and then applies; `RejectAlwaysRetryable` answers it every
time. `blind_after_update` makes every later
`load_table` fail, so the library status check stays unknown.

| Pin | Proves |
|---|---|
| `test_append_lost_reply_unknown_error_carries_id_found_in_summary` | (i) Append: the update lands, the reply is lost, the status check cannot read; the error stays top-level `External(iceberg::Error)` of kind `CommitStateUnknown`, not retryable, carries one minted UUID entry, the landed snapshot's summary holds that same id, one `update_table` call (no retry, no double append) |
| `test_overwrite_lost_reply_unknown_error_carries_id_found_in_summary` | (i) the same for the Overwrite arm |
| `test_append_still_unknown_outcome_error_carries_id` | (ii) the request never lands, the refresh finds it absent; the original unknown surfaces as top-level `External(iceberg::Error)`, not retryable, with the supplied id; table unchanged |
| `test_supplied_id_is_stamped_and_carried_on_unknown_error` | (iii) the supplied id is the stamped id and the id on the error; a forged `engine.operation-id` in `snapshot_properties` stays out (SLICE 6 precedence) |
| `test_supplied_id_is_stamped_on_success` | (iii) the supplied id is stamped on a successful commit (Overwrite arm) |
| `test_catalog_tagged_id_is_not_added_twice` | PR #303 composition: a catalog error that already carries the id keeps exactly one entry |
| `test_supplied_id_already_in_history_is_refused` | (iv) reuse of an id in history: top-level `iceberg::Error` of kind `PreconditionFailed`, not retryable, `commit_operation_id` is `None`, `OperationIdReused` reachable as the source with the marking snapshot id, the input plan never executes (plan-time pre-check), metadata location and snapshot count unchanged; a different id then commits |
| `test_supplied_id_landed_after_planning_is_refused` | (iv) the fresh-load check: the plan-time pre-check passes (input runs once), the fresh load refuses with the same shape and no id |
| `test_retryable_commit_error_keeps_its_flag_and_carries_id` | a retryable rejection that outlasts the retry budget (4 sends) surfaces as top-level `External(iceberg::Error)` of kind `CatalogCommitConflicts`, `retryable()` still true, with the id |
| `test_reuse_check_load_failure_carries_id_and_sends_nothing` | the fresh-load check cannot read the catalog: kind `Unexpected` unchanged, not retryable, id present, `update_table` never called |
| `test_supplied_id_on_staged_snapshot_is_refused` | (iv) a staged (`stage_only`) snapshot that no ref points at still counts |
| `test_no_supplied_id_mints_distinct_uuid_per_execution` | (v) no extension: two executions mint two distinct parseable UUIDs |
| `test_supplied_id_survives_retryable_rejection_once` | (vi) a retryable rejection then success: two `update_table` calls, one snapshot, one stamp, the file once |
| `test_supplied_id_survives_concurrent_rebase_once` | (vi) a frozen plan re-bases over a concurrent append: one stamp on the new head, both files live once |
| `test_sql_insert_per_statement_id_is_stamped` | the SQL recipe: a per-execution `TaskContext` stamps the supplied id; the next statement without it mints a UUID |
| `test_sql_insert_unknown_outcome_error_carries_supplied_id` | (i)+(iii) through SQL planning and `IcebergCatalogProvider`: the id survives DataFusion's layers |
| `test_operation_id_refuses_empty_and_whitespace` | `try_new` refuses blank ids and keeps a padded id as given |
| `test_commit_operation_id_reads_through_wrappers` | the reader walks `External`, `Context` and `Shared`, and returns `None` without the key |
| core `error::tests::test_context_value_reads_first_entry_by_key` | `context_value` returns the first entry for a key, `None` when absent, kind unchanged |

## Mutations

Harness: copy backup, apply one string replacement (exit 3 and restore when the target does not
occur exactly once), run, restore with plain `cp` plus `touch`, `cmp` against the backup.

Round 1 at `a349f9adb` (population 480 passed, 5 ignored) is superseded by round 2 below, which
re-runs the whole catalogue against the round-2 code (Critic findings S2-1, S2-2, S3-1, S4-1).

Round 2 at `1d40c7841`. Population `cargo test -p iceberg-datafusion --lib -- --test-threads 8`:
baseline 482 passed, 5 ignored; restored tree 482 passed. Core population
`cargo test -p iceberg --lib error::tests`: baseline 7 passed; restored 7 passed.

| # | Mutation | Result |
|---|---|---|
| M1 | `commit_error` drops `with_context` | 7 red out of 482: both lost-reply pins, still-unknown, supplied-on-unknown, SQL unknown, retryable-flag, reuse-check load failure |
| M2 | the final `committed.map_err` uses `to_datafusion_error` | 6 red out of 482: M1's set minus the load-failure pin |
| M3 | the exec ignores the `IcebergOperationId` extension | 13 red out of 482: every supplied-id pin |
| M4 | the fresh-load reuse check is removed | 1 red out of 482: `test_supplied_id_landed_after_planning_is_refused` (the pre-check now refuses the history and staged cases first) |
| M5 | the fresh-load check reads the plan-time `table` | 1 red out of 482: `test_supplied_id_landed_after_planning_is_refused` |
| M6 | the shared check reads only the current snapshot | 1 red out of 482: `test_supplied_id_on_staged_snapshot_is_refused` |
| M7 | the shared check refuses any stamped snapshot, whatever its id | 1 red out of 482: `test_supplied_id_already_in_history_is_refused` |
| M8 | `commit_operation_id` does not walk `source()` | 9 red out of 482 |
| M8b | the walk stops after one level | 1 red out of 482: `test_commit_operation_id_reads_through_wrappers` |
| M9 | the same-id de-duplication guard is `if false` | 1 red out of 482: `test_catalog_tagged_id_is_not_added_twice` |
| M10 | `try_new` refuses only the empty string | 1 red out of 482: `test_operation_id_refuses_empty_and_whitespace` |
| M11 | core `context_value` returns the last entry | 1 red out of 7 (core): `test_context_value_reads_first_entry_by_key`; 0 red out of 482 (datafusion), no datafusion error carries two entries |
| M12 | core `context_value` matches `!= key` | 9 red out of 482 (datafusion); 1 red out of 7 (core) |
| M13 | the Append arm's `.apply(tx)` maps with `to_datafusion_error` | 0 red out of 482. Not load-bearing: `ApplyTransactionAction::apply` only pushes the action and returns `Ok`, so this site cannot fail today. It uses `commit_error` so a future fallible `apply` keeps the contract. The Overwrite `.apply` site is the same shape |
| MX1 | the fresh-load check's `load_table` error maps with `to_datafusion_error` | 1 red out of 482: `test_reuse_check_load_failure_carries_id_and_sends_nothing` |
| MX2 | `commit_error` adds `.with_retryable(true)` | 4 red out of 482: both lost-reply pins, still-unknown, load failure |
| MX3 | `commit_error` wraps its result in `DataFusionError::Context` | 5 red out of 482: both lost-reply pins, still-unknown, retryable-flag, load failure |
| MP | the plan-time pre-check is removed | 1 red out of 482: `test_supplied_id_already_in_history_is_refused` (input executions 1, not 0) |
| MR1 | the refusal carries `engine.operation-id` context | 2 red out of 482: both refusal pins that assert `commit_operation_id` is `None` |
| MR2 | the refusal is retryable | 1 red out of 482: `test_supplied_id_already_in_history_is_refused` |
| MR3 | the refusal kind is `CommitStateUnknown` | 2 red out of 482: `test_supplied_id_already_in_history_is_refused`, `test_supplied_id_landed_after_planning_is_refused` |

Not mutated: the single id across the refresh loop. The id is a local computed once before
`Transaction::new`; there is no per-attempt code in this unit to mutate. The core re-base guard
(`sent_ids`) owns no-double-append and has its own pins (ICE-COMMIT-REBASE-DUP-1);
the two `(vi)` pins observe it end to end.

## Critic round 1 dispositions (all fixed in `1d40c7841`)

- S2-1: refusal is `PreconditionFailed`, not retryable, `OperationIdReused` as source, no id
  context; `commit_operation_id` returns `None` for it; §8 says it is a known failure.
- S2-2: the External wrapper, top-level downcast and `retryable()` are pinned; a retryable case
  added; MX2 and MX3 red.
- S3-1: reuse-check load failure pinned; MX1 red.
- S3-2: §8 narrowed to "errors from the commit step", names the id-less exceptions, says "any
  snapshot in the table's current metadata", and names the expired-snapshot and late-landing
  gaps.
- S3-3: the core test moved above the R157 rationale doc comment.
- S4-1: plan-time pre-check before `input_plan.execute` (about 3 lines plus a shared helper);
  pinned by the input execution counter; MP red.
- S4-2: §8 line on `DataFrame::collect` / `write_table` and `create_physical_plan`.

## Deferred and residue

- DELETE and UPDATE stamp no id (symmetry sweep above). Adding a stamp is a separate unit.
- The reuse check runs once; two concurrent statements that share an id are not detected
  (uniqueness contract above).
- `InsertOp::Replace` with a supplied id now does the reuse-check load before it returns
  `NotImplemented`. A load failure there surfaces instead of `NotImplemented`.
- A statement refused by the fresh-load check (its id landed after planning) leaves its
  written data files as orphans. The plan-time pre-check refuses before any file is written.
- Docker-gated S5/S8 integration tests in `tests/integration_datafusion_test.rs` were not
  extended; they run unchanged.

## Public surface (additive)

- `iceberg::Error::context_value(&self, key: &str) -> Option<&str>`.
- `iceberg_datafusion::IcebergOperationId` (`try_new`, `as_str`), a `SessionConfig` extension.
- `iceberg_datafusion::OperationIdReused` (`operation_id`, `snapshot_id`; `Display`, `Error`),
  reached as the source of the `PreconditionFailed` refusal.
- `iceberg_datafusion::commit_operation_id(&DataFusionError) -> Option<&str>`; `None` for the
  reuse refusal.
- Behavior: every `IcebergCommitExec` commit error's `Display` now includes
  `context: { engine.operation-id: <id> }`. `kind()`, `retryable()` and the `External` wrapper
  are unchanged. No existing signature changes.
