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
carries it, or from an `OperationIdReused`. The walk is iterative and the chain is finite by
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
`SessionContext` config. The exec adds one backstop. Before it builds the transaction it loads the
table from the catalog and refuses a supplied id that already appears in the
`engine.operation-id` of any snapshot in that metadata, staged snapshots included. The refusal is
`DataFusionError::External(Box<OperationIdReused>)` with `operation_id()` and `snapshot_id()`.
Nothing is sent to the catalog. The data files the statement already wrote become orphans, as
for any failed commit.

Decision: the check runs once, against a fresh catalog load, and is not re-run on the
transaction's refresh and retry path.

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
- Cost: one extra `load_table` per execution, only when an id is supplied. The minted path does
  no extra load.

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
retryable `CatalogCommitConflicts` once and then applies. `blind_after_update` makes every later
`load_table` fail, so the library status check stays unknown.

| Pin | Proves |
|---|---|
| `test_append_lost_reply_unknown_error_carries_id_found_in_summary` | (i) Append: the update lands, the reply is lost, the status check cannot read; the error stays `CommitStateUnknown`, carries one minted UUID entry, the landed snapshot's summary holds that same id, one `update_table` call (no retry, no double append) |
| `test_overwrite_lost_reply_unknown_error_carries_id_found_in_summary` | (i) the same for the Overwrite arm |
| `test_append_still_unknown_outcome_error_carries_id` | (ii) the request never lands, the refresh finds it absent; the original unknown surfaces with the supplied id; table unchanged |
| `test_supplied_id_is_stamped_and_carried_on_unknown_error` | (iii) the supplied id is the stamped id and the id on the error; a forged `engine.operation-id` in `snapshot_properties` stays out (SLICE 6 precedence) |
| `test_supplied_id_is_stamped_on_success` | (iii) the supplied id is stamped on a successful commit (Overwrite arm) |
| `test_catalog_tagged_id_is_not_added_twice` | PR #303 composition: a catalog error that already carries the id keeps exactly one entry |
| `test_supplied_id_already_in_history_is_refused` | (iv) reuse of an id in history: `OperationIdReused` with the marking snapshot id, no `iceberg::Error` kind, metadata location and snapshot count unchanged; a different id then commits |
| `test_supplied_id_landed_after_planning_is_refused` | (iv) the check reads a fresh load, not the plan-time table |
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
Population `cargo test -p iceberg-datafusion --lib -- --test-threads 8`: baseline 480 passed, 5
ignored, at commit `a349f9adb`. Core population `cargo test -p iceberg --lib error::tests`:
baseline 7 passed. After the sweep the restored tree ran 480 passed again.

| # | Mutation | Result |
|---|---|---|
| M1 | `commit_error` drops `with_context` | 5 red out of 480: both lost-reply pins, still-unknown, supplied-on-unknown, SQL unknown |
| M2 | the final `committed.map_err` uses `to_datafusion_error` | 5 red out of 480: the same five |
| M3 | the exec ignores the `IcebergOperationId` extension | 11 red out of 480: every supplied-id pin |
| M4 | the reuse check is removed | 3 red out of 480: the three refusal pins |
| M5 | the check reads the plan-time `table`, not a fresh load | 1 red out of 480: `test_supplied_id_landed_after_planning_is_refused` |
| M6 | the check reads only the current snapshot | 1 red out of 480: `test_supplied_id_on_staged_snapshot_is_refused` |
| M7 | the check refuses any stamped snapshot, whatever its id | 1 red out of 480: `test_supplied_id_already_in_history_is_refused` |
| M8 | `commit_operation_id` does not walk `source()` | 8 red out of 480 |
| M8b | the walk stops after one level | 1 red out of 480: `test_commit_operation_id_reads_through_wrappers` |
| M9 | the same-id de-duplication guard is `if false` | 1 red out of 480: `test_catalog_tagged_id_is_not_added_twice` |
| M10 | `try_new` refuses only the empty string | 1 red out of 480: `test_operation_id_refuses_empty_and_whitespace` |
| M11 | core `context_value` returns the last entry | 1 red out of 7 (core): `test_context_value_reads_first_entry_by_key` |
| M12 | core `context_value` matches `!= key` | 7 red out of 480 (datafusion); 1 red out of 7 (core) |
| M13 | the Append arm's `.apply(tx)` maps with `to_datafusion_error` | 0 red out of 480. Not load-bearing: `ApplyTransactionAction::apply` only pushes the action and returns `Ok`, so this site cannot fail today. It uses `commit_error` so a future fallible `apply` keeps the contract. The Overwrite `.apply` site is the same shape |

Not mutated: the single id across the refresh loop. The id is a local computed once before
`Transaction::new`; there is no per-attempt code in this unit to mutate. The core re-base guard
(`sent_ids`) owns no-double-append and has its own pins (ICE-COMMIT-REBASE-DUP-1);
the two `(vi)` pins observe it end to end.

## Deferred and residue

- DELETE and UPDATE stamp no id (symmetry sweep above). Adding a stamp is a separate unit.
- The reuse check runs once; two concurrent statements that share an id are not detected
  (uniqueness contract above).
- `InsertOp::Replace` with a supplied id now does the reuse-check load before it returns
  `NotImplemented`. A load failure there surfaces instead of `NotImplemented`.
- A refused statement leaves its written data files as orphans.
- Docker-gated S5/S8 integration tests in `tests/integration_datafusion_test.rs` were not
  extended; they run unchanged.

## Public surface (additive)

- `iceberg::Error::context_value(&self, key: &str) -> Option<&str>`.
- `iceberg_datafusion::IcebergOperationId` (`try_new`, `as_str`), a `SessionConfig` extension.
- `iceberg_datafusion::OperationIdReused` (`operation_id`, `snapshot_id`; `Display`, `Error`).
- `iceberg_datafusion::commit_operation_id(&DataFusionError) -> Option<&str>`.
- Behavior: every `IcebergCommitExec` commit error's `Display` now includes
  `context: { engine.operation-id: <id> }`. `kind()`, `retryable()` and the `External` wrapper
  are unchanged. No existing signature changes.
