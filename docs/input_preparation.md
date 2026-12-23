# Match-result input preparation

`src.data.input_preparation.prepare_match_inputs` is a standalone in-memory
layer between locally normalized source tables and
`src.analysis.match_results.calculate_team_match_results`. It does not read
GRID files, discover columns, inspect event files, or infer source meanings.
The caller supplies normalized frames only after privately establishing their
source mappings.

## Input contract

All inputs are Pandas DataFrames:

| Argument | Required normalized columns | Purpose |
|---|---|---|
| `teams` | `team_id` | Team catalog passed through to analytics. |
| `games` | `game_id`, `series_id`, `winner_team_id` | Candidate game results. |
| `game_participants` | `game_id`, `team_id` | Long-form game participation rows. |
| `played_game_index` | `game_id` | The sole authority for game eligibility. |
| `events` | `event_scope`, `game_id`, `series_id` | Explicitly associated game- or series-scoped events. |
| `series_metadata` | `series_id`, `session_valid` | Optional session-validity flags. |

`event_scope` must be `game` or `series` (case-insensitive). Game events use
`game_id`; series events use `series_id`. A game event is associated only
through a unique game present in both the official index and candidate game
input. A supplied series ID must match that game's non-missing series ID; an
event-supplied series ID cannot fill a missing or unverified game-to-series
link. For series-scoped events, a supplied game ID must also identify a unique
indexed candidate game whose series matches the event's series. Unknown,
missing, ambiguous, or conflicting associations are quarantined. A series
event with no game ID may remain a series event when its series ID is known.
Series events are returned separately and are never folded into game events.

Call with the explicit keyword-only `session_policy`:

- `include_all` keeps otherwise eligible games and events while attaching a
  nullable boolean `session_valid` value (`True`, `False`, or unknown) wherever
  a series can be identified through a verified association. Game flags are
  looked up only after the game is uniquely identified in both the candidate
  input and played-game index; duplicate, unindexed, or otherwise unverified
  games receive unknown validity even if their supplied series has a `True`
  metadata flag. Missing or duplicate series metadata also remains unknown.
- `valid_only` keeps only data linked to exactly one `session_valid=true`
  metadata row. False, missing, unknown, or duplicate flags are placed in the
  corresponding excluded output, so this deliberate restriction is visible.
  Exclusion reasons are stored in separate reason columns and do not replace
  the computed nullable validity flag. A quarantined event has an unknown flag
  when its association is not verified.

The result is a `PreparedMatchInputs` object. Pass `result.teams`,
`result.games`, and `result.game_participants` directly to the existing
analytics function. It also exposes `game_events`, `series_events`,
`quarantined_events`, `excluded_events`, `excluded_games`,
`excluded_participants`, `games_without_participants`, `coverage_gaps`,
`identifier_issues`, and the selected `session_policy`.
Excluded and quarantined rows retain a separate reason column; all event
partitions and both retained/excluded game partitions expose a nullable
`session_valid` flag. `coverage_gaps` reports official index IDs with missing
or ambiguous candidate matches. `excluded_participants` reports participant
rows that were not passed to analytics and why. `identifier_issues` reports
normalized IDs whose raw forms or numeric representations collide, by ID
domain; ambiguous IDs are never used to establish a trusted relationship.
`games_without_participants` lists retained games with no participant rows
whose game IDs can be associated with that game. The diagnostic reason is
`missing_participant_rows`; rows with missing or unknown game IDs remain in
`excluded_participants` and are never assigned to a game by inference. These
games stay visible in `result.games`, but the analytics function excludes them
because they have no valid two-team participant set.
The result contains no `series_results`; series winners and completion are
never inferred from game outcomes.

Only unique, non-missing IDs in `played_game_index` are eligible. Candidate
games absent from that index and duplicate/ambiguous IDs are excluded. Index
entries without a unique candidate game appear in `coverage_gaps`; this is an
input-to-input check, not proof that either source is complete. Coverage IDs
retain the original values and types from the supplied index rather than being
replaced with normalized strings. For each retained game's complete original
participant group, preparation requires exactly two rows for distinct,
uniquely known, non-ambiguous teams. If any row is missing, duplicated,
ambiguous, unknown, or otherwise invalid, the entire group's participant rows
are omitted from analytics; individually valid rows are not allowed to turn an
invalid larger group into an apparent two-team game. Every omitted participant
row is preserved in `excluded_participants` with its specific problem or the
`invalid_participant_set` group reason. Games may remain in `result.games`
without participants, but analytics will not count them as valid results.

IDs are compared as stripped strings, but the preparation layer detects
different raw types or formats that collapse to the same normalized ID, plus
numeric aliases such as `1`, `1.0`, and `01`. It does not choose which form is
authoritative: affected IDs are excluded from trusted mappings, and ambiguous
team catalog rows are omitted. Exact duplicate team IDs are passed through so
the existing analytics function can reject the duplicated team identity; a
participant referring to a duplicated team identity invalidates that game's
entire participant group. Source rows are selected positionally rather than
reconstructed from mixed-type row dictionaries, preserving original identifier
values and avoiding integer-to-float coercion during processing. Accepted and
excluded participant rows retain their original input order, including when
participant groups are interleaved.
Event rows referencing IDs in `rolled_back_game_ids` are excluded from event
processing, with rollback exclusion taking precedence over quarantine reasons;
a rollback ID does not override official played-game eligibility for game
results. The preparation layer leaves winner and participant-pair validation
to `calculate_team_match_results`, which excludes invalid results rather than
inferring missing participants or winners.

Pass the names of timestamp columns through `timestamp_columns`. Each named
column found in the `teams`, `games`, `game_participants`, or `events` frame is
parsed with `utc=True`; timestamps with an explicit offset are normalized to
UTC, and missing or invalid values become `NaT`. Retained and excluded
participant frames preserve those UTC-aware dtypes, including when a partition
is empty. A requested name absent from those output frames raises `ValueError`.
Timestamp fields are not discovered automatically.

## Synthetic example

The tests use fictional IDs such as `Falcons`, `g-1`, and `s-1`. A normalized
call has this shape:

```python
prepared = prepare_match_inputs(
    teams=teams,
    games=games,
    game_participants=participants,
    played_game_index=played_games,
    events=events,
    series_metadata=series,
    rolled_back_game_ids=["g-rollback"],
    session_policy="include_all",
    timestamp_columns=("started_at", "occurred_at"),
)
results = calculate_team_match_results(
    prepared.teams, prepared.games, prepared.game_participants
)
```

This example shows the API shape only; it is not a GRID mapping or a claim that
any real source relationship has been verified.

## Private local verification still required

Before a local adapter supplies these frames, independently verify and document
privately:

1. Which authoritative source and field constitute the official played-game
   index, and that it covers the intended population.
2. The meanings, scope, uniqueness, and type normalization of team IDs, game
   IDs, series IDs, winners, and participant rows; confirm winner membership
   against exactly two participants and resolve duplicates/remakes explicitly.
3. How each event is authoritatively classified as game-level or series-level,
   how its association is established, and how rolled-back game IDs are
   identified and scoped.
4. The source and interpretation of `session_valid`, including missing and
   duplicate flags, and which explicit session policy is appropriate for the
   intended analysis.
5. Which fields are timestamps, their formats and timezone semantics, and
   whether source coverage or exceptional cases require additional handling.

Matching identifier values alone does not establish these relationships,
source authority, or complete coverage. The reported coverage gaps are limited
to the supplied index and candidate frames; unmatched event or participant
rows and invalid winners/participants also affect usable analytics totals.
`calculate_team_match_results` reports totals only for valid games and does not
itself expose those preparation exclusions. The preparation layer does not
validate provenance or source completeness and must not be used to claim
verified GRID relationships by itself. Perform that investigation locally; do
not print, upload, or share proprietary schemas, records, identifiers, or
derived statistics. No GRID files were read or modified while implementing
or testing this layer.