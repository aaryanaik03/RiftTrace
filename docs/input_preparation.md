# Match-result input preparation

`src.data.input_preparation.prepare_match_inputs` is a standalone in-memory
layer between locally normalized source tables and
`src.analysis.match_results.calculate_team_match_results`. It does not read
GRID files, discover columns, inspect event files, or infer source meanings.
The caller supplies normalized frames only after privately establishing their
source mappings.

## Input contract

Tabular inputs are Pandas DataFrames; `rolled_back_game_ids` is an iterable:

| Argument | Required normalized columns | Purpose |
|---|---|---|
| `teams` | `team_id` | Team catalog passed through to analytics. |
| `games` | `game_id`, `series_id`, `winner_team_id` | Candidate game results. |
| `game_participants` | `game_id`, `team_id` | Long-form game participation rows. |
| `played_game_index` | `game_id` | The sole authority for game eligibility. |
| `sessions` | `session_id`, `series_id`, `session_valid` | One explicit feed-session identity, its series association, and that session's validity flag. |
| `game_sessions` | `game_id`, `session_id` | Explicit game-to-session associations; each game must have exactly one trusted link. |
| `events` | `event_scope`, `game_id`, `series_id`; `session_id` for trusted events | Game- or series-scoped event rows. A missing `session_id` is quarantined. |
| `game_rollback_status` | `game_id`, `rollback_status` | Optional status rows with `clean`, `rolled_back`, or `unknown`; an absent or ambiguous status is unknown. |
| `rolled_back_game_ids` | iterable of game IDs | Compatibility shortcut for explicitly confirmed rollback IDs. |
| `series_metadata` | `series_id`, `session_valid` | Deprecated compatibility argument; series-only rows do not establish session identity or validity. Prefer `sessions`. |

`event_scope` must be `game` or `series` (case-insensitive). Each session ID
must be unique in `sessions`, and the session's series must match the candidate
game's series. Each eligible game must have one explicit row in
`game_sessions`; duplicate, missing, unknown, ambiguous, or conflicting links
are excluded and reported rather than inferred from a shared series ID. A
game-scoped event must identify an indexed candidate game and carry the exact
verified session ID for that game. A series-scoped event must carry a known
session ID whose series matches the event's series; if it also supplies a game
ID, that game must map to the same session. Bad event links are quarantined.
Series events without a game ID remain separate from game events, and no
events are deduplicated by sequence number, so sequence restarts across
sessions do not collide.

Call with the explicit keyword-only `session_policy`:

- `include_all` keeps otherwise eligible games and events while attaching the
  nullable flag from their exact, uniquely verified session. A flag is never
  selected by series alone. Duplicate, missing, unindexed, or otherwise
  unverified associations remain unknown and are excluded or quarantined.
- `valid_only` keeps only data linked to exactly one session row with
  `session_valid=true`. False, missing, unknown, or duplicate flags are placed
  in the corresponding excluded output. Exclusion reasons are separate from
  the nullable validity flag; an unverified event association has unknown
  validity.

Both policies additionally require confirmed-clean rollback status for
game-scoped game results and events. `rolled_back` excludes the game and its
events even if its ID appears in `played_game_index`; `unknown` is not treated
as clean. The output's `rollback_status` distinguishes `rolled_back`, `clean`,
and `unknown` (series-only events with no game association use
`not_applicable`). If `game_rollback_status` is omitted, every game is unknown
unless its ID is explicitly listed in `rolled_back_game_ids`; therefore no
game can contribute a result until confirmed-clean statuses are supplied.

The result is a `PreparedMatchInputs` object. It preserves supplied session
rows in `result.sessions` (with requested timestamps normalized), including
duplicates for audit; duplicated or unresolved rows are not used to establish
trusted links. The resolved `session_id` and computed `session_valid` are also
attached to game and event partitions. Pass `result.teams`, `result.games`, and
`result.game_participants` directly to the existing analytics function. It
also exposes `game_events`, `series_events`,
`quarantined_events`, `excluded_events`, `excluded_games`,
`excluded_participants`, `games_without_participants`, `coverage_gaps`,
`identifier_issues`, `unresolved_associations`, and the selected
`session_policy`.
Excluded and quarantined rows retain a separate reason column; all event
partitions and both retained/excluded game partitions expose a nullable
`session_valid` flag, a `rollback_status`, and a verified `session_id` when
available. `coverage_gaps` reports official index IDs with missing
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

An empty session row is metadata only; it cannot overwrite or replace game
rows from another session in the same series. The layer does not merge or
deduplicate sessions based on sequence numbers. `unresolved_associations`
contains invalid game/session mapping rows, missing mapping diagnostics, and
quarantined event links.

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
Only a confirmed-clean game's result enters `result.games`; an indexed game
with confirmed rollback is explicitly excluded, and an absent or ambiguous
rollback status is `unknown` and cannot enter game analytics. The
`rolled_back_game_ids` shortcut confirms rollback and takes precedence over a
conflicting clean status row. Rollback exclusion takes precedence over event
quarantine reasons. The preparation layer does not verify winner provenance or
infer missing winners, game completion, or series outcomes; `calculate_team_match_results`
continues to reject missing/invalid winners and participants conservatively.

Pass the names of timestamp columns through `timestamp_columns`. Each named
column found in the `teams`, `games`, `game_participants`, `events`, or
`sessions` frame is parsed with `utc=True`; timestamps with an explicit offset
are normalized to UTC, and missing or invalid values become `NaT`. Retained
and excluded participant frames preserve those UTC-aware dtypes, including
when a partition is empty. A requested name absent from all input frames
raises `ValueError`. Timestamp fields are not discovered automatically.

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
    sessions=sessions,
    game_sessions=game_sessions,
    game_rollback_status=rollback_statuses,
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

## Structural relationship validator

`scripts/validate_grid_relationships.py` can check the same normalized
relationships in memory or load them from a private, explicitly supplied CSV
mapping. Its existing team, game, participant, and optional series-result
inputs remain supported. Optional inputs are `played_game_index` with
`game_id`; `sessions` with `session_id`, `series_id`, and `session_valid`;
`game_sessions` with `game_id` and `session_id`; `game_rollback_status` with
`game_id` and `rollback_status`; and `rolled_back_game_ids`, an iterable of
explicitly confirmed IDs. Local mappings use those names as role keys and map
each role to a private file and its normalized field names. The validator
never guesses a source-column mapping or prints mapped values or schema.

When supplied, the played-game index must contain each candidate game ID
exactly once; duplicate or missing IDs and candidates absent from the index
fail the check. Session records must have unique IDs, nonmissing series IDs,
and recognized validity flags. Each candidate game must have one explicit
game/session row, the session must exist, and its series must match the game's
series. Additional well-formed session or game/session rows are allowed,
including sessions not referenced by any candidate game; their relationships
to candidate games are not inferred or verified. Duplicate or malformed rows
and candidate-link conflicts still fail. Validity is checked per unique
session, so two feed sessions in one series may independently carry different
`true`, `false`, or `unknown` states; duplicate session identities are rejected
rather than overwritten. Missing optional evidence is `UNVERIFIED`, while
malformed or conflicting supplied evidence is `FAIL`.

Rollback status values are normalized as `clean`, `rolled_back`, or `unknown`.
For a `PASS`, every candidate must have exactly one `clean` status; `unknown`,
`rolled_back`, missing, or unrecognized candidate statuses fail. Status-table
IDs must still be present and unique, but missing or unrecognized statuses on
noncandidate rows do not invalidate candidate evidence and are never treated as
`clean`. A recognized `rolled_back` status for any ID in the supplied
played-game index still fails. An explicit rollback ID also takes precedence
over a conflicting `clean` status and fails if it appears in the index. The
validator does not silently treat such a game as clean. All three modules
normalize an identifier as `str(value).strip()` (with missing/empty values
invalid); values are not rewritten. Thus integer `42` and text `"42"` both
compare as `"42"`, while float `42.0` compares as `"42.0"`. The validator now
follows this same normalization rather than converting integral floats to
integer text.

Preparation and the validator additionally check raw forms within each ID
domain (team, game, series, or session) before trusting those comparisons. A
`PASS` requires the same source type and exact raw representation wherever a
normalized ID is reused. For example, repeated integer `42`, repeated float
`42.0`, or repeated text `"42"` is internally consistent, but mixing integer
`42` with text `"42"` is ambiguous because they collapse to one comparison ID;
mixing integer `42` with float `42.0` is ambiguous because their comparison
IDs differ even though both are numerically equal. Numeric aliases such as
`"042"` and `"42"`, and formatting variants such as `" g1"` and `"g1"`, are
also rejected rather than merged. These checks do not change identifiers or
weaken the uniqueness, participant, winner, played-index, session, or rollback
checks. Checks process DataFrame columns directly to avoid row-wise type
coercion.

`calculate_team_match_results` applies the shared stripped-string comparison
but does not independently detect raw-type or numeric-alias ambiguity. Feed it
the prepared frames (and review the validator/preparation diagnostics); calling
it directly on mixed raw identifiers can match integer `42` with text `"42"`
or fail to match integer `42` with float `42.0` without explaining the source
ambiguity. The validator can only compare values it receives: if a CSV reader
or caller has already coerced distinct source forms to one Python type/value,
that lost distinction cannot be recovered. Preserve source types during local
loading and resolve any reported ambiguity from authoritative source meaning,
not by normalizing or merging the values.

All status output is fixed, sanitized, and limited to `PASS`, `FAIL`, or
`UNVERIFIED`. The source meaning and authority category always remains
`UNVERIFIED`; structural matches do not establish provenance, authoritative
field semantics, complete coverage, or reliable per-game result state. A
`PASS` only describes the explicitly supplied normalized inputs, not GRID
source verification. The local adapter and its mappings still require
independent private validation before use.

## Envelope-preserving event parser

`src.data.event_parser.iter_envelope_records(envelopes, ...)` is an additive,
in-memory parser API. It yields an `EnvelopeRecord` for every supplied
envelope, including envelopes with an explicitly empty event list. Each record contains
`envelope_series_id`, `original_timestamp`, `timestamp_utc`,
`sequence_number`, a zero-based `envelope_position`, and an ordered tuple of
`EventRecord` objects. It also exposes `envelope`, the original envelope
dictionary itself. This preserves all additional envelope-level fields and
nested values without copying them. Each event record repeats the selected
envelope context and adds a zero-based `event_position` and `event`, which is
the original event dictionary object without modification. These are shared
references, not immutable snapshots: the parser does not modify them, but
mutations by a caller are visible through the records. The record
representations omit IDs, timestamps, sequence values, and event contents.

The caller must supply `series_id_field`, `timestamp_field`, and
`sequence_field` as keyword arguments, using field names whose meanings have
been independently established. `events_field` defaults to `events`. A
missing events field raises a sanitized `ValueError`; an explicitly empty
list produces an envelope record with no event records. A non-list or a list
containing non-dictionary entries also raises a sanitized `ValueError`. The
timestamp field may be absent, in which case `original_timestamp` and
`timestamp_utc` are both `None`. This API accepts an already-produced envelope
iterable; it does not choose files or establish source mappings. Existing
`read_series_envelopes()` behavior is unchanged and selects only the first
matching series-index entry.

ISO timestamp strings and Python `datetime` values are converted to UTC.
Naive timestamps are treated as UTC; invalid and unsupported present values
are retained in `original_timestamp` and produce `timestamp_utc=None`. An
absent timestamp is represented by `original_timestamp=None` and
`timestamp_utc=None`. Failures while consuming the supplied envelope iterable
are replaced with sanitized errors; a recognized JSON-reader error retains
only its numeric line number, not its chained decoder exception or input line.
The parser retains input order and repeated sequence numbers; it does not infer a
session boundary from a sequence reset, even for an empty envelope. It also
does not infer game IDs, session IDs, event scope, game completion, or rollback
status. Reversal events remain ordinary untouched event dictionaries and are
not interpreted as game rollbacks. The existing flattened event helpers keep
their behavior for callers that do not need envelope context.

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
4. The independent session identity and game/session link, the source and
   interpretation of `session_valid` for each session, and the proper policy
   for missing or duplicate flags.
5. How confirmed rollback, confirmed clean, and unknown statuses are
   established, and which fields are timestamps, their formats, and timezone
   semantics.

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

## ID-based team history

`src.analysis.team_history.get_team_match_history_by_id(prepared_inputs,
team_id, timestamp_column="scheduled_start")` accepts a
`PreparedMatchInputs` object and a stable team ID. It returns the prepared game
rows in which that ID is one of exactly two distinct, known participants, with
`selected_team_id` and `opponent_team_id` columns. The original game columns
are retained, including any supplied broadcast/display fields and verified
`session_id`/`session_valid` fields. Display or historical names are never used
to select a team or infer participation.

Missing requested IDs raise `ValueError`; ambiguous IDs reported by preparation
or duplicate team catalog IDs also raise `ValueError`. Caller IDs are not
silently stripped and stringified into a match: raw type/format collisions and
numeric aliases between the requested ID and supplied team identities raise
`ValueError`. IDs are not numerically coerced, so leading-zero forms are never
matched to their non-zero-padded forms. Unknown, non-ambiguous IDs return an
empty frame. Existing `selected_team_id` or `opponent_team_id` game columns are
rejected rather than overwritten.

Games with missing/duplicate/ambiguous game IDs or invalid participant sets are
omitted. This is **game history**, not verified match-result analytics: a
missing or invalid winner does not by itself exclude an otherwise eligible
game, and the function does not calculate wins or losses. Use the separate
match-results API for result metrics, after reviewing preparation diagnostics
and independently validating source mappings and provenance.

By default, `timestamp_column` must name an existing column containing strings
or datetime values; other nonmissing value types raise `ValueError`. Supported
values are parsed individually as UTC, naive timestamps are treated as UTC,
invalid strings become `NaT`, and history is sorted newest-first with stable
input order for ties and invalid timestamps last. The selected timestamp
column is intentionally normalized in the returned copy; unrelated columns
are not converted. Pass `None` to preserve input ordering and all timestamp
values unchanged. The output follows the session policy already applied by
preparation: `valid_only` excludes invalid/unknown sessions, while
`include_all` retains their explicit nullable flags, including unknown flags.

The existing `get_team_match_history(team_name)` and `get_team_summary(team_name)`
remain for dashboard compatibility and still use an unverified broadcast-name
substring lookup. They are not stable-ID history APIs and must not be presented
as identity-verified results. Dashboard migration is intentionally separate;
the new function is usable only with prepared inputs whose source mappings,
team IDs, game participants, session associations, rollback evidence and
coverage have been privately verified.