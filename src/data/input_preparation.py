"""Prepare explicitly normalized inputs for match-result analytics.

This module does not read GRID files or infer source-column meanings. Callers
must map source data locally into the documented normalized frames first.
"""

from collections import Counter
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation

import pandas as pd


@dataclass(frozen=True)
class PreparedMatchInputs:
    """Normalized analytics inputs and separately classified event data."""

    teams: pd.DataFrame
    sessions: pd.DataFrame
    games: pd.DataFrame
    game_participants: pd.DataFrame
    games_without_participants: pd.DataFrame
    game_events: pd.DataFrame
    series_events: pd.DataFrame
    quarantined_events: pd.DataFrame
    excluded_events: pd.DataFrame
    excluded_games: pd.DataFrame
    excluded_participants: pd.DataFrame
    coverage_gaps: pd.DataFrame
    identifier_issues: pd.DataFrame
    unresolved_associations: pd.DataFrame
    session_policy: str


def _require_columns(frame, required, name):
    if not isinstance(frame, pd.DataFrame):
        raise TypeError(f"{name} must be a pandas DataFrame.")
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"{name} is missing required columns: {', '.join(missing)}")


def _identifier(value):
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        return None
    normalized = str(value).strip()
    return normalized or None


def _normalized_counts(values):
    return Counter(_identifier(value) for value in values)


def _raw_signature(value):
    """Keep type and formatting differences visible before normalization."""

    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        return None
    return type(value).__module__, type(value).__qualname__, repr(value)


def _numeric_conversion_key(value):
    """Return a conservative numeric alias key without changing the ID."""

    if isinstance(value, bool):
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        number = Decimal(text)
    except (InvalidOperation, TypeError, ValueError):
        return None
    if not number.is_finite():
        return None
    normalized = format(number, "f")
    if "." in normalized:
        normalized = normalized.rstrip("0").rstrip(".")
    return "0" if normalized in {"", "-0"} else normalized


def _ambiguous_identifiers(values):
    """Find IDs whose raw forms can collapse to the same normalized value."""

    signatures_by_id = {}
    ids_by_numeric_value = {}
    for value in values:
        identifier = _identifier(value)
        signature = _raw_signature(value)
        if identifier is None or signature is None:
            continue
        signatures_by_id.setdefault(identifier, set()).add(signature)
        numeric_key = _numeric_conversion_key(value)
        if numeric_key is not None:
            ids_by_numeric_value.setdefault(numeric_key, set()).add(identifier)

    ambiguous = {
        identifier
        for identifier, signatures in signatures_by_id.items()
        if len(signatures) > 1
    }
    for identifiers in ids_by_numeric_value.values():
        if len(identifiers) > 1:
            ambiguous.update(identifiers)
    return ambiguous


def _identifier_ambiguities(
    teams,
    games,
    participants,
    played_game_index,
    events,
    sessions,
    game_sessions,
    rollback_statuses,
    rolled_back_game_ids,
):
    team_values = [
        *teams["team_id"].tolist(),
        *games["winner_team_id"].tolist(),
        *participants["team_id"].tolist(),
    ]
    game_values = [
        *games["game_id"].tolist(),
        *played_game_index["game_id"].tolist(),
        *participants["game_id"].tolist(),
        *events["game_id"].tolist(),
    ]
    if game_sessions is not None:
        game_values.extend(game_sessions["game_id"].tolist())
    if rollback_statuses is not None:
        game_values.extend(rollback_statuses["game_id"].tolist())
    if rolled_back_game_ids is not None:
        if isinstance(rolled_back_game_ids, (str, bytes)):
            game_values.append(rolled_back_game_ids)
        else:
            try:
                game_values.extend(list(rolled_back_game_ids))
            except TypeError:
                pass

    series_values = [*games["series_id"].tolist(), *events["series_id"].tolist()]
    if sessions is not None:
        series_values.extend(sessions["series_id"].tolist())
    session_values = []
    if sessions is not None:
        session_values.extend(sessions["session_id"].tolist())
    if game_sessions is not None:
        session_values.extend(game_sessions["session_id"].tolist())
    if "session_id" in events.columns:
        session_values.extend(events["session_id"].tolist())
    return {
        "team": _ambiguous_identifiers(team_values),
        "game": _ambiguous_identifiers(game_values),
        "series": _ambiguous_identifiers(series_values),
        "session": _ambiguous_identifiers(session_values),
    }


def _session_flag(value):
    if isinstance(value, bool):
        return value
    try:
        if pd.isna(value):
            return pd.NA
    except (TypeError, ValueError):
        return pd.NA
    normalized = str(value).strip().casefold()
    if normalized == "true":
        return True
    if normalized == "false":
        return False
    return pd.NA


def _utc_columns(frame, timestamp_columns):
    result = frame.copy(deep=True)
    for column in timestamp_columns:
        if column in result.columns:
            result[column] = pd.to_datetime(result[column], errors="coerce", utc=True)
    return result


def _rollback_ids(values):
    if values is None:
        return set()
    if isinstance(values, (str, bytes)):
        values = [values]
    try:
        return {
            identifier
            for value in values
            if (identifier := _identifier(value)) is not None
        }
    except TypeError as error:
        raise TypeError("rolled_back_game_ids must be an iterable of identifiers.") from error


def _session_lookup(sessions, ambiguous_session_ids=(), ambiguous_series_ids=()):
    if sessions is None:
        return {}, set()

    counts = _normalized_counts(sessions["session_id"])
    lookup = {}
    known_sessions = set()
    for raw_session_id, raw_series_id, raw_session_valid in zip(
        sessions["session_id"].tolist(),
        sessions["series_id"].tolist(),
        sessions["session_valid"].tolist(),
    ):
        session_id = _identifier(raw_session_id)
        series_id = _identifier(raw_series_id)
        if session_id is None:
            continue
        known_sessions.add(session_id)
        if (
            counts[session_id] == 1
            and session_id not in ambiguous_session_ids
            and series_id is not None
            and series_id not in ambiguous_series_ids
        ):
            lookup[session_id] = {
                "series_id": series_id,
                "session_valid": _session_flag(raw_session_valid),
            }
    return lookup, known_sessions


def _rollback_lookup(rollback_statuses, rolled_back_game_ids, ambiguous_game_ids):
    lookup = {}
    if rollback_statuses is not None:
        counts = _normalized_counts(rollback_statuses["game_id"])
        for raw_game_id, raw_status in zip(
            rollback_statuses["game_id"].tolist(),
            rollback_statuses["rollback_status"].tolist(),
        ):
            game_id = _identifier(raw_game_id)
            if game_id is None or counts[game_id] != 1 or game_id in ambiguous_game_ids:
                continue
            status = str(raw_status).strip().casefold()
            if status not in {"rolled_back", "clean", "unknown"}:
                status = "unknown"
            lookup[game_id] = status
    for game_id in rolled_back_game_ids:
        if game_id not in ambiguous_game_ids:
            lookup[game_id] = "rolled_back"
    return lookup


def _selected_rows(frame, positions, timestamp_columns):
    """Select source rows positionally without coercing mixed-type IDs."""

    result = frame.iloc[positions].copy(deep=True).reset_index(drop=True)
    return _utc_columns(result, timestamp_columns)


def _mask_ambiguous_series(frame, source_positions, source_series_ids, ambiguous_ids):
    mask_positions = [
        output_position
        for output_position, source_position in enumerate(source_positions)
        if _identifier(source_series_ids[source_position]) in ambiguous_ids
    ]
    if mask_positions:
        series_ids = frame["series_id"].astype(object)
        for position in mask_positions:
            series_ids.iloc[position] = pd.NA
        frame["series_id"] = series_ids
    return frame


def prepare_match_inputs(
    teams,
    games,
    game_participants,
    played_game_index,
    events,
    series_metadata=None,
    rolled_back_game_ids=(),
    *,
    session_policy,
    timestamp_columns=(),
    sessions=None,
    game_sessions=None,
    game_rollback_status=None,
):
    """Prepare explicit normalized frames for ``calculate_team_match_results``.

    ``played_game_index`` is the sole source of game eligibility. Game results
    absent from that index are excluded; only unique, non-missing index IDs are
    eligible. A result also requires a unique game-to-session association,
    uniquely identified session, and confirmed ``clean`` rollback status.

    ``session_policy`` must be ``"valid_only"`` (include only games/events
    linked to a unique session flag explicitly equal to true) or ``"include_all"``
    (include otherwise eligible data while retaining true/false/unknown flags).
    Unknown or duplicate session flags are never treated as valid. Sessions
    require unique ``session_id`` values and explicit series associations;
    ``game_sessions`` links each game to its session. Events must carry a
    matching session ID. Legacy series-only ``series_metadata`` is accepted
    but cannot establish a session or verify its flag.

    ``game_rollback_status`` has ``game_id`` and ``rollback_status`` columns;
    values are ``clean``, ``rolled_back``, or ``unknown``. Missing or invalid
    statuses are unknown. ``rolled_back_game_ids`` remains a shortcut for
    confirmed rollback IDs. Only confirmed-clean games contribute analytics;
    confirmed rollbacks are excluded from games and events.

    Timestamp columns are converted to UTC-aware values; invalid or missing
    values become ``NaT``. Only columns named in ``timestamp_columns`` are
    converted. Series winners and completion are never inferred or produced.
    """

    _require_columns(teams, ["team_id"], "teams")
    _require_columns(games, ["game_id", "series_id", "winner_team_id"], "games")
    _require_columns(game_participants, ["game_id", "team_id"], "game_participants")
    _require_columns(played_game_index, ["game_id"], "played_game_index")
    _require_columns(events, ["event_scope", "game_id", "series_id"], "events")
    if series_metadata is not None:
        _require_columns(series_metadata, ["series_id", "session_valid"], "series_metadata")
        if sessions is not None:
            raise ValueError("Provide either sessions or series_metadata, not both.")
        if "session_id" in series_metadata.columns:
            sessions = series_metadata
    if sessions is not None:
        _require_columns(sessions, ["session_id", "series_id", "session_valid"], "sessions")
    if game_sessions is not None:
        _require_columns(game_sessions, ["game_id", "session_id"], "game_sessions")
    if game_rollback_status is not None:
        _require_columns(
            game_rollback_status,
            ["game_id", "rollback_status"],
            "game_rollback_status",
        )
    if session_policy not in {"valid_only", "include_all"}:
        raise ValueError("session_policy must be 'valid_only' or 'include_all'.")
    if isinstance(timestamp_columns, str):
        raise TypeError("timestamp_columns must be an iterable of column names.")
    try:
        timestamp_columns = tuple(timestamp_columns)
    except TypeError as error:
        raise TypeError("timestamp_columns must be an iterable of column names.") from error
    if any(not isinstance(column, str) for column in timestamp_columns):
        raise TypeError("timestamp_columns must contain only column names.")
    timestamp_sources = [teams, games, game_participants, events]
    if sessions is not None:
        timestamp_sources.append(sessions)
    available_columns = set().union(*(set(frame.columns) for frame in timestamp_sources))
    missing_timestamps = [
        column for column in timestamp_columns if column not in available_columns
    ]
    if missing_timestamps:
        raise ValueError(
            "Timestamp columns were not found in the supplied frames: "
            + ", ".join(missing_timestamps)
        )

    rollback_values = []
    if rolled_back_game_ids is not None:
        if isinstance(rolled_back_game_ids, (str, bytes)):
            rollback_values = [rolled_back_game_ids]
        else:
            try:
                rollback_values = list(rolled_back_game_ids)
            except TypeError as error:
                raise TypeError(
                    "rolled_back_game_ids must be an iterable of identifiers."
                ) from error
    rollback_ids = _rollback_ids(rollback_values)
    events_source = events.copy(deep=True)
    if "session_id" not in events_source.columns:
        events_source["session_id"] = pd.NA
    if game_sessions is None:
        game_sessions = pd.DataFrame(columns=["game_id", "session_id"])
    ambiguities = _identifier_ambiguities(
        teams,
        games,
        game_participants,
        played_game_index,
        events_source,
        sessions,
        game_sessions,
        game_rollback_status,
        rollback_values,
    )
    session_lookup, known_sessions = _session_lookup(
        sessions, ambiguities["session"], ambiguities["series"]
    )
    rollback_lookup = _rollback_lookup(
        game_rollback_status, rollback_ids, ambiguities["game"]
    )

    teams_copy = _utc_columns(teams, timestamp_columns)
    team_ids = teams_copy["team_id"].map(_identifier).tolist()
    team_positions = [
        position
        for position, team_id in enumerate(team_ids)
        if team_id not in ambiguities["team"]
    ]
    teams_copy = _selected_rows(teams_copy, team_positions, timestamp_columns)
    team_counts = _normalized_counts(teams["team_id"])
    games_copy = _utc_columns(games, timestamp_columns)
    participants_copy = _utc_columns(game_participants, timestamp_columns)
    events_copy = _utc_columns(events_source, timestamp_columns)
    sessions_copy = (
        _utc_columns(sessions, timestamp_columns)
        if sessions is not None
        else pd.DataFrame(columns=["session_id", "series_id", "session_valid"])
    )
    index_values = played_game_index["game_id"].tolist()
    game_values = games_copy["game_id"].tolist()
    series_values = games_copy["series_id"].tolist()
    index_counts = _normalized_counts(index_values)
    game_counts = _normalized_counts(game_values)

    # Candidate rows and explicit mapping rows establish game-to-session links.
    candidate_series_by_game = {}
    for raw_game_id, raw_series_id in zip(game_values, series_values):
        game_id = _identifier(raw_game_id)
        series_id = _identifier(raw_series_id)
        if (
            game_id is None
            or game_id in ambiguities["game"]
            or game_counts[game_id] != 1
            or index_counts[game_id] != 1
        ):
            continue
        if series_id in ambiguities["series"]:
            continue
        candidate_series_by_game[game_id] = series_id

    mapping_game_values = game_sessions["game_id"].tolist()
    mapping_session_values = game_sessions["session_id"].tolist()
    mapping_counts = _normalized_counts(mapping_game_values)
    game_to_session = {}
    unresolved_association_rows = []
    for raw_game_id, raw_session_id in zip(
        mapping_game_values, mapping_session_values
    ):
        game_id = _identifier(raw_game_id)
        session_id = _identifier(raw_session_id)
        association_reason = None
        if game_id is None:
            association_reason = "missing_game_id"
        elif game_id in ambiguities["game"]:
            association_reason = "ambiguous_normalized_game_id"
        elif mapping_counts[game_id] != 1:
            association_reason = "ambiguous_game_session_association"
        elif game_id not in candidate_series_by_game:
            association_reason = "unknown_or_unverified_game_association"
        elif session_id is None:
            association_reason = "missing_session_id"
        elif session_id in ambiguities["session"]:
            association_reason = "ambiguous_normalized_session_id"
        elif session_id not in known_sessions:
            association_reason = "unknown_session_id"
        elif session_id not in session_lookup:
            association_reason = "ambiguous_session_metadata"
        elif session_lookup[session_id]["series_id"] != candidate_series_by_game[game_id]:
            association_reason = "conflicting_game_session_series"

        if association_reason is None:
            game_to_session[game_id] = session_id
        else:
            unresolved_association_rows.append(
                {
                    "game_id": raw_game_id,
                    "session_id": raw_session_id,
                    "association_reason": association_reason,
                }
            )

    index_positions = {}
    for position, raw_game_id in enumerate(index_values):
        index_positions.setdefault(_identifier(raw_game_id), []).append(position)

    coverage_positions = []
    coverage_reasons = []
    for game_id, positions in index_positions.items():
        count = len(positions)
        reason = None
        if game_id is None:
            reason = "missing_played_game_id"
        elif game_id in ambiguities["game"]:
            reason = "ambiguous_normalized_game_id"
        elif count != 1:
            reason = "ambiguous_played_game_id"
        elif game_counts[game_id] == 0:
            reason = "missing_candidate_game"
        elif game_counts[game_id] != 1:
            reason = "ambiguous_candidate_game"
        if reason is not None:
            coverage_positions.append(positions[0])
            coverage_reasons.append(reason)
    coverage_gaps = _selected_rows(
        played_game_index[["game_id"]], coverage_positions, ()
    )
    coverage_gaps["coverage_reason"] = coverage_reasons

    prepared_game_positions = []
    prepared_game_flags = []
    prepared_game_rollback_statuses = []
    prepared_game_session_ids = []
    excluded_game_positions = []
    excluded_game_flags = []
    excluded_game_rollback_statuses = []
    excluded_game_session_ids = []
    excluded_game_reasons = []
    retained_game_ids = set()
    game_exclusion_reasons = {}
    for position, (raw_game_id, raw_series_id) in enumerate(
        zip(game_values, series_values)
    ):
        game_id = _identifier(raw_game_id)
        series_id = _identifier(raw_series_id)
        rollback_status = rollback_lookup.get(game_id, "unknown")
        reason = None
        if game_id is None:
            reason = "missing_game_id"
        elif game_id in ambiguities["game"]:
            reason = "ambiguous_normalized_game_id"
        elif game_counts[game_id] != 1:
            reason = "ambiguous_game_id"
        elif index_counts[game_id] == 0:
            reason = "not_in_played_game_index"
        elif index_counts[game_id] != 1:
            reason = "ambiguous_played_game_id"
        elif series_id in ambiguities["series"]:
            reason = "ambiguous_normalized_series_id"

        session_valid = pd.NA
        session_id = game_to_session.get(game_id)
        if reason is None and session_id is None:
            reason = "unverified_game_session_association"
            if mapping_counts[game_id] == 0:
                unresolved_association_rows.append(
                    {
                        "game_id": raw_game_id,
                        "session_id": pd.NA,
                        "association_reason": "missing_game_session_association",
                    }
                )
        if reason is None and session_id not in session_lookup:
            reason = "unverified_session_association"
        if reason is None:
            session_record = session_lookup[session_id]
            if session_record["series_id"] != series_id:
                reason = "conflicting_game_session_series"
            else:
                session_valid = session_record["session_valid"]
        if reason is None and rollback_status == "rolled_back":
            reason = "rolled_back_game"
        elif reason is None and rollback_status != "clean":
            reason = "rollback_status_unknown"
        if reason is None and session_policy == "valid_only" and session_valid is not True:
            reason = "session_not_verified_valid"

        if reason is None:
            prepared_game_positions.append(position)
            prepared_game_flags.append(session_valid)
            prepared_game_rollback_statuses.append(rollback_status)
            prepared_game_session_ids.append(session_id)
            retained_game_ids.add(game_id)
        else:
            excluded_game_positions.append(position)
            excluded_game_flags.append(session_valid)
            excluded_game_rollback_statuses.append(rollback_status)
            excluded_game_session_ids.append(
                session_id if session_id is not None else pd.NA
            )
            excluded_game_reasons.append(reason)
            game_exclusion_reasons[game_id] = reason

    prepared_games = _selected_rows(
        games_copy, prepared_game_positions, timestamp_columns
    )
    prepared_games = _mask_ambiguous_series(
        prepared_games, prepared_game_positions, series_values, ambiguities["series"]
    )
    prepared_games["session_valid"] = pd.array(
        prepared_game_flags, dtype="boolean"
    )
    prepared_games["rollback_status"] = prepared_game_rollback_statuses
    prepared_games["session_id"] = prepared_game_session_ids
    excluded_games = _selected_rows(
        games_copy, excluded_game_positions, timestamp_columns
    )
    excluded_games = _mask_ambiguous_series(
        excluded_games, excluded_game_positions, series_values, ambiguities["series"]
    )
    excluded_games["session_valid"] = pd.array(
        excluded_game_flags, dtype="boolean"
    )
    excluded_games["rollback_status"] = excluded_game_rollback_statuses
    excluded_games["session_id"] = excluded_game_session_ids
    excluded_games["exclusion_reason"] = excluded_game_reasons
    unresolved_associations = pd.DataFrame(
        unresolved_association_rows,
        columns=["game_id", "session_id", "association_reason"],
    )

    participant_game_values = participants_copy["game_id"].tolist()
    participant_team_values = participants_copy["team_id"].tolist()
    participant_groups = {}
    for position, raw_game_id in enumerate(participant_game_values):
        participant_groups.setdefault(_identifier(raw_game_id), []).append(position)

    accepted_participant_positions = []
    participant_reasons = {}
    for position, raw_game_id in enumerate(participant_game_values):
        game_id = _identifier(raw_game_id)
        if game_id in retained_game_ids:
            continue
        if game_id is None:
            reason = "missing_game_id"
        elif game_id in ambiguities["game"]:
            reason = "ambiguous_normalized_game_id"
        elif index_counts[game_id] > 1:
            reason = "ambiguous_played_game_id"
        elif index_counts[game_id] != 1:
            reason = "unknown_or_unplayed_game"
        elif game_counts[game_id] > 1:
            reason = "ambiguous_game_association"
        else:
            reason = game_exclusion_reasons.get(game_id, "game_not_retained")
        participant_reasons[position] = reason

    for game_id in retained_game_ids:
        positions = participant_groups.get(game_id, [])
        if not positions:
            continue
        team_ids_for_game = {
            position: _identifier(participant_team_values[position])
            for position in positions
        }
        participant_team_counts = Counter(
            team_id for team_id in team_ids_for_game.values() if team_id is not None
        )
        group_reasons = {}
        for position in positions:
            team_id = team_ids_for_game[position]
            if team_id is None:
                group_reasons[position] = "missing_team_id"
            elif team_id in ambiguities["team"]:
                group_reasons[position] = "ambiguous_normalized_team_id"
            elif team_counts[team_id] == 0:
                group_reasons[position] = "unknown_team_id"
            elif team_counts[team_id] != 1:
                group_reasons[position] = "ambiguous_team_id"
            elif participant_team_counts[team_id] > 1:
                group_reasons[position] = "duplicate_participant_team"

        valid_team_ids = {
            team_ids_for_game[position]
            for position in positions
            if position not in group_reasons
        }
        invalid_group = (
            len(positions) != 2
            or len(valid_team_ids) != 2
            or bool(group_reasons)
        )
        if invalid_group:
            for position in positions:
                participant_reasons[position] = group_reasons.get(
                    position, "invalid_participant_set"
                )
        else:
            accepted_participant_positions.extend(positions)

    accepted_participant_positions.sort()
    excluded_participant_positions = sorted(participant_reasons)
    prepared_participants = _selected_rows(
        participants_copy, accepted_participant_positions, timestamp_columns
    )
    excluded_participants = _selected_rows(
        participants_copy, excluded_participant_positions, timestamp_columns
    )
    excluded_participants["exclusion_reason"] = [
        participant_reasons[position] for position in excluded_participant_positions
    ]
    missing_participant_game_positions = [
        output_position
        for output_position, source_position in enumerate(prepared_game_positions)
        if not participant_groups.get(_identifier(game_values[source_position]))
    ]
    games_without_participants = _selected_rows(
        prepared_games, missing_participant_game_positions, timestamp_columns
    )
    games_without_participants["diagnostic_reason"] = "missing_participant_rows"

    event_scope_values = events_copy["event_scope"].tolist()
    event_game_values = events_copy["game_id"].tolist()
    event_series_values = events_copy["series_id"].tolist()
    event_session_values = events_copy["session_id"].tolist()
    game_event_positions = []
    game_event_flags = []
    game_event_rollback_statuses = []
    series_event_positions = []
    series_event_flags = []
    series_event_rollback_statuses = []
    quarantined_event_positions = []
    quarantined_event_flags = []
    quarantined_event_rollback_statuses = []
    quarantined_event_reasons = []
    excluded_event_positions = []
    excluded_event_flags = []
    excluded_event_rollback_statuses = []
    excluded_event_reasons = []

    for position, (scope_value, raw_game_id, raw_series_id, raw_session_id) in enumerate(
        zip(
            event_scope_values,
            event_game_values,
            event_series_values,
            event_session_values,
        )
    ):
        scope = str(scope_value).strip().casefold() if not pd.isna(scope_value) else ""
        game_id = _identifier(raw_game_id)
        series_id = _identifier(raw_series_id)
        session_id = _identifier(raw_session_id)
        rollback_status = (
            rollback_lookup.get(game_id, "unknown")
            if game_id is not None
            else "not_applicable"
        )
        quarantine_reason = None
        session_record = None

        if scope == "game":
            if game_id is None:
                quarantine_reason = "missing_game_association"
            elif game_id in ambiguities["game"]:
                quarantine_reason = "ambiguous_normalized_game_association"
            elif index_counts[game_id] > 1:
                quarantine_reason = "ambiguous_played_game_association"
            elif index_counts[game_id] != 1:
                quarantine_reason = "unknown_or_unplayed_game_association"
            elif game_counts[game_id] > 1:
                quarantine_reason = "ambiguous_game_association"
            elif series_id is not None and series_id in ambiguities["series"]:
                quarantine_reason = "ambiguous_normalized_series_association"
            elif game_id not in game_to_session:
                quarantine_reason = "unverified_game_session_association"
            elif session_id is None:
                quarantine_reason = "missing_session_association"
            elif session_id in ambiguities["session"]:
                quarantine_reason = "ambiguous_normalized_session_association"
            elif session_id not in session_lookup:
                quarantine_reason = "unknown_or_ambiguous_session_association"
            elif game_to_session[game_id] != session_id:
                quarantine_reason = "conflicting_game_session_association"
            else:
                session_record = session_lookup[session_id]
                if series_id is not None and series_id != session_record["series_id"]:
                    quarantine_reason = "conflicting_game_series_association"
        elif scope == "series":
            if series_id is None:
                quarantine_reason = "missing_series_association"
            elif series_id in ambiguities["series"]:
                quarantine_reason = "ambiguous_normalized_series_association"
            elif session_id is None:
                quarantine_reason = "missing_session_association"
            elif session_id in ambiguities["session"]:
                quarantine_reason = "ambiguous_normalized_session_association"
            elif session_id not in session_lookup:
                quarantine_reason = "unknown_or_ambiguous_session_association"
            elif session_lookup[session_id]["series_id"] != series_id:
                quarantine_reason = "conflicting_session_series_association"
            else:
                session_record = session_lookup[session_id]
                if game_id is not None:
                    if game_id in ambiguities["game"]:
                        quarantine_reason = "ambiguous_normalized_game_association"
                    elif index_counts[game_id] > 1:
                        quarantine_reason = "ambiguous_played_game_association"
                    elif index_counts[game_id] != 1:
                        quarantine_reason = "unknown_or_unplayed_game_association"
                    elif game_counts[game_id] > 1:
                        quarantine_reason = "ambiguous_game_association"
                    elif game_id not in game_to_session:
                        quarantine_reason = "unverified_game_session_association"
                    elif game_to_session[game_id] != session_id:
                        quarantine_reason = "conflicting_game_session_association"
        else:
            quarantine_reason = "missing_or_invalid_event_scope"

        session_valid = (
            session_record["session_valid"]
            if quarantine_reason is None and session_record is not None
            else pd.NA
        )

        # A confirmed rollback takes precedence over all event associations.
        if rollback_status == "rolled_back":
            excluded_event_positions.append(position)
            excluded_event_flags.append(session_valid)
            excluded_event_rollback_statuses.append(rollback_status)
            excluded_event_reasons.append("rolled_back_game")
            continue

        if quarantine_reason is not None:
            quarantined_event_positions.append(position)
            quarantined_event_flags.append(pd.NA)
            quarantined_event_rollback_statuses.append(rollback_status)
            quarantined_event_reasons.append(quarantine_reason)
            continue

        if game_id is not None and rollback_status != "clean":
            excluded_event_positions.append(position)
            excluded_event_flags.append(session_valid)
            excluded_event_rollback_statuses.append(rollback_status)
            excluded_event_reasons.append("rollback_status_unknown")
            continue

        if session_policy == "valid_only" and session_valid is not True:
            excluded_event_positions.append(position)
            excluded_event_flags.append(session_valid)
            excluded_event_rollback_statuses.append(rollback_status)
            excluded_event_reasons.append("session_not_verified_valid")
            continue

        if scope == "game":
            game_event_positions.append(position)
            game_event_flags.append(session_valid)
            game_event_rollback_statuses.append(rollback_status)
        else:
            series_event_positions.append(position)
            series_event_flags.append(session_valid)
            series_event_rollback_statuses.append(rollback_status)

    def event_frame(positions, flags, rollback_statuses, reason_column=None, reasons=None):
        result = _selected_rows(events_copy, positions, timestamp_columns)
        result["session_valid"] = pd.array(flags, dtype="boolean")
        result["rollback_status"] = rollback_statuses
        if reason_column is not None:
            result[reason_column] = reasons
        return result

    game_events = event_frame(
        game_event_positions, game_event_flags, game_event_rollback_statuses
    )
    series_events = event_frame(
        series_event_positions, series_event_flags, series_event_rollback_statuses
    )
    quarantined_events = event_frame(
        quarantined_event_positions,
        quarantined_event_flags,
        quarantined_event_rollback_statuses,
        "quarantine_reason",
        quarantined_event_reasons,
    )
    excluded_events = event_frame(
        excluded_event_positions,
        excluded_event_flags,
        excluded_event_rollback_statuses,
        "exclusion_reason",
        excluded_event_reasons,
    )
    identifier_issues = pd.DataFrame(
        [
            {
                "identifier_type": identifier_type,
                "normalized_id": identifier,
                "issue_reason": "ambiguous_normalized_or_numeric_alias",
            }
            for identifier_type, identifiers in ambiguities.items()
            for identifier in sorted(identifiers)
        ],
        columns=["identifier_type", "normalized_id", "issue_reason"],
    )
    unresolved_associations = pd.concat(
        [
            unresolved_associations,
            quarantined_events[["game_id", "session_id", "quarantine_reason"]]
            .rename(columns={"quarantine_reason": "association_reason"}),
        ],
        ignore_index=True,
    )
    return PreparedMatchInputs(
        teams=teams_copy,
        sessions=sessions_copy,
        games=prepared_games,
        game_participants=prepared_participants,
        games_without_participants=games_without_participants,
        game_events=game_events,
        series_events=series_events,
        quarantined_events=quarantined_events,
        excluded_events=excluded_events,
        excluded_games=excluded_games,
        excluded_participants=excluded_participants,
        coverage_gaps=coverage_gaps,
        identifier_issues=identifier_issues,
        unresolved_associations=unresolved_associations,
        session_policy=session_policy,
    )