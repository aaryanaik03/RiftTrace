"""Validate explicitly mapped GRID relationships without revealing source data.

Run with a private JSON mapping piped to standard input. The mapping describes
CSV paths relative to the sibling dataset and the source column serving each
normalized role. It is read only in memory and never printed or written. The
validator reports structural consistency only; it cannot prove that a chosen
source column has the claimed meaning.

The mapping keys are ``teams`` (``file``, ``team_id``), ``games`` (``file``,
``game_id``, ``series_id``, ``winner_team_id``), and ``participants`` (``file``,
``game_id`` plus either ``team_id`` for long form or ``team_columns`` with two
fields for wide form). Optional mappings can also supply ``played_game_index``
(``file``, ``game_id``), ``sessions`` (``file``, ``session_id``, ``series_id``,
``session_valid``), ``game_sessions`` (``file``, ``game_id``, ``session_id``),
``game_rollback_status`` (``file``, ``game_id``, ``rollback_status``), and
``rolled_back_game_ids`` (``file``, ``game_id``). An optional
``series_results`` mapping has ``file``, ``series_id``, ``team_1_id``,
``team_2_id``, ``winner_team_id`` and ``complete``. All field values are
selected privately by the local operator.
"""

import json
import numbers
import sys
import warnings
from decimal import Decimal, InvalidOperation
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET_ROOT = PROJECT_ROOT.parent / "stl-hackathon-2026-grid-starter"

_UNVERIFIED = ("UNVERIFIED", "Required source mapping or evidence is unavailable.")
_STATUS_ORDER = (
    "Dataset files",
    "Explicit mapping",
    "Team identifiers",
    "Game identifiers",
    "Winner-to-participant consistency",
    "Game participants",
    "Game-to-series consistency",
    "Series outcome structure",
    "Played-game eligibility",
    "Session identity and associations",
    "Session validity flags",
    "Rollback status",
    "Identifier normalization",
    "Source meaning and authority",
)
_SAFE_MESSAGES = {
    "dataset_pass": "Configured local files were read successfully.",
    "mapping_pass": "Explicit source fields were supplied.",
    "team_pass": "Team identifiers are present and unique.",
    "team_fail": "Team identifiers contain missing or duplicate values.",
    "game_pass": "Game identifiers are present and unique.",
    "game_fail": "Game identifiers contain missing or duplicate values.",
    "winner_pass": "Each mapped winner is one of that game's two mapped participants.",
    "winner_fail": "At least one mapped winner is missing, unknown, or not a participant.",
    "participants_pass": "Each game has exactly two distinct, known participants.",
    "participants_fail": "Participant rows are missing, duplicated, ambiguous, or reference unknown IDs.",
    "game_series_pass": "Games have series links and each series has a consistent participant pair.",
    "game_series_fail": "Game-to-series links are missing or have inconsistent participants.",
    "series_structure_pass": "Supplied series outcomes are structurally complete and participant-matched.",
    "series_structure_fail": "Supplied series outcomes are incomplete, duplicated, or inconsistent.",
    "series_structure_missing": "No independently mapped series outcome source was supplied.",
    "played_pass": "Each candidate game appears exactly once in the supplied played-game index.",
    "played_fail": "Candidate game IDs are missing, duplicated, ambiguous, or absent from the supplied index.",
    "session_association_pass": "Sessions and game/session links are unique and series-consistent.",
    "session_association_fail": "Session identities or game/session links are missing, duplicated, unknown, or conflicting.",
    "session_flags_pass": "Each unique session has a recognized true, false, or unknown validity state.",
    "session_flags_fail": "Session validity values are invalid or session identities are duplicated.",
    "rollback_pass": "Every candidate has one confirmed-clean status and no explicit rollback conflict.",
    "rollback_fail": "Rollback evidence is missing, unknown, conflicting, or marks a candidate as rolled back.",
    "identifier_pass": "No ambiguous normalized identifiers were found across supplied ID domains.",
    "identifier_fail": "Different identifier forms collide after normalization or numeric equivalence.",
    "authority": "Matching values cannot establish field meaning, provenance, or dataset coverage.",
    "dataset_fail": "A configured local file could not be read safely.",
    "mapping_fail": "The private mapping was missing or invalid.",
}


class _MappingError(Exception):
    pass


class _DatasetError(Exception):
    pass


def _identifier(value):
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        return None
    if not isinstance(value, bool) and isinstance(value, numbers.Real):
        try:
            number = Decimal(str(value))
        except (InvalidOperation, ValueError):
            number = None
        if number is not None and number.is_finite() and number == number.to_integral_value():
            return str(int(number))
    normalized = str(value).strip()
    return normalized or None


def _status(is_valid, pass_key, fail_key):
    key = pass_key if is_valid else fail_key
    return ("PASS" if is_valid else "FAIL", _SAFE_MESSAGES[key])


def _unique(values):
    identifiers = [_identifier(value) for value in values]
    valid = [identifier for identifier in identifiers if identifier is not None]
    return (
        bool(valid)
        and len(valid) == len(identifiers)
        and len(set(valid)) == len(valid),
        set(valid),
        identifiers,
    )


def _numeric_identifier(value):
    if isinstance(value, bool):
        return None
    try:
        number = Decimal(str(value).strip())
    except (InvalidOperation, ValueError):
        return None
    if not number.is_finite():
        return None
    return format(number.normalize(), "f")


def _identifier_source_form(value):
    if isinstance(value, str):
        return value
    identifier = _identifier(value)
    if identifier is not None and not isinstance(value, bool):
        try:
            numeric = Decimal(str(value).strip())
        except (InvalidOperation, ValueError):
            numeric = None
        if numeric is not None and numeric.is_finite() and numeric == numeric.to_integral_value():
            return identifier
    return type(value).__name__, repr(value)


def _has_identifier_collisions(values):
    """Detect ambiguous forms, while accepting equivalent integral numeric objects."""
    raw_forms = {}
    numeric_forms = {}
    for value in values:
        identifier = _identifier(value)
        if identifier is None:
            continue
        raw_forms.setdefault(identifier, set()).add(_identifier_source_form(value))
        numeric = _numeric_identifier(value)
        if numeric is not None:
            numeric_forms.setdefault(numeric, set()).add(identifier)
    return (
        any(len(forms) > 1 for forms in raw_forms.values())
        or any(len(forms) > 1 for forms in numeric_forms.values())
    )


def _column_values(frame, column):
    if isinstance(frame, pd.DataFrame) and column in frame.columns:
        return frame[column].tolist()
    return []


def _recognized_flag(value):
    try:
        if pd.isna(value):
            return True
    except (TypeError, ValueError):
        return False
    if isinstance(value, bool):
        return True
    normalized = str(value).strip().casefold()
    return normalized in {"true", "false", "unknown", ""}


def _rollback_value(value):
    normalized = _identifier(value)
    if normalized is None:
        return None
    normalized = normalized.casefold()
    return normalized if normalized in {"clean", "rolled_back", "unknown"} else None


def _validate_played_eligibility(games, played_game_index, game_ids_clean):
    if played_game_index is None:
        return _UNVERIFIED
    if not isinstance(played_game_index, pd.DataFrame) or "game_id" not in played_game_index:
        return _status(False, "played_pass", "played_fail")
    candidates = _column_values(games, "game_id")
    indexed = _column_values(played_game_index, "game_id")
    candidates_valid, _, candidate_ids = _unique(candidates)
    index_valid, _, index_ids = _unique(indexed)
    valid = (
        game_ids_clean
        and candidates_valid
        and index_valid
        and all(identifier in set(index_ids) for identifier in candidate_ids)
    )
    return _status(valid, "played_pass", "played_fail")


def _validate_sessions(
    games,
    sessions,
    game_sessions,
    game_ids_clean,
    session_ids_clean,
    series_ids_clean,
):
    association_available = sessions is not None and game_sessions is not None
    if not association_available:
        association_status = _UNVERIFIED
    elif (
        not isinstance(sessions, pd.DataFrame)
        or not {"session_id", "series_id", "session_valid"}.issubset(sessions.columns)
        or not isinstance(game_sessions, pd.DataFrame)
        or not {"game_id", "session_id"}.issubset(game_sessions.columns)
    ):
        association_status = _status(False, "session_association_pass", "session_association_fail")
    else:
        session_unique, known_sessions, session_values = _unique(_column_values(sessions, "session_id"))
        session_series = [
            _identifier(value) for value in _column_values(sessions, "series_id")
        ]
        candidate_unique, known_games, candidate_values = _unique(_column_values(games, "game_id"))
        game_series_values = [
            _identifier(value) for value in _column_values(games, "series_id")
        ]
        link_game_values = _column_values(game_sessions, "game_id")
        link_session_values = _column_values(game_sessions, "session_id")
        link_game_unique, _, normalized_link_games = _unique(link_game_values)
        link_session_valid = all(
            _identifier(session_id) is not None
            and _identifier(session_id) in known_sessions
            for session_id in link_session_values
        )
        session_series_valid = all(series_id is not None for series_id in session_series)
        links_cover_games = set(candidate_values).issubset(set(normalized_link_games))
        links_match_series = True
        session_by_id = dict(zip(session_values, session_series))
        game_series_by_id = dict(zip(candidate_values, game_series_values))
        for game_id, session_id in zip(normalized_link_games, link_session_values):
            normalized_session = _identifier(session_id)
            if normalized_session not in session_by_id:
                links_match_series = False
                continue
            if game_id in known_games and session_by_id[normalized_session] != game_series_by_id[game_id]:
                links_match_series = False
        association_valid = (
            session_unique
            and candidate_unique
            and link_game_unique
            and game_ids_clean
            and session_ids_clean
            and series_ids_clean
            and session_series_valid
            and link_session_valid
            and links_cover_games
            and links_match_series
        )
        association_status = _status(
            association_valid, "session_association_pass", "session_association_fail"
        )

    if sessions is None:
        flags_status = _UNVERIFIED
    elif (
        not isinstance(sessions, pd.DataFrame)
        or not {"session_id", "session_valid"}.issubset(sessions.columns)
    ):
        flags_status = _status(False, "session_flags_pass", "session_flags_fail")
    else:
        flag_ids_valid, _, _ = _unique(_column_values(sessions, "session_id"))
        flags_valid = flag_ids_valid and all(
            _recognized_flag(value) for value in _column_values(sessions, "session_valid")
        )
        flags_status = _status(flags_valid, "session_flags_pass", "session_flags_fail")
    return association_status, flags_status


def _validate_rollback(
    games,
    played_game_index,
    game_rollback_status,
    rolled_back_game_ids,
    game_ids_clean,
):
    if isinstance(rolled_back_game_ids, (str, bytes)):
        return _status(False, "rollback_pass", "rollback_fail")
    if game_rollback_status is None and rolled_back_game_ids is None:
        return _UNVERIFIED
    if game_rollback_status is not None and (
        not isinstance(game_rollback_status, pd.DataFrame)
        or not {"game_id", "rollback_status"}.issubset(game_rollback_status.columns)
    ):
        return _status(False, "rollback_pass", "rollback_fail")

    candidate_ids = _column_values(games, "game_id")
    normalized_candidates = [_identifier(value) for value in candidate_ids]
    candidate_set = set(value for value in normalized_candidates if value is not None)
    candidate_unique, _, _ = _unique(candidate_ids)
    explicit_values = [] if rolled_back_game_ids is None else list(rolled_back_game_ids)
    if rolled_back_game_ids is None or not explicit_values:
        explicit_valid, explicit_ids = True, []
    else:
        explicit_valid, _, explicit_ids = _unique(explicit_values)
    explicit_set = set(explicit_ids)
    table_well_formed = game_rollback_status is not None
    status_by_game = {}
    if table_well_formed:
        status_ids_valid, _, status_ids = _unique(_column_values(game_rollback_status, "game_id"))
        status_values = _column_values(game_rollback_status, "rollback_status")
        normalized_statuses = [_rollback_value(value) for value in status_values]
        table_well_formed = (
            status_ids_valid
            and len(status_ids) == len(normalized_statuses)
        )
        status_by_game = dict(zip(status_ids, normalized_statuses))
    candidate_statuses_clean = (
        table_well_formed
        and candidate_set.issubset(status_by_game)
        and all(status_by_game.get(identifier) == "clean" for identifier in candidate_set)
    )
    index_set = set()
    if played_game_index is not None and isinstance(played_game_index, pd.DataFrame) and "game_id" in played_game_index:
        index_ids = [_identifier(value) for value in _column_values(played_game_index, "game_id")]
        index_set = set(identifier for identifier in index_ids if identifier is not None)
    rollback_conflicts = bool(candidate_set & explicit_set)
    index_conflicts = bool(index_set & explicit_set)
    if table_well_formed:
        index_conflicts = index_conflicts or any(
            status == "rolled_back" and identifier in index_set
            for identifier, status in status_by_game.items()
        )
    valid = (
        game_ids_clean
        and candidate_unique
        and explicit_valid
        and candidate_statuses_clean
        and not rollback_conflicts
        and not index_conflicts
    )
    return _status(valid, "rollback_pass", "rollback_fail")


def validate_frames(
    teams,
    games,
    participants,
    series_results=None,
    played_game_index=None,
    sessions=None,
    game_sessions=None,
    game_rollback_status=None,
    rolled_back_game_ids=None,
):
    """Return sanitized statuses for normalized, in-memory tables.

    The frames must use ``team_id``; ``game_id``, ``series_id`` and
    ``winner_team_id``; and participant ``game_id`` and ``team_id`` columns.
    Optional normalized inputs are ``played_game_index`` (``game_id``),
    ``sessions`` (``session_id``, ``series_id``, ``session_valid``),
    ``game_sessions`` (``game_id``, ``session_id``), and
    ``game_rollback_status`` (``game_id``, ``rollback_status``). Explicit
    rollback IDs can be supplied separately. Optional series outcomes use
    ``series_id``, ``team_1_id``, ``team_2_id``, ``winner_team_id`` and
    ``complete``. No input values or schema details are returned.
    """

    statuses = {name: _UNVERIFIED for name in _STATUS_ORDER}
    try:
        if rolled_back_game_ids is not None and not isinstance(
            rolled_back_game_ids, (str, bytes)
        ):
            rolled_back_game_ids = list(rolled_back_game_ids)
        required = (
            (teams, {"team_id"}),
            (games, {"game_id", "series_id", "winner_team_id"}),
            (participants, {"game_id", "team_id"}),
        )
        if any(not isinstance(frame, pd.DataFrame) or not columns.issubset(frame.columns)
               for frame, columns in required):
            return statuses

        team_values = _column_values(teams, "team_id")
        game_values = _column_values(games, "game_id")
        participant_game_values = _column_values(participants, "game_id")
        participant_team_values = _column_values(participants, "team_id")
        outcome_team_values = []
        outcome_series_values = []
        if isinstance(series_results, pd.DataFrame):
            for column in ("team_1_id", "team_2_id", "winner_team_id"):
                outcome_team_values.extend(_column_values(series_results, column))
            outcome_series_values = _column_values(series_results, "series_id")

        team_id_values = (
            team_values
            + _column_values(games, "winner_team_id")
            + participant_team_values
            + outcome_team_values
        )
        game_id_values = (
            game_values
            + participant_game_values
            + _column_values(played_game_index, "game_id")
            + _column_values(game_sessions, "game_id")
            + _column_values(game_rollback_status, "game_id")
            + ([] if rolled_back_game_ids is None else list(rolled_back_game_ids))
        )
        series_id_values = (
            _column_values(games, "series_id")
            + _column_values(sessions, "series_id")
            + outcome_series_values
        )
        session_id_values = (
            _column_values(sessions, "session_id")
            + _column_values(game_sessions, "session_id")
        )
        team_ids_clean = not _has_identifier_collisions(team_id_values)
        game_ids_clean = not _has_identifier_collisions(game_id_values)
        series_ids_clean = not _has_identifier_collisions(series_id_values)
        session_ids_clean = not _has_identifier_collisions(session_id_values)
        identifiers_clean = (
            team_ids_clean and game_ids_clean and series_ids_clean and session_ids_clean
        )
        statuses["Identifier normalization"] = _status(
            identifiers_clean, "identifier_pass", "identifier_fail"
        )

        teams_unique, team_ids, _ = _unique(team_values)
        games_unique, _, game_ids = _unique(game_values)
        teams_valid = teams_unique and team_ids_clean
        games_valid = games_unique and game_ids_clean
        statuses["Team identifiers"] = _status(teams_valid, "team_pass", "team_fail")
        statuses["Game identifiers"] = _status(games_valid, "game_pass", "game_fail")

        participant_rows = {}
        extra_participant_refs = False
        valid_game_ids = set(game_ids)
        for raw_game_id, raw_team_id in zip(participant_game_values, participant_team_values):
            game_id = _identifier(raw_game_id)
            team_id = _identifier(raw_team_id)
            if game_id is None or game_id not in valid_game_ids:
                extra_participant_refs = True
                continue
            participant_rows.setdefault(game_id, []).append(team_id)

        participants_valid = not extra_participant_refs and team_ids_clean and game_ids_clean
        winners_valid = True
        game_series_valid = True
        participants_by_series = {}
        game_series = {}
        game_series_values = _column_values(games, "series_id")
        winner_values = _column_values(games, "winner_team_id")
        for game_id, raw_series_id, raw_winner_id in zip(
            game_ids, game_series_values, winner_values
        ):
            series_id = _identifier(raw_series_id)
            winner_id = _identifier(raw_winner_id)
            game_participant_ids = participant_rows.get(game_id, [])
            is_valid_pair = (
                len(game_participant_ids) == 2
                and teams_valid
                and all(team_id is not None and team_id in team_ids for team_id in game_participant_ids)
                and len(set(game_participant_ids)) == 2
            )
            if not is_valid_pair:
                participants_valid = False
            if not teams_valid or winner_id not in team_ids or not is_valid_pair or winner_id not in game_participant_ids:
                winners_valid = False
            if series_id is None or not series_ids_clean:
                game_series_valid = False
            else:
                game_series[game_id] = series_id
                if is_valid_pair:
                    pair = frozenset(game_participant_ids)
                    prior_pair = participants_by_series.setdefault(series_id, pair)
                    if prior_pair != pair:
                        game_series_valid = False
                else:
                    game_series_valid = False

        # Any participant rows not associated with a unique game are ambiguous.
        if not games_valid:
            participants_valid = False
            winners_valid = False
            game_series_valid = False
        statuses["Game participants"] = _status(
            participants_valid, "participants_pass", "participants_fail"
        )
        statuses["Winner-to-participant consistency"] = _status(
            winners_valid, "winner_pass", "winner_fail"
        )
        statuses["Game-to-series consistency"] = _status(
            game_series_valid, "game_series_pass", "game_series_fail"
        )

        if series_results is None:
            statuses["Series outcome structure"] = (
                "UNVERIFIED", _SAFE_MESSAGES["series_structure_missing"]
            )
        else:
            outcome_columns = {
                "series_id", "team_1_id", "team_2_id", "winner_team_id", "complete"
            }
            outcomes_valid = (
                isinstance(series_results, pd.DataFrame)
                and outcome_columns.issubset(series_results.columns)
            )
            if outcomes_valid:
                outcome_ids_valid, outcome_ids, normalized_outcome_ids = _unique(
                    _column_values(series_results, "series_id")
                )
                expected_series_ids = set(game_series.values())
                outcomes_valid = (
                    outcome_ids_valid
                    and bool(expected_series_ids)
                    and outcome_ids == expected_series_ids
                    and game_series_valid
                    and participants_valid
                )
                if outcomes_valid:
                    for series_id, raw_team_1, raw_team_2, raw_winner, raw_complete in zip(
                        normalized_outcome_ids,
                        _column_values(series_results, "team_1_id"),
                        _column_values(series_results, "team_2_id"),
                        _column_values(series_results, "winner_team_id"),
                        _column_values(series_results, "complete"),
                    ):
                        team_1 = _identifier(raw_team_1)
                        team_2 = _identifier(raw_team_2)
                        winner = _identifier(raw_winner)
                        complete = str(raw_complete).strip().casefold() == "true"
                        expected_pair = participants_by_series.get(series_id)
                        if (
                            not complete
                            or team_1 is None
                            or team_2 is None
                            or team_1 == team_2
                            or frozenset((team_1, team_2)) != expected_pair
                            or winner not in (team_1, team_2)
                        ):
                            outcomes_valid = False
                            break
            statuses["Series outcome structure"] = _status(
                outcomes_valid, "series_structure_pass", "series_structure_fail"
            )

        statuses["Played-game eligibility"] = _validate_played_eligibility(
            games, played_game_index, game_ids_clean
        )
        session_association_status, session_flags_status = _validate_sessions(
            games,
            sessions,
            game_sessions,
            game_ids_clean,
            session_ids_clean,
            series_ids_clean,
        )
        statuses["Session identity and associations"] = session_association_status
        statuses["Session validity flags"] = session_flags_status
        statuses["Rollback status"] = _validate_rollback(
            games,
            played_game_index,
            game_rollback_status,
            rolled_back_game_ids,
            game_ids_clean,
        )

        statuses["Source meaning and authority"] = (
            "UNVERIFIED", _SAFE_MESSAGES["authority"]
        )
        return statuses
    except Exception:
        # Do not let data-dependent exceptions disclose source details.
        return statuses


def _required_string(mapping, key):
    value = mapping.get(key)
    if not isinstance(value, str) or not value.strip():
        raise _MappingError
    return value.strip()


def _read_mapped_file(root, source):
    relative_path = _required_string(source, "file")
    path = (root / relative_path).resolve()
    if not path.is_relative_to(root.resolve()):
        raise _MappingError
    if not path.is_file():
        raise _DatasetError
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return pd.read_csv(path, dtype=object)
    except Exception as error:
        raise _DatasetError from error


def _column(frame, source, key):
    column_name = _required_string(source, key)
    if column_name not in frame.columns:
        raise _MappingError
    return frame[column_name]


def _load_optional_frame(root, mapping, role, columns):
    source = mapping.get(role)
    if source is None:
        return None
    if not isinstance(source, dict):
        raise _MappingError
    frame = _read_mapped_file(root, source)
    return pd.DataFrame({column: _column(frame, source, column) for column in columns})


def _load_frames(root, mapping):
    if not isinstance(mapping, dict):
        raise _MappingError
    team_source = mapping.get("teams")
    game_source = mapping.get("games")
    participant_source = mapping.get("participants")
    if not all(isinstance(item, dict) for item in (team_source, game_source, participant_source)):
        raise _MappingError

    team_frame = _read_mapped_file(root, team_source)
    game_frame = _read_mapped_file(root, game_source)
    participant_frame = _read_mapped_file(root, participant_source)
    teams = pd.DataFrame({"team_id": _column(team_frame, team_source, "team_id")})
    games = pd.DataFrame(
        {
            "game_id": _column(game_frame, game_source, "game_id"),
            "series_id": _column(game_frame, game_source, "series_id"),
            "winner_team_id": _column(game_frame, game_source, "winner_team_id"),
        }
    )
    participant_game_ids = _column(participant_frame, participant_source, "game_id")
    if "team_id" in participant_source:
        participants = pd.DataFrame(
            {
                "game_id": participant_game_ids,
                "team_id": _column(participant_frame, participant_source, "team_id"),
            }
        )
    else:
        participant_columns = participant_source.get("team_columns")
        if (
            not isinstance(participant_columns, list)
            or len(participant_columns) != 2
            or any(not isinstance(column, str) or column not in participant_frame.columns
                   for column in participant_columns)
        ):
            raise _MappingError
        participants = pd.concat(
            [
                pd.DataFrame({"game_id": participant_game_ids, "team_id": participant_frame[column]})
                for column in participant_columns
            ],
            ignore_index=True,
        )

    series_source = mapping.get("series_results")
    series_results = None
    if series_source is not None:
        if not isinstance(series_source, dict):
            raise _MappingError
        source_frame = _read_mapped_file(root, series_source)
        series_results = pd.DataFrame(
            {
                normalized: _column(source_frame, series_source, normalized)
                for normalized in (
                    "series_id", "team_1_id", "team_2_id", "winner_team_id", "complete"
                )
            }
        )

    played_game_index = _load_optional_frame(
        root, mapping, "played_game_index", ("game_id",)
    )
    sessions = _load_optional_frame(
        root, mapping, "sessions", ("session_id", "series_id", "session_valid")
    )
    game_sessions = _load_optional_frame(
        root, mapping, "game_sessions", ("game_id", "session_id")
    )
    game_rollback_status = _load_optional_frame(
        root, mapping, "game_rollback_status", ("game_id", "rollback_status")
    )
    rollback_source = mapping.get("rolled_back_game_ids")
    if rollback_source is None:
        rolled_back_game_ids = None
    else:
        rollback_frame = _load_optional_frame(
            root, mapping, "rolled_back_game_ids", ("game_id",)
        )
        rolled_back_game_ids = rollback_frame["game_id"].tolist()
    return (
        teams,
        games,
        participants,
        series_results,
        played_game_index,
        sessions,
        game_sessions,
        game_rollback_status,
        rolled_back_game_ids,
    )


def validate_local_dataset(dataset_root, mapping):
    """Load only explicitly mapped CSVs and return sanitized validation statuses."""

    statuses = {name: _UNVERIFIED for name in _STATUS_ORDER}
    try:
        root = Path(dataset_root).resolve()
        if not root.is_dir():
            raise _DatasetError
        frames = _load_frames(root, mapping)
    except _MappingError:
        statuses["Explicit mapping"] = ("FAIL", _SAFE_MESSAGES["mapping_fail"])
        return statuses
    except _DatasetError:
        statuses["Dataset files"] = ("FAIL", _SAFE_MESSAGES["dataset_fail"])
        return statuses
    except Exception:
        statuses["Dataset files"] = ("FAIL", _SAFE_MESSAGES["dataset_fail"])
        statuses["Explicit mapping"] = ("FAIL", _SAFE_MESSAGES["mapping_fail"])
        return statuses

    statuses["Dataset files"] = ("PASS", _SAFE_MESSAGES["dataset_pass"])
    statuses["Explicit mapping"] = ("PASS", _SAFE_MESSAGES["mapping_pass"])
    frame_statuses = validate_frames(*frames)
    statuses.update(
        {
            category: result
            for category, result in frame_statuses.items()
            if category not in {"Dataset files", "Explicit mapping"}
        }
    )
    return statuses


def _print_report(statuses, output):
    for category in _STATUS_ORDER:
        status, explanation = statuses[category]
        print(f"{category}: {status} — {explanation}", file=output)


def main():
    try:
        mapping_text = "" if sys.stdin.isatty() else sys.stdin.read()
        mapping = json.loads(mapping_text) if mapping_text.strip() else None
    except Exception:
        mapping = None

    if mapping is None:
        statuses = {name: _UNVERIFIED for name in _STATUS_ORDER}
        statuses["Explicit mapping"] = ("FAIL", _SAFE_MESSAGES["mapping_fail"])
        _print_report(statuses, sys.stdout)
        return 1

    statuses = validate_local_dataset(DEFAULT_DATASET_ROOT, mapping)
    _print_report(statuses, sys.stdout)
    return 0 if all(value[0] != "FAIL" for value in statuses.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())