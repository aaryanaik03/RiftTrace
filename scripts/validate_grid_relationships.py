"""Validate explicitly mapped GRID relationships without revealing source data.

Run with a private JSON mapping piped to standard input. The mapping describes
CSV paths relative to the sibling dataset and the source column serving each
normalized role. It is read only in memory and never printed or written. The
validator reports structural consistency only; it cannot prove that a chosen
source column has the claimed meaning.

The mapping keys are ``teams`` (``file``, ``team_id``), ``games`` (``file``,
``game_id``, ``series_id``, ``winner_team_id``), and ``participants`` (``file``,
``game_id`` plus either ``team_id`` for long form or ``team_columns`` with two
fields for wide form). An optional ``series_results`` mapping has ``file``,
``series_id``, ``team_1_id``, ``team_2_id``, ``winner_team_id`` and ``complete``.
All field values are selected privately by the local operator.
"""

import json
import sys
import warnings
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


def validate_frames(teams, games, participants, series_results=None):
    """Return sanitized statuses for normalized, in-memory tables.

    The frames must use ``team_id``; ``game_id``, ``series_id`` and
    ``winner_team_id``; and participant ``game_id`` and ``team_id`` columns.
    Optional series outcomes use ``series_id``, ``team_1_id``, ``team_2_id``,
    ``winner_team_id`` and ``complete``. No input values or schema details are
    returned.
    """

    statuses = {name: _UNVERIFIED for name in _STATUS_ORDER}
    try:
        required = (
            (teams, {"team_id"}),
            (games, {"game_id", "series_id", "winner_team_id"}),
            (participants, {"game_id", "team_id"}),
        )
        if any(not isinstance(frame, pd.DataFrame) or not columns.issubset(frame.columns)
               for frame, columns in required):
            return statuses

        teams_valid, team_ids, _ = _unique(teams["team_id"].tolist())
        games_valid, _, game_ids = _unique(games["game_id"].tolist())
        statuses["Team identifiers"] = _status(teams_valid, "team_pass", "team_fail")
        statuses["Game identifiers"] = _status(games_valid, "game_pass", "game_fail")

        participant_rows = {}
        extra_participant_refs = False
        valid_game_ids = set(game_ids)
        for _, row in participants.iterrows():
            game_id = _identifier(row["game_id"])
            team_id = _identifier(row["team_id"])
            if game_id is None or game_id not in valid_game_ids:
                extra_participant_refs = True
                continue
            participant_rows.setdefault(game_id, []).append(team_id)

        participants_valid = not extra_participant_refs
        winners_valid = True
        game_series_valid = True
        participants_by_series = {}
        game_series = {}
        for game_id, (_, row) in zip(game_ids, games.iterrows()):
            series_id = _identifier(row["series_id"])
            winner_id = _identifier(row["winner_team_id"])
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
            if series_id is None:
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
                    series_results["series_id"].tolist()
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
                    for series_id, (_, row) in zip(
                        normalized_outcome_ids, series_results.iterrows()
                    ):
                        team_1 = _identifier(row["team_1_id"])
                        team_2 = _identifier(row["team_2_id"])
                        winner = _identifier(row["winner_team_id"])
                        complete = str(row["complete"]).strip().casefold() == "true"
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
    return teams, games, participants, series_results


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