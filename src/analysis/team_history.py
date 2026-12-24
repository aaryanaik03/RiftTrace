
from datetime import date, datetime

import pandas as pd
from src.data.grid_loader import load_series_index
from src.data.input_preparation import PreparedMatchInputs, _ambiguous_identifiers


def _identifier(value):
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        return None
    normalized = str(value).strip()
    return normalized or None


def _required_frame(frame, columns, name):
    if not isinstance(frame, pd.DataFrame):
        raise TypeError(f"Prepared {name} must be a pandas DataFrame.")
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"Prepared {name} is missing required columns.")


def _validate_timestamp_column(games, timestamp_column):
    if timestamp_column is None:
        return
    if timestamp_column not in games.columns:
        raise ValueError("The selected timestamp column is not present in prepared games.")

    for value in games[timestamp_column].tolist():
        try:
            if bool(pd.isna(value)):
                continue
        except (TypeError, ValueError):
            pass
        is_numpy_datetime = (
            type(value).__module__ == "numpy"
            and type(value).__name__ == "datetime64"
        )
        if not isinstance(value, (str, date, datetime)) and not is_numpy_datetime:
            raise ValueError(
                "The selected timestamp column must contain strings or datetime values."
            )


def _parse_utc_timestamps(values):
    parsed = [pd.to_datetime(value, errors="coerce", utc=True) for value in values]
    return pd.Series(parsed, index=values.index, dtype="datetime64[ns, UTC]")


def get_team_match_history_by_id(
    prepared_inputs,
    team_id,
    *,
    timestamp_column="scheduled_start",
):
    """Return prepared game history for one stable team ID.

    Team identity is matched only against explicit team IDs and game
    participants. Display names and historical names are retained as supplied
    fields but never used to establish identity. Games with unresolved IDs or
    invalid participant sets are omitted. Winner validity is not checked, so
    this is game history rather than verified match-result analytics.
    """

    if not isinstance(prepared_inputs, PreparedMatchInputs):
        raise TypeError("prepared_inputs must be PreparedMatchInputs.")
    requested_id = _identifier(team_id)
    if requested_id is None:
        raise ValueError("Please provide a non-missing team ID.")
    if timestamp_column is not None and not isinstance(timestamp_column, str):
        raise TypeError("timestamp_column must be a column name or None.")

    teams = prepared_inputs.teams
    games = prepared_inputs.games
    participants = prepared_inputs.game_participants
    _required_frame(teams, ["team_id"], "teams")
    _required_frame(games, ["game_id"], "games")
    _required_frame(participants, ["game_id", "team_id"], "game_participants")

    generated_columns = {"selected_team_id", "opponent_team_id"}
    conflicting_columns = generated_columns.intersection(games.columns)
    if conflicting_columns:
        raise ValueError(
            "Prepared games already contains reserved output columns: "
            + ", ".join(sorted(conflicting_columns))
            + "."
        )
    _validate_timestamp_column(games, timestamp_column)

    team_ids = [_identifier(value) for value in teams["team_id"].tolist()]
    team_counts = {}
    team_values = {}
    for raw_id, normalized_id in zip(teams["team_id"].tolist(), team_ids):
        if normalized_id is not None:
            team_counts[normalized_id] = team_counts.get(normalized_id, 0) + 1
            team_values.setdefault(normalized_id, raw_id)

    identifier_issues = prepared_inputs.identifier_issues
    ambiguous_team_ids = set()
    ambiguous_game_ids = set()
    if isinstance(identifier_issues, pd.DataFrame) and {
        "identifier_type", "normalized_id"
    }.issubset(identifier_issues.columns):
        for identifier_type, normalized_id in zip(
            identifier_issues["identifier_type"].tolist(),
            identifier_issues["normalized_id"].tolist(),
        ):
            if identifier_type == "team":
                normalized = _identifier(normalized_id)
                if normalized is not None:
                    ambiguous_team_ids.add(normalized)
            elif identifier_type == "game":
                normalized = _identifier(normalized_id)
                if normalized is not None:
                    ambiguous_game_ids.add(normalized)

    if team_counts.get(requested_id, 0) > 1 or requested_id in ambiguous_team_ids:
        raise ValueError("Requested team ID is ambiguous in the prepared inputs.")

    team_identity_values = [team_id, *teams["team_id"].tolist()]
    if "winner_team_id" in games.columns:
        team_identity_values.extend(games["winner_team_id"].tolist())
    team_identity_values.extend(participants["team_id"].tolist())
    if requested_id in _ambiguous_identifiers(team_identity_values):
        raise ValueError("Requested team ID is ambiguous in the prepared inputs.")

    if requested_id not in team_values:
        return _empty_history(games, timestamp_column)

    known_team_ids = {
        identifier
        for identifier, count in team_counts.items()
        if count == 1 and identifier not in ambiguous_team_ids
    }
    game_ids = [_identifier(value) for value in games["game_id"].tolist()]
    game_counts = {}
    for identifier in game_ids:
        if identifier is not None:
            game_counts[identifier] = game_counts.get(identifier, 0) + 1

    participant_groups = {}
    for raw_game_id, raw_team_id in zip(
        participants["game_id"].tolist(), participants["team_id"].tolist()
    ):
        game_id = _identifier(raw_game_id)
        if game_id is not None:
            participant_groups.setdefault(game_id, []).append(
                (raw_team_id, _identifier(raw_team_id))
            )

    selected_positions = []
    selected_team_values = []
    opponent_values = []
    for position, game_id in enumerate(game_ids):
        if (
            game_id is None
            or game_counts.get(game_id) != 1
            or game_id in ambiguous_game_ids
        ):
            continue
        group = participant_groups.get(game_id, [])
        if len(group) != 2:
            continue
        raw_participant_ids = [item[0] for item in group]
        normalized_participant_ids = [item[1] for item in group]
        if (
            any(identifier is None for identifier in normalized_participant_ids)
            or len(set(normalized_participant_ids)) != 2
            or any(identifier not in known_team_ids for identifier in normalized_participant_ids)
        ):
            continue
        if requested_id not in normalized_participant_ids:
            continue

        opponent_position = 1 if normalized_participant_ids[0] == requested_id else 0
        selected_positions.append(position)
        selected_team_values.append(team_values[requested_id])
        opponent_values.append(raw_participant_ids[opponent_position])

    history = games.iloc[selected_positions].copy().reset_index(drop=True)
    history["selected_team_id"] = pd.Series(selected_team_values, dtype=object)
    history["opponent_team_id"] = pd.Series(opponent_values, dtype=object)
    if timestamp_column is not None:
        history[timestamp_column] = _parse_utc_timestamps(history[timestamp_column])
        history = history.sort_values(
            timestamp_column,
            ascending=False,
            na_position="last",
            kind="mergesort",
        ).reset_index(drop=True)
    return history


def _empty_history(games, timestamp_column):
    history = games.iloc[0:0].copy()
    history["selected_team_id"] = pd.Series(dtype=object)
    history["opponent_team_id"] = pd.Series(dtype=object)
    if timestamp_column is not None:
        history[timestamp_column] = _parse_utc_timestamps(history[timestamp_column])
    return history


def get_team_match_history(team_name):
    """Legacy, unverified name-based lookup retained for dashboard compatibility."""

    if not team_name or not team_name.strip():
        raise ValueError("Please provide a team name.")

    series = load_series_index()

    team_matches = series[
        series["teams"].str.contains(
            team_name.strip(),
            case=False,
            na=False,
            regex=False
        )
    ].copy()

    if team_matches.empty:
        return team_matches

    team_matches["scheduled_start"] = pd.to_datetime(
        team_matches["scheduled_start"],
        errors="coerce",
        utc=True
    )

    return team_matches.sort_values(
        "scheduled_start",
        ascending=False
    ).reset_index(drop=True)


def get_team_summary(team_name):
    """Return basic totals from the legacy name-based lookup."""

    matches = get_team_match_history(team_name)

    if matches.empty:
        return {
            "team": team_name,
            "matches_found": 0,
            "events": 0
        }

    return {
        "team": team_name,
        "matches_found": len(matches),
        "events": matches["event"].nunique()
    }
