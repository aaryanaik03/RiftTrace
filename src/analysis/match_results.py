"""Conservative team-level game and series result analytics."""

import pandas as pd


RESULT_COLUMNS = [
    "team_id",
    "games_played",
    "game_wins",
    "game_losses",
    "game_win_rate",
    "matches_played",
    "series_wins",
    "series_losses",
    "series_win_rate",
]


def _identifier(value):
    """Return a comparable identifier, or None for a missing value."""

    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        return None

    identifier = str(value).strip()
    return identifier or None


def _require_columns(frame, required_columns, name):
    if not isinstance(frame, pd.DataFrame):
        raise TypeError(f"{name} must be a pandas DataFrame.")

    missing_columns = [
        column for column in required_columns if column not in frame.columns
    ]
    if missing_columns:
        raise ValueError(
            f"{name} is missing required columns: {', '.join(missing_columns)}"
        )


def _is_complete(value):
    return str(value).strip().casefold() == "true"


def _unique_identifiers(values):
    """Return unique valid identifiers, their original values, and duplicates."""

    counts = {}
    original_values = {}
    order = []

    for value in values:
        identifier = _identifier(value)
        if identifier is None:
            continue

        if identifier not in counts:
            counts[identifier] = 0
            original_values[identifier] = value
            order.append(identifier)
        counts[identifier] += 1

    unique_ids = [identifier for identifier in order if counts[identifier] == 1]
    duplicate_ids = {
        identifier for identifier, count in counts.items() if count > 1
    }
    return unique_ids, original_values, duplicate_ids


def calculate_team_match_results(
    teams,
    games,
    game_participants,
    series_results=None,
):
    """Calculate team game results and, when verifiable, series results.

    Inputs use normalized, explicit relationships rather than inferred names:

    * ``teams`` has a ``team_id`` column.
    * ``games`` has ``game_id``, ``series_id``, and ``winner_team_id`` columns.
    * ``game_participants`` has one row per game participant with ``game_id``
      and ``team_id`` columns. Every counted game must have exactly two
      distinct, known participants.
    * ``series_results`` is optional. When supplied, it has ``series_id``,
      ``team_1_id``, ``team_2_id``, ``winner_team_id``, and ``complete``
      columns. Only complete outcomes whose participants match the game
      participants for that series are counted. Series metrics are exposed only
      when every game has a series identifier and every observed series has one
      accepted result.

    Identifiers are compared as stripped strings. Duplicate identifiers in
    the team catalog, duplicate game IDs, invalid references, ambiguous
    participation, and winners outside the participant pair are excluded.
    Missing series outcomes are represented by NaN series metrics; game wins
    are never treated as series wins.
    """

    _require_columns(teams, ["team_id"], "teams")
    _require_columns(
        games,
        ["game_id", "series_id", "winner_team_id"],
        "games",
    )
    _require_columns(
        game_participants,
        ["game_id", "team_id"],
        "game_participants",
    )
    if series_results is not None:
        _require_columns(
            series_results,
            [
                "series_id",
                "team_1_id",
                "team_2_id",
                "winner_team_id",
                "complete",
            ],
            "series_results",
        )

    team_ids, original_team_ids, _ = _unique_identifiers(teams["team_id"])
    valid_team_ids = set(team_ids)

    team_metrics = {
        team_id: {
            "games_played": 0,
            "game_wins": 0,
            "matches_played": 0,
            "series_wins": 0,
        }
        for team_id in team_ids
    }

    participant_map = {}
    for raw_game_id, raw_team_id in zip(
        game_participants["game_id"].tolist(),
        game_participants["team_id"].tolist(),
    ):
        game_id = _identifier(raw_game_id)
        if game_id is not None:
            participant_map.setdefault(game_id, []).append(
                _identifier(raw_team_id)
            )

    game_rows = []
    game_id_counts = {}
    for raw_game_id, raw_series_id, raw_winner_id in zip(
        games["game_id"].tolist(),
        games["series_id"].tolist(),
        games["winner_team_id"].tolist(),
    ):
        game_id = _identifier(raw_game_id)
        series_id = _identifier(raw_series_id)
        record = {
            "game_id": game_id,
            "series_id": series_id,
            "winner_id": _identifier(raw_winner_id),
        }
        game_rows.append(record)
        if game_id is not None:
            game_id_counts[game_id] = game_id_counts.get(game_id, 0) + 1

    game_results = []
    series_game_participants = {}
    invalid_series_ids = set()
    expected_series_ids = set()
    series_mapping_complete = True

    for game in game_rows:
        game_id = game["game_id"]
        series_id = game["series_id"]
        if series_id is None:
            series_mapping_complete = False
        else:
            expected_series_ids.add(series_id)

        if game_id is None:
            series_mapping_complete = False
            if series_id is not None:
                invalid_series_ids.add(series_id)
            continue

        if game_id_counts[game_id] != 1:
            series_mapping_complete = False
            if series_id is not None:
                invalid_series_ids.add(series_id)
            continue

        participant_ids = participant_map.get(game_id, [])
        participants_valid = (
            len(participant_ids) == 2
            and all(team_id in valid_team_ids for team_id in participant_ids)
            and len(set(participant_ids)) == 2
        )

        if series_id is not None:
            if participants_valid:
                series_game_participants.setdefault(series_id, set()).update(
                    participant_ids
                )
            else:
                invalid_series_ids.add(series_id)

        winner_id = game["winner_id"]
        if (
            participants_valid
            and winner_id in valid_team_ids
            and winner_id in participant_ids
        ):
            game_results.append((participant_ids, winner_id))

    for participant_ids, winner_id in game_results:
        for team_id in participant_ids:
            team_metrics[team_id]["games_played"] += 1
        team_metrics[winner_id]["game_wins"] += 1

    accepted_series = []
    if series_results is not None:
        series_ids, _, duplicate_series_ids = _unique_identifiers(
            series_results["series_id"]
        )
        duplicate_series_ids.update(
            series_id
            for series_id in expected_series_ids
            if series_id not in series_ids
        )
        accepted_series_ids = set()

        series_result_values = zip(
            series_results["series_id"].tolist(),
            series_results["team_1_id"].tolist(),
            series_results["team_2_id"].tolist(),
            series_results["winner_team_id"].tolist(),
            series_results["complete"].tolist(),
        )
        for (
            raw_series_id,
            raw_team_1_id,
            raw_team_2_id,
            raw_winner_id,
            complete,
        ) in series_result_values:
            series_id = _identifier(raw_series_id)
            if (
                series_id is None
                or series_id not in expected_series_ids
                or series_id in duplicate_series_ids
                or series_id in invalid_series_ids
                or not _is_complete(complete)
            ):
                continue

            team_1_id = _identifier(raw_team_1_id)
            team_2_id = _identifier(raw_team_2_id)
            winner_id = _identifier(raw_winner_id)
            if (
                team_1_id not in valid_team_ids
                or team_2_id not in valid_team_ids
                or team_1_id == team_2_id
                or winner_id not in (team_1_id, team_2_id)
            ):
                continue

            participants = {team_1_id, team_2_id}
            if series_game_participants.get(series_id) != participants:
                continue

            accepted_series.append((participants, winner_id))
            accepted_series_ids.add(series_id)

        series_metrics_available = (
            bool(expected_series_ids)
            and series_mapping_complete
            and accepted_series_ids == expected_series_ids
        )
    else:
        series_metrics_available = False

    if series_metrics_available:
        for participants, winner_id in accepted_series:
            for team_id in participants:
                team_metrics[team_id]["matches_played"] += 1
            team_metrics[winner_id]["series_wins"] += 1

    rows = []
    for team_id in team_ids:
        metrics = team_metrics[team_id]
        games_played = metrics["games_played"]
        game_wins = metrics["game_wins"]
        row = {
            "team_id": original_team_ids[team_id],
            "games_played": games_played,
            "game_wins": game_wins,
            "game_losses": games_played - game_wins,
            "game_win_rate": (
                game_wins / games_played if games_played else float("nan")
            ),
        }

        if series_metrics_available:
            matches_played = metrics["matches_played"]
            series_wins = metrics["series_wins"]
            row.update(
                {
                    "matches_played": matches_played,
                    "series_wins": series_wins,
                    "series_losses": matches_played - series_wins,
                    "series_win_rate": (
                        series_wins / matches_played
                        if matches_played
                        else float("nan")
                    ),
                }
            )
        else:
            row.update(
                {
                    "matches_played": float("nan"),
                    "series_wins": float("nan"),
                    "series_losses": float("nan"),
                    "series_win_rate": float("nan"),
                }
            )

        rows.append(row)

    return pd.DataFrame(rows, columns=RESULT_COLUMNS)