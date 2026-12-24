from dataclasses import replace

import pandas as pd
import pytest

from src.analysis.team_history import get_team_match_history_by_id
from src.data.input_preparation import prepare_match_inputs


def _prepared_history_inputs(
    *,
    session_policy="include_all",
    teams=None,
    games=None,
    participants=None,
):
    teams = teams if teams is not None else pd.DataFrame(
        {
            "team_id": ["team-1", "team-2", "team-3", "team-4"],
            "broadcast_name": ["Shared", "Shared", "North", "North Academy"],
            "historical_names": [
                ["Old Shared", "Earlier Club"],
                [],
                [],
                [],
            ],
        }
    )
    games = games if games is not None else pd.DataFrame(
        {
            "game_id": ["game-1", "game-2", "game-3"],
            "series_id": ["series-1", "series-2", "series-3"],
            "winner_team_id": ["team-1", "team-2", "team-1"],
            "scheduled_start": [
                "2026-04-03T10:00:00-04:00",
                "2026-04-02T10:00:00Z",
                "2026-04-01T10:00:00Z",
            ],
            "broadcast_teams": [
                "Shared vs North",
                "Shared vs North Academy",
                "Old Shared vs North Academy",
            ],
        }
    )
    participants = participants if participants is not None else pd.DataFrame(
        {
            "game_id": ["game-1", "game-1", "game-2", "game-2", "game-3", "game-3"],
            "team_id": ["team-1", "team-3", "team-2", "team-4", "team-1", "team-4"],
        }
    )
    session_rows = games[["series_id"]].drop_duplicates().reset_index(drop=True)
    session_rows["session_id"] = [f"session-{index + 1}" for index in range(len(session_rows))]
    session_rows["session_valid"] = [True, False, True][:len(session_rows)]
    game_sessions = games[["game_id", "series_id"]].merge(
        session_rows[["series_id", "session_id"]], on="series_id", how="left"
    )[["game_id", "session_id"]]
    rollback_status = pd.DataFrame(
        {"game_id": games["game_id"].tolist(), "rollback_status": ["clean"] * len(games)}
    )
    prepared = prepare_match_inputs(
        teams=teams,
        games=games,
        game_participants=participants,
        played_game_index=pd.DataFrame({"game_id": games["game_id"].tolist()}),
        events=pd.DataFrame(columns=["event_scope", "game_id", "series_id"]),
        sessions=session_rows,
        game_sessions=game_sessions,
        game_rollback_status=rollback_status,
        session_policy=session_policy,
        timestamp_columns=("scheduled_start",),
    )
    return prepared


def test_history_uses_exact_team_ids_not_identical_or_similar_display_names():
    prepared = _prepared_history_inputs()

    team_one = get_team_match_history_by_id(prepared, "team-1")
    team_two = get_team_match_history_by_id(prepared, "team-2")
    team_three = get_team_match_history_by_id(prepared, "team-3")

    assert team_one["game_id"].tolist() == ["game-1", "game-3"]
    assert team_two["game_id"].tolist() == ["game-2"]
    assert team_three["game_id"].tolist() == ["game-1"]
    assert team_one["opponent_team_id"].tolist() == ["team-3", "team-4"]
    assert team_one["broadcast_teams"].tolist() == [
        "Shared vs North",
        "Old Shared vs North Academy",
    ]


def test_multiple_historical_names_do_not_change_stable_team_identity():
    prepared = _prepared_history_inputs()

    history = get_team_match_history_by_id(prepared, "team-1")

    assert prepared.teams.loc[0, "historical_names"] == ["Old Shared", "Earlier Club"]
    assert history["game_id"].tolist() == ["game-1", "game-3"]


@pytest.mark.parametrize("team_id", [None, pd.NA, "", "   "])
def test_missing_requested_team_id_is_rejected(team_id):
    with pytest.raises(ValueError, match="non-missing team ID"):
        get_team_match_history_by_id(_prepared_history_inputs(), team_id)


def test_unknown_team_id_returns_empty_history_with_expected_columns():
    history = get_team_match_history_by_id(_prepared_history_inputs(), "unknown-team")

    assert history.empty
    assert {"game_id", "selected_team_id", "opponent_team_id"}.issubset(history.columns)


def test_missing_catalog_team_id_cannot_be_a_valid_participant():
    teams = pd.DataFrame({"team_id": ["team-1", pd.NA], "broadcast_name": ["Shared", "Shared"]})
    games = pd.DataFrame(
        {
            "game_id": ["game-1"],
            "series_id": ["series-1"],
            "winner_team_id": ["team-1"],
            "scheduled_start": ["2026-04-03T10:00:00Z"],
        }
    )
    participants = pd.DataFrame(
        {"game_id": ["game-1", "game-1"], "team_id": ["team-1", pd.NA]}
    )
    prepared = _prepared_history_inputs(teams=teams, games=games, participants=participants)

    assert get_team_match_history_by_id(prepared, "team-1").empty


def test_duplicate_team_ids_are_rejected_as_ambiguous():
    teams = pd.DataFrame(
        {"team_id": ["duplicate", "duplicate", "opponent"], "broadcast_name": ["Same", "Same", "Other"]}
    )
    games = pd.DataFrame(
        {
            "game_id": ["game-1"],
            "series_id": ["series-1"],
            "winner_team_id": ["duplicate"],
            "scheduled_start": ["2026-04-03T10:00:00Z"],
        }
    )
    participants = pd.DataFrame(
        {"game_id": ["game-1", "game-1"], "team_id": ["duplicate", "opponent"]}
    )
    prepared = _prepared_history_inputs(teams=teams, games=games, participants=participants)

    with pytest.raises(ValueError, match="ambiguous"):
        get_team_match_history_by_id(prepared, "duplicate")


def test_preparation_flags_ambiguous_numeric_team_aliases():
    teams = pd.DataFrame({"team_id": [1, "1", "opponent"]})
    games = pd.DataFrame(
        {
            "game_id": ["game-1"],
            "series_id": ["series-1"],
            "winner_team_id": [1],
            "scheduled_start": ["2026-04-03T10:00:00Z"],
        }
    )
    participants = pd.DataFrame(
        {"game_id": ["game-1", "game-1"], "team_id": [1, "opponent"]}
    )
    prepared = _prepared_history_inputs(teams=teams, games=games, participants=participants)

    with pytest.raises(ValueError, match="ambiguous"):
        get_team_match_history_by_id(prepared, 1)


@pytest.mark.parametrize(
    ("catalog_id", "requested_id"),
    [(42, "42"), ("42", 42)],
)
def test_caller_id_representation_collisions_are_rejected(catalog_id, requested_id):
    teams = pd.DataFrame({"team_id": [catalog_id, "opponent"]})
    games = pd.DataFrame(
        {
            "game_id": ["game-1"],
            "series_id": ["series-1"],
            "winner_team_id": [catalog_id],
            "scheduled_start": ["2026-04-03T10:00:00Z"],
        }
    )
    participants = pd.DataFrame(
        {"game_id": ["game-1", "game-1"], "team_id": [catalog_id, "opponent"]}
    )
    prepared = _prepared_history_inputs(teams=teams, games=games, participants=participants)

    with pytest.raises(ValueError, match="ambiguous"):
        get_team_match_history_by_id(prepared, requested_id)


def test_leading_zero_caller_id_is_not_merged_with_catalog_id():
    teams = pd.DataFrame({"team_id": ["42", "opponent"]})
    games = pd.DataFrame(
        {
            "game_id": ["game-1"],
            "series_id": ["series-1"],
            "winner_team_id": ["42"],
            "scheduled_start": ["2026-04-03T10:00:00Z"],
        }
    )
    participants = pd.DataFrame(
        {"game_id": ["game-1", "game-1"], "team_id": ["42", "opponent"]}
    )
    prepared = _prepared_history_inputs(teams=teams, games=games, participants=participants)

    with pytest.raises(ValueError, match="ambiguous"):
        get_team_match_history_by_id(prepared, "042")


def test_invalid_original_participant_set_is_not_returned_as_history():
    participants = pd.DataFrame(
        {
            "game_id": ["game-1", "game-1", "game-1", "game-2", "game-2", "game-3", "game-3"],
            "team_id": [
                "team-1", "team-3", "unknown-team",
                "team-2", "team-4",
                "team-1", None,
            ],
        }
    )
    prepared = _prepared_history_inputs(participants=participants)

    history = get_team_match_history_by_id(prepared, "team-1")

    assert history.empty
    assert set(prepared.excluded_participants["game_id"]) == {"game-1", "game-3"}


def test_empty_prepared_inputs_return_empty_history():
    empty_teams = pd.DataFrame({"team_id": pd.Series(dtype="object")})
    empty_games = pd.DataFrame(
        {
            "game_id": pd.Series(dtype="object"),
            "series_id": pd.Series(dtype="object"),
            "winner_team_id": pd.Series(dtype="object"),
            "scheduled_start": pd.Series(dtype="object"),
        }
    )
    prepared = _prepared_history_inputs(
        teams=empty_teams,
        games=empty_games,
        participants=pd.DataFrame(
            {"game_id": pd.Series(dtype="object"), "team_id": pd.Series(dtype="object")}
        ),
    )

    history = get_team_match_history_by_id(prepared, "unknown-team")

    assert history.empty
    assert history["scheduled_start"].dt.tz is not None
    assert str(history["scheduled_start"].dt.tz) == "UTC"


def test_history_sorts_supplied_timestamps_in_utc_and_retains_session_flags():
    prepared = _prepared_history_inputs(session_policy="include_all")

    history = get_team_match_history_by_id(prepared, "team-1")

    assert history["game_id"].tolist() == ["game-1", "game-3"]
    assert history["scheduled_start"].dt.tz is not None
    assert str(history["scheduled_start"].dt.tz) == "UTC"
    assert history["session_valid"].tolist() == [True, True]


def test_timestamp_sort_is_stable_for_aware_naive_ties_and_puts_invalid_last():
    prepared = _prepared_history_inputs()
    games = prepared.games.copy()
    games["scheduled_start"] = pd.Series(
        [
            "2026-04-03T10:00:00-04:00",
            "not-a-timestamp",
            "2026-04-03T14:00:00",
        ],
        dtype=object,
    )
    participants = prepared.game_participants.copy()
    participants.loc[participants["game_id"] == "game-2", "team_id"] = [
        "team-1", "team-4"
    ]
    prepared = replace(prepared, games=games, game_participants=participants)

    history = get_team_match_history_by_id(prepared, "team-1")

    assert history["game_id"].tolist() == ["game-1", "game-3", "game-2"]
    assert history.loc[0, "scheduled_start"] == pd.Timestamp("2026-04-03T14:00:00Z")
    assert history.loc[1, "scheduled_start"] == pd.Timestamp("2026-04-03T14:00:00Z")
    assert pd.isna(history.loc[2, "scheduled_start"])


def test_selected_timestamp_column_must_exist_and_contain_timestamp_like_values():
    prepared = _prepared_history_inputs()

    with pytest.raises(ValueError, match="timestamp column"):
        get_team_match_history_by_id(prepared, "team-1", timestamp_column="unknown_time")

    games = prepared.games.copy()
    games["scheduled_start"] = [1, 2, 3]
    prepared_with_numbers = replace(prepared, games=games)
    with pytest.raises(ValueError, match="timestamp column"):
        get_team_match_history_by_id(prepared_with_numbers, "team-1")


def test_output_columns_cannot_overwrite_prepared_game_columns():
    prepared = _prepared_history_inputs()
    games = prepared.games.copy()
    games["selected_team_id"] = "preexisting"
    prepared = replace(prepared, games=games)

    with pytest.raises(ValueError, match="output columns"):
        get_team_match_history_by_id(prepared, "team-1")


def test_duplicate_game_ids_are_omitted_at_history_boundary():
    prepared = _prepared_history_inputs()
    games = pd.concat([prepared.games, prepared.games.iloc[[0]]], ignore_index=True)
    prepared = replace(prepared, games=games)

    history = get_team_match_history_by_id(prepared, "team-1")

    assert history["game_id"].tolist() == ["game-3"]


def test_unknown_session_flag_is_preserved_in_include_all_history():
    prepared = _prepared_history_inputs(session_policy="include_all")
    games = prepared.games.copy()
    games.loc[games["game_id"] == "game-1", "session_valid"] = pd.NA
    prepared = replace(prepared, games=games)

    history = get_team_match_history_by_id(prepared, "team-1")

    game_one = history.loc[history["game_id"] == "game-1", "session_valid"].iloc[0]
    assert pd.isna(game_one)


def test_invalid_winner_does_not_exclude_otherwise_eligible_game_history():
    prepared = _prepared_history_inputs()
    games = prepared.games.copy()
    games.loc[games["game_id"] == "game-1", "winner_team_id"] = pd.NA
    prepared = replace(prepared, games=games)

    history = get_team_match_history_by_id(prepared, "team-1")

    assert history["game_id"].tolist() == ["game-1", "game-3"]


def test_session_validity_policy_is_respected_by_preparation():
    include_all = _prepared_history_inputs(session_policy="include_all")
    valid_only = _prepared_history_inputs(session_policy="valid_only")

    all_history = get_team_match_history_by_id(include_all, "team-2")
    valid_history = get_team_match_history_by_id(valid_only, "team-2")

    assert all_history["game_id"].tolist() == ["game-2"]
    assert all_history["session_valid"].tolist() == [False]
    assert valid_history.empty


def test_ids_that_differ_only_by_format_are_not_merged():
    teams = pd.DataFrame({"team_id": ["team-1", "team-2", "team-3", "team-4"]})
    games = pd.DataFrame(
        {
            "game_id": ["game-1", "game-2", "game-3"],
            "series_id": ["series-1", "series-2", "series-3"],
            "winner_team_id": ["team-1", "team-2", "team-1"],
            "scheduled_start": [
                "2026-04-03T00:00:00Z",
                "2026-04-02T00:00:00Z",
                "2026-04-01T00:00:00Z",
            ],
        }
    )
    participants = pd.DataFrame(
        {
            "game_id": ["game-1", "game-1", "game-2", "game-2", "game-3", "game-3"],
            "team_id": ["team-1", "team-3", "team-2", "team-4", "team-1", "team-4"],
        }
    )
    prepared = _prepared_history_inputs(teams=teams, games=games, participants=participants)

    assert get_team_match_history_by_id(prepared, "team-01").empty
    assert get_team_match_history_by_id(prepared, "team-1")["game_id"].tolist() == [
        "game-1", "game-3"
    ]