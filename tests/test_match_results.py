import math

import pandas as pd
import pytest

from src.analysis.match_results import calculate_team_match_results


def _teams(team_ids=("A", "B", "C")):
    return pd.DataFrame({"team_id": team_ids})


def _games(rows):
    return pd.DataFrame(
        rows,
        columns=["game_id", "series_id", "winner_team_id"],
    )


def _participants(rows):
    return pd.DataFrame(rows, columns=["game_id", "team_id"])


def _series_results(rows):
    return pd.DataFrame(
        rows,
        columns=[
            "series_id",
            "team_1_id",
            "team_2_id",
            "winner_team_id",
            "complete",
        ],
    )


def _team_result(results, team_id):
    return results.loc[results["team_id"] == team_id].iloc[0]


def test_counts_games_and_one_verified_result_for_a_multi_game_series():
    results = calculate_team_match_results(
        _teams(),
        _games(
            [
                ("g1", "s1", "A"),
                ("g2", "s1", "B"),
            ]
        ),
        _participants(
            [
                ("g1", "A"),
                ("g1", "B"),
                ("g2", "A"),
                ("g2", "B"),
            ]
        ),
        _series_results([("s1", "A", "B", "B", True)]),
    ).set_index("team_id")

    assert results.loc["A", "games_played"] == 2
    assert results.loc["A", "game_wins"] == 1
    assert results.loc["A", "game_losses"] == 1
    assert results.loc["A", "game_win_rate"] == 0.5
    assert results.loc["A", "matches_played"] == 1
    assert results.loc["A", "series_losses"] == 1
    assert results.loc["B", "series_wins"] == 1
    assert results.loc["B", "series_win_rate"] == 1.0
    assert results.loc["C", "games_played"] == 0
    assert math.isnan(results.loc["C", "game_win_rate"])
    assert results.loc["C", "matches_played"] == 0
    assert math.isnan(results.loc["C", "series_win_rate"])


def test_mixed_numeric_identifiers_match_without_row_iteration_coercion():
    teams = pd.DataFrame({"team_id": pd.Series([10, 11], dtype="int64")})
    games = pd.DataFrame(
        {
            "game_id": pd.Series([7], dtype="int64"),
            "series_id": pd.Series([2.5], dtype="float64"),
            "winner_team_id": pd.Series([10], dtype="int64"),
        }
    )
    participants = pd.DataFrame(
        {
            "game_id": pd.Series([7, 7], dtype="int64"),
            "team_id": pd.Series([10, 11], dtype="int64"),
        }
    )
    series_results = pd.DataFrame(
        {
            "series_id": pd.Series([2.5], dtype="float64"),
            "team_1_id": pd.Series([10], dtype="int64"),
            "team_2_id": pd.Series([11], dtype="int64"),
            "winner_team_id": pd.Series([10], dtype="int64"),
            "complete": [True],
        }
    )

    results = calculate_team_match_results(
        teams, games, participants, series_results
    ).set_index("team_id")

    assert results.loc[10, "games_played"] == 1
    assert results.loc[10, "game_wins"] == 1
    assert results.loc[11, "game_losses"] == 1
    assert results.loc[10, "matches_played"] == 1
    assert results.loc[10, "series_wins"] == 1
    assert results.loc[11, "series_losses"] == 1


def test_excludes_missing_invalid_ambiguous_and_duplicate_game_records():
    teams = _teams(("A", "B", "duplicate", "duplicate"))
    games = _games(
        [
            ("valid", "s1", "A"),
            ("not-a-participant", "s2", "C"),
            (None, "s3", "A"),
            ("repeated", "s4", "A"),
            ("repeated", "s4", "B"),
            ("duplicate-team", "s5", "duplicate"),
            ("missing-winner", "s6", None),
        ]
    )
    participants = _participants(
        [
            ("valid", "A"),
            ("valid", "B"),
            ("not-a-participant", "A"),
            ("not-a-participant", "B"),
            ("repeated", "A"),
            ("repeated", "B"),
            ("duplicate-team", "duplicate"),
            ("duplicate-team", "B"),
            ("missing-winner", "A"),
            ("missing-winner", "B"),
        ]
    )

    results = calculate_team_match_results(teams, games, participants)
    assert results["team_id"].tolist() == ["A", "B"]
    assert _team_result(results, "A")["games_played"] == 1
    assert _team_result(results, "B")["games_played"] == 1
    assert results["matches_played"].isna().all()


def test_excludes_games_with_duplicate_or_unknown_participants():
    results = calculate_team_match_results(
        _teams(),
        _games(
            [
                ("duplicate-participant", "s1", "A"),
                ("unknown-participant", "s2", "A"),
            ]
        ),
        _participants(
            [
                ("duplicate-participant", "A"),
                ("duplicate-participant", "A"),
                ("unknown-participant", "A"),
                ("unknown-participant", "unlisted"),
            ]
        ),
    )

    assert results["games_played"].sum() == 0


def test_series_results_require_complete_matching_and_unique_records():
    results = calculate_team_match_results(
        _teams(),
        _games(
            [
                ("g1", "s1", "A"),
                ("g2", "s2", "B"),
                ("g3", "s3", "A"),
            ]
        ),
        _participants(
            [
                ("g1", "A"),
                ("g1", "B"),
                ("g2", "A"),
                ("g2", "B"),
                ("g3", "A"),
                ("g3", "B"),
            ]
        ),
        _series_results(
            [
                ("s1", "A", "B", "A", False),
                ("s2", "A", "C", "A", True),
                ("s3", "A", "B", "C", True),
                ("s3", "A", "B", "A", True),
            ]
        ),
    )

    assert results["matches_played"].isna().all()
    assert results["series_wins"].isna().all()


def test_partial_series_outcomes_do_not_report_totals_as_complete():
    results = calculate_team_match_results(
        _teams(),
        _games(
            [
                ("g1", "s1", "A"),
                ("g2", "s2", "B"),
            ]
        ),
        _participants(
            [
                ("g1", "A"),
                ("g1", "B"),
                ("g2", "A"),
                ("g2", "B"),
            ]
        ),
        _series_results([("s1", "A", "B", "A", True)]),
    )

    assert results["matches_played"].isna().all()
    assert results["series_wins"].isna().all()


def test_missing_game_series_link_disables_only_series_metrics():
    results = calculate_team_match_results(
        _teams(("A", "B")),
        _games(
            [
                ("g1", "s1", "A"),
                ("g2", None, "B"),
            ]
        ),
        _participants(
            [
                ("g1", "A"),
                ("g1", "B"),
                ("g2", "A"),
                ("g2", "B"),
            ]
        ),
        _series_results([("s1", "A", "B", "A", True)]),
    )

    assert results["games_played"].tolist() == [2, 2]
    assert results["game_wins"].tolist() == [1, 1]
    assert results["matches_played"].isna().all()


def test_empty_inputs_return_a_stable_empty_result():
    results = calculate_team_match_results(
        _teams(()),
        _games([]),
        _participants([]),
    )

    assert results.empty
    assert results.columns.tolist() == [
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


def test_missing_canonical_input_columns_are_rejected():
    with pytest.raises(ValueError, match="game_id"):
        calculate_team_match_results(
            _teams(),
            pd.DataFrame({"series_id": ["s1"]}),
            _participants([]),
        )