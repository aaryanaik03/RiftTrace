import io

import pandas as pd

from scripts.validate_grid_relationships import (
    _print_report,
    validate_frames,
    validate_local_dataset,
)


def _tables(
    team_ids=("A", "B"),
    games=(("g1", "s1", "A"),),
    participants=(("g1", "A"), ("g1", "B")),
):
    return (
        pd.DataFrame({"team_id": list(team_ids)}),
        pd.DataFrame(games, columns=["game_id", "series_id", "winner_team_id"]),
        pd.DataFrame(participants, columns=["game_id", "team_id"]),
    )


def _series(rows):
    return pd.DataFrame(
        rows,
        columns=["series_id", "team_1_id", "team_2_id", "winner_team_id", "complete"],
    )


def test_passes_explicitly_mapped_consistent_relationships_but_not_authority():
    teams, games, participants = _tables(
        games=(("g1", "s1", "A"), ("g2", "s1", "B")),
        participants=(
            ("g1", "A"), ("g1", "B"),
            ("g2", "A"), ("g2", "B"),
        ),
    )
    report = validate_frames(
        teams,
        games,
        participants,
        _series([("s1", "A", "B", "B", True)]),
    )

    assert report["Team identifiers"][0] == "PASS"
    assert report["Game identifiers"][0] == "PASS"
    assert report["Winner-to-participant consistency"][0] == "PASS"
    assert report["Game participants"][0] == "PASS"
    assert report["Game-to-series consistency"][0] == "PASS"
    assert report["Series outcome structure"][0] == "PASS"
    assert report["Source meaning and authority"][0] == "UNVERIFIED"


def test_rejects_empty_missing_and_duplicate_team_or_game_identifiers():
    teams, games, participants = _tables(team_ids=("A", "A"))
    report = validate_frames(teams, games, participants)
    assert report["Team identifiers"][0] == "FAIL"
    assert report["Game participants"][0] == "FAIL"
    assert report["Winner-to-participant consistency"][0] == "FAIL"

    teams, games, participants = _tables(games=(("g1", "s1", "A"), ("g1", "s1", "A")))
    report = validate_frames(teams, games, participants)
    assert report["Game identifiers"][0] == "FAIL"
    assert report["Game participants"][0] == "FAIL"

    teams, games, participants = _tables(team_ids=(), games=(), participants=())
    report = validate_frames(teams, games, participants)
    assert report["Team identifiers"][0] == "FAIL"
    assert report["Game identifiers"][0] == "FAIL"
    assert report["Game-to-series consistency"][0] == "FAIL"

    teams, games, participants = _tables(team_ids=("A", None))
    report = validate_frames(teams, games, participants)
    assert report["Team identifiers"][0] == "FAIL"


def test_rejects_winner_who_is_not_a_participant():
    teams, games, participants = _tables(
        team_ids=("A", "B", "C"),
        games=(("g1", "s1", "C"),),
    )
    report = validate_frames(teams, games, participants)
    assert report["Winner-to-participant consistency"][0] == "FAIL"


def test_rejects_missing_duplicate_or_unknown_participants():
    teams, games, participants = _tables(
        participants=(("g1", "A"), ("g1", "A")),
    )
    report = validate_frames(teams, games, participants)
    assert report["Game participants"][0] == "FAIL"

    teams, games, participants = _tables(
        participants=(("g1", "A"), ("g1", "unknown")),
    )
    report = validate_frames(teams, games, participants)
    assert report["Game participants"][0] == "FAIL"

    teams, games, participants = _tables(participants=(("g1", "A"),))
    report = validate_frames(teams, games, participants)
    assert report["Game participants"][0] == "FAIL"


def test_rejects_inconsistent_series_participants_and_unverified_outcomes():
    teams, games, participants = _tables(
        team_ids=("A", "B", "C"),
        games=(("g1", "s1", "A"), ("g2", "s1", "A")),
        participants=(
            ("g1", "A"), ("g1", "B"),
            ("g2", "A"), ("g2", "C"),
        ),
    )
    report = validate_frames(teams, games, participants)
    assert report["Game-to-series consistency"][0] == "FAIL"
    assert report["Series outcome structure"][0] == "UNVERIFIED"


def test_rejects_duplicate_or_incomplete_series_outcomes():
    teams, games, participants = _tables()
    incomplete = _series([("s1", "A", "B", "A", False)])
    report = validate_frames(teams, games, participants, incomplete)
    assert report["Series outcome structure"][0] == "FAIL"

    duplicate = _series(
        [
            ("s1", "A", "B", "A", True),
            ("s1", "A", "B", "A", True),
        ]
    )
    report = validate_frames(teams, games, participants, duplicate)
    assert report["Series outcome structure"][0] == "FAIL"


def test_loads_only_explicit_mappings_and_never_echoes_mapping_details(tmp_path):
    pd.DataFrame({"team_key": ["A", "B"]}).to_csv(tmp_path / "teams.csv", index=False)
    pd.DataFrame(
        {"game_key": ["g1"], "series_key": ["s1"], "winner_key": ["A"]}
    ).to_csv(tmp_path / "games.csv", index=False)
    pd.DataFrame(
        {"game_key": ["g1", "g1"], "participant_key": ["A", "B"]}
    ).to_csv(tmp_path / "participants.csv", index=False)
    mapping = {
        "teams": {"file": "teams.csv", "team_id": "team_key"},
        "games": {
            "file": "games.csv",
            "game_id": "game_key",
            "series_id": "series_key",
            "winner_team_id": "winner_key",
        },
        "participants": {
            "file": "participants.csv",
            "game_id": "game_key",
            "team_id": "participant_key",
        },
    }
    report = validate_local_dataset(tmp_path, mapping)
    assert report["Dataset files"][0] == "PASS"
    assert report["Explicit mapping"][0] == "PASS"
    assert report["Winner-to-participant consistency"][0] == "PASS"
    assert report["Series outcome structure"][0] == "UNVERIFIED"

    pd.DataFrame(
        {"game_key": ["g1"], "first_team": ["A"], "second_team": ["B"]}
    ).to_csv(tmp_path / "wide_participants.csv", index=False)
    mapping["participants"] = {
        "file": "wide_participants.csv",
        "game_id": "game_key",
        "team_columns": ["first_team", "second_team"],
    }
    report = validate_local_dataset(tmp_path, mapping)
    assert report["Game participants"][0] == "PASS"

    mapping["teams"]["team_id"] = "private_column_name_must_not_appear"
    report = validate_local_dataset(tmp_path, mapping)
    output = io.StringIO()
    _print_report(report, output)
    assert "private_column_name_must_not_appear" not in output.getvalue()
    assert "g1" not in output.getvalue()


def test_rejects_paths_outside_the_dataset_root_without_echoing_them(tmp_path):
    mapping = {
        "teams": {"file": "..\\private.csv", "team_id": "id"},
        "games": {},
        "participants": {},
    }
    report = validate_local_dataset(tmp_path, mapping)
    output = io.StringIO()
    _print_report(report, output)
    assert "..\\private.csv" not in output.getvalue()
    assert all(status in {"PASS", "FAIL", "UNVERIFIED"} for status, _ in report.values())