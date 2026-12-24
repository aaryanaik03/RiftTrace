import io

import pandas as pd

from scripts.validate_grid_relationships import (
    _identifier,
    _has_identifier_collisions,
    _print_report,
    validate_frames,
    validate_local_dataset,
)
from src.analysis.match_results import _identifier as _analytics_identifier
from src.analysis.match_results import calculate_team_match_results
from src.data.input_preparation import (
    _ambiguous_identifiers,
    _identifier as _preparation_identifier,
    prepare_match_inputs,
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


def _session_contract():
    teams, games, participants = _tables(
        games=(("g1", "s1", "A"), ("g2", "s1", "B")),
        participants=(("g1", "A"), ("g1", "B"), ("g2", "A"), ("g2", "B")),
    )
    return {
        "teams": teams,
        "games": games,
        "participants": participants,
        "played_game_index": pd.DataFrame({"game_id": ["g1", "g2"]}),
        "sessions": pd.DataFrame(
            {
                "session_id": ["feed-early", "feed-late"],
                "series_id": ["s1", "s1"],
                "session_valid": [True, False],
            }
        ),
        "game_sessions": pd.DataFrame(
            {"game_id": ["g1", "g2"], "session_id": ["feed-early", "feed-late"]}
        ),
        "game_rollback_status": pd.DataFrame(
            {"game_id": ["g1", "g2"], "rollback_status": ["clean", "clean"]}
        ),
    }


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


def test_missing_optional_contract_evidence_is_unverified():
    teams, games, participants = _tables()
    report = validate_frames(teams, games, participants)

    assert report["Played-game eligibility"][0] == "UNVERIFIED"
    assert report["Session identity and associations"][0] == "UNVERIFIED"
    assert report["Session validity flags"][0] == "UNVERIFIED"
    assert report["Rollback status"][0] == "UNVERIFIED"
    assert report["Source meaning and authority"][0] == "UNVERIFIED"


def test_valid_played_game_session_and_rollback_contracts_pass():
    report = validate_frames(**_session_contract())

    assert report["Played-game eligibility"][0] == "PASS"
    assert report["Session identity and associations"][0] == "PASS"
    assert report["Session validity flags"][0] == "PASS"
    assert report["Rollback status"][0] == "PASS"
    assert report["Source meaning and authority"][0] == "UNVERIFIED"


def test_played_game_index_rejects_missing_duplicate_and_unindexed_ids():
    inputs = _session_contract()
    inputs["played_game_index"] = pd.DataFrame({"game_id": ["g1"]})
    assert validate_frames(**inputs)["Played-game eligibility"][0] == "FAIL"

    inputs = _session_contract()
    inputs["played_game_index"] = pd.DataFrame({"game_id": ["g1", "g1", "g2"]})
    assert validate_frames(**inputs)["Played-game eligibility"][0] == "FAIL"

    inputs = _session_contract()
    inputs["games"].loc[1, "game_id"] = "not-indexed"
    assert validate_frames(**inputs)["Played-game eligibility"][0] == "FAIL"

    inputs = _session_contract()
    inputs["games"].loc[1, "game_id"] = None
    assert validate_frames(**inputs)["Played-game eligibility"][0] == "FAIL"


def test_session_links_reject_missing_duplicate_unknown_and_conflicting_rows():
    inputs = _session_contract()
    inputs["game_sessions"] = inputs["game_sessions"].iloc[[0]].copy()
    assert validate_frames(**inputs)["Session identity and associations"][0] == "FAIL"

    inputs = _session_contract()
    inputs["game_sessions"] = pd.concat(
        [inputs["game_sessions"], inputs["game_sessions"].iloc[[0]]], ignore_index=True
    )
    assert validate_frames(**inputs)["Session identity and associations"][0] == "FAIL"

    inputs = _session_contract()
    inputs["game_sessions"].loc[1, "session_id"] = "missing-session"
    assert validate_frames(**inputs)["Session identity and associations"][0] == "FAIL"

    inputs = _session_contract()
    inputs["game_sessions"].loc[0, "session_id"] = None
    assert validate_frames(**inputs)["Session identity and associations"][0] == "FAIL"

    inputs = _session_contract()
    inputs["sessions"].loc[1, "series_id"] = "other-series"
    assert validate_frames(**inputs)["Session identity and associations"][0] == "FAIL"


def test_conflicting_session_flags_do_not_overwrite_between_sessions():
    inputs = _session_contract()
    report = validate_frames(**inputs)
    assert report["Session validity flags"][0] == "PASS"
    assert report["Session identity and associations"][0] == "PASS"

    inputs["sessions"] = pd.concat(
        [inputs["sessions"], inputs["sessions"].iloc[[0]].assign(session_valid=False)],
        ignore_index=True,
    )
    report = validate_frames(**inputs)
    assert report["Session validity flags"][0] == "FAIL"
    assert report["Session identity and associations"][0] == "FAIL"


def test_session_validity_accepts_unknown_and_rejects_unrecognized_values():
    inputs = _session_contract()
    inputs["sessions"]["session_valid"] = inputs["sessions"]["session_valid"].astype(object)
    inputs["sessions"].loc[0, "session_valid"] = "unknown"
    assert validate_frames(**inputs)["Session validity flags"][0] == "PASS"

    inputs["sessions"].loc[0, "session_valid"] = "maybe"
    assert validate_frames(**inputs)["Session validity flags"][0] == "FAIL"


def test_rollback_statuses_require_clean_candidates_and_explicit_ids_win():
    inputs = _session_contract()
    assert validate_frames(**inputs)["Rollback status"][0] == "PASS"

    inputs = _session_contract()
    inputs["game_rollback_status"].loc[1, "rollback_status"] = "unknown"
    assert validate_frames(**inputs)["Rollback status"][0] == "FAIL"

    inputs = _session_contract()
    inputs["game_rollback_status"].loc[1, "rollback_status"] = "not-a-status"
    assert validate_frames(**inputs)["Rollback status"][0] == "FAIL"

    inputs = _session_contract()
    inputs["game_rollback_status"] = inputs["game_rollback_status"].iloc[[0]].copy()
    assert validate_frames(**inputs)["Rollback status"][0] == "FAIL"

    inputs = _session_contract()
    inputs["game_rollback_status"] = pd.concat(
        [inputs["game_rollback_status"], inputs["game_rollback_status"].iloc[[0]]],
        ignore_index=True,
    )
    assert validate_frames(**inputs)["Rollback status"][0] == "FAIL"

    inputs = _session_contract()
    inputs["game_rollback_status"].loc[0, "rollback_status"] = "rolled_back"
    assert validate_frames(**inputs)["Rollback status"][0] == "FAIL"

    inputs = _session_contract()
    inputs["rolled_back_game_ids"] = ["g1"]
    report = validate_frames(**inputs)
    assert report["Rollback status"][0] == "FAIL"
    assert report["Rollback status"][1] == (
        "Rollback evidence is missing, unknown, conflicting, or marks a candidate as rolled back."
    )

    inputs = _session_contract()
    inputs["rolled_back_game_ids"] = ["g1"]
    inputs["game_rollback_status"].loc[0, "rollback_status"] = "rolled_back"
    assert validate_frames(**inputs)["Rollback status"][0] == "FAIL"


def test_rollback_index_conflicts_are_reported_even_for_noncandidate_ids():
    inputs = _session_contract()
    inputs["rolled_back_game_ids"] = ["g-index-conflict"]
    inputs["played_game_index"] = pd.DataFrame(
        {"game_id": ["g1", "g2", "g-index-conflict"]}
    )
    assert validate_frames(**inputs)["Rollback status"][0] == "FAIL"


def test_unrelated_session_and_association_rows_do_not_fail_candidate_validation():
    inputs = _session_contract()
    inputs["sessions"] = pd.concat(
        [
            inputs["sessions"],
            pd.DataFrame(
                {
                    "session_id": ["unrelated-feed"],
                    "series_id": ["unrelated-series"],
                    "session_valid": ["unknown"],
                }
            ),
            pd.DataFrame(
                {
                    "session_id": ["unreferenced-feed"],
                    "series_id": ["unreferenced-series"],
                    "session_valid": [True],
                }
            ),
        ],
        ignore_index=True,
    )
    inputs["game_sessions"] = pd.concat(
        [
            inputs["game_sessions"],
            pd.DataFrame(
                {"game_id": ["unrelated-game"], "session_id": ["unrelated-feed"]}
            ),
        ],
        ignore_index=True,
    )

    report = validate_frames(**inputs)

    assert report["Session identity and associations"][0] == "PASS"
    assert report["Session validity flags"][0] == "PASS"

    inputs["game_sessions"].loc[0, "session_id"] = "unrelated-feed"
    assert validate_frames(**inputs)["Session identity and associations"][0] == "FAIL"


def test_unrelated_rollback_rows_are_ignored_but_indexed_rollbacks_fail():
    inputs = _session_contract()
    inputs["game_rollback_status"] = pd.concat(
        [
            inputs["game_rollback_status"],
            pd.DataFrame(
                {
                    "game_id": ["unrelated-unknown", "unrelated-rollback"],
                    "rollback_status": ["unknown", "rolled_back"],
                }
            ),
        ],
        ignore_index=True,
    )
    inputs["rolled_back_game_ids"] = ["unrelated-explicit-rollback"]

    assert validate_frames(**inputs)["Rollback status"][0] == "PASS"

    inputs["played_game_index"] = pd.DataFrame(
        {"game_id": ["g1", "g2", "unrelated-rollback"]}
    )
    assert validate_frames(**inputs)["Rollback status"][0] == "FAIL"


def test_unrelated_missing_or_unrecognized_rollback_statuses_do_not_fail_candidates():
    inputs = _session_contract()
    inputs["game_rollback_status"] = pd.concat(
        [
            inputs["game_rollback_status"],
            pd.DataFrame(
                {
                    "game_id": ["unrelated-unknown", "unrelated-invalid", "unrelated-missing"],
                    "rollback_status": ["unknown", "not-a-status", None],
                }
            ),
        ],
        ignore_index=True,
    )

    assert validate_frames(**inputs)["Rollback status"][0] == "PASS"


def test_numeric_ids_keep_their_column_values_without_row_coercion():
    teams = pd.DataFrame({"team_id": [2, 3]})
    games = pd.DataFrame(
        {"game_id": [1], "series_id": [10.5], "winner_team_id": [2]}
    )
    participants = pd.DataFrame({"game_id": [1, 1], "team_id": [2, 3]})
    report = validate_frames(
        teams,
        games,
        participants,
        played_game_index=pd.DataFrame({"game_id": [1]}),
        sessions=pd.DataFrame(
            {"session_id": ["feed-1"], "series_id": [10.5], "session_valid": [True]}
        ),
        game_sessions=pd.DataFrame({"game_id": [1], "session_id": ["feed-1"]}),
        game_rollback_status=pd.DataFrame(
            {"game_id": [1], "rollback_status": ["clean"]}
        ),
    )

    assert report["Game participants"][0] == "PASS"
    assert report["Winner-to-participant consistency"][0] == "PASS"
    assert report["Game-to-series consistency"][0] == "PASS"
    assert report["Played-game eligibility"][0] == "PASS"
    assert report["Session identity and associations"][0] == "PASS"
    assert report["Rollback status"][0] == "PASS"


def test_identifier_normalization_and_ambiguity_match_downstream_contracts():
    for value, expected in ((42, "42"), (42.0, "42.0"), ("42", "42")):
        assert _identifier(value) == expected
        assert _preparation_identifier(value) == expected
        assert _analytics_identifier(value) == expected

    for team_ids, game_id in (
        ((42, 43), 7),
        ((42.0, 43.0), 7.0),
        (("42", "43"), "7"),
    ):
        teams, games, participants = _tables(
            team_ids=team_ids,
            games=((game_id, "s1", team_ids[0]),),
            participants=((game_id, team_ids[0]), (game_id, team_ids[1])),
        )
        report = validate_frames(teams, games, participants)
        assert report["Identifier normalization"][0] == "PASS"
        assert report["Team identifiers"][0] == "PASS"
        assert report["Game identifiers"][0] == "PASS"
        assert report["Game participants"][0] == "PASS"
        assert report["Winner-to-participant consistency"][0] == "PASS"

    assert not _has_identifier_collisions([42, 42])
    assert not _has_identifier_collisions([42.0, 42.0])
    assert not _has_identifier_collisions(["42", "42"])
    for values in (
        [42, 42.0],
        [42, "42"],
        [42.0, "42.0"],
        ["042", "42"],
        [0, -0.0],
        [10**20, float(10**20)],
    ):
        assert _has_identifier_collisions(values)
        assert _ambiguous_identifiers(values)

    teams, games, participants = _tables(team_ids=(1, "01"))
    report = validate_frames(teams, games, participants)
    assert report["Identifier normalization"][0] == "FAIL"
    assert report["Team identifiers"][0] == "FAIL"

    teams, games, participants = _tables(team_ids=(42, "42"))
    report = validate_frames(teams, games, participants)
    assert report["Identifier normalization"][0] == "FAIL"
    assert report["Team identifiers"][0] == "FAIL"

    teams = pd.DataFrame({"team_id": pd.Series([42, 43.0], dtype=object)})
    games = pd.DataFrame(
        {
            "game_id": pd.Series([42], dtype=object),
            "series_id": pd.Series([7], dtype=object),
            "winner_team_id": pd.Series(["42"], dtype=object),
        }
    )
    participants = pd.DataFrame(
        {
            "game_id": pd.Series([42.0, "42"], dtype=object),
            "team_id": pd.Series([42.0, "43"], dtype=object),
        }
    )
    report = validate_frames(
        teams,
        games,
        participants,
        played_game_index=pd.DataFrame(
            {"game_id": pd.Series(["42"], dtype=object)}
        ),
        sessions=pd.DataFrame(
            {
                "session_id": ["feed-42"],
                "series_id": pd.Series([7.0], dtype=object),
                "session_valid": [True],
            }
        ),
        game_sessions=pd.DataFrame(
            {
                "game_id": pd.Series(["42"], dtype=object),
                "session_id": ["feed-42"],
            }
        ),
        game_rollback_status=pd.DataFrame(
            {
                "game_id": pd.Series([42.0], dtype=object),
                "rollback_status": ["clean"],
            }
        ),
    )
    assert report["Identifier normalization"][0] == "FAIL"
    assert report["Team identifiers"][0] == "FAIL"
    assert report["Game identifiers"][0] == "FAIL"
    assert report["Game participants"][0] == "FAIL"
    assert report["Winner-to-participant consistency"][0] == "FAIL"
    assert report["Played-game eligibility"][0] == "FAIL"
    assert report["Session identity and associations"][0] == "FAIL"
    assert report["Rollback status"][0] == "FAIL"

    duplicate_teams = pd.DataFrame(
        {"team_id": pd.Series([42, 42.0], dtype=object)}
    )
    _, duplicate_games, duplicate_participants = _tables()
    report = validate_frames(duplicate_teams, duplicate_games, duplicate_participants)
    assert report["Identifier normalization"][0] == "FAIL"
    assert report["Team identifiers"][0] == "FAIL"

    teams, games, participants = _tables(team_ids=("042", "42"))
    report = validate_frames(teams, games, participants)
    assert report["Identifier normalization"][0] == "FAIL"
    assert report["Team identifiers"][0] == "FAIL"

    teams, games, participants = _tables()
    games["game_id"] = pd.Series(["g1"], dtype=object)
    participants["game_id"] = pd.Series(["g1", " g1 "], dtype=object)
    report = validate_frames(teams, games, participants)
    assert report["Identifier normalization"][0] == "FAIL"


def test_validator_and_preparation_gate_ambiguous_ids_before_analytics():
    inputs = {
        "teams": pd.DataFrame(
            {"team_id": pd.Series([42, 43], dtype=object)}
        ),
        "games": pd.DataFrame(
            {
                "game_id": pd.Series([7], dtype=object),
                "series_id": ["s1"],
                "winner_team_id": pd.Series([42], dtype=object),
            }
        ),
        "participants": pd.DataFrame(
            {
                "game_id": pd.Series([7, 7], dtype=object),
                "team_id": pd.Series([42, 43], dtype=object),
            }
        ),
        "played_game_index": pd.DataFrame(
            {"game_id": pd.Series([7], dtype=object)}
        ),
        "events": pd.DataFrame(
            {
                "event_scope": pd.Series(dtype=object),
                "game_id": pd.Series(dtype=object),
                "series_id": pd.Series(dtype=object),
                "session_id": pd.Series(dtype=object),
            }
        ),
        "sessions": pd.DataFrame(
            {
                "session_id": ["feed-1"],
                "series_id": ["s1"],
                "session_valid": [True],
            }
        ),
        "game_sessions": pd.DataFrame(
            {"game_id": pd.Series([7], dtype=object), "session_id": ["feed-1"]}
        ),
        "game_rollback_status": pd.DataFrame(
            {
                "game_id": pd.Series([7], dtype=object),
                "rollback_status": ["clean"],
            }
        ),
    }

    def prepare(inputs_to_prepare):
        return prepare_match_inputs(
            teams=inputs_to_prepare["teams"],
            games=inputs_to_prepare["games"],
            game_participants=inputs_to_prepare["participants"],
            played_game_index=inputs_to_prepare["played_game_index"],
            events=inputs_to_prepare["events"],
            sessions=inputs_to_prepare["sessions"],
            game_sessions=inputs_to_prepare["game_sessions"],
            game_rollback_status=inputs_to_prepare["game_rollback_status"],
            session_policy="valid_only",
        )

    def validate(inputs_to_validate):
        return validate_frames(
            inputs_to_validate["teams"],
            inputs_to_validate["games"],
            inputs_to_validate["participants"],
            played_game_index=inputs_to_validate["played_game_index"],
            sessions=inputs_to_validate["sessions"],
            game_sessions=inputs_to_validate["game_sessions"],
            game_rollback_status=inputs_to_validate["game_rollback_status"],
        )

    clean_report = validate(inputs)
    assert clean_report["Identifier normalization"][0] == "PASS"
    prepared = prepare(inputs)
    clean_results = calculate_team_match_results(
        prepared.teams, prepared.games, prepared.game_participants
    )
    assert clean_results["games_played"].sum() == 2

    ambiguous_inputs = dict(inputs)
    ambiguous_inputs["games"] = inputs["games"].copy(deep=True)
    ambiguous_inputs["games"].at[0, "winner_team_id"] = "42"
    ambiguous_report = validate(ambiguous_inputs)
    assert ambiguous_report["Identifier normalization"][0] == "FAIL"

    ambiguous_prepared = prepare(ambiguous_inputs)
    ambiguous_results = calculate_team_match_results(
        ambiguous_prepared.teams,
        ambiguous_prepared.games,
        ambiguous_prepared.game_participants,
    )
    assert ambiguous_results["games_played"].sum() == 0
    assert not ambiguous_prepared.identifier_issues.empty


def test_local_mapping_can_supply_all_optional_contract_tables_without_echoing(tmp_path):
    pd.DataFrame({"team_key": ["A", "B"]}).to_csv(tmp_path / "teams.csv", index=False)
    pd.DataFrame(
        {"game_key": ["g1"], "series_key": ["s1"], "winner_key": ["A"]}
    ).to_csv(tmp_path / "games.csv", index=False)
    pd.DataFrame(
        {"game_key": ["g1", "g1"], "participant_key": ["A", "B"]}
    ).to_csv(tmp_path / "participants.csv", index=False)
    pd.DataFrame({"official_game": ["g1"]}).to_csv(tmp_path / "index.csv", index=False)
    pd.DataFrame(
        {"feed_key": ["feed1"], "series_key": ["s1"], "is_valid": ["true"]}
    ).to_csv(tmp_path / "sessions.csv", index=False)
    pd.DataFrame({"game_key": ["g1"], "feed_key": ["feed1"]}).to_csv(
        tmp_path / "associations.csv", index=False
    )
    pd.DataFrame({"game_key": ["g1"], "rollback_state": ["clean"]}).to_csv(
        tmp_path / "rollback.csv", index=False
    )
    pd.DataFrame({"rolled_game": []}).to_csv(tmp_path / "rolled_back.csv", index=False)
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
        "played_game_index": {"file": "index.csv", "game_id": "official_game"},
        "sessions": {
            "file": "sessions.csv",
            "session_id": "feed_key",
            "series_id": "series_key",
            "session_valid": "is_valid",
        },
        "game_sessions": {
            "file": "associations.csv",
            "game_id": "game_key",
            "session_id": "feed_key",
        },
        "game_rollback_status": {
            "file": "rollback.csv",
            "game_id": "game_key",
            "rollback_status": "rollback_state",
        },
        "rolled_back_game_ids": {"file": "rolled_back.csv", "game_id": "rolled_game"},
    }

    report = validate_local_dataset(tmp_path, mapping)

    assert report["Played-game eligibility"][0] == "PASS"
    assert report["Session identity and associations"][0] == "PASS"
    assert report["Session validity flags"][0] == "PASS"
    assert report["Rollback status"][0] == "PASS"
    assert report["Source meaning and authority"][0] == "UNVERIFIED"