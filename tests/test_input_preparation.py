import pandas as pd
import pytest

from src.analysis.match_results import calculate_team_match_results
from src.data.input_preparation import prepare_match_inputs


def _inputs():
    teams = pd.DataFrame({"team_id": ["Falcons", "Otters"]})
    games = pd.DataFrame(
        {
            "game_id": ["g-1", "g-2"],
            "series_id": ["s-1", "s-2"],
            "winner_team_id": ["Falcons", "Otters"],
            "started_at": ["2026-03-01T10:00:00-05:00", "not-a-time"],
        }
    )
    participants = pd.DataFrame(
        {
            "game_id": ["g-1", "g-1", "g-2", "g-2"],
            "team_id": ["Falcons", "Otters", "Falcons", "Otters"],
        }
    )
    played_game_index = pd.DataFrame({"game_id": ["g-1", "g-2"]})
    events = pd.DataFrame(
        {
            "event_scope": ["game", "game", "game", "game", "series", "series"],
            "game_id": ["g-1", "g-2", None, "g-unknown", None, None],
            "series_id": ["s-1", "s-2", None, None, "s-1", None],
            "occurred_at": [
                "2026-03-01T10:30:00-05:00",
                "2026-03-01T11:00:00Z",
                "2026-03-01T11:01:00Z",
                "2026-03-01T11:02:00Z",
                "2026-03-01T11:03:00Z",
                "2026-03-01T11:04:00Z",
            ],
        }
    )
    series_metadata = pd.DataFrame(
        {"series_id": ["s-1", "s-2"], "session_valid": [True, False]}
    )
    return teams, games, participants, played_game_index, events, series_metadata


def _prepare(
    policy="include_all",
    rollback_ids=(),
    timestamp_columns=("started_at", "occurred_at"),
    **overrides,
):
    values = dict(zip(
        (
            "teams",
            "games",
            "game_participants",
            "played_game_index",
            "events",
            "series_metadata",
        ),
        _inputs(),
    ))
    values.update(overrides)
    explicit_sessions = values.pop("sessions", None)
    legacy_metadata = values.pop("series_metadata", None)
    if explicit_sessions is None:
        if legacy_metadata is not None and "session_id" in legacy_metadata.columns:
            explicit_sessions = legacy_metadata.copy(deep=True)
        elif legacy_metadata is not None:
            explicit_sessions = legacy_metadata.copy(deep=True)
            explicit_sessions["session_id"] = explicit_sessions["series_id"].map(
                lambda value: f"session-{value}"
            )
            explicit_sessions = explicit_sessions[
                ["session_id", "series_id", "session_valid"]
            ]
    game_sessions = values.pop("game_sessions", None)
    if game_sessions is None:
        game_sessions = values["games"][ ["game_id", "series_id"] ].copy(deep=True)
        game_sessions["session_id"] = game_sessions["series_id"].map(
            lambda value: f"session-{value}" if pd.notna(value) else pd.NA
        )
        game_sessions = game_sessions[["game_id", "session_id"]]
    events = values["events"].copy(deep=True)
    if "session_id" not in events.columns:
        game_to_session = {}
        mapping_counts = game_sessions["game_id"].map(str).value_counts()
        for game_id, session_id in zip(
            game_sessions["game_id"].tolist(), game_sessions["session_id"].tolist()
        ):
            if mapping_counts.get(str(game_id), 0) == 1:
                game_to_session[str(game_id)] = session_id
        session_by_series = {}
        if explicit_sessions is not None:
            for series_id, session_id in zip(
                explicit_sessions["series_id"].tolist(),
                explicit_sessions["session_id"].tolist(),
            ):
                session_by_series.setdefault(str(series_id), []).append(session_id)
        event_sessions = []
        for game_id, series_id in zip(
            events["game_id"].tolist(), events["series_id"].tolist()
        ):
            session_id = None
            if pd.notna(game_id):
                session_id = game_to_session.get(str(game_id))
            if session_id is None and pd.notna(series_id):
                matches = session_by_series.get(str(series_id), [])
                if len(matches) == 1:
                    session_id = matches[0]
            event_sessions.append(session_id)
        events["session_id"] = event_sessions
    values["events"] = events
    values["game_rollback_status"] = values.pop("game_rollback_status", None)
    if values["game_rollback_status"] is None:
        values["game_rollback_status"] = pd.DataFrame(
            {
                "game_id": values["games"]["game_id"].tolist(),
                "rollback_status": ["clean"] * len(values["games"]),
            }
        )
    return prepare_match_inputs(
        **values,
        sessions=explicit_sessions,
        game_sessions=game_sessions,
        rolled_back_game_ids=rollback_ids,
        session_policy=policy,
        timestamp_columns=timestamp_columns,
    )


def test_official_played_index_produces_analytics_compatible_inputs_and_utc_times():
    teams, games, participants, played_index, events, series = _inputs()
    games = pd.concat(
        [games, pd.DataFrame([("g-not-played", "s-1", "Falcons", "2026-03-01")], columns=games.columns)],
        ignore_index=True,
    )
    participants = pd.concat(
        [participants, pd.DataFrame([("g-not-played", "Falcons"), ("g-not-played", "Otters")], columns=participants.columns)],
        ignore_index=True,
    )
    result = _prepare(
        teams=teams,
        games=games,
        game_participants=participants,
        played_game_index=played_index,
        events=events,
        series_metadata=series,
    )

    assert result.games["game_id"].tolist() == ["g-1", "g-2"]
    assert "not_in_played_game_index" in result.excluded_games["exclusion_reason"].tolist()
    assert result.game_participants["game_id"].nunique() == 2
    assert isinstance(result.games["started_at"].dtype, pd.DatetimeTZDtype)
    assert str(result.games["started_at"].dtype.tz) == "UTC"
    assert result.games.loc[0, "started_at"] == pd.Timestamp("2026-03-01T15:00:00Z")
    assert isinstance(result.game_events["occurred_at"].dtype, pd.DatetimeTZDtype)
    assert str(result.game_events["occurred_at"].dtype.tz) == "UTC"
    assert pd.isna(result.games.loc[1, "started_at"])

    metrics = calculate_team_match_results(
        result.teams, result.games, result.game_participants
    ).set_index("team_id")
    assert metrics.loc["Falcons", "games_played"] == 2
    assert metrics.loc["Falcons", "game_wins"] == 1
    assert metrics.loc["Otters", "game_wins"] == 1
    assert metrics["matches_played"].isna().all()


def test_rolled_back_events_and_indexed_game_results_are_excluded():
    teams, games, participants, played_index, events, _ = _inputs()
    events["session_id"] = ["feed-1", "feed-2", None, None, "feed-1", None]
    result = prepare_match_inputs(
        teams=teams,
        games=games,
        game_participants=participants,
        played_game_index=played_index,
        events=events,
        sessions=pd.DataFrame(
            {
                "session_id": ["feed-1", "feed-2"],
                "series_id": ["s-1", "s-2"],
                "session_valid": [True, False],
            }
        ),
        game_sessions=pd.DataFrame(
            {"game_id": ["g-1", "g-2"], "session_id": ["feed-1", "feed-2"]}
        ),
        game_rollback_status=pd.DataFrame(
            {"game_id": ["g-1", "g-2"], "rollback_status": ["clean", "clean"]}
        ),
        rolled_back_game_ids=("g-1",),
        session_policy="include_all",
    )

    assert "g-1" not in result.games["game_id"].tolist()
    excluded_game = result.excluded_games.set_index("game_id").loc["g-1"]
    assert excluded_game["rollback_status"] == "rolled_back"
    assert excluded_game["exclusion_reason"] == "rolled_back_game"
    assert "g-1" not in result.game_events["game_id"].tolist()
    assert result.excluded_events.iloc[0]["exclusion_reason"] == "rolled_back_game"
    assert result.excluded_events.iloc[0]["rollback_status"] == "rolled_back"


def test_missing_unknown_and_series_events_are_separated_or_quarantined():
    result = _prepare()

    assert result.game_events["game_id"].tolist() == ["g-1", "g-2"]
    assert result.series_events["series_id"].tolist() == ["s-1"]
    assert "missing_game_association" in result.quarantined_events["quarantine_reason"].tolist()
    assert "unknown_or_unplayed_game_association" in result.quarantined_events["quarantine_reason"].tolist()
    assert "missing_series_association" in result.quarantined_events["quarantine_reason"].tolist()


def test_duplicate_game_association_is_quarantined():
    teams, games, participants, played_index, _, _ = _inputs()
    duplicated_game = pd.concat([games, games.iloc[[0]]], ignore_index=True)
    result = prepare_match_inputs(
        teams=teams,
        games=duplicated_game,
        game_participants=participants,
        played_game_index=played_index,
        events=pd.DataFrame(
            {
                "event_scope": ["game"],
                "game_id": ["g-1"],
                "series_id": ["s-1"],
                "session_id": ["feed-1"],
            }
        ),
        sessions=pd.DataFrame(
            {
                "session_id": ["feed-1", "feed-2"],
                "series_id": ["s-1", "s-2"],
                "session_valid": [True, False],
            }
        ),
        game_sessions=pd.DataFrame(
            {"game_id": ["g-1", "g-2"], "session_id": ["feed-1", "feed-2"]}
        ),
        game_rollback_status=pd.DataFrame(
            {"game_id": ["g-1", "g-2"], "rollback_status": ["clean", "clean"]}
        ),
        session_policy="include_all",
        timestamp_columns=(),
    )

    assert "g-1" not in result.game_events["game_id"].tolist()
    assert "ambiguous_game_association" in result.quarantined_events["quarantine_reason"].tolist()


def test_duplicate_played_index_ids_are_not_eligible_or_counted_as_unambiguous():
    teams, games, participants, played_index, _, _ = _inputs()
    duplicated_index = pd.concat([played_index, played_index.iloc[[0]]], ignore_index=True)
    result = prepare_match_inputs(
        teams=teams,
        games=games,
        game_participants=participants,
        played_game_index=duplicated_index,
        events=pd.DataFrame(
            {
                "event_scope": ["game"],
                "game_id": ["g-1"],
                "series_id": ["s-1"],
                "session_id": ["feed-1"],
            }
        ),
        sessions=pd.DataFrame(
            {
                "session_id": ["feed-1", "feed-2"],
                "series_id": ["s-1", "s-2"],
                "session_valid": [True, False],
            }
        ),
        game_sessions=pd.DataFrame(
            {"game_id": ["g-1", "g-2"], "session_id": ["feed-1", "feed-2"]}
        ),
        game_rollback_status=pd.DataFrame(
            {"game_id": ["g-1", "g-2"], "rollback_status": ["clean", "clean"]}
        ),
        session_policy="include_all",
        timestamp_columns=(),
    )

    assert "g-1" not in result.games["game_id"].tolist()
    assert "ambiguous_played_game_id" in result.excluded_games["exclusion_reason"].tolist()
    assert "ambiguous_played_game_association" in result.quarantined_events[
        "quarantine_reason"
    ].tolist()


def test_session_policy_is_explicit_and_preserves_false_and_unknown_flags():
    include_all = _prepare()
    assert include_all.games["session_valid"].tolist() == [True, False]
    assert include_all.game_events["session_valid"].tolist() == [True, False]

    valid_only = _prepare("valid_only")
    assert valid_only.games["game_id"].tolist() == ["g-1"]
    assert valid_only.excluded_games.iloc[0]["exclusion_reason"] == "session_not_verified_valid"
    assert valid_only.game_events["game_id"].tolist() == ["g-1"]
    assert valid_only.excluded_events.iloc[0]["exclusion_reason"] == "session_not_verified_valid"

    missing_series = prepare_match_inputs(
        teams=pd.DataFrame({"team_id": ["Falcons", "Otters"]}),
        games=pd.DataFrame(
            {"game_id": ["g-1"], "series_id": ["s-unknown"], "winner_team_id": ["Falcons"]}
        ),
        game_participants=pd.DataFrame(
            {"game_id": ["g-1", "g-1"], "team_id": ["Falcons", "Otters"]}
        ),
        played_game_index=pd.DataFrame({"game_id": ["g-1"]}),
        events=pd.DataFrame(
            {
                "event_scope": ["game"],
                "game_id": ["g-1"],
                "series_id": [None],
                "session_id": ["feed-unknown"],
            }
        ),
        sessions=pd.DataFrame(columns=["session_id", "series_id", "session_valid"]),
        game_sessions=pd.DataFrame(
            {"game_id": ["g-1"], "session_id": ["feed-unknown"]}
        ),
        game_rollback_status=pd.DataFrame(
            {"game_id": ["g-1"], "rollback_status": ["clean"]}
        ),
        session_policy="include_all",
        timestamp_columns=(),
    )
    assert missing_series.games.empty
    assert missing_series.excluded_games.iloc[0]["exclusion_reason"] == (
        "unverified_game_session_association"
    )
    assert missing_series.quarantined_events.iloc[0]["quarantine_reason"] == (
        "unverified_game_session_association"
    )


def test_duplicate_session_metadata_is_unknown_not_valid():
    teams, games, participants, played_index, _, _ = _inputs()
    result = prepare_match_inputs(
        teams=teams,
        games=games,
        game_participants=participants,
        played_game_index=played_index,
        events=pd.DataFrame(columns=["event_scope", "game_id", "series_id", "session_id"]),
        sessions=pd.DataFrame(
            {
                "session_id": ["feed-1", "feed-1", "feed-2"],
                "series_id": ["s-1", "s-1", "s-2"],
                "session_valid": [True, False, False],
            }
        ),
        game_sessions=pd.DataFrame(
            {"game_id": ["g-1", "g-2"], "session_id": ["feed-1", "feed-2"]}
        ),
        game_rollback_status=pd.DataFrame(
            {"game_id": ["g-1", "g-2"], "rollback_status": ["clean", "clean"]}
        ),
        session_policy="include_all",
        timestamp_columns=(),
    )

    assert result.games["game_id"].tolist() == ["g-2"]
    excluded = result.excluded_games.set_index("game_id").loc["g-1"]
    assert pd.isna(excluded["session_valid"])
    assert excluded["exclusion_reason"] == "unverified_game_session_association"


def test_invalid_policy_is_rejected():
    teams, games, participants, played_index, events, _ = _inputs()
    with pytest.raises(ValueError, match="session_policy"):
        prepare_match_inputs(
            teams=teams,
            games=games,
            game_participants=participants,
            played_game_index=played_index,
            events=events,
            session_policy="guess",
        )


def test_unknown_timestamp_column_is_rejected():
    values = dict(zip(
        (
            "teams",
            "games",
            "game_participants",
            "played_game_index",
            "events",
            "series_metadata",
        ),
        _inputs(),
    ))
    with pytest.raises(ValueError, match="Timestamp columns"):
        prepare_match_inputs(
            **values,
            session_policy="include_all",
            timestamp_columns=("misspelled_time",),
        )


def test_empty_index_returns_empty_utc_aware_event_partitions():
    teams, _, _, _, _, series = _inputs()
    games = pd.DataFrame(columns=["game_id", "series_id", "winner_team_id", "started_at"])
    participants = pd.DataFrame(columns=["game_id", "team_id"])
    played_index = pd.DataFrame(columns=["game_id"])
    events = pd.DataFrame(columns=["event_scope", "game_id", "series_id", "occurred_at"])
    result = _prepare(
        teams=teams,
        games=games,
        game_participants=participants,
        played_game_index=played_index,
        events=events,
        series_metadata=series,
    )

    assert result.games.empty
    assert result.game_participants.empty
    assert result.game_events.empty
    assert result.series_events.empty
    assert isinstance(result.game_events["occurred_at"].dtype, pd.DatetimeTZDtype)
    assert str(result.game_events["occurred_at"].dtype.tz) == "UTC"


@pytest.mark.parametrize("policy", ["include_all", "valid_only"])
def test_missing_game_series_mapping_stays_unknown_under_both_policies(policy):
    result = prepare_match_inputs(
        teams=pd.DataFrame({"team_id": ["Falcons", "Otters"]}),
        games=pd.DataFrame(
            {"game_id": ["g-1"], "series_id": [None], "winner_team_id": ["Falcons"]}
        ),
        game_participants=pd.DataFrame(
            {"game_id": ["g-1", "g-1"], "team_id": ["Falcons", "Otters"]}
        ),
        played_game_index=pd.DataFrame({"game_id": ["g-1"]}),
        events=pd.DataFrame(
            {
                "event_scope": ["game"],
                "game_id": ["g-1"],
                "series_id": ["s-1"],
                "session_id": ["feed-1"],
            }
        ),
        sessions=pd.DataFrame(
            {"session_id": ["feed-1"], "series_id": ["s-1"], "session_valid": [True]}
        ),
        game_sessions=pd.DataFrame(columns=["game_id", "session_id"]),
        game_rollback_status=pd.DataFrame(
            {"game_id": ["g-1"], "rollback_status": ["clean"]}
        ),
        session_policy=policy,
        timestamp_columns=(),
    )

    assert result.games.empty
    assert result.excluded_games.iloc[0]["exclusion_reason"] == (
        "unverified_game_session_association"
    )
    assert pd.isna(result.excluded_games.iloc[0]["session_valid"])
    assert result.game_events.empty
    assert result.quarantined_events.iloc[0]["quarantine_reason"] == (
        "unverified_game_session_association"
    )
    assert pd.isna(result.quarantined_events.iloc[0]["session_valid"])


def test_series_events_with_unknown_or_conflicting_game_links_are_quarantined():
    teams, games, participants, played_index, _, _ = _inputs()
    events = pd.DataFrame(
        {
            "event_scope": ["series", "series", "series"],
            "game_id": ["g-1", "g-unknown", "g-1"],
            "series_id": ["s-2", "s-1", "s-1"],
            "session_id": ["feed-1", "feed-1", "feed-1"],
        }
    )
    result = prepare_match_inputs(
        teams=teams,
        games=games,
        game_participants=participants,
        played_game_index=played_index,
        events=events,
        sessions=pd.DataFrame(
            {
                "session_id": ["feed-1", "feed-2"],
                "series_id": ["s-1", "s-2"],
                "session_valid": [True, False],
            }
        ),
        game_sessions=pd.DataFrame(
            {"game_id": ["g-1", "g-2"], "session_id": ["feed-1", "feed-2"]}
        ),
        game_rollback_status=pd.DataFrame(
            {"game_id": ["g-1", "g-2"], "rollback_status": ["clean", "clean"]}
        ),
        session_policy="include_all",
        timestamp_columns=(),
    )

    assert result.series_events["game_id"].tolist() == ["g-1"]
    reasons = result.quarantined_events["quarantine_reason"].tolist()
    assert reasons == [
        "conflicting_session_series_association",
        "unknown_or_unplayed_game_association",
    ]
    assert result.quarantined_events["session_valid"].isna().all()


def test_excluded_games_and_events_keep_false_and_unknown_flags_separate():
    games = pd.DataFrame(
        {
            "game_id": ["g-1", "g-2", "g-3"],
            "series_id": ["s-1", "s-2", None],
            "winner_team_id": ["Falcons", "Otters", "Falcons"],
        }
    )
    played_index = pd.DataFrame({"game_id": ["g-1", "g-2", "g-3"]})
    events = pd.DataFrame(
        {
            "event_scope": ["game", "game"],
            "game_id": ["g-2", "g-3"],
            "series_id": ["s-2", None],
            "session_id": ["feed-2", None],
        }
    )
    result = prepare_match_inputs(
        teams=pd.DataFrame({"team_id": ["Falcons", "Otters"]}),
        games=games,
        game_participants=pd.DataFrame(columns=["game_id", "team_id"]),
        played_game_index=played_index,
        events=events,
        sessions=pd.DataFrame(
            {
                "session_id": ["feed-1", "feed-2"],
                "series_id": ["s-1", "s-2"],
                "session_valid": [True, False],
            }
        ),
        game_sessions=pd.DataFrame(
            {"game_id": ["g-1", "g-2"], "session_id": ["feed-1", "feed-2"]}
        ),
        game_rollback_status=pd.DataFrame(
            {
                "game_id": ["g-1", "g-2", "g-3"],
                "rollback_status": ["clean", "clean", "clean"],
            }
        ),
        session_policy="valid_only",
        timestamp_columns=(),
    )

    excluded_games = result.excluded_games.set_index("game_id")
    assert excluded_games.loc["g-2", "session_valid"] == False
    assert pd.isna(excluded_games.loc["g-3", "session_valid"])
    assert excluded_games.loc["g-2", "exclusion_reason"] == "session_not_verified_valid"
    excluded_events = result.excluded_events.set_index("game_id")
    assert excluded_events.loc["g-2", "session_valid"] == False
    assert excluded_events.loc["g-2", "exclusion_reason"] == (
        "session_not_verified_valid"
    )
    quarantined = result.quarantined_events.set_index("game_id").loc["g-3"]
    assert pd.isna(quarantined["session_valid"])
    assert quarantined["quarantine_reason"] == "unverified_game_session_association"


def test_indexed_games_missing_candidates_and_unmatched_participants_are_reported():
    teams, games, participants, played_index, events, series = _inputs()
    games = pd.concat(
        [
            games,
            pd.DataFrame(
                [("g-not-indexed", "s-1", "Falcons", "2026-03-01")],
                columns=games.columns,
            ),
        ],
        ignore_index=True,
    )
    participants = pd.concat(
        [
            participants,
            pd.DataFrame(
                [
                    ("g-not-indexed", "Falcons"),
                    ("g-missing-candidate", "Otters"),
                    (None, "Falcons"),
                ],
                columns=participants.columns,
            ),
        ],
        ignore_index=True,
    )
    played_index = pd.DataFrame(
        {"game_id": ["g-1", "g-2", "g-missing-candidate"]}
    )
    result = _prepare(
        teams=teams,
        games=games,
        game_participants=participants,
        played_game_index=played_index,
        events=events,
        series_metadata=series,
    )

    assert result.coverage_gaps.to_dict("records") == [
        {"game_id": "g-missing-candidate", "coverage_reason": "missing_candidate_game"}
    ]
    assert "unknown_or_unplayed_game" in result.excluded_participants[
        "exclusion_reason"
    ].tolist()
    assert "game_not_retained" in result.excluded_participants[
        "exclusion_reason"
    ].tolist()
    assert "missing_game_id" in result.excluded_participants[
        "exclusion_reason"
    ].tolist()


def test_normalized_and_numeric_format_collisions_are_not_used_as_ids():
    teams, games, participants, played_index, events, series = _inputs()
    colliding_games = pd.concat(
        [games.iloc[[0]], games.iloc[[0]].assign(game_id=" g-1 ")],
        ignore_index=True,
    )
    normalized_collision = _prepare(
        teams=teams,
        games=colliding_games,
        game_participants=participants,
        played_game_index=played_index,
        events=events,
        series_metadata=series,
    )
    assert normalized_collision.games.empty
    assert normalized_collision.excluded_games["exclusion_reason"].eq(
        "ambiguous_normalized_game_id"
    ).all()
    assert "ambiguous_normalized_game_id" in normalized_collision.coverage_gaps[
        "coverage_reason"
    ].tolist()
    assert "game" in normalized_collision.identifier_issues[
        "identifier_type"
    ].tolist()

    numeric_games = pd.DataFrame(
        {"game_id": ["01"], "series_id": ["s-1"], "winner_team_id": ["Falcons"]}
    )
    numeric_result = _prepare(
        games=numeric_games,
        played_game_index=pd.DataFrame({"game_id": [1]}),
        game_participants=pd.DataFrame(
            {"game_id": ["01", "01"], "team_id": ["Falcons", "Otters"]}
        ),
        events=pd.DataFrame(columns=["event_scope", "game_id", "series_id"]),
        timestamp_columns=(),
    )
    assert numeric_result.games.empty
    assert numeric_result.excluded_games.iloc[0]["exclusion_reason"] == (
        "ambiguous_normalized_game_id"
    )

    series_collision = _prepare(
        events=pd.DataFrame(
            {
                "event_scope": ["game"],
                "game_id": ["g-1"],
                "series_id": [" s-1 "],
            }
        ),
        timestamp_columns=(),
    )
    assert "series" in series_collision.identifier_issues[
        "identifier_type"
    ].tolist()
    excluded = series_collision.excluded_games.set_index("game_id").loc["g-1"]
    assert pd.isna(excluded["series_id"])
    assert series_collision.quarantined_events.iloc[0]["quarantine_reason"] == (
        "ambiguous_normalized_series_association"
    )


def test_team_id_collision_is_blocked_before_analytics():
    teams, games, participants, played_index, events, series = _inputs()
    teams = pd.DataFrame({"team_id": ["Falcons", " Falcons ", "Otters"]})
    result = _prepare(teams=teams)

    assert result.teams["team_id"].tolist() == ["Otters"]
    assert "ambiguous_normalized_team_id" in result.excluded_participants[
        "exclusion_reason"
    ].tolist()
    assert result.game_participants.empty
    assert len(result.excluded_participants) == 4
    metrics = calculate_team_match_results(
        result.teams, result.games, result.game_participants
    )
    assert metrics["games_played"].sum() == 0


def test_duplicate_teams_and_participants_remain_conservative_through_analytics():
    teams, games, participants, played_index, events, series = _inputs()
    duplicate_teams = pd.DataFrame({"team_id": ["Falcons", "Falcons", "Otters"]})
    duplicate_team_result = _prepare(teams=duplicate_teams)
    duplicate_team_metrics = calculate_team_match_results(
        duplicate_team_result.teams,
        duplicate_team_result.games,
        duplicate_team_result.game_participants,
    )
    assert duplicate_team_metrics["team_id"].tolist() == ["Otters"]
    assert duplicate_team_metrics["games_played"].sum() == 0

    duplicate_participants = pd.concat(
        [participants, participants.iloc[[0]]], ignore_index=True
    )
    duplicate_participant_result = _prepare(game_participants=duplicate_participants)
    duplicate_participant_metrics = calculate_team_match_results(
        duplicate_participant_result.teams,
        duplicate_participant_result.games,
        duplicate_participant_result.game_participants,
    )
    duplicate_participant_metrics = duplicate_participant_metrics.set_index("team_id")
    assert duplicate_participant_metrics.loc["Falcons", "games_played"] == 1
    assert duplicate_participant_metrics.loc["Falcons", "game_wins"] == 0
    assert duplicate_participant_metrics.loc["Otters", "games_played"] == 1
    assert duplicate_participant_metrics.loc["Otters", "game_wins"] == 1


def test_duplicate_session_metadata_is_unknown_under_valid_only_for_games_and_events():
    teams, games, participants, played_index, _, _ = _inputs()
    result = prepare_match_inputs(
        teams=teams,
        games=games,
        game_participants=participants,
        played_game_index=played_index,
        events=pd.DataFrame(
            {
                "event_scope": ["game", "game"],
                "game_id": ["g-1", "g-2"],
                "series_id": ["s-1", "s-2"],
                "session_id": ["feed-1", "feed-2"],
            }
        ),
        sessions=pd.DataFrame(
            {
                "session_id": ["feed-1", "feed-1", "feed-2"],
                "series_id": ["s-1", "s-1", "s-2"],
                "session_valid": [True, False, False],
            }
        ),
        game_sessions=pd.DataFrame(
            {"game_id": ["g-1", "g-2"], "session_id": ["feed-1", "feed-2"]}
        ),
        game_rollback_status=pd.DataFrame(
            {"game_id": ["g-1", "g-2"], "rollback_status": ["clean", "clean"]}
        ),
        session_policy="valid_only",
        timestamp_columns=(),
    )

    assert result.games.empty
    excluded_games = result.excluded_games.set_index("game_id")
    assert pd.isna(excluded_games.loc["g-1", "session_valid"])
    assert excluded_games.loc["g-2", "session_valid"] == False
    assert excluded_games.loc["g-1", "exclusion_reason"] == (
        "unverified_game_session_association"
    )
    assert excluded_games.loc["g-2", "exclusion_reason"] == (
        "session_not_verified_valid"
    )
    assert result.game_events.empty
    quarantined_events = result.quarantined_events.set_index("game_id")
    assert quarantined_events.loc["g-1", "quarantine_reason"] == (
        "unverified_game_session_association"
    )
    excluded_events = result.excluded_events.set_index("game_id")
    assert excluded_events.loc["g-2", "session_valid"] == False
    assert excluded_events.loc["g-2", "exclusion_reason"] == (
        "session_not_verified_valid"
    )


def test_rollback_exclusion_takes_precedence_over_association_quarantine():
    teams, games, participants, played_index, _, _ = _inputs()
    events = pd.DataFrame(
        {
            "event_scope": ["game"],
            "game_id": ["g-1"],
            "series_id": ["s-2"],
            "session_id": ["feed-1"],
        }
    )
    result = prepare_match_inputs(
        teams=teams,
        games=games,
        game_participants=participants,
        played_game_index=played_index,
        events=events,
        sessions=pd.DataFrame(
            {"session_id": ["feed-1", "feed-2"], "series_id": ["s-1", "s-2"],
             "session_valid": [True, False]}
        ),
        game_sessions=pd.DataFrame(
            {"game_id": ["g-1", "g-2"], "session_id": ["feed-1", "feed-2"]}
        ),
        game_rollback_status=pd.DataFrame(
            {"game_id": ["g-1", "g-2"], "rollback_status": ["clean", "clean"]}
        ),
        rolled_back_game_ids=("g-1",),
        session_policy="include_all",
        timestamp_columns=(),
    )

    assert result.excluded_events.iloc[0]["exclusion_reason"] == "rolled_back_game"
    assert result.quarantined_events.empty
    assert pd.isna(result.excluded_events.iloc[0]["session_valid"])


def test_invalid_original_participant_sets_are_excluded_as_a_unit_through_analytics():
    teams = pd.DataFrame(
        {"team_id": ["Falcons", "Otters", "Tigers", " Tigers "]}
    )
    games = pd.DataFrame(
        {
            "game_id": [
                "g-extra", "g-duplicate", "g-unknown", "g-missing",
                "g-ambiguous", "g-valid",
            ],
            "series_id": ["s-1"] * 6,
            "winner_team_id": ["Falcons"] * 6,
        }
    )
    participants = pd.DataFrame(
        {
            "game_id": [
                "g-extra", "g-extra", "g-extra",
                "g-duplicate", "g-duplicate", "g-duplicate",
                "g-unknown", "g-unknown",
                "g-missing", "g-missing",
                "g-ambiguous", "g-ambiguous", "g-ambiguous",
                "g-valid", "g-valid",
            ],
            "team_id": [
                "Falcons", "Otters", "Falcons",
                "Falcons", "Falcons", "Otters",
                "Falcons", "Missing",
                "Falcons", None,
                "Falcons", "Otters", "Tigers",
                "Falcons", "Otters",
            ],
        }
    )
    prepared = _prepare(
        teams=teams,
        games=games,
        game_participants=participants,
        played_game_index=pd.DataFrame({"game_id": games["game_id"]}),
        events=pd.DataFrame(columns=["event_scope", "game_id", "series_id"]),
        series_metadata=pd.DataFrame({"series_id": ["s-1"], "session_valid": [True]}),
        timestamp_columns=(),
    )

    assert prepared.game_participants["game_id"].tolist() == ["g-valid", "g-valid"]
    excluded = prepared.excluded_participants
    assert excluded.groupby("game_id").size().to_dict() == {
        "g-duplicate": 3,
        "g-ambiguous": 3,
        "g-extra": 3,
        "g-missing": 2,
        "g-unknown": 2,
    }
    assert "duplicate_participant_team" in excluded["exclusion_reason"].tolist()
    assert "ambiguous_normalized_team_id" in excluded["exclusion_reason"].tolist()
    assert "unknown_team_id" in excluded["exclusion_reason"].tolist()
    assert "missing_team_id" in excluded["exclusion_reason"].tolist()
    assert "invalid_participant_set" in excluded["exclusion_reason"].tolist()

    metrics = calculate_team_match_results(
        prepared.teams, prepared.games, prepared.game_participants
    ).set_index("team_id")
    assert metrics.loc["Falcons", "games_played"] == 1
    assert metrics.loc["Falcons", "game_wins"] == 1
    assert metrics.loc["Otters", "games_played"] == 1


def test_unverified_games_never_receive_verified_session_flags():
    games = pd.DataFrame(
        {
            "game_id": ["g-duplicate", "g-duplicate", "g-unindexed"],
            "series_id": ["s-1", "s-1", "s-1"],
            "winner_team_id": ["Falcons", "Otters", "Falcons"],
        }
    )
    prepared = prepare_match_inputs(
        teams=pd.DataFrame({"team_id": ["Falcons", "Otters"]}),
        games=games,
        game_participants=pd.DataFrame(columns=["game_id", "team_id"]),
        played_game_index=pd.DataFrame({"game_id": ["g-duplicate"]}),
        events=pd.DataFrame(
            columns=["event_scope", "game_id", "series_id", "session_id"]
        ),
        sessions=pd.DataFrame(
            {"session_id": ["feed-1"], "series_id": ["s-1"], "session_valid": [True]}
        ),
        game_sessions=pd.DataFrame(
            {"game_id": ["g-duplicate"], "session_id": ["feed-1"]}
        ),
        game_rollback_status=pd.DataFrame(
            {
                "game_id": ["g-duplicate", "g-unindexed"],
                "rollback_status": ["clean", "clean"],
            }
        ),
        session_policy="include_all",
        timestamp_columns=(),
    )

    assert prepared.games.empty
    assert prepared.excluded_games["session_valid"].isna().all()
    assert set(prepared.excluded_games["exclusion_reason"]) == {
        "ambiguous_game_id",
        "not_in_played_game_index",
    }


def test_mixed_numeric_identifiers_keep_original_values_and_types():
    teams = pd.DataFrame({"team_id": [10, 11]})
    games = pd.DataFrame(
        {
            "game_id": [7],
            "series_id": [2.5],
            "winner_team_id": [10],
        }
    )
    participants = pd.DataFrame(
        {
            "game_id": [7, 7],
            "team_id": [10, 11],
        }
    )
    played_game_index = pd.DataFrame({"game_id": [7, 9]})
    prepared = _prepare(
        teams=teams,
        games=games,
        game_participants=participants,
        played_game_index=played_game_index,
        events=pd.DataFrame(columns=["event_scope", "game_id", "series_id"]),
        series_metadata=pd.DataFrame(
            {"series_id": [2.5], "session_valid": [True]}
        ),
        timestamp_columns=(),
    )

    assert prepared.games["game_id"].array[0] == 7
    assert type(prepared.games["game_id"].array[0]) is type(games["game_id"].array[0])
    assert prepared.games["series_id"].array[0] == 2.5
    assert type(prepared.games["series_id"].array[0]) is type(games["series_id"].array[0])
    assert prepared.game_participants["game_id"].tolist() == [7, 7]
    assert prepared.coverage_gaps["game_id"].tolist() == [9]
    assert prepared.coverage_gaps["game_id"].dtype == played_game_index["game_id"].dtype


def test_empty_participant_partitions_keep_utc_timestamp_dtypes():
    teams, games, _, played_index, events, series = _inputs()
    participants = pd.DataFrame(
        {
            "game_id": pd.Series(dtype="object"),
            "team_id": pd.Series(dtype="object"),
            "participant_at": pd.Series(dtype="object"),
        }
    )
    prepared = _prepare(
        teams=teams,
        games=games,
        game_participants=participants,
        played_game_index=played_index,
        events=events,
        series_metadata=series,
        timestamp_columns=("participant_at",),
    )

    for frame in (prepared.game_participants, prepared.excluded_participants):
        assert frame.empty
        assert isinstance(frame["participant_at"].dtype, pd.DatetimeTZDtype)
        assert str(frame["participant_at"].dtype.tz) == "UTC"


def test_mixed_numeric_identifiers_survive_preparation_through_analytics():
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
    prepared = _prepare(
        teams=teams,
        games=games,
        game_participants=participants,
        played_game_index=pd.DataFrame({"game_id": pd.Series([7], dtype="int64")}),
        events=pd.DataFrame(columns=["event_scope", "game_id", "series_id"]),
        series_metadata=pd.DataFrame(
            {
                "series_id": pd.Series([2.5], dtype="float64"),
                "session_valid": [True],
            }
        ),
        timestamp_columns=(),
    )

    metrics = calculate_team_match_results(
        prepared.teams, prepared.games, prepared.game_participants
    ).set_index("team_id")

    assert prepared.games["game_id"].tolist() == [7]
    assert prepared.game_participants["team_id"].tolist() == [10, 11]
    assert metrics.loc[10, "games_played"] == 1
    assert metrics.loc[10, "game_wins"] == 1
    assert metrics.loc[11, "game_losses"] == 1


def test_participant_output_preserves_input_order_for_valid_and_excluded_rows():
    teams = pd.DataFrame({"team_id": ["A", "B"]})
    games = pd.DataFrame(
        {
            "game_id": ["g-1", "g-2", "g-invalid"],
            "series_id": ["s-1", "s-2", "s-3"],
            "winner_team_id": ["A", "B", "A"],
        }
    )
    participants = pd.DataFrame(
        {
            "game_id": [
                "g-2", "g-invalid", "g-1", "g-invalid", "g-2", "g-1",
                "g-invalid",
            ],
            "team_id": ["B", "A", "A", "B", "A", "B", "A"],
        }
    )
    prepared = _prepare(
        teams=teams,
        games=games,
        game_participants=participants,
        played_game_index=pd.DataFrame({"game_id": games["game_id"]}),
        events=pd.DataFrame(columns=["event_scope", "game_id", "series_id"]),
        series_metadata=pd.DataFrame(
            {"series_id": ["s-1", "s-2", "s-3"], "session_valid": [True] * 3}
        ),
        timestamp_columns=(),
    )

    assert prepared.game_participants["game_id"].tolist() == [
        "g-2", "g-1", "g-2", "g-1"
    ]
    assert prepared.game_participants["team_id"].tolist() == ["B", "A", "A", "B"]
    assert prepared.excluded_participants["game_id"].tolist() == [
        "g-invalid", "g-invalid", "g-invalid"
    ]
    assert prepared.excluded_participants["team_id"].tolist() == ["A", "B", "A"]


def test_games_without_participant_rows_are_reported_not_inferred():
    teams = pd.DataFrame({"team_id": ["A", "B"]})
    games = pd.DataFrame(
        {
            "game_id": ["g-valid", "g-no-participants"],
            "series_id": ["s-1", "s-2"],
            "winner_team_id": ["A", "B"],
        }
    )
    participants = pd.DataFrame(
        {
            "game_id": ["g-valid", "g-valid", None],
            "team_id": ["A", "B", "B"],
        }
    )
    prepared = _prepare(
        teams=teams,
        games=games,
        game_participants=participants,
        played_game_index=pd.DataFrame({"game_id": games["game_id"]}),
        events=pd.DataFrame(columns=["event_scope", "game_id", "series_id"]),
        series_metadata=pd.DataFrame(
            {"series_id": ["s-1", "s-2"], "session_valid": [True, True]}
        ),
        timestamp_columns=(),
    )

    assert prepared.games_without_participants["game_id"].tolist() == [
        "g-no-participants"
    ]
    assert prepared.games_without_participants["diagnostic_reason"].tolist() == [
        "missing_participant_rows"
    ]
    assert len(prepared.excluded_participants) == 1
    assert pd.isna(prepared.excluded_participants["game_id"].iloc[0])
    assert prepared.excluded_participants["exclusion_reason"].tolist() == [
        "missing_game_id"
    ]
    metrics = calculate_team_match_results(
        prepared.teams, prepared.games, prepared.game_participants
    ).set_index("team_id")
    assert metrics.loc["A", "games_played"] == 1
    assert metrics.loc["B", "games_played"] == 1


def test_duplicate_played_index_ids_never_receive_verified_session_validity():
    games = pd.DataFrame(
        {"game_id": ["g-1"], "series_id": ["s-1"], "winner_team_id": ["Falcons"]}
    )
    prepared = prepare_match_inputs(
        teams=pd.DataFrame({"team_id": ["Falcons", "Otters"]}),
        games=games,
        game_participants=pd.DataFrame(columns=["game_id", "team_id"]),
        played_game_index=pd.DataFrame({"game_id": ["g-1", "g-1"]}),
        events=pd.DataFrame(
            columns=["event_scope", "game_id", "series_id", "session_id"]
        ),
        sessions=pd.DataFrame(
            {"session_id": ["feed-1"], "series_id": ["s-1"], "session_valid": [True]}
        ),
        game_sessions=pd.DataFrame({"game_id": ["g-1"], "session_id": ["feed-1"]}),
        game_rollback_status=pd.DataFrame(
            {"game_id": ["g-1"], "rollback_status": ["clean"]}
        ),
        session_policy="include_all",
        timestamp_columns=(),
    )

    assert prepared.games.empty
    assert prepared.excluded_games["exclusion_reason"].tolist() == [
        "ambiguous_played_game_id"
    ]
    assert prepared.excluded_games["session_valid"].isna().all()


def test_same_series_sessions_keep_independent_flags_and_restarted_sequences():
    games = pd.DataFrame(
        {
            "game_id": ["g-early", "g-late"],
            "series_id": ["s-1", "s-1"],
            "winner_team_id": ["A", "B"],
        }
    )
    events = pd.DataFrame(
        {
            "event_scope": ["game", "game"],
            "game_id": ["g-early", "g-late"],
            "series_id": ["s-1", "s-1"],
            "session_id": ["feed-early", "feed-late"],
            "sequence": [1, 1],
            "occurred_at": ["2026-03-01T10:00:00-05:00", "2026-03-01T16:00:00Z"],
        }
    )
    prepared = prepare_match_inputs(
        teams=pd.DataFrame({"team_id": ["A", "B"]}),
        games=games,
        game_participants=pd.DataFrame(
            {
                "game_id": ["g-early", "g-early", "g-late", "g-late"],
                "team_id": ["A", "B", "A", "B"],
            }
        ),
        played_game_index=pd.DataFrame({"game_id": games["game_id"]}),
        sessions=pd.DataFrame(
            {
                "session_id": ["feed-early", "feed-late"],
                "series_id": ["s-1", "s-1"],
                "session_valid": [True, False],
            }
        ),
        game_sessions=pd.DataFrame(
            {
                "game_id": ["g-early", "g-late"],
                "session_id": ["feed-early", "feed-late"],
            }
        ),
        game_rollback_status=pd.DataFrame(
            {"game_id": ["g-early", "g-late"], "rollback_status": ["clean", "clean"]}
        ),
        session_policy="include_all",
        events=events,
        timestamp_columns=("occurred_at",),
    )

    assert prepared.games["session_valid"].tolist() == [True, False]
    assert prepared.game_events["session_id"].tolist() == ["feed-early", "feed-late"]
    assert prepared.game_events["sequence"].tolist() == [1, 1]
    assert prepared.game_events["session_valid"].tolist() == [True, False]
    assert str(prepared.game_events["occurred_at"].dtype.tz) == "UTC"
    assert prepared.game_events["occurred_at"].tolist() == [
        pd.Timestamp("2026-03-01T15:00:00Z"),
        pd.Timestamp("2026-03-01T16:00:00Z"),
    ]


def test_empty_later_session_does_not_replace_earlier_game_inputs():
    game = pd.DataFrame(
        {"game_id": ["g-early"], "series_id": ["s-1"], "winner_team_id": ["A"]}
    )
    prepared = prepare_match_inputs(
        teams=pd.DataFrame({"team_id": ["A", "B"]}),
        games=game,
        game_participants=pd.DataFrame(
            {"game_id": ["g-early", "g-early"], "team_id": ["A", "B"]}
        ),
        played_game_index=pd.DataFrame({"game_id": ["g-early"]}),
        sessions=pd.DataFrame(
            {
                "session_id": ["feed-early", "feed-empty-later"],
                "series_id": ["s-1", "s-1"],
                "session_valid": [True, False],
            }
        ),
        game_sessions=pd.DataFrame(
            {"game_id": ["g-early"], "session_id": ["feed-early"]}
        ),
        game_rollback_status=pd.DataFrame(
            {"game_id": ["g-early"], "rollback_status": ["clean"]}
        ),
        events=pd.DataFrame(
            {
                "event_scope": ["game"],
                "game_id": ["g-early"],
                "series_id": ["s-1"],
                "session_id": ["feed-early"],
            }
        ),
        session_policy="include_all",
        timestamp_columns=(),
    )

    assert prepared.games["game_id"].tolist() == ["g-early"]
    assert prepared.game_events["game_id"].tolist() == ["g-early"]
    assert prepared.games["session_valid"].tolist() == [True]
    assert prepared.sessions["session_id"].tolist() == [
        "feed-early",
        "feed-empty-later",
    ]


def test_rollback_status_conflicting_with_played_index_excludes_game_and_events():
    game = pd.DataFrame(
        {"game_id": ["g-rollback", "g-clean"], "series_id": ["s-1", "s-1"],
         "winner_team_id": ["A", "B"]}
    )
    prepared = prepare_match_inputs(
        teams=pd.DataFrame({"team_id": ["A", "B"]}),
        games=game,
        game_participants=pd.DataFrame(
            {
                "game_id": ["g-rollback", "g-rollback", "g-clean", "g-clean"],
                "team_id": ["A", "B", "A", "B"],
            }
        ),
        played_game_index=pd.DataFrame({"game_id": game["game_id"]}),
        sessions=pd.DataFrame(
            {"session_id": ["feed-1"], "series_id": ["s-1"], "session_valid": [True]}
        ),
        game_sessions=pd.DataFrame(
            {"game_id": game["game_id"], "session_id": ["feed-1", "feed-1"]}
        ),
        game_rollback_status=pd.DataFrame(
            {
                "game_id": ["g-rollback", "g-clean"],
                "rollback_status": ["rolled_back", "clean"],
            }
        ),
        events=pd.DataFrame(
            {
                "event_scope": ["game", "game"],
                "game_id": ["g-rollback", "g-clean"],
                "series_id": ["s-1", "s-1"],
                "session_id": ["feed-1", "feed-1"],
            }
        ),
        session_policy="include_all",
        timestamp_columns=(),
    )

    assert prepared.games["game_id"].tolist() == ["g-clean"]
    assert prepared.excluded_games.set_index("game_id").loc[
        "g-rollback", "rollback_status"
    ] == "rolled_back"
    assert prepared.game_events["game_id"].tolist() == ["g-clean"]
    assert prepared.excluded_events["rollback_status"].tolist() == ["rolled_back"]


def test_explicit_rollback_id_overrides_clean_status_for_indexed_game_and_events():
    games = pd.DataFrame(
        {
            "game_id": ["g-explicit-rollback", "g-clean"],
            "series_id": ["s-1", "s-1"],
            "winner_team_id": ["A", "B"],
        }
    )
    result = prepare_match_inputs(
        teams=pd.DataFrame({"team_id": ["A", "B"]}),
        games=games,
        game_participants=pd.DataFrame(
            {
                "game_id": [
                    "g-explicit-rollback", "g-explicit-rollback", "g-clean", "g-clean"
                ],
                "team_id": ["A", "B", "A", "B"],
            }
        ),
        played_game_index=pd.DataFrame({"game_id": games["game_id"]}),
        events=pd.DataFrame(
            {
                "event_scope": ["game", "game"],
                "game_id": ["g-explicit-rollback", "g-clean"],
                "series_id": ["s-1", "s-1"],
                "session_id": ["feed-1", "feed-1"],
            }
        ),
        sessions=pd.DataFrame(
            {"session_id": ["feed-1"], "series_id": ["s-1"], "session_valid": [True]}
        ),
        game_sessions=pd.DataFrame(
            {
                "game_id": games["game_id"],
                "session_id": ["feed-1", "feed-1"],
            }
        ),
        game_rollback_status=pd.DataFrame(
            {
                "game_id": games["game_id"],
                "rollback_status": ["clean", "clean"],
            }
        ),
        rolled_back_game_ids=("g-explicit-rollback",),
        session_policy="include_all",
        timestamp_columns=(),
    )

    assert result.games["game_id"].tolist() == ["g-clean"]
    excluded_game = result.excluded_games.iloc[0]
    assert excluded_game["game_id"] == "g-explicit-rollback"
    assert excluded_game["rollback_status"] == "rolled_back"
    assert excluded_game["exclusion_reason"] == "rolled_back_game"
    assert result.game_events["game_id"].tolist() == ["g-clean"]
    excluded_event = result.excluded_events.iloc[0]
    assert excluded_event["game_id"] == "g-explicit-rollback"
    assert excluded_event["rollback_status"] == "rolled_back"
    assert excluded_event["exclusion_reason"] == "rolled_back_game"
    assert result.quarantined_events.empty


def test_unknown_rollback_and_missing_winner_never_become_game_results():
    games = pd.DataFrame(
        {
            "game_id": ["g-no-winner", "g-unknown-rollback"],
            "series_id": ["s-1", "s-1"],
            "winner_team_id": [None, "B"],
        }
    )
    prepared = prepare_match_inputs(
        teams=pd.DataFrame({"team_id": ["A", "B"]}),
        games=games,
        game_participants=pd.DataFrame(
            {
                "game_id": ["g-no-winner", "g-no-winner", "g-unknown-rollback", "g-unknown-rollback"],
                "team_id": ["A", "B", "A", "B"],
            }
        ),
        played_game_index=pd.DataFrame({"game_id": games["game_id"]}),
        sessions=pd.DataFrame(
            {"session_id": ["feed-1"], "series_id": ["s-1"], "session_valid": [True]}
        ),
        game_sessions=pd.DataFrame(
            {"game_id": games["game_id"], "session_id": ["feed-1", "feed-1"]}
        ),
        game_rollback_status=pd.DataFrame(
            {
                "game_id": games["game_id"],
                "rollback_status": ["clean", "unknown"],
            }
        ),
        events=pd.DataFrame(
            {
                "event_scope": ["game"],
                "game_id": ["g-unknown-rollback"],
                "series_id": ["s-1"],
                "session_id": ["feed-1"],
            }
        ),
        session_policy="include_all",
        timestamp_columns=(),
    )

    assert prepared.games["game_id"].tolist() == ["g-no-winner"]
    excluded = prepared.excluded_games.set_index("game_id").loc["g-unknown-rollback"]
    assert excluded["rollback_status"] == "unknown"
    assert excluded["exclusion_reason"] == "rollback_status_unknown"
    assert prepared.excluded_events["rollback_status"].tolist() == ["unknown"]
    assert prepared.excluded_events["exclusion_reason"].tolist() == [
        "rollback_status_unknown"
    ]
    metrics = calculate_team_match_results(
        prepared.teams, prepared.games, prepared.game_participants
    )
    assert metrics["games_played"].sum() == 0
    assert metrics["game_wins"].sum() == 0


def test_ambiguous_game_and_session_associations_are_exposed_and_quarantined():
    games = pd.DataFrame(
        {"game_id": ["g-ambiguous", "g-duplicate-session"], "series_id": ["s-1", "s-1"],
         "winner_team_id": ["A", "B"]}
    )
    sessions = pd.DataFrame(
        {
            "session_id": ["feed-a", "feed-b", "feed-b"],
            "series_id": ["s-1", "s-1", "s-1"],
            "session_valid": [True, True, False],
        }
    )
    prepared = prepare_match_inputs(
        teams=pd.DataFrame({"team_id": ["A", "B"]}),
        games=games,
        game_participants=pd.DataFrame(
            {
                "game_id": ["g-ambiguous", "g-ambiguous", "g-duplicate-session", "g-duplicate-session"],
                "team_id": ["A", "B", "A", "B"],
            }
        ),
        played_game_index=pd.DataFrame({"game_id": games["game_id"]}),
        sessions=sessions,
        game_sessions=pd.DataFrame(
            {
                "game_id": ["g-ambiguous", "g-ambiguous", "g-duplicate-session"],
                "session_id": ["feed-a", "feed-b", "feed-b"],
            }
        ),
        events=pd.DataFrame(
            {
                "event_scope": ["game", "game", "series"],
                "game_id": ["g-ambiguous", "g-duplicate-session", None],
                "series_id": ["s-1", "s-1", "s-1"],
                "session_id": ["feed-a", "feed-b", "unknown-feed"],
            }
        ),
        game_rollback_status=pd.DataFrame(
            {
                "game_id": games["game_id"],
                "rollback_status": ["clean", "clean"],
            }
        ),
        session_policy="include_all",
        timestamp_columns=(),
    )

    assert prepared.games.empty
    assert set(prepared.unresolved_associations["association_reason"]) >= {
        "ambiguous_game_session_association",
        "ambiguous_session_metadata",
    }
    assert prepared.quarantined_events["quarantine_reason"].tolist() == [
        "unverified_game_session_association",
        "unverified_game_session_association",
        "unknown_or_ambiguous_session_association",
    ]
    assert prepared.quarantined_events["rollback_status"].tolist() == [
        "clean",
        "clean",
        "not_applicable",
    ]


def test_missing_rollback_status_is_unknown_and_cannot_count_as_clean():
    games = pd.DataFrame(
        {"game_id": ["g-1"], "series_id": ["s-1"], "winner_team_id": ["A"]}
    )
    prepared = prepare_match_inputs(
        teams=pd.DataFrame({"team_id": ["A", "B"]}),
        games=games,
        game_participants=pd.DataFrame(
            {"game_id": ["g-1", "g-1"], "team_id": ["A", "B"]}
        ),
        played_game_index=pd.DataFrame({"game_id": ["g-1"]}),
        events=pd.DataFrame(
            columns=["event_scope", "game_id", "series_id", "session_id"]
        ),
        sessions=pd.DataFrame(
            {"session_id": ["feed-1"], "series_id": ["s-1"], "session_valid": [True]}
        ),
        game_sessions=pd.DataFrame(
            {"game_id": ["g-1"], "session_id": ["feed-1"]}
        ),
        session_policy="include_all",
        timestamp_columns=(),
    )

    assert prepared.games.empty
    excluded = prepared.excluded_games.iloc[0]
    assert excluded["rollback_status"] == "unknown"
    assert excluded["exclusion_reason"] == "rollback_status_unknown"


def test_legacy_series_metadata_cannot_establish_session_identity():
    games = pd.DataFrame(
        {"game_id": ["g-1"], "series_id": ["s-1"], "winner_team_id": ["A"]}
    )
    prepared = prepare_match_inputs(
        teams=pd.DataFrame({"team_id": ["A", "B"]}),
        games=games,
        game_participants=pd.DataFrame(
            {"game_id": ["g-1", "g-1"], "team_id": ["A", "B"]}
        ),
        played_game_index=pd.DataFrame({"game_id": ["g-1"]}),
        events=pd.DataFrame(
            columns=["event_scope", "game_id", "series_id", "session_id"]
        ),
        series_metadata=pd.DataFrame(
            {"series_id": ["s-1"], "session_valid": [True]}
        ),
        game_sessions=pd.DataFrame(
            {"game_id": ["g-1"], "session_id": ["feed-1"]}
        ),
        game_rollback_status=pd.DataFrame(
            {"game_id": ["g-1"], "rollback_status": ["clean"]}
        ),
        session_policy="include_all",
        timestamp_columns=(),
    )

    assert prepared.games.empty
    assert pd.isna(prepared.excluded_games.iloc[0]["session_valid"])
    assert prepared.excluded_games.iloc[0]["exclusion_reason"] == (
        "unverified_game_session_association"
    )
    assert "unknown_session_id" in prepared.unresolved_associations[
        "association_reason"
    ].tolist()