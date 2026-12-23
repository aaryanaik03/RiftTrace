
import pandas as pd
from src.data.grid_loader import load_series_index


def get_team_match_history(team_name):
    """Retrieve indexed matches involving a selected team."""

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
    """Return basic match-history totals."""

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
