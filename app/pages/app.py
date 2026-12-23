
import streamlit as st
import pandas as pd
import plotly.express as px
from src.data.grid_loader import load_series_index
from src.analysis.team_history import (
    get_team_match_history,
    get_team_summary
)

series = load_series_index()

team_names = sorted({
    team.strip()
    for teams in series["teams"].dropna()
    for team in teams.split(" vs ")
})

st.set_page_config(
    page_title="RiftTrace | Esports Intelligence",
    page_icon="⚔️",
    layout="wide"
)

# Temporary prototype data — not real esports statistics
matches = pd.DataFrame({
    "Opponent": ["Team Alpha", "Team Alpha", "Team Alpha",
                 "Team Beta", "Team Beta", "Team Beta"],
    "Result": ["Win", "Loss", "Win", "Loss", "Win", "Loss"],
    "Game": [1, 2, 3, 1, 2, 3]
})

champions = pd.DataFrame({
    "Champion": ["Ahri", "Jinx", "Lee Sin", "Orianna", "Nautilus"],
    "Pick Count": [12, 10, 8, 7, 5]
})

st.markdown("""
# ⚔️ RIFTTRACE
### Know their patterns. Prepare your strategy.
""")

st.caption("Competitive intelligence workspace for League of Legends coaching teams")

st.divider()

# Sidebar
st.sidebar.title("RiftTrace")
st.sidebar.caption("COACHING WORKSPACE")

page = st.sidebar.radio(
    "Navigation",
    [
        "Overview",
        "Opponent Intelligence",
        "Macro Intelligence",
        "Draft Intelligence",
        "RiftCompass"
    ]
)

opponent = st.sidebar.selectbox(
    "Select opponent",
    team_names
)

if page == "Overview":
    st.title("Scouting Overview")
    st.write(f"Preparation workspace for **{opponent}**")

    st.info(
        "Prototype preview: all statistics below are illustrative sample data. "
        "GRID match data has not been connected yet."
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Matches analysed", "3")
    col2.metric("Wins", "2")
    col3.metric("Losses", "1")
    col4.metric("Win rate", "66.7%")

    st.divider()

    left, right = st.columns(2)

    opponent_matches = matches[matches["Opponent"] == opponent]

    with left:
        st.subheader("Match results")

        result_counts = (
            opponent_matches["Result"]
            .value_counts()
            .reset_index()
        )
        result_counts.columns = ["Result", "Matches"]

        fig = px.pie(
            result_counts,
            names="Result",
            values="Matches",
            hole=0.55
        )
        st.plotly_chart(fig, use_container_width=True)

    with right:
        st.subheader("Champion preferences")

        fig = px.bar(
            champions,
            x="Champion",
            y="Pick Count",
            title="Illustrative champion picks"
        )
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Recent match records")
    st.dataframe(opponent_matches, use_container_width=True)


elif page == "Opponent Intelligence":
    from src.analysis.team_history import (
        get_team_match_history,
        get_team_summary
    )
    from src.data.grid_loader import load_series_index

    st.title("Opponent Intelligence")
    st.caption("Historical match intelligence powered by GRID data")

    series = load_series_index()

    # Build team options from the series index
    team_names = sorted({
        team.strip()
        for teams in series["teams"].dropna()
        for team in teams.split(" vs ")
    })

    selected_team = opponent
    history = get_team_match_history(selected_team)
    summary = get_team_summary(selected_team)

    col1, col2 = st.columns(2)

    col1.metric(
        "Matches found",
        summary["matches_found"]
    )

    col2.metric(
        "Tournaments",
        summary["events"]
    )

    st.divider()
    st.subheader(f"{selected_team} — Match History")

    if history.empty:
        st.warning("No match history found.")
    else:
        display_history = history[
            ["scheduled_start", "event", "stage", "teams"]
        ].copy()

        display_history["scheduled_start"] = (
            display_history["scheduled_start"]
            .dt.strftime("%d %b %Y, %H:%M UTC")
        )

        st.dataframe(
            display_history,
            use_container_width=True,
            hide_index=True
        )

    st.caption("Source: Local GRID Hackathon Dataset")


elif page == "Macro Intelligence":
    st.title("Macro Intelligence")
    st.info("Objective control, map activity and game timelines will be developed here.")

elif page == "Draft Intelligence":
    st.title("Draft Intelligence")
    st.info("Champion pools, draft scenarios and pick/ban analysis will be developed here.")

elif page == "RiftCompass":
    st.title("RiftCompass")
    st.info("Evidence-based scouting summaries and coach preparation notes will be developed here.")

st.divider()
st.caption("RiftTrace | Hackathon 2026 | Prototype")
