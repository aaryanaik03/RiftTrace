# Match-result analytics contract

`src.analysis.match_results.calculate_team_match_results` accepts normalized
tables with explicit relationships. It does not read the GRID files or guess
column mappings:

- Team catalog: `team_id`.
- Games: `game_id`, `series_id`, and `winner_team_id`.
- Game participation: `game_id` and `team_id`, with exactly two distinct
  participants for a counted game.
- Optional independently verified series outcomes: `series_id`, `team_1_id`,
  `team_2_id`, `winner_team_id`, and `complete`.

Identifiers are normalized one input column at a time as stripped strings,
avoiding row-wise mixed-numeric type coercion. Missing values, duplicate team
or game identifiers, unknown team references, ambiguous participant lists,
and winners outside the participant pair are excluded from game metrics. Games
without exactly two identifiable participants do not contribute game results;
the preparation layer exposes retained games with no associated participant
rows in `games_without_participants`. Game win rates are undefined (`NaN`)
when a team has no counted games.

Series metrics are only populated when every game has a series identifier and
every observed series has one complete, unambiguous outcome whose two
participants match the teams observed in that series' games. A missing,
incomplete, duplicate, or mismatched outcome is not inferred from game wins;
any such gap makes all series metrics `NaN` rather than reporting a partial
total. When series results are available, teams with no counted series have
zero matches and an undefined (`NaN`) win rate.

## Dataset validation status

The repository code available here contains loaders and name-based match
history, but it does not define or verify the relationships needed to map raw
game records to participants and series outcomes. The task context reports
that winner identifiers match exactly one team identifier field, but that
alone does not establish each game's two participants, its series mapping, or
a complete series winner. Therefore no raw GRID field mapping or series-result
calculation is claimed here. Confirm those relationships locally and privately
before adapting the raw tables to this function's normalized inputs. Do not
print or export proprietary schema, records, or derived results during that
validation.