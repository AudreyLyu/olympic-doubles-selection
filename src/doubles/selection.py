"""Score the teams, fill the twelve roster places, and pick the development camp."""
from __future__ import annotations

from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F

from . import rules as R

SHORTLIST = 200   # teams per country and division brought to the driver for the roster rules
TEAM_FIELDS = ["country_code", "division", "team_id", "player_1", "player_2", "score", "rank", "field_size", "confidence",
               "current_rating", "performance_rating", "opponent_rating", "wins", "losses", "above_expected", "points_per_game"]


def scorecard(teams: DataFrame, how: R.Scoring = R.BASE) -> DataFrame:
    group = Window.partitionBy("country_code", "division")
    order = group.orderBy(F.desc("score"), F.desc("above_expected"), F.asc("team_id"))
    d = (teams.where(F.col("excluded_because").isNull() & (F.col("matches") >= how.min_matches))
         .withColumn("score", how.rating_weight * F.col("current_rating") + (1 - how.rating_weight) * F.col("performance_rating"))
         .withColumns({"rank": F.row_number().over(order), "field_size": F.count("*").over(group),
                       "lead": F.col("score") - F.lead("score").over(order)}))
    weak = (F.col("above_expected") < R.WEAK_RESULTS) | (2 * F.col("wins") < F.col("matches"))
    clear = (F.col("lead") >= R.CLEAR_LEAD) & (F.col("above_expected") >= 0)
    return d.withColumn("confidence", F.when(weak, "low").when(clear, "high").otherwise("moderate"))


def roster(card: DataFrame, how: R.Scoring = R.BASE) -> list[dict]:
    """A primary and an alternate for each country and division; nobody appears twice.

    The top score is primary, unless its results are weak and a team without that problem is within 30 points.
    """
    short = [r.asDict() for r in card.where(F.col("rank") <= SHORTLIST).select(*TEAM_FIELDS).collect()]
    taken: set[int] = set()
    places = []
    for slot in R.SLOTS:
        def free(d):
            return not {d["player_1"], d["player_2"]} & taken
        field = sorted((d for d in short if (d["country_code"], d["division"]) == slot), key=lambda d: d["rank"])
        open_teams = [d for d in field if free(d)]
        if len(open_teams) < 2:
            raise ValueError(f"fewer than two teams available for {slot}")
        first, guard = open_teams[0], False
        if how.guardrail and first["confidence"] == "low":
            better = [d for d in open_teams if d["confidence"] != "low" and d["score"] >= first["score"] - R.GUARD_WINDOW]
            first, guard = (better[0], True) if better else (first, False)
        taken |= {first["player_1"], first["player_2"]}
        second = next(d for d in open_teams if d["team_id"] != first["team_id"] and free(d))
        taken |= {second["player_1"], second["player_2"]}
        places += [dict(first, role="primary", guardrail=guard), dict(second, role="alternate", guardrail=False)]
    return places


def camp(players: DataFrame, places: list[dict]) -> DataFrame:
    """25 players per country aged 25 or under. Score = latest rating + gain over the season."""
    chosen = [p for d in places for p in (d["player_1"], d["player_2"])]
    pool = (players.where((F.col("player_status") == "active") & F.col("country_code").isin(*R.COUNTRIES)
                          & (F.col("age") <= R.CAMP_MAX_AGE) & (F.col("matches") >= R.CAMP_MIN_MATCHES)
                          & ~F.col("player_id").isin(chosen))
            .withColumn("development_score", F.col("last_rating") + F.col("rating_gain")))
    order = Window.partitionBy("country_code").orderBy(F.desc("development_score"), F.desc("above_expected"), F.asc("player_id"))
    return (pool.withColumn("priority", F.row_number().over(order)).where(F.col("priority") <= R.CAMP_SIZE)
            .withColumn("elite", F.col("last_rating") >= R.ELITE)
            .select("country_code", "priority", "player_id", "gender", "age", "development_score", "last_rating", "rating_gain",
                    "matches", "wins", "above_expected", "elite").orderBy("country_code", "priority"))


def sensitivity(teams: DataFrame, base: list[dict]) -> list[dict]:
    ids = lambda places: {(d["country_code"], d["division"], d["role"]): d["team_id"] for d in places}  # noqa: E731
    before, out = ids(base), []
    for how in R.SCENARIOS:
        now = before if how == R.BASE else ids(roster(scorecard(teams, how), how))
        out += [dict(scenario=how.name, country_code=c, division=d, role=r, team_id=i, changed=i != before[(c, d, r)])
                for (c, d, r), i in now.items()]
    return out
