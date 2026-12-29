"""Evidence about teams and players: ratings, results, and results compared with what the ratings predict."""
from __future__ import annotations

from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from .rules import COUNTRIES, DIVISIONS


def match_sides(t: dict[str, DataFrame]) -> DataFrame:
    """One row per side of a match, with the opponent's rating and the win probability the two ratings imply."""
    a, b = t["sides"].alias("a"), t["sides"].alias("b")
    pts = t["games"].groupBy("match_id").agg(F.sum(F.col("team_one_score") - F.col("team_two_score")).alias("margin"),
                                             F.count("*").alias("games"))
    m = t["matches"].select(F.col("id").alias("match_id"), "match_date", "match_type", "winning_team_id")
    s = (a.join(b, (F.col("a.match_id") == F.col("b.match_id")) & (F.col("a.team_number") != F.col("b.team_number")))
         .select("a.match_id", F.col("a.id").alias("side_id"), "a.team_id", "a.team_number",
                 F.col("a.rating").alias("own_rating"),
                 F.col("b.rating").alias("opponent_rating"))
         .join(m, "match_id").join(pts, "match_id", "left"))
    return s.withColumns({
        "win": (F.col("winning_team_id") == F.col("team_id")).cast("int"),
        "margin": F.when(F.col("team_number") == 1, F.col("margin")).otherwise(-F.col("margin")),
        "expected": 1 / (1 + F.pow(F.lit(10.0), (F.col("opponent_rating") - F.col("own_rating")) / 400)),  # Elo curve
    }).drop("winning_team_id")


def player_measures(t: dict[str, DataFrame], sides: DataFrame) -> DataFrame:
    played = t["side_players"].select(F.col("id").alias("row"), F.col("match_team_id").alias("side_id"), "player_id",
                                      F.col("player_rating_at_match").cast("double").alias("rating")).join(
        sides.select("side_id", "match_date", "win", "expected"), "side_id")
    when = F.struct("match_date", "row")
    season = played.groupBy("player_id").agg(
        F.count("*").alias("matches"), F.sum("win").alias("wins"),
        F.min_by("rating", when).alias("first_rating"), F.max_by("rating", when).alias("last_rating"),
        F.avg(F.col("win") - F.col("expected")).alias("above_expected"))
    return (t["players"].select("player_id", "country_code", "gender", "player_status", "age",
                                F.col("rating_value").cast("double").alias("current_rating"))
            .join(season, "player_id", "left").fillna(0, ["matches", "wins"])
            .withColumn("rating_gain", F.col("last_rating") - F.col("first_rating")))


def team_measures(t: dict[str, DataFrame], sides: DataFrame, players: DataFrame) -> DataFrame:
    """One row per competitive team, with the reason if it cannot be selected."""
    teams = (t["teams"].where("team_type = 'competitive'")
             .withColumn("division", F.regexp_replace("team_division", "_doubles$", ""))
             .where(F.col("division").isin(*DIVISIONS)).select(F.col("id").alias("team_id"), "country_code", "division", "team_status"))
    roster = (t["members"].join(teams.select("team_id", F.col("country_code").alias("home")), "team_id")
              .join(players.select("player_id", "country_code", "gender", "player_status", "current_rating"), "player_id", "left")
              .groupBy("team_id").agg(
                  F.count("*").alias("members"), F.min("player_id").alias("player_1"), F.max("player_id").alias("player_2"),
                  F.sum((F.col("player_status") == "active").cast("int")).alias("active"),
                  F.sum((F.col("country_code") == F.col("home")).cast("int")).alias("same_country"),
                  F.concat_ws("", F.sort_array(F.collect_list("gender"))).alias("genders"),
                  F.avg("current_rating").alias("current_rating")))
    season = (sides.join(teams.select("team_id"), "team_id", "left_semi").groupBy("team_id").agg(
        F.count("*").alias("matches"), F.sum("win").alias("wins"), F.avg("opponent_rating").alias("opponent_rating"),
        F.avg(F.col("win") - F.col("expected")).alias("above_expected"),
        (F.sum("margin") / F.sum("games")).alias("points_per_game")))
    d = teams.join(roster, "team_id", "left").join(season, "team_id", "left").fillna(0, ["members", "active", "same_country", "matches", "wins"])
    right_genders = F.element_at(F.create_map(*[F.lit(x) for x in ("mens", "mm", "womens", "ff", "mixed", "fm")]), F.col("division"))
    return d.withColumns({
        "losses": F.col("matches") - F.col("wins"),
        # the rating at which this record against these opponents would be expected; half a win and half a loss are
        # added so that an unbeaten team keeps a finite value
        "performance_rating": F.col("opponent_rating") + 400 * F.log10((F.col("wins") + 0.5) / (F.col("matches") - F.col("wins") + 0.5)),
        "excluded_because": (F.when(~F.col("country_code").isin(*COUNTRIES), "country")
                             .when(F.col("team_status") != "active", "team not active")
                             .when(F.col("members") != 2, "not two members")
                             .when(F.col("active") != 2, "player not active")
                             .when(F.col("same_country") != 2, "players from another country")
                             .when(F.col("genders") != right_genders, "genders do not fit the division")),
    }).drop("active", "same_country", "genders")
