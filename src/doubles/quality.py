"""Read the seven source tables, repair what can be repaired, and set aside what cannot.

Four kinds of problems occur in the records:
  spelling    'ad-hoc', 'Ad_Hoc' and 'ad hoc' mean the same thing. Text is standardised, and a value outside the
              vocabulary after that is quarantined.
  duplicates  a match entered twice under two identifiers would count twice for both teams. Matches are compared by
              content (date, place, type, the two teams, and the score of every game), and the first entry is kept.
  ratings     the rating of a side should be the average of its two players at the time of the match. Some recorded
              values are far above both players, which would make their opponents look stronger than they were. The
              side rating is always recomputed from the players.
  references  a side without its match or team, or a match without exactly two sides, cannot be used.
A wrong share of points in a game is counted but costs nothing: the share is derived from the score, which is intact.

Nothing disappears silently: `Report` counts the rows read, repaired and set aside in every table.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from .rules import SEASON_END, VOCABULARY

COLUMNS = {  # table: (file, columns used)
    "teams": ("teams", ["id", "team_type", "team_division", "team_status", "country_code"]),
    "members": ("team_memberships", ["team_id", "player_id"]),
    "players": ("player_master", ["player_id", "gender", "birth_date", "country_code", "player_status", "rating_value"]),
    "matches": ("matches", ["id", "match_date", "region_id", "match_type", "match_format",
                            "winning_team_id", "total_points_played"]),
    "sides": ("match_teams", ["id", "match_id", "team_number", "team_id", "team_score", "average_team_rating"]),
    "side_players": ("match_team_players", ["id", "match_team_id", "player_id", "player_rating_at_match"]),
    "games": ("match_games", ["id", "match_id", "game_number", "team_one_score", "team_two_score",
                              "winning_team_number", "target_score", "win_by", "actual_team_one_score_share"]),
}


@dataclass
class Report:
    rows: list[dict] = field(default_factory=list)

    def add(self, table: str, check: str, count: int, action: str) -> None:
        self.rows.append(dict(table=table, check=check, rows=int(count), action=action))


def standard(column: str):
    """'Best-Of 2' -> 'best_of_2'"""
    return F.regexp_replace(F.lower(F.trim(F.col(column))), r"[\s\-]+", "_")


def load(spark: SparkSession, folder: str | Path) -> dict[str, DataFrame]:
    return {t: spark.read.parquet(str(Path(folder) / f"{file}.parquet")).select(*cols)
            for t, (file, cols) in COLUMNS.items()}


def fix_spelling(raw: dict[str, DataFrame], report: Report, repair: bool = True) -> dict[str, DataFrame]:
    out = dict(raw)
    for table, columns in VOCABULARY.items():
        df = raw[table]
        fixed = df.withColumns({c: standard(c) for c in columns})
        if not repair:                                 # only the usual spelling of each value counts as known
            usual = {c: [r["best"] for r in df.groupBy(c).count().withColumn("meaning", standard(c)).groupBy("meaning")
                         .agg(F.max_by(c, "count").alias("best")).collect()] for c in columns}
            fixed = df.withColumns({c: F.when(F.col(c).isin(*usual[c]), standard(c)) for c in columns})
        known = F.lit(True)
        for c, allowed in columns.items():
            known = known & F.coalesce(F.col(c).isin(*allowed), F.lit(False))
        # a repair is a value that differs from the usual spelling of its meaning in this table
        repaired = 0
        for c in columns:
            usual = df.groupBy(c).count().withColumn("meaning", standard(c))
            best = usual.groupBy("meaning").agg(F.max("count").alias("top"), F.sum("count").alias("all"))
            repaired += best.agg(F.sum(F.col("all") - F.col("top"))).first()[0] or 0
        report.add(table, "spelling variants", repaired, "repaired" if repair else "set aside")
        report.add(table, "unknown value", fixed.where(~known).count(), "set aside")
        out[table] = fixed.where(known)
    return out


def drop_duplicate_matches(t: dict[str, DataFrame], report: Report) -> dict[str, DataFrame]:
    """Two records are the same match if everything except the identifiers agrees, down to the score of each game."""
    games = t["games"].groupBy("match_id").agg(F.sort_array(F.collect_list(
        F.struct("game_number", "team_one_score", "team_two_score"))).alias("scores"))
    teams = t["sides"].groupBy("match_id").agg(F.sort_array(F.collect_list(
        F.struct("team_number", "team_id", "team_score"))).alias("lineup"))
    content = ["match_date", "region_id", "match_type", "match_format", "lineup", "scores"]
    m = (t["matches"].join(games, F.col("id") == games.match_id, "left").drop("match_id")
         .join(teams, F.col("id") == teams.match_id, "left").drop("match_id"))
    first = m.groupBy(*content).agg(F.min("id").alias("keep"), F.count("*").alias("copies"))
    report.add("matches", "same match entered twice", first.agg(F.sum(F.col("copies") - 1)).first()[0] or 0, "extra copy dropped")
    return {**t, "matches": t["matches"].join(first.select(F.col("keep").alias("id")), "id", "left_semi")}


def restore_side_ratings(t: dict[str, DataFrame], report: Report, repair: bool = True) -> dict[str, DataFrame]:
    rating = F.col("player_rating_at_match").cast("double")
    pair = (t["side_players"].groupBy(F.col("match_team_id").alias("id"))
            .agg(F.avg(rating).alias("from_players"), F.count("*").alias("n")).where("n = 2"))
    d = (t["sides"].join(pair, "id", "left")
         .withColumn("recorded", F.col("average_team_rating").cast("double")))
    wrong = d.where(F.abs(F.col("recorded") - F.col("from_players")) > 1)
    report.add("sides", "rating contradicts the players", wrong.count(),
               "recomputed from the players" if repair else "used as recorded")
    report.add("sides", "without two player ratings", d.where("from_players IS NULL").count(), "match set aside")
    d = d.where("from_players IS NOT NULL")
    d = d.withColumn("rating", F.col("from_players" if repair else "recorded"))
    return {**t, "sides": d.drop("average_team_rating", "recorded", "from_players", "n")}


def check_references(t: dict[str, DataFrame], report: Report) -> dict[str, DataFrame]:
    sides = (t["sides"].join(t["matches"].select(F.col("id").alias("match_id")), "match_id", "left_semi"))
    orphan = sides.join(t["teams"].select(F.col("id").alias("team_id")), "team_id", "left_anti")
    report.add("sides", "team not found", orphan.count(), "match set aside")
    whole = (sides.join(t["teams"].select(F.col("id").alias("team_id")), "team_id", "left_semi")
             .groupBy("match_id").agg(F.countDistinct("team_number").alias("n")).where("n = 2").select("match_id"))
    report.add("matches", "without two sides", t["matches"].count() - whole.count(), "set aside")
    g = t["games"]
    bad_score = ((F.greatest("team_one_score", "team_two_score") < F.col("target_score"))
                 | (F.abs(F.col("team_one_score") - F.col("team_two_score")) < F.col("win_by"))
                 | ((F.col("team_two_score") > F.col("team_one_score")).cast("int") + 1 != F.col("winning_team_number")))
    report.add("games", "impossible score", g.where(bad_score).count(), "reported")
    share = F.col("team_one_score") / (F.col("team_one_score") + F.col("team_two_score"))
    report.add("games", "wrong share of points", g.where(F.abs(share - F.col("actual_team_one_score_share")) > 1e-4).count(),
               "ignored, recomputed from the score")
    keep = lambda df, key="match_id": df.join(whole, df[key] == whole.match_id, "left_semi")  # noqa: E731
    return {**t, "matches": keep(t["matches"], "id"), "sides": keep(sides), "games": keep(g)}


def clean(spark: SparkSession, folder: str | Path, repair: bool = True) -> tuple[dict[str, DataFrame], Report]:
    """With repair=False the records are used as they are, which shows what the errors would have changed."""
    report, raw = Report(), load(spark, folder)
    for name, df in raw.items():
        report.add(name, "rows read", df.count(), "")
    t = fix_spelling(raw, report, repair)
    if repair:
        t = drop_duplicate_matches(t, report)
    t = restore_side_ratings(t, report, repair)
    t = check_references(t, report)
    t["players"] = t["players"].withColumn(
        "age", F.floor(F.months_between(F.to_date(F.lit(SEASON_END)), F.to_date("birth_date")) / 12).cast("int"))
    report.add("matches", "rows used", t["matches"].count(), "")
    return t, report
