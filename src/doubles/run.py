"""Run the whole selection on one folder of parquet files.

    python -m doubles.run --data data/sample --out outputs/sample
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import pandas as pd
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

from . import measures, quality, selection
from . import rules as R


def session(memory: str = "6g", partitions: int = 24) -> SparkSession:
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)      # workers use this interpreter, not the first on the path
    return (SparkSession.builder.master("local[6]").appName("doubles").config("spark.driver.memory", memory)
            .config("spark.sql.shuffle.partitions", partitions).config("spark.sql.session.timeZone", "UTC")
            .config("spark.ui.enabled", "false").config("spark.log.level", "ERROR").getOrCreate())


def verify(places: list[dict], camp: pd.DataFrame, card, changes: list[dict]) -> dict[str, bool]:
    """Conditions that must hold before anything is written."""
    players = [p for d in places for p in (d["player_1"], d["player_2"])]
    off = card.where(F.abs(F.col("score") - (R.BASE.rating_weight * F.col("current_rating")
                                             + (1 - R.BASE.rating_weight) * F.col("performance_rating"))) > 1e-6).count()
    ranks = card.groupBy("country_code", "division").agg(F.max("rank").alias("a"), F.count("*").alias("b")).where("a <> b").count()
    return {
        "one primary and one alternate in each of six groups": len({(d["country_code"], d["division"], d["role"]) for d in places}) == 12,
        "24 different roster players": len(set(players)) == 24,
        "scores recompute from their parts": off == 0,
        "ranks run without gaps": ranks == 0,
        "every scored team has enough matches": card.where(F.col("matches") < R.BASE.min_matches).count() == 0,
        "25 camp players per country": camp.groupby("country_code").size().to_dict() == dict.fromkeys(R.COUNTRIES, R.CAMP_SIZE),
        "camp players are 25 or younger": bool((camp.age <= R.CAMP_MAX_AGE).all()),
        "no camp player is on the roster": not set(camp.player_id) & set(players),
        "the base scenario equals the roster": not any(c["changed"] for c in changes if c["scenario"] == "base"),
    }


def select(spark: SparkSession, folder: str | Path, out: str | Path, repair: bool = True) -> dict:
    start = time.time()
    t, report = quality.clean(spark, folder, repair)
    sides = measures.match_sides(t).cache()
    players = measures.player_measures(t, sides).cache()
    teams = measures.team_measures(t, sides, players).cache()
    card = selection.scorecard(teams).cache()
    places = selection.roster(card)
    camp = selection.camp(players, places).toPandas()
    changes = selection.sensitivity(teams, places)
    checks = verify(places, camp, card, changes)
    if not all(checks.values()):
        raise RuntimeError(f"not written, failed: {[k for k, ok in checks.items() if not ok]}")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    reasons = teams.groupBy(F.coalesce("excluded_because", F.when(F.col("matches") < R.BASE.min_matches, "fewer than 20 matches"),
                                       F.lit("eligible")).alias("status")).count().toPandas()
    keep = lambda d: d.round(4)  # noqa: E731
    keep(pd.DataFrame(places)).to_csv(out / "roster.csv", index=False)
    keep(camp).to_csv(out / "development_camp.csv", index=False)
    keep(card.where("rank <= 10").select(*selection.TEAM_FIELDS).orderBy("country_code", "division", "rank").toPandas()).to_csv(out / "top10.csv", index=False)
    pd.DataFrame(changes).to_csv(out / "sensitivity.csv", index=False)
    pd.DataFrame(report.rows).to_csv(out / "data_quality.csv", index=False)
    reasons.sort_values("count", ascending=False).to_csv(out / "eligibility.csv", index=False)
    (players.groupBy((F.floor(F.col("current_rating") / 100) * 100).cast("int").alias("rating_from")).count().orderBy("rating_from")
     .toPandas().to_csv(out / "rating_distribution.csv", index=False))
    q = players.where("player_status = 'active'").select(F.percentile_approx("current_rating", 0.5).alias("median"),
                                                         F.avg((F.col("current_rating") >= R.ELITE).cast("int")).alias("elite")).first()
    summary = dict(eligible_teams=int(reasons.set_index("status")["count"].get("eligible", 0)), players=players.count(),
                   matches=t["matches"].count(), median_rating=float(q["median"]), elite_share=float(q["elite"]), checks=checks,
                   seconds=round(time.time() - start))
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    return summary


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--data", required=True)
    cli.add_argument("--out", required=True)
    cli.add_argument("--memory", default="6g")
    cli.add_argument("--no-repair", action="store_true", help="use the records as they are")
    a = cli.parse_args()
    s = select(session(a.memory), a.data, a.out, repair=not a.no_repair)
    print(json.dumps(s, indent=1))
