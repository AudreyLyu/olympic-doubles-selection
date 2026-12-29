"""The tests run on the invented sample, once clean and once with errors injected."""
import numpy as np
import pandas as pd
import pytest
from pyspark.sql import Row

from doubles import quality, run, sample, selection
from doubles import rules as R


@pytest.fixture(scope="session")
def spark():
    s = run.session("2g", partitions=4)
    yield s
    s.stop()


@pytest.fixture(scope="session")
def results(spark, tmp_path_factory):
    """Both versions of the sample, selected in full."""
    root, data, out = tmp_path_factory.mktemp("doubles"), sample.build(), {}
    for name, tables in (("clean", data), ("spoiled", sample.spoil(data))):
        sample.write(tables, root / name)
        run.select(spark, root / name, root / f"{name}_out")
        out[name] = {f.stem: pd.read_csv(f) for f in (root / f"{name}_out").glob("*.csv")}
    out["folder"] = root
    return out


def quality_count(results, version, check):
    q = results[version]["data_quality"]
    return int(q.loc[q.check.eq(check), "rows"].sum())


def test_errors_do_not_change_the_selection(results):
    for table, key in (("roster", "team_id"), ("development_camp", "player_id"), ("top10", "team_id")):
        a, b = results["clean"][table], results["spoiled"][table]
        assert a[key].tolist() == b[key].tolist(), table
    assert (results["clean"]["roster"].score - results["spoiled"]["roster"].score).abs().max() < 0.01


def test_every_injected_error_is_found(results):
    assert quality_count(results, "spoiled", "same match entered twice") == 60
    assert quality_count(results, "clean", "same match entered twice") == 0
    assert 140 <= quality_count(results, "spoiled", "rating contradicts the players") <= 150   # a few fall on dropped copies
    assert quality_count(results, "clean", "rating contradicts the players") == 0
    assert quality_count(results, "spoiled", "wrong share of points") > 100
    assert quality_count(results, "spoiled", "unknown value") == 0


def test_roster_rules(results):
    r = results["spoiled"]["roster"]
    assert len(r) == 12 and r.groupby(["country_code", "division"]).role.apply(set).map({"primary", "alternate"}.__eq__).all()
    assert pd.concat([r.player_1, r.player_2]).is_unique
    camp = results["spoiled"]["development_camp"]
    assert camp.groupby("country_code").size().tolist() == [25, 25] and camp.age.max() <= 25
    assert not set(camp.player_id) & set(r.player_1) | set(camp.player_id) & set(r.player_2)


def test_spelling_is_standardised(spark):
    d = spark.createDataFrame([Row(x=v) for v in ("ad-hoc", "Ad_Hoc", "AD HOC", " ad  hoc ")])
    assert {r[0] for r in d.select(quality.standard("x")).collect()} == {"ad_hoc"}


def card(spark, rows):
    base = dict(country_code="US", division="mens", excluded_because=None, matches=30, points_per_game=0.0, opponent_rating=4200.0, losses=0)
    return spark.createDataFrame([Row(**{**base, **r}) for r in rows], schema=(
        "country_code string, division string, excluded_because string, matches long, points_per_game double, opponent_rating double, "
        "losses long, team_id long, player_1 long, player_2 long, current_rating double, performance_rating double, wins long, above_expected double"))


def test_score_and_guardrail(spark, monkeypatch):
    monkeypatch.setattr(R, "SLOTS", [("US", "mens")])
    teams = card(spark, [
        dict(team_id=1, player_1=1, player_2=2, current_rating=4300.0, performance_rating=4250.0, wins=12, above_expected=-0.10),   # top, weak results
        dict(team_id=2, player_1=3, player_2=4, current_rating=4270.0, performance_rating=4280.0, wins=18, above_expected=0.02),    # 6 points behind
        dict(team_id=3, player_1=2, player_2=5, current_rating=4260.0, performance_rating=4260.0, wins=17, above_expected=0.01),    # shares player 2
        dict(team_id=4, player_1=6, player_2=7, current_rating=4100.0, performance_rating=4100.0, wins=16, above_expected=0.00)])
    c = selection.scorecard(teams)
    assert {r.team_id: r.score for r in c.collect()}[1] == pytest.approx(0.6 * 4300 + 0.4 * 4250)
    assert [(d["team_id"], d["role"], d["guardrail"]) for d in selection.roster(c)] == [(2, "primary", True), (1, "alternate", False)]
    plain = R.Scoring("no_guardrail", guardrail=False)
    assert [d["team_id"] for d in selection.roster(selection.scorecard(teams, plain), plain)] == [1, 2]


def test_team_results_match_a_separate_calculation(results):
    """Wins and performance ratings of the ten best teams per group, recomputed from the raw clean files with pandas."""
    read = lambda f: pd.read_parquet(results["folder"] / "clean" / f"{f}.parquet")  # noqa: E731
    sides, matches = read("match_teams"), read("matches").set_index("id")
    sides["rating"] = sides.average_team_rating.astype(float)
    other = sides.merge(sides, on="match_id", suffixes=("", "_opp")).query("team_number != team_number_opp")
    other["win"] = other.team_id == other.match_id.map(matches.winning_team_id)
    want = other.groupby("team_id").agg(n=("win", "size"), wins=("win", "sum"), opp=("rating_opp", "mean"))
    want["performance"] = want.opp + 400 * np.log10((want.wins + 0.5) / (want.n - want.wins + 0.5))
    got = results["spoiled"]["top10"].set_index("team_id")
    assert len(got) > 40
    assert (got.wins == want.wins.reindex(got.index)).all()
    assert (got.performance_rating - want.performance.reindex(got.index)).abs().max() < 0.01
