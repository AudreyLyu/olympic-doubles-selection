"""Numbers and table rows of the report, from outputs/. Usage: python report/make_tables.py"""
import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "outputs"
base, raw = OUT / "250k", OUT / "250k_no_repair"
roster, raw_roster, top = (pd.read_csv(p) for p in (base / "roster.csv", raw / "roster.csv", base / "top10.csv"))
q, s, camp = pd.read_csv(base / "data_quality.csv"), pd.read_csv(base / "sensitivity.csv"), pd.read_csv(base / "development_camp.csv")
summary = json.loads((base / "summary.json").read_text())
LAND, DIV = {"US": "United States", "CA": "Canada"}, {"mens": "men", "womens": "women", "mixed": "mixed"}
key = ["country_code", "division", "role"]
got = lambda check, table=None: int(q[q.check.eq(check) & (q.table.eq(table) if table else True)].rows.sum())  # noqa: E731
n = lambda x: f"{int(x):,}"  # noqa: E731
m = {}

m |= dict(Matches=n(got("rows read", "matches")), Sides=n(got("rows read", "sides")), Players=n(got("rows read", "players")), Teams=n(got("rows read", "teams")),
          Used=n(got("rows used")), Duplicates=n(got("same match entered twice")), WrongRatings=n(got("rating contradicts the players")),
          WrongShare=f"{100 * got('rating contradicts the players') / got('rows read', 'sides'):.1f}", Spelling=n(got("spelling variants")),
          Shares=n(got("wrong share of points")), Eligible=n(summary["eligible_teams"]), Median=n(summary["median_rating"]), EliteShare=f"{1000 * summary['elite_share']:.0f}")
one, two = roster.set_index(key).loc[("US", "womens", "alternate")], raw_roster.set_index(key).loc[("US", "womens", "alternate")]
fixed = top.set_index("team_id").loc[two.team_id]
m |= dict(PickNow=str(one.team_id), PickRaw=str(two.team_id), ScoreNow=f"{one.score:,.1f}", ScoreRaw=f"{two.score:,.1f}", ScoreRawFixed=f"{fixed.score:,.1f}",
          Gain=f"{two.score - fixed.score:.0f}", Changed=str((roster.team_id != raw_roster.team_id).sum()), EliteUS=str(camp[camp.country_code.eq("US")].elite.sum()),
          EliteCA=str(camp[camp.country_code.eq("CA")].elite.sum()))
(HERE / "numbers.tex").write_text("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in m.items()))

rows = []
for (c, d), g in roster.groupby(["country_code", "division"], sort=False):
    for i, r in enumerate(g.itertuples()):
        rows.append(" & ".join([f"{LAND[c]}, {DIV[d]}" if i == 0 else "", r.role, str(r.team_id), f"{r.current_rating:,.0f}", f"{r.performance_rating:,.0f}",
                                f"{r.score:,.0f}", f"{r.wins}--{r.losses}", r.confidence]) + r" \\")
    rows.append(r"\addlinespace[2pt]")
(HERE / "roster_rows.tex").write_text("\n".join(rows[:-1]) + "\n")

names = [("weights_50_50", "Equal weights for rating and results"), ("no_guardrail", "No check of weak results"), ("weights_40_60", "40\\% rating, 60\\% results"),
         ("results_only", "Results only"), ("rating_only", "Rating only"), ("min_30_matches", "At least 30 matches instead of 20")]
count = lambda sc, role: int(s[s.scenario.eq(sc) & s.role.eq(role)].changed.sum())  # noqa: E731
(HERE / "rule_rows.tex").write_text("\n".join(f"{label} & {count(sc, 'primary')} & {count(sc, 'alternate')} \\\\" for sc, label in names) + "\n")
print(m)
