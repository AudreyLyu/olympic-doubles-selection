"""Figures and data for the project page, from outputs/250k and outputs/250k_no_repair."""
import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
BASE, RAW, DOCS = ROOT / "outputs/250k", ROOT / "outputs/250k_no_repair", ROOT / "docs"
ACCENT, MARK, GREY, INK, SOFT = "#1d35f0", "#e8321a", "#c5ced4", "#12123a", "#5b5b74"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 11,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": SOFT, "axes.labelcolor": INK,
                     "xtick.color": SOFT, "ytick.color": INK, "svg.fonttype": "path"})


def ratings():
    d = pd.read_csv(BASE / "rating_distribution.csv").set_index("rating_from")["count"]
    d = d.reindex(range(int(d.index.min()), int(d.index.max()) + 100, 100), fill_value=0)
    fig, ax = plt.subplots(figsize=(5.8, 3.1))
    ax.bar(d.index + 50, d.to_numpy(), width=92, color=[ACCENT if x >= 3000 else GREY for x in d.index])
    ax.set_yscale("log")
    ax.set_ylim(0.8, d.max() * 2)
    ax.set_xlabel("Player rating")
    ax.set_ylabel("Players (log scale)")
    ax.text(1500, d.max() * 1.15, "everyone else", ha="center", va="bottom", color=SOFT)
    top = d[d.index >= 3000]
    ax.text(4200, top.max() * 1.7, f"elite: {int(top.sum()):,} players", ha="center", va="bottom", color=ACCENT, fontweight="bold")
    fig.tight_layout(pad=0.4)
    fig.savefig(DOCS / "img/ratings.svg")
    fig.savefig(DOCS / "img/ratings.pdf")


def main():
    roster, raw = pd.read_csv(BASE / "roster.csv"), pd.read_csv(RAW / "roster.csv")
    s = pd.read_csv(BASE / "sensitivity.csv")
    key = ["country_code", "division", "role"]
    places = roster[key].to_dict("records")
    picks = {name: g.set_index(key).team_id.reindex(pd.MultiIndex.from_frame(roster[key])).tolist() for name, g in s.groupby("scenario")}
    picks["records_as_they_are"] = raw.set_index(key).team_id.reindex(pd.MultiIndex.from_frame(roster[key])).tolist()
    facts = roster[["team_id", "score", "wins", "losses", "confidence"]].round(0).to_dict("records")
    (DOCS / "data.js").write_text("const PLACES = " + json.dumps(places) + ";\nconst PICKS = " + json.dumps(picks) + ";\nconst FACTS = " + json.dumps(facts) + ";\n")
    for f in ("roster", "sensitivity", "data_quality"):
        shutil.copy(BASE / f"{f}.csv", DOCS / f"{f}.csv")
    ratings()
    base = picks["base"]
    print({k: sum(a != b for a, b in zip(v, base)) for k, v in picks.items()})


if __name__ == "__main__":
    main()
