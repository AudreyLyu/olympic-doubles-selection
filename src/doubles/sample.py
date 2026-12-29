"""Make a small invented dataset with the same layout and the same kinds of errors, so the code runs without the course data.

    python -m doubles.sample --out data/sample            # with errors
    python -m doubles.sample --out data/sample_clean --clean

Ratings follow a bell curve around 1,500 with a small elite group above 4,000. Match results are drawn from the Elo win
probability, so the scoring has something real to find. Both versions share the random seed: apart from the injected
errors they are identical, which is what the tests rely on.
"""
from __future__ import annotations

import argparse
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd

PLAYERS, TEAMS, MATCHES = 2400, 900, 14000
DATES = pd.date_range("2025-01-01", "2025-12-31").strftime("%Y-%m-%d").to_numpy()


def play(rng, p: float) -> tuple[int, int]:
    """A game to 11, win by 2. The stronger side wins with probability p."""
    lose = int(rng.choice(np.arange(12), p=np.array([1, 1, 2, 3, 4, 5, 6, 7, 7, 7, 4, 3]) / 50))
    win = 11 if lose <= 9 else lose + 2
    return (win, lose) if rng.random() < p else (lose, win)


def build(seed: int = 7) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    country = rng.choice(["US", "CA"], PLAYERS, p=[0.6, 0.4])
    gender = rng.choice(["M", "F"], PLAYERS)
    elite = rng.random(PLAYERS) < 0.04
    rating = np.where(elite, rng.normal(4200, 80, PLAYERS), rng.normal(1500, 200, PLAYERS)).round(3)
    born = pd.Timestamp("2025-12-31") - pd.to_timedelta(rng.integers(15 * 365, 70 * 365, PLAYERS), "D")
    players = pd.DataFrame(dict(player_id=np.arange(1, PLAYERS + 1), gender=gender, birth_date=born.strftime("%Y-%m-%d"),
                                country_code=country, player_status=rng.choice(["ACTIVE", "INJURED", "RETIRED"], PLAYERS, p=[0.96, 0.02, 0.02]),
                                rating_value=rating))
    teams, members, idx = [], [], np.arange(PLAYERS)
    for k in range(1, TEAMS + 1):
        c, d = rng.choice(["US", "CA"]), rng.choice(["mens_doubles", "womens_doubles", "mixed_doubles"])
        want = {"mens_doubles": "MM", "womens_doubles": "FF", "mixed_doubles": "MF"}[d]
        top = rng.random() < 0.05                      # partners play at a similar level
        pick = [int(rng.choice(idx[(country == c) & (gender == g) & (elite == top)])) for g in want]
        while pick[0] == pick[1]:
            pick[1] = int(rng.choice(idx[(country == c) & (gender == want[1]) & (elite == top)]))
        teams.append(dict(id=k, team_type="competitive" if rng.random() < 0.9 else "ad_hoc", team_division=d, team_status="active", country_code=c))
        members += [dict(id=2 * k - 1 + i, team_id=k, player_id=p + 1, player_position=i + 1) for i, p in enumerate(pick)]
    teams, members = pd.DataFrame(teams), pd.DataFrame(members)
    pair = members.groupby("team_id").player_id.apply(list)
    strength = pair.map(lambda ps: rating[[p - 1 for p in ps]].mean())
    order = strength.sort_values().index.to_numpy()
    matches, sides, side_players, games = [], [], [], []
    formats = {"single_game": 1, "best_of_3": 3}
    for m in range(1, MATCHES + 1):
        at = int(rng.integers(0, TEAMS))               # opponents are close in strength
        near = np.clip(at + rng.integers(-12, 13), 0, TEAMS - 1)
        a, b = int(order[at]), int(order[near if near != at else (at + 1) % TEAMS])
        if set(pair[a]) & set(pair[b]):
            b = int(order[(at + 25) % TEAMS])
        r = {t: [round(rating[p - 1] + rng.normal(0, 15), 3) for p in pair[t]] for t in (a, b)}
        own, opp = np.mean(r[a]), np.mean(r[b])
        p, fmt = 1 / (1 + 10 ** ((opp - own) / 400)), str(rng.choice(list(formats)))
        won = [0, 0]
        for n in range(1, formats[fmt] + 1):
            x, y = play(rng, p)
            won[int(y > x)] += 1
            games.append(dict(id=len(games) + 1, match_id=m, game_number=n, team_one_score=x, team_two_score=y,
                              winning_team_number=1 + int(y > x), target_score=11, win_by=2, actual_team_one_score_share=round(x / (x + y), 4)))
        matches.append(dict(id=m, match_date=str(rng.choice(DATES)), region_id=int(rng.integers(1, 60)),
                            match_type=str(rng.choice(["recreational", "league", "tournament"])), match_format=fmt, winning_team_id=a if won[0] > won[1] else b))
        for number, t, w in ((1, a, won[0]), (2, b, won[1])):
            sides.append(dict(id=len(sides) + 1, match_id=m, team_number=number, team_id=t, team_score=w, average_team_rating=round(float(np.mean(r[t])), 3)))
            side_players += [dict(id=len(side_players) + 1 + i, match_team_id=len(sides), player_id=p, player_rating_at_match=v)
                             for i, (p, v) in enumerate(zip(pair[t], r[t]))]
    points = pd.DataFrame(games).eval("team_one_score + team_two_score").groupby(pd.DataFrame(games).match_id).sum()
    matches = pd.DataFrame(matches)
    matches["total_points_played"] = points.reindex(matches.id).to_numpy()
    return dict(teams=teams, team_memberships=members, player_master=players, matches=matches, match_teams=pd.DataFrame(sides),
                match_team_players=pd.DataFrame(side_players), match_games=pd.DataFrame(games))


def spoil(t: dict[str, pd.DataFrame], seed: int = 11) -> dict[str, pd.DataFrame]:
    """Spelling variants, matches entered twice, inflated side ratings, wrong shares of points."""
    rng, t = np.random.default_rng(seed), {k: v.copy() for k, v in t.items()}
    variants = [str.upper, str.title, lambda s: s.replace("_", "-"), lambda s: s.replace("_", " ")]
    for table, column in (("teams", "team_type"), ("teams", "team_division"), ("matches", "match_type"), ("matches", "match_format"), ("player_master", "gender")):
        rows = rng.choice(len(t[table]), max(3, len(t[table]) // 100), replace=False)
        change = (lambda s, _: s.lower()) if column == "gender" else (lambda s, k: variants[k](s))
        t[table].loc[rows, column] = [change(s, int(rng.integers(4))) for s in t[table].loc[rows, column]]
    again = rng.choice(t["matches"].id, 60, replace=False)
    new = dict(zip(again, range(int(t["matches"].id.max()) + 1, int(t["matches"].id.max()) + 61)))
    old_side = t["match_teams"][t["match_teams"].match_id.isin(new)]
    side_new = dict(zip(old_side.id, range(int(t["match_teams"].id.max()) + 1, int(t["match_teams"].id.max()) + 1 + len(old_side))))
    old_players = t["match_team_players"][t["match_team_players"].match_team_id.isin(side_new)]
    old_games = t["match_games"][t["match_games"].match_id.isin(new)]
    copies = dict(
        matches=t["matches"][t["matches"].id.isin(new)].assign(id=lambda d: d.id.map(new)),
        match_teams=old_side.assign(id=old_side.id.map(side_new), match_id=old_side.match_id.map(new)),
        match_team_players=old_players.assign(id=np.arange(len(old_players)) + t["match_team_players"].id.max() + 1, match_team_id=old_players.match_team_id.map(side_new)),
        match_games=old_games.assign(id=np.arange(len(old_games)) + t["match_games"].id.max() + 1, match_id=old_games.match_id.map(new)))
    for name, extra in copies.items():
        t[name] = pd.concat([t[name], extra], ignore_index=True)
    rows = rng.choice(len(t["match_teams"]), 150, replace=False)
    t["match_teams"].loc[rows, "average_team_rating"] = (t["match_teams"].loc[rows, "average_team_rating"] + rng.uniform(300, 1000, 150)).round(3)
    rows = rng.choice(len(t["match_games"]), 120, replace=False)
    t["match_games"].loc[rows, "actual_team_one_score_share"] = rng.uniform(0.05, 0.95, 120).round(4)
    return t


def write(t: dict[str, pd.DataFrame], folder: str | Path) -> None:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for name, df in t.items():
        for c in ("rating_value", "average_team_rating", "player_rating_at_match", "actual_team_one_score_share"):
            if c in df:
                df = df.assign(**{c: [Decimal(f"{v:.4f}" if c.endswith("share") else f"{v:.3f}") for v in df[c]]})
        df.to_parquet(folder / f"{name}.parquet", index=False)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--out", required=True)
    cli.add_argument("--clean", action="store_true")
    a = cli.parse_args()
    data = build()
    write(data if a.clean else spoil(data), a.out)
    print(f"{a.out}: {len(data['teams'])} teams, {len(data['matches']):,} matches")
