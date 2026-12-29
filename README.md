# Twelve teams from 4.3 million matches

Which pairs should represent the United States and Canada in Olympic doubles, and which young players should train for
the next Games? This project answers with a short scoring rule and a long look at the records, because one wrong
rating in 8.6 million would have changed the roster.

[Project page](https://audreylyu.github.io/olympic-doubles-selection/) · [Report (PDF)](docs/report.pdf) · [Video](https://youtu.be/sVKoPb_TqeE)

## What it does

1. **Repairs the records.** Spelling variants are standardized, matches entered twice are dropped, and each team's match
   rating is recomputed from its two players. Every change is counted in `data_quality.csv`.
2. **Finds who qualifies.** Two active players from the team's country, genders that fit the division, at least 20
   matches in 2025.
3. **Scores the teams.** 60% current rating and 40% performance rating, the level at which a team's record against its
   opponents would be expected.
4. **Fills the roster.** A primary and an alternate for each country and division, no player twice, and a check that
   the top team has not lost more than its rating predicts.
5. **Names a development camp.** 25 players per country aged 25 or under, ranked by rating plus the gain over the season.
6. **Tests the answer.** Six other rules are run on the same data, and every pick that changes is listed.

## Results on the full dataset

| Records | |
|---|---:|
| Matches read | 4,310,550 |
| Matches entered twice, dropped | 5,381 |
| Team ratings that contradict the players, recomputed | 25,869 |
| Spelling variants repaired | 29,263 |
| Teams that qualify | 104,523 |

- Without the repairs, the U.S. women's alternate would be a different team. The cause is one match in which an
  opponent was recorded at 5,000 while its two players averaged 4,384.
- Equal weights for ratings and results change one of twelve picks. Requiring 30 matches instead of 20 changes ten.
- The data comes in a clean and a corrupted version. After the repairs, the corrupted version gives the same roster,
  the same top ten in every group and the same camp as the clean one.

## Run it

```bash
conda env create -f environment.yml && conda activate doubles
pip install -e . --no-deps
python -m doubles.sample --out data/sample                    # an invented dataset with known errors
python -m doubles.run --data data/sample --out outputs/sample # about a minute
pytest                                                        # six tests, about a minute
```

Add `--no-repair` to see what the errors would have changed. The code uses plain PySpark and also runs on Databricks.

## Layout

| Path | Contents |
|---|---|
| `src/doubles/rules.py` | every decision that shapes the result: weights, minimums, thresholds, scenarios |
| `src/doubles/quality.py` | reading, repairs and the count of every change |
| `src/doubles/measures.py` | results and ratings of teams and players |
| `src/doubles/selection.py` | scoring, roster rules, camp, sensitivity |
| `src/doubles/run.py` | the full run; nothing is written unless nine conditions hold |
| `src/doubles/sample.py` | the invented dataset |
| `outputs/` | results on the full dataset, with and without repairs |

## Credits

By Audrey Lyu. This independent version grew out of a four-person team project in DSB 6000, Data Science Strategy and
Leadership, at Wayne State University; the code in this repository is my own. The case, the North American Pickleball
Association and its synthetic data were created by Brett Vermette for the course. The data and course materials are not
included here. Thanks to my teammates Ashana Durham, Tahmid Islam and Nikhil Pillai.
