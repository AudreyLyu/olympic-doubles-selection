"""Every decision that shapes the result, in one place."""
from __future__ import annotations

from dataclasses import dataclass

COUNTRIES = ("US", "CA")
DIVISIONS = ("mens", "womens", "mixed")
SLOTS = [(c, d) for c in COUNTRIES for d in DIVISIONS]    # also the order in which players are claimed
SEASON_END = "2025-12-31"

# text columns and the values they may hold after spelling is standardised
VOCABULARY = {
    "teams": {
        "team_type": ("competitive", "ad_hoc"),
        "team_division": ("mens_doubles", "womens_doubles", "mixed_doubles", "open_doubles"),
        "team_status": ("active", "inactive", "dissolved"),
    },
    "players": {"gender": ("m", "f"), "player_status": ("active", "inactive", "injured", "retired")},
    "matches": {
        "match_type": ("recreational", "league", "tournament", "ladder", "challenge", "clinic"),
        "match_format": ("single_game", "best_of_2", "best_of_3"),
    },
}


@dataclass(frozen=True)
class Scoring:
    """Score = rating weight x current rating + (1 - rating weight) x performance rating."""
    name: str = "base"
    rating_weight: float = 0.6
    min_matches: int = 20
    guardrail: bool = True


BASE = Scoring()
SCENARIOS = (
    BASE,
    Scoring("weights_50_50", rating_weight=0.5),
    Scoring("weights_40_60", rating_weight=0.4),
    Scoring("rating_only", rating_weight=1.0),
    Scoring("results_only", rating_weight=0.0),
    Scoring("min_30_matches", min_matches=30),
    Scoring("no_guardrail", guardrail=False),
)

# confidence label of a team
WEAK_RESULTS = -0.05      # wins per match below what the ratings predict
CLEAR_LEAD = 30.0         # rating points ahead of the next team
GUARD_WINDOW = 30.0       # the guardrail looks this far below the top score

# development camp
CAMP_SIZE, CAMP_MAX_AGE, CAMP_MIN_MATCHES = 25, 25, 20
ELITE = 3000.0            # the rating distribution is empty between roughly 2,500 and 3,500
