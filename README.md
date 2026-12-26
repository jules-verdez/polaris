# Polaris

A single-file 6-max No-Limit Hold'em (NLHE) poker bot built for the **Fullhouse Hackathon** (Round 1 / Qualifier submission — 23rd place).

## Overview

Polaris is structured in four layers inside a single standalone file ([`bot.py`](bot.py)) with no external data files:

1. **Position-aware preflop charts** — 6-max open, 3-bet (value + bluff), call, BB defense, and 4-bet ranges across positions (`UTG` through `BB`), with 4-bet/5-bet calldown discipline against dominated broadways.
2. **Equity engine (`eval7`)** — Adaptive Monte Carlo rollouts vs. uniform ranges (500 / 1,500 / 4,000 sims based on decision proximity), range-aware Monte Carlo when facing a heads-up bet, and exact heads-up river equity against a uniformly random hand. With two hole cards and five board cards known, 45 cards remain, giving $\binom{45}{2} = 990$ possible opponent hands.
3. **Postflop EV & multiway decision tree** — Explicit chip-EV calling (`ev_call`) with position/hand-type equity realization ($\rho$), EV-gated heads-up c-bets/bluffs (`f_min_bluff`), multiway equity discounting and scaled risk penalties, plus HU and multiway river calldown cushions.
4. **Live opponent profiling** — Recomputes per-opponent VPIP, PFR, aggression, and fold rates from the rolling `match_action_log` using Beta-Binomial Bayesian shrinkage, classifying opponents into `maniac`, `station`, `nit`, `overfolder`, `tag`, or `regular` to adjust preflop ranges and fold-equity estimates.

## Requirements

- Python 3.10+
- [`eval7`](https://pypi.org/project/eval7/)

## Interface

The engine invokes `decide(game_state)` in [`bot.py`](bot.py):

```python
from bot import decide

# Optional warmup before hand 1
decide({"type": "warmup"})

# Action decision during a hand
action = decide(game_state)
# -> {"action": "fold" | "check" | "call" | "all_in"} or {"action": "raise", "amount": int}
```

Every decision is wrapped in error handling and schema validation so unexpected inputs safely fall back to `"fold"`.
