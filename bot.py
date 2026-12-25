"""
Polaris — Fullhouse Hackathon NLHE bot.

Strategy in four layers:

1. Preflop charts (6-max GTO-leaning open / 3-bet / 4-bet ranges by position).
2. Monte Carlo equity vs random opponent hands via eval7 (~4M evals/sec).
3. Postflop decision tree off (equity, pot odds, SPR, # opponents, position).
   Value/call thresholds *scale with multiway* — tighter when 3+ players are
   in the pot, since any one of them is more likely to have a real hand.
4. Live opponent profiling from `state["match_action_log"]` (rolling 200 ent.):
   per-opp VPIP / PFR / aggression / fold rate → maniac / nit / regular bucket.
   Adjusts preflop ranges (3-bet wider for value vs maniac, much tighter vs nit)
   and HU BB defense (defend almost any 2 cards vs a maniac open).

Design constraints:
- Single-file submission, no `data/` payload (everything fits in <30 KB).
- All decisions wrapped in try/except: any error returns a safe fold so the
  bot stays in the tournament.
- Module-level random uses a fixed seed at import time so behavior is
  reproducible run-to-run for a given engine seed.
- Decision time profiled at p99 ~15 ms (budget is 2000 ms — ~130x headroom).

Notable guardrails:
- Multiway (n_opp >= 2): no bluffing, value bets need higher equity, larger
  call buffer above pot odds. Variance is what kills you in 6-max field play.
- HU vs maniac in BB: defend almost any 2 cards (only fold low offsuit junk
  like 72o/52o). Pot odds make wide defense correct vs a 70%+ open frequency.
- Validator-safe: no banned imports (subprocess/threading/socket/etc),
  no eval/exec/__import__/getattr-on-builtins.
"""

import random
from collections import defaultdict

import eval7

BOT_NAME   = "Polaris"
BOT_AVATAR = "robot_2"


# ---------------------------------------------------------------------------
# Engine constants (mirroring engine/game.py — these are frozen rules)
# ---------------------------------------------------------------------------
SMALL_BLIND    = 50
BIG_BLIND      = 100
STARTING_STACK = 10_000


# ---------------------------------------------------------------------------
# Tunables — Monte Carlo simulation budgets per street
# eval7 does ~4M evals/sec on M-series silicon, so even 15000 sims with
# 5 opponents = 90k evals = ~22ms. Profiled p95 in real play: 15ms.
# Adaptive sim count downscales when the answer is obvious (equity far from
# any threshold) and upscales near close decisions.
# ---------------------------------------------------------------------------
MC_FAST_SIMS      = 500            # obviously dominated / obvious value
MC_NORMAL_SIMS    = 1500           # routine spot
MC_PRECISE_SIMS   = 4000           # close to a threshold; precision matters
WARMUP_SIMS       = 400            # touched once at hand 1 to JIT eval7

# Preflop bluff frequency baseline (used by _bluff_ok for 3-bet/4-bet bluffs).
# Postflop bluffs are gated by explicit f_min_bluff EV calc instead.
BLUFF_FREQ_BASE   = 0.22

# Deterministic RNG (seeded once at import)
_RNG = random.Random(0xC01D_DEC2)


# ---------------------------------------------------------------------------
# Bayesian priors for opponent stats. Each tuple is (prior_mean, k) where k
# is the effective prior sample size. Posterior estimate after observing
# `count` over `n` is:
#     theta_hat = (n*observed + k*prior_mean) / (n + k)
# With small n we trust the prior; with large n the data dominates.
# Reference values are the rough population averages for online 6-max NLHE.
# ---------------------------------------------------------------------------
_PRIOR_VPIP = (0.28, 20)
_PRIOR_PFR  = (0.16, 20)
_PRIOR_AGG  = (0.20, 15)
_PRIOR_FOLD = (0.35, 15)


def _shrink(count, n, prior_mean, prior_k):
    """Posterior mean under a Beta-Binomial prior (closed-form shrinkage)."""
    if n <= 0:
        return prior_mean
    return (count + prior_k * prior_mean) / (n + prior_k)


# ---------------------------------------------------------------------------
# Card / hand utilities
# ---------------------------------------------------------------------------
RANK_ORDER  = "23456789TJQKA"
RANK_TO_INT = {r: i for i, r in enumerate(RANK_ORDER, 2)}
SUITS       = "shdc"

VALID_ACTIONS = {"fold", "check", "call", "raise", "all_in"}


def _hand_key(hole):
    """Convert ['As', 'Kh'] to canonical 169-grid key like 'AKo' / 'AA' / 'T9s'."""
    r1, r2 = hole[0][0], hole[1][0]
    s1, s2 = hole[0][1], hole[1][1]
    if r1 == r2:
        return r1 + r1
    if RANK_TO_INT[r1] >= RANK_TO_INT[r2]:
        high, low = r1, r2
    else:
        high, low = r2, r1
    return high + low + ("s" if s1 == s2 else "o")


# ---------------------------------------------------------------------------
# Preflop charts — 6-max GTO-leaning ranges (sets of 169-grid keys)
# ---------------------------------------------------------------------------
_ALL_PAIRS = {r + r for r in RANK_ORDER}

# UTG ~13.5%
_OPEN_UTG = _ALL_PAIRS | {
    "AKs", "AQs", "AJs", "ATs",
    "KQs", "KJs", "KTs", "QJs", "QTs", "JTs",
    "T9s", "98s", "87s", "76s",
    "AKo", "AQo", "AJo", "KQo",
}

# HJ ~17%
_OPEN_HJ = _OPEN_UTG | {
    "A9s", "A8s", "A7s", "A6s", "A5s", "A4s", "A3s", "A2s",
    "K9s",
    "Q9s",
    "J9s",
    "T8s", "97s", "86s", "65s",
    "ATo", "KJo", "QJo",
}

# CO ~25%
_OPEN_CO = _OPEN_HJ | {
    "K8s", "K7s", "K6s", "K5s",
    "Q8s", "Q7s",
    "J8s",
    "T7s", "96s", "85s", "75s", "64s", "54s",
    "A9o", "A8o", "KTo", "K9o", "QTo", "Q9o", "JTo", "J9o", "T9o",
}

# BTN ~42%
_OPEN_BTN = _OPEN_CO | {
    "K4s", "K3s", "K2s",
    "Q6s", "Q5s", "Q4s", "Q3s", "Q2s",
    "J7s", "J6s", "J5s", "J4s",
    "T6s", "T5s", "T4s",
    "95s", "84s", "74s", "63s", "53s", "43s",
    "A7o", "A6o", "A5o", "A4o", "A3o", "A2o",
    "K8o", "K7o", "K6o",
    "Q8o", "Q7o",
    "J8o", "T8o",
    "98o", "87o", "76o", "65o", "54o",
}

# SB ~32% (folded to us, vs BB only)
_OPEN_SB = _OPEN_HJ | {
    "K8s", "K7s", "K6s", "K5s",
    "Q8s", "Q7s",
    "J8s",
    "T7s", "97s", "86s", "75s", "64s", "54s",
    "ATo", "A9o", "A8o", "A7o", "A6o", "A5o", "A4o", "A3o", "A2o",
    "K9o", "K8o", "Q9o", "J9o", "T9o", "98o", "87o", "76o", "65o",
}

PREFLOP_OPEN = {
    "UTG":  _OPEN_UTG,
    "UTG1": _OPEN_UTG,
    "MP":   _OPEN_HJ,
    "HJ":   _OPEN_HJ,
    "CO":   _OPEN_CO,
    "BTN":  _OPEN_BTN,
    "SB":   _OPEN_SB,
    "BB":   set(),  # never "open" from BB, we either check or 3-bet
}

# 3-bet ranges (when facing a single raise before us)
_3BET_VALUE = {"AA", "KK", "QQ", "JJ", "AKs", "AKo", "AQs"}
_3BET_BLUFF = {"A5s", "A4s", "A3s", "KJs", "KTs", "T9s", "98s", "76s"}

# Calling range vs a single open (call but don't 3-bet)
_CALL_VS_OPEN = {
    "TT", "99", "88", "77", "66", "55",
    "AQo", "AJs", "ATs", "KQs", "KJs", "KTs",
    "QJs", "QTs", "JTs", "T9s", "98s", "87s",
}

# 4-bet ranges (vs a 3-bet)
_4BET_VALUE = {"AA", "KK", "QQ"}  # v8: AK out of 4bet-value -> calls 3bets (was a top preflop bust cause)
_4BET_BLUFF = {"A5s", "A4s"}
_4BET_CALL  = {"JJ", "TT", "AQs", "AQo", "AKs", "AKo", "KQs", "QQ"}

# BB defense vs late opens (CO/BTN/SB) — wide
_BB_DEFEND_VS_LATE = _OPEN_CO | {
    "Q2s", "J3s", "J2s", "T3s", "T2s", "94s", "93s", "84s", "83s", "73s", "62s", "52s", "42s", "32s",
    "Q6o", "Q5o", "Q4o", "J7o", "J6o", "T7o", "97o", "86o", "75o", "64o", "53o",
    "K5o", "K4o", "K3o", "K2o",
}
_BB_DEFEND_VS_EARLY = _OPEN_HJ  # tighter vs UTG/HJ opens

# Premium hands that are never folded preflop
_PREMIUM = {"AA", "KK", "QQ", "JJ", "AKs", "AKo"}

# Hands too weak even in HU BB-defense vs a maniac. Bottom ~5% of grid
# (low offsuit unconnected). Suited / connected / Ax / Kx / pairs are all
# defended even at 0.45 pot odds.
_HU_TRASH = {
    "72o","73o","74o","82o","83o","84o","92o","93o","94o",
    "62o","63o","52o","53o","42o","43o","32o",
    "T2o","T3o","T4o","J2o","J3o","J4o","Q2o","Q3o","Q4o",
}


# ---------------------------------------------------------------------------
# Position
# ---------------------------------------------------------------------------
def _find_blinds(action_log):
    """Locate small_blind / big_blind seats from the engine's per-hand action_log."""
    sb = bb = None
    for a in action_log:
        act = a.get("action")
        if act == "small_blind" and sb is None:
            sb = a["seat"]
        elif act == "big_blind" and bb is None:
            bb = a["seat"]
        if sb is not None and bb is not None:
            break
    return sb, bb


_POS_TABLE = {
    2: ("BTN", "BB"),                                         # HU: dealer = SB = BTN
    3: ("BTN", "SB", "BB"),
    4: ("BTN", "SB", "BB", "UTG"),
    5: ("BTN", "SB", "BB", "UTG", "CO"),
    6: ("BTN", "SB", "BB", "UTG", "HJ", "CO"),
    7: ("BTN", "SB", "BB", "UTG", "UTG1", "HJ", "CO"),
    8: ("BTN", "SB", "BB", "UTG", "UTG1", "MP", "HJ", "CO"),
    9: ("BTN", "SB", "BB", "UTG", "UTG1", "UTG2", "MP", "HJ", "CO"),
}


def _position(state):
    """Return (label, btn_seat) for the current actor."""
    n = len(state["players"])
    sb, bb = _find_blinds(state["action_log"])
    me = state["seat_to_act"]
    if sb is None:
        return "BTN", me
    if n == 2:
        return ("BTN" if me == sb else "BB"), sb
    btn = (sb - 1) % n
    distance = (me - btn) % n
    table = _POS_TABLE.get(n, _POS_TABLE[6])
    if distance < len(table):
        return table[distance], btn
    return "MP", btn


# ---------------------------------------------------------------------------
# Opponent modeling — recomputed each call from the rolling 200-entry log.
# (The window shifts as the match progresses; an incremental counter would
# drift once the window starts evicting older entries, so we just recount.)
# ---------------------------------------------------------------------------
def _opponent_stats(state):
    """Returns dict[bot_id] -> stats dict computed from match_action_log."""
    stats = defaultdict(lambda: {
        "raises": 0, "calls": 0, "checks": 0, "folds": 0, "allins": 0,
        "vpip": 0, "pfr": 0, "n_hands": 0,
    })
    seen_first_action = set()
    log = state.get("match_action_log") or []
    for entry in log:
        bid    = entry.get("bot_id")
        action = entry.get("action")
        hand   = entry.get("hand_num")
        if not bid or not action:
            continue
        s = stats[bid]
        if   action == "raise":  s["raises"] += 1
        elif action == "call":   s["calls"]  += 1
        elif action == "check":  s["checks"] += 1
        elif action == "fold":   s["folds"]  += 1
        elif action == "all_in": s["allins"] += 1
        if (hand, bid) not in seen_first_action:
            seen_first_action.add((hand, bid))
            s["n_hands"] += 1
            if action in ("call", "raise", "all_in"):
                s["vpip"] += 1
            if action in ("raise", "all_in"):
                s["pfr"] += 1
    return stats


def _opp_profile(stats_dict, bot_id):
    """Bayesian-shrunk opponent profile + behavioural type.

    Shrinkage means small samples don't get classified as "maniac" off three
    aggressive actions — they default toward the population prior until we
    see enough evidence.
    """
    s = stats_dict.get(bot_id) or {
        "n_hands": 0, "vpip": 0, "pfr": 0,
        "raises": 0, "calls": 0, "checks": 0, "folds": 0, "allins": 0,
    }
    n_hands = s["n_hands"]
    n_acts  = s["raises"] + s["calls"] + s["checks"] + s["folds"] + s["allins"]

    vpip = _shrink(s["vpip"],                    n_hands, *_PRIOR_VPIP)
    pfr  = _shrink(s["pfr"],                     n_hands, *_PRIOR_PFR)
    agg  = _shrink(s["raises"] + s["allins"],    n_acts,  *_PRIOR_AGG)
    fold = _shrink(s["folds"],                   n_acts,  *_PRIOR_FOLD)

    # Classification — needs decent sample for confident label, otherwise "unknown"
    # Shrunk values pull toward population so even small-sample labels are sane.
    if n_acts < 4:
        otype = "unknown"
    elif pfr >= 0.40 or agg >= 0.45:
        otype = "maniac"
    elif vpip >= 0.50 and pfr <= 0.18:
        otype = "station"
    elif vpip <= 0.18 and pfr <= 0.10:
        otype = "nit"
    elif fold >= 0.50 and n_acts >= 8:
        otype = "overfolder"
    elif pfr / max(vpip, 0.01) >= 0.65:
        otype = "tag"
    else:
        otype = "regular"
    return {"type": otype, "n": n_hands, "n_acts": n_acts,
            "vpip": vpip, "pfr": pfr, "agg": agg, "fold": fold}


def _bot_id_for_seat(state, seat):
    """Map seat index -> bot_id via the players list."""
    for p in state["players"]:
        if p["seat"] == seat:
            return p["bot_id"]
    return None


def _last_raiser_profile(state, stats_dict):
    """Profile of the most recent preflop raiser other than us, or None if none."""
    me = state["seat_to_act"]
    last_raiser_seat = None
    for a in state["action_log"]:
        if a.get("action") in ("raise", "all_in") and a.get("seat") != me:
            last_raiser_seat = a["seat"]
    if last_raiser_seat is None:
        return None
    bid = _bot_id_for_seat(state, last_raiser_seat)
    if not bid:
        return None
    return _opp_profile(stats_dict, bid)


def _i_was_last_raiser(state):
    """True if WE put in the most recent voluntary raise/all_in on this hand.

    Used for c-bet detection: on the flop, the most recent raise must have
    been preflop (no flop action yet at first decision), so this becomes
    'were we the preflop aggressor'.
    """
    me = state["seat_to_act"]
    for a in reversed(state["action_log"]):
        if a.get("action") in ("raise", "all_in"):
            return a.get("seat") == me
    return False


def _value_threshold(n_opp):
    """Equity needed to bet/raise for value, scaled by opponent count.

    HU: 0.55. +0.08 per extra opponent in the pot. Caps at 0.85.
    Reasoning: in a multiway pot the chance someone has a real hand grows
    fast, so you need much more equity before betting thin value.
    """
    base = 0.55
    extra = max(0, n_opp - 1) * 0.08
    return min(0.85, base + extra)


def _strong_value_threshold(n_opp):
    """Equity needed for a big value bet (75-100% pot)."""
    return min(0.92, 0.72 + max(0, n_opp - 1) * 0.06)


# ---------------------------------------------------------------------------
# Explicit chip-EV math (the maths behind the heuristics)
# ---------------------------------------------------------------------------
def ev_call(pot, owed, equity, rho=1.0):
    """EV of calling `owed` into pot `pot` with raw equity `equity`.

    rho is the equity realization factor — fraction of pure equity we'll
    actually capture given position / hand-type. e.g. dominated broadway OOP
    might realize ~0.65 of its raw all-in equity.
    """
    eff = max(0.0, min(1.0, rho * equity))
    return eff * (pot + owed) - (1.0 - eff) * owed


def ev_bet(pot, bet, equity_if_called, fold_prob):
    """EV of betting `bet` chips into `pot`, given P(opp folds) and equity if called."""
    fold_prob = max(0.0, min(1.0, fold_prob))
    return fold_prob * pot + (1.0 - fold_prob) * (equity_if_called * (pot + bet) - bet)


def f_min_bluff(pot, bet, equity_if_called=0.0):
    """Minimum P(fold) for a bet to be +EV given our equity if called.

    F_min = (B − E·(P+B)) / (P + B − E·(P+B))    when E·(P+B) < B
    For pure bluff (E=0):  F_min = B / (P + B).
    """
    eq_val = equity_if_called * (pot + bet) - bet
    if eq_val >= 0:
        return 0.0          # already +EV with equity alone
    denom = pot + bet - equity_if_called * (pot + bet)
    if denom <= 0:
        return 1.0
    return (-eq_val) / denom


# ---------------------------------------------------------------------------
# Equity realization — how much of our raw equity we capture given hand+pos
# ---------------------------------------------------------------------------
def _equity_realization(key, position):
    """Realization factor ρ ∈ [0.5, 1.05].

    Premium hands realize ≈100%. Marginal offsuit OOP realizes ~55-65% of
    raw equity (we miss flops, get bluffed off, get value-owned).
    Small pairs IP can over-realize via implied odds → values >1 allowed.
    """
    pos_oop = position in ("SB", "BB")
    is_pair = (len(key) == 2)

    if key in {"AA", "KK", "QQ", "JJ", "AKs", "AKo"}:
        return 1.0
    if key in {"TT", "99", "88", "AQs", "AQo", "AJs"}:
        return 0.85 if pos_oop else 0.95
    if is_pair:
        # Small pairs set-mine; implied odds boost (>1 allowed)
        return 0.95 if pos_oop else 1.05

    suit = key[2] if len(key) == 3 else "x"
    if suit == "s":
        return 0.75 if pos_oop else 0.90
    return 0.55 if pos_oop else 0.75


# ---------------------------------------------------------------------------
# Fold-probability estimate by opponent type — used for bluff EV calc
# ---------------------------------------------------------------------------
# Per-opponent baseline P(fold | facing a moderate bet). Combined assuming
# independence: P(all fold) = ∏ P(opp_i folds).
_FOLD_BY_TYPE = {
    "nit":        0.55,
    "tag":        0.45,
    "regular":    0.42,
    "overfolder": 0.65,
    "station":    0.18,
    "maniac":     0.30,
    "unknown":    0.42,
}


def _estimate_fold_prob(state, ctx, bet_frac=0.5):
    """Estimate combined P(all live opponents fold to a `bet_frac`-of-pot bet).

    Uses opp profile baseline scaled by bet size (bigger bets fold a bit less).
    """
    me = state["seat_to_act"]
    stats = ctx["stats"]
    # Bigger bets typically *increase* folds for marginal hands but decrease
    # the fold rate of strong hands. Net effect roughly neutral in [0.4, 0.8].
    # Use a small linear factor centered at 0.5.
    size_factor = 1.0 + 0.10 * (0.5 - bet_frac)
    p_all_fold = 1.0
    n_live = 0
    for p in state["players"]:
        if p["seat"] == me or p.get("is_folded", False) or p.get("is_all_in", False):
            continue
        prof = _opp_profile(stats, p["bot_id"])
        base = _FOLD_BY_TYPE.get(prof["type"], 0.42)
        p_all_fold *= max(0.05, min(0.95, base * size_factor))
        n_live += 1
    if n_live == 0:
        return 1.0
    return p_all_fold


# ---------------------------------------------------------------------------
# Equity engine — Monte Carlo via eval7
# ---------------------------------------------------------------------------
def _build_remaining_deck(used_strs):
    """Build eval7 Card list excluding already-known cards."""
    return [eval7.Card(r + s) for r in RANK_ORDER for s in SUITS if (r + s) not in used_strs]


def equity_vs_random(hole, board, n_opponents, n_sims):
    """Probability hole-cards win + half ties, vs n_opponents holding random hands."""
    if n_opponents <= 0:
        return 1.0
    hole_e7  = [eval7.Card(c) for c in hole]
    board_e7 = [eval7.Card(c) for c in board]
    used = set(hole) | set(board)
    deck = _build_remaining_deck(used)

    cards_per_sim = n_opponents * 2 + (5 - len(board))
    if cards_per_sim > len(deck):
        return 0.5

    wins = 0.0
    sample = _RNG.sample
    eval_fn = eval7.evaluate
    n_opp = n_opponents
    extra_board = 5 - len(board)
    for _ in range(n_sims):
        s = sample(deck, cards_per_sim)
        opp_holes = [s[i*2:i*2+2] for i in range(n_opp)]
        runout    = s[n_opp*2:n_opp*2+extra_board]
        full_board = board_e7 + runout
        my_score  = eval_fn(hole_e7 + full_board)
        opp_scores = [eval_fn(oh + full_board) for oh in opp_holes]
        max_opp = max(opp_scores)
        if my_score > max_opp:
            wins += 1.0
        elif my_score == max_opp:
            n_winners = 1 + sum(1 for sc in opp_scores if sc == my_score)
            wins += 1.0 / n_winners
    return wins / n_sims


def adaptive_equity(hole, board, n_opponents, threshold=0.50, margin=0.10):
    """Adaptive Monte Carlo: cheap probe first, refine only if close to threshold.

    Saves compute when the answer is obviously fold or obviously value.
    """
    coarse = equity_vs_random(hole, board, n_opponents, MC_FAST_SIMS)
    # Far from any threshold → answer is obvious, no need for more sims
    if abs(coarse - threshold) > margin:
        return coarse
    # Mid-band: refine with a normal sample
    mid = equity_vs_random(hole, board, n_opponents, MC_NORMAL_SIMS)
    if abs(mid - threshold) > margin * 0.5:
        # Combined estimator (variance-weighted)
        return (coarse * MC_FAST_SIMS + mid * MC_NORMAL_SIMS) / (MC_FAST_SIMS + MC_NORMAL_SIMS)
    # Very close call: spend the extra cycles
    precise = equity_vs_random(hole, board, n_opponents, MC_PRECISE_SIMS)
    return (coarse * MC_FAST_SIMS + mid * MC_NORMAL_SIMS + precise * MC_PRECISE_SIMS) \
         / (MC_FAST_SIMS + MC_NORMAL_SIMS + MC_PRECISE_SIMS)


# ---------------------------------------------------------------------------
# Range-aware equity: opponent samples from a likely range, not uniform random.
# This is the fix for "I have 70% equity vs random but only 35% vs an opp who
# CHOSE to bet" — bettors have stronger ranges than random hands.
# ---------------------------------------------------------------------------
def _key_to_combos(key, used_strs):
    """Expand a 169-grid key (e.g. 'AA','AKs','AKo') into card-string combos,
    excluding any combos that conflict with already-known cards."""
    combos = []
    if len(key) == 2:
        rank = key[0]
        avail = [rank + s for s in SUITS if (rank + s) not in used_strs]
        for i in range(len(avail)):
            for j in range(i + 1, len(avail)):
                combos.append((avail[i], avail[j]))
        return combos
    r1, r2, suit = key[0], key[1], key[2]
    if suit == "s":
        for s in SUITS:
            c1, c2 = r1 + s, r2 + s
            if c1 in used_strs or c2 in used_strs:
                continue
            combos.append((c1, c2))
    else:
        for s1 in SUITS:
            for s2 in SUITS:
                if s1 == s2:
                    continue
                c1, c2 = r1 + s1, r2 + s2
                if c1 in used_strs or c2 in used_strs:
                    continue
                combos.append((c1, c2))
    return combos


def equity_vs_range(hole, board, range_keys, n_sims):
    """Probability our `hole` wins vs a single opponent drawn uniformly from
    the combo expansion of `range_keys` (a set of 169-grid keys)."""
    used = set(hole) | set(board)
    valid_combos = []
    for key in range_keys:
        valid_combos.extend(_key_to_combos(key, used))
    if not valid_combos:
        # Conflicted: fall back to random
        return equity_vs_random(hole, board, 1, n_sims)

    hole_e7  = [eval7.Card(c) for c in hole]
    board_e7 = [eval7.Card(c) for c in board]
    deck = _build_remaining_deck(used)
    cards_for_runout = 5 - len(board)

    wins = 0.0
    choice = _RNG.choice
    sample = _RNG.sample
    eval_fn = eval7.evaluate
    for _ in range(n_sims):
        opp = choice(valid_combos)
        opp_e7 = [eval7.Card(opp[0]), eval7.Card(opp[1])]
        # Filter the deck of the opponent's specific cards (not just the rank)
        avail = [c for c in deck if (str(c) != opp[0] and str(c) != opp[1])]
        runout = sample(avail, cards_for_runout) if cards_for_runout > 0 else []
        full_board = board_e7 + runout
        my_score = eval_fn(hole_e7 + full_board)
        opp_score = eval_fn(opp_e7 + full_board)
        if my_score > opp_score:
            wins += 1.0
        elif my_score == opp_score:
            wins += 0.5
    return wins / n_sims


def equity_river_exact_hu(hole, board):
    """Exact heads-up river equity by enumerating all C(50,2)=1225 opp hands.

    Costs 1225 eval7.evaluate calls (~0.3 ms) and returns the true equity
    against a uniform-random opponent hand. Massively more accurate than MC
    for the river (where there's no card-runout variance to average over).
    """
    used = set(hole) | set(board)
    deck = _build_remaining_deck(used)
    hole_e7  = [eval7.Card(c) for c in hole]
    board_e7 = [eval7.Card(c) for c in board]
    my_score = eval7.evaluate(hole_e7 + board_e7)
    wins = ties = losses = 0
    n_deck = len(deck)
    eval_fn = eval7.evaluate
    for i in range(n_deck):
        for j in range(i + 1, n_deck):
            opp_score = eval_fn([deck[i], deck[j]] + board_e7)
            if my_score > opp_score:
                wins += 1
            elif my_score == opp_score:
                ties += 1
            else:
                losses += 1
    total = wins + ties + losses
    if total == 0:
        return 0.5
    return (wins + 0.5 * ties) / total


def equity_vs_range_exact_river(hole, board, range_keys):
    """Exact HU river equity vs a 169-grid range. Enumerates every combo in
    the range that doesn't conflict with our cards / the board. Typical 25%
    range = ~330 combos = ~80 µs. Much faster than MC and exactly accurate."""
    used = set(hole) | set(board)
    valid_combos = []
    for key in range_keys:
        valid_combos.extend(_key_to_combos(key, used))
    if not valid_combos:
        return equity_river_exact_hu(hole, board)
    hole_e7  = [eval7.Card(c) for c in hole]
    board_e7 = [eval7.Card(c) for c in board]
    my_score = eval7.evaluate(hole_e7 + board_e7)
    eval_fn = eval7.evaluate
    wins = ties = 0
    for combo in valid_combos:
        opp_e7 = [eval7.Card(combo[0]), eval7.Card(combo[1])]
        opp_score = eval_fn(opp_e7 + board_e7)
        if my_score > opp_score:
            wins += 1
        elif my_score == opp_score:
            ties += 1
    total = len(valid_combos)
    return (wins + 0.5 * ties) / total


# Standard ranges used for range-aware equity calculations.
# Key insight: when an opponent has bet/raised, sample their hand from one of
# these instead of uniformly. Buckets calibrated to opponent type.
_RANGE_VERY_TIGHT = {  # ~6% — premium pair + AK
    "AA", "KK", "QQ", "JJ", "TT",
    "AKs", "AKo", "AQs",
}
_RANGE_TIGHT      = _OPEN_UTG          # ~13.5%, also reused as nit raising range
_RANGE_STANDARD   = _OPEN_CO           # ~25%, default opponent range
_RANGE_WIDE       = _OPEN_BTN          # ~42%
_RANGE_VERY_WIDE  = _OPEN_BTN | {      # ~55%, maniac-style
    "85o", "84o", "74o", "75o", "73s", "63s", "53s", "43s",
    "Q5o", "J6o", "J5o", "T6o", "T5o", "97o", "96o", "86o",
}


def _range_for_type(opp_type):
    """Map opponent type → presumed bet/raise range (169-grid keys)."""
    if opp_type == "nit":        return _RANGE_VERY_TIGHT
    if opp_type == "tag":        return _RANGE_TIGHT
    if opp_type == "regular":    return _RANGE_STANDARD
    if opp_type == "overfolder": return _RANGE_STANDARD
    if opp_type == "station":    return _RANGE_WIDE
    if opp_type == "maniac":     return _RANGE_VERY_WIDE
    return _RANGE_STANDARD       # unknown


# ---------------------------------------------------------------------------
# Bet sizing helpers
# ---------------------------------------------------------------------------
def _legal_raise(state, target):
    """Snap a target total-bet amount to the legal interval [min_raise_to, max_to].

    If target >= max_to, the engine will reinterpret a raise to max_to as all-in,
    which is exactly what we want for short-stack situations.
    """
    min_to     = state["min_raise_to"]
    stack      = state["your_stack"]
    bet_so_far = state["your_bet_this_street"]
    max_to     = stack + bet_so_far
    target = max(min_to, target)
    return min(target, max_to)


def _open_target(state):
    """Preflop open-raise sizing: 2.5x BB + 1 BB per limper."""
    target = int(2.5 * BIG_BLIND)
    me = state["seat_to_act"]
    n_limpers = sum(
        1 for a in state["action_log"]
        if a.get("action") == "call" and a.get("amount") == BIG_BLIND and a.get("seat") != me
    )
    target += n_limpers * BIG_BLIND
    return _legal_raise(state, target)


def _three_bet_target(state, position_oop):
    """3-bet sizing: 3x last raise IP, 3.5x OOP."""
    cur = state["current_bet"]
    mult = 3.5 if position_oop else 3.0
    return _legal_raise(state, int(cur * mult))


def _four_bet_target(state):
    """4-bet sizing: 2.2x last raise."""
    cur = state["current_bet"]
    return _legal_raise(state, int(cur * 2.2))


def _bet_or_raise_pct(state, frac_pot):
    """
    Build a 'raise' total target as fraction of the pot.

    - When current_bet == 0 (we're betting first this street): target = pot * frac.
    - When facing a bet: target = current_bet + frac * (pot + amount_to_call).
    """
    pot   = state["pot"]
    cur   = state["current_bet"]
    owed  = state["amount_owed"]
    if cur == 0:
        target = int(pot * frac_pot)
    else:
        raise_amount = int(frac_pot * (pot + owed))
        target = cur + raise_amount
    return _legal_raise(state, target)


# ---------------------------------------------------------------------------
# Aggression context — average opponent fold/agg, used to scale our bluff freq
# ---------------------------------------------------------------------------
def _bluff_ok(state, hand_id, street, stats_dict):
    """Per-spot bluff coin flip, seeded by hand_id+street so it's stable within a hand."""
    seed = hash((hand_id, street, "bluff")) & 0xFFFFFFFF
    coin = random.Random(seed).random()

    # If average opponent folds a lot, bluff more. If they're stations, bluff less.
    fold_rates = [s["folds"] / max(s["raises"]+s["calls"]+s["checks"]+s["folds"]+s["allins"], 1)
                  for s in stats_dict.values() if (s["raises"]+s["calls"]+s["checks"]+s["folds"]+s["allins"]) >= 4]
    avg_fold = (sum(fold_rates) / len(fold_rates)) if fold_rates else 0.30
    target = BLUFF_FREQ_BASE + (avg_fold - 0.30) * 0.5  # +/- depending on field
    target = max(0.05, min(0.45, target))
    return coin < target


# ---------------------------------------------------------------------------
# Preflop decision
# ---------------------------------------------------------------------------
def _count_preflop_raises(state):
    """Number of voluntary raises so far this hand (excluding blind posts)."""
    me = state["seat_to_act"]
    raises = 0
    for a in state["action_log"]:
        if a.get("action") in ("raise", "all_in") and a.get("seat") != me:
            raises += 1
    return raises


def _last_raiser_seat(state):
    me = state["seat_to_act"]
    last = None
    for a in state["action_log"]:
        if a.get("action") in ("raise", "all_in") and a.get("seat") != me:
            last = a["seat"]
    return last


def _preflop_decision(state, ctx):
    hole  = state["your_cards"]
    key   = _hand_key(hole)
    pos   = ctx["position"]
    stats = ctx["stats"]
    can_check = state["can_check"]
    owed = state["amount_owed"]
    pot  = state["pot"]

    raises_before = _count_preflop_raises(state)

    # No raises (might be limp pot or unopened) ----------------------------
    if raises_before == 0:
        if can_check:
            # We're BB with no raise, or limp behind in BB. Just take the free flop.
            return {"action": "check"}
        if key in PREFLOP_OPEN.get(pos, set()):
            return {"action": "raise", "amount": _open_target(state)}
        # SB completing into BB: only complete with playable hands; otherwise fold
        if pos == "SB" and key in (_OPEN_BTN | _PREMIUM):
            return {"action": "call"}
        return {"action": "fold"}

    # Facing one raise --------------------------------------------------------
    if raises_before == 1:
        raiser_profile = _last_raiser_profile(state, stats)
        raiser_type    = raiser_profile["type"] if raiser_profile else "unknown"
        is_oop         = pos in ("SB", "BB")

        # vs maniac: widen 3-bet for value, tighten flat-call (don't pay them off out of position)
        if raiser_type == "maniac":
            wider_value = _3BET_VALUE | {"TT", "99", "AJs", "AJo", "KQs"}
            if key in wider_value:
                return {"action": "raise", "amount": _three_bet_target(state, is_oop)}
            # vs maniac, don't 3-bet bluff (they don't fold) — flat-call wider for value
            wider_call = _CALL_VS_OPEN | {"66", "55", "44", "33", "22",
                                           "AJo", "ATo", "KJo", "KQo", "QJo",
                                           "K9s", "Q9s", "J9s", "76s", "65s"}
            if key in wider_call:
                return {"action": "call"}
            # HU BB vs maniac: defend almost any 2 cards. Pot odds are great
            # and the maniac's range is so wide we have equity with most hands.
            # Only fold the bottom of the grid (low offsuit unconnected).
            if pos == "BB" and len(state["players"]) == 2:
                pot_odds = owed / max(pot + owed, 1)
                if pot_odds < 0.45 and key not in _HU_TRASH:
                    return {"action": "call"}
            # Multiway BB defense: still wide but not nearly as wide as HU
            if pos == "BB":
                pot_odds = owed / max(pot + owed, 1)
                if key in _BB_DEFEND_VS_LATE and pot_odds < 0.45:
                    return {"action": "call"}
            return {"action": "fold"}

        # vs nit (rarely raises): respect their range — fold most non-premium 3-bet bluffs
        if raiser_type == "nit":
            if key in {"AA", "KK", "QQ", "AKs", "AKo"}:
                return {"action": "raise", "amount": _three_bet_target(state, is_oop)}
            if key in {"JJ", "TT", "99", "AQs", "AQo", "AJs", "KQs"}:
                return {"action": "call"}
            return {"action": "fold"}

        # Default vs unknown / regular / tag
        if key in _3BET_VALUE:
            return {"action": "raise", "amount": _three_bet_target(state, is_oop)}
        if key in _3BET_BLUFF and ctx["bluff_freq_ok"] and ctx["players_to_act"] <= 2:
            return {"action": "raise", "amount": _three_bet_target(state, is_oop)}
        if key in _CALL_VS_OPEN:
            return {"action": "call"}
        if pos == "BB":
            pot_odds = owed / max(pot + owed, 1)
            raiser_seat = _last_raiser_seat(state)
            late_raise = raiser_seat is None or _is_late_position(state, raiser_seat)
            defend_set = _BB_DEFEND_VS_LATE if late_raise else _BB_DEFEND_VS_EARLY
            if key in defend_set and pot_odds < 0.42:
                return {"action": "call"}
        return {"action": "fold"}

    # Facing a 3-bet (or more) -----------------------------------------------
    if raises_before >= 2:
        if key in _4BET_VALUE:
            return {"action": "raise", "amount": _four_bet_target(state)}
        # 4-bet bluff only vs a single 3-bet, in position, and at low frequency
        if (key in _4BET_BLUFF and ctx["bluff_freq_ok"]
                and raises_before == 2 and not (pos in ("SB", "BB"))):
            return {"action": "raise", "amount": _four_bet_target(state)}
        if key in _4BET_CALL:
            pot_odds = owed / max(pot + owed, 1)
            # cand_disc: don't stack off DOMINATED broadways to a big 4bet+/5bet
            # vs a non-maniac — that deep preflop cooler is a top bust source.
            rp = _last_raiser_profile(state, stats)
            rtype = rp["type"] if rp else "unknown"
            if (raises_before >= 3 and owed / BIG_BLIND >= 12 and rtype != "maniac"
                    and key in {"JJ", "TT", "AQs", "AQo", "KQs"}):
                return {"action": "fold"}
            if pot_odds < 0.36:
                return {"action": "call"}
        return {"action": "fold"}

    return {"action": "fold"}


def _is_late_position(state, seat):
    """Quick check: was the given seat in late position relative to the table?"""
    n = len(state["players"])
    sb, bb = _find_blinds(state["action_log"])
    if sb is None:
        return False
    if n == 2:
        return seat == sb  # HU: dealer = SB = late
    btn = (sb - 1) % n
    distance = (seat - btn) % n
    # 0=BTN, 1=SB, n-1=CO, n-2=HJ.  Treat 0/1/n-1 as late.
    return distance in (0, 1, n - 1)


# ---------------------------------------------------------------------------
# Postflop decision
# ---------------------------------------------------------------------------
def _active_opponents(state):
    me = state["seat_to_act"]
    return sum(1 for p in state["players"]
               if not p.get("is_folded", False) and p["seat"] != me)


def _spr(state):
    return state["your_stack"] / max(state["pot"], 1.0)


def _postflop_decision(state, ctx):
    hole   = state["your_cards"]
    board  = state["community_cards"]
    pot    = state["pot"]
    owed   = state["amount_owed"]
    stack  = state["your_stack"]
    can_check = state["can_check"]
    street = state["street"]

    n_opp     = max(_active_opponents(state), 1)
    multiway  = n_opp >= 2
    heads_up  = n_opp == 1

    val_thr  = _value_threshold(n_opp)
    big_thr  = _strong_value_threshold(n_opp)

    # Equity calculation — three modes by accuracy/cost tradeoff:
    #   1. River HU         → exact enumeration (1225 evals, ~0.3 ms, perfect)
    #   2. HU facing a bet  → range-aware MC vs bettor's presumed range
    #   3. Else             → adaptive MC vs uniform random opponents
    facing_bet = (owed > 0)
    if street == "river" and heads_up:
        # Exact enumeration vs uniform random opp. Tried range-aware exact
        # here too but it REGRESSED (+10k → +14k field): our preflop ranges
        # don't model river bettor ranges accurately enough — too narrow for
        # opps that bluff, costing us legitimate calls. Stick with vs-random.
        equity = equity_river_exact_hu(hole, board)
    elif heads_up and facing_bet:
        # Pre-river HU vs a bettor — sample from their presumed preflop range.
        # On flop/turn this approximation works because we're modeling
        # "did they get to this street with what kind of hand", not "what do
        # they bet right now".
        last_seat = _last_raiser_seat(state)
        bettor_bid = _bot_id_for_seat(state, last_seat) if last_seat is not None else None
        if bettor_bid:
            opp_type = _opp_profile(ctx["stats"], bettor_bid)["type"]
            opp_range = _range_for_type(opp_type)
            equity = equity_vs_range(hole, board, opp_range, MC_NORMAL_SIMS)
        else:
            equity = adaptive_equity(hole, board, 1, threshold=val_thr, margin=0.12)
    else:
        equity = adaptive_equity(hole, board, n_opp, threshold=val_thr, margin=0.12)
        # v9: multiway equity-vs-random is inflated — 2+ opponents who put money
        # in have stronger, board-correlated ranges. Discount the raw number
        # ONLY when facing a bet (checked/cheap multiway pots untouched, so we
        # don't over-fold). Scales with n_opp, larger on turn/river.
        if multiway and facing_bet:
            disc = 1.0 - min(0.12, 0.05 * (n_opp - 1) + (0.03 if street in ("turn", "river") else 0.0))
            equity *= disc

    pot_odds = owed / max(pot + owed, 1) if owed > 0 else 0.0
    spr      = _spr(state)
    pf_aggressor = ctx["was_pf_aggressor"]

    # ---- Checked to us ----------------------------------------------------
    if can_check:
        # Big value bet: clear ahead of n_opp opponents
        if equity >= big_thr:
            return {"action": "raise", "amount": _bet_or_raise_pct(state, 0.75)}
        # Standard value bet: ahead enough that bigger sample of opps still folds worse
        if equity >= val_thr:
            size = 0.60 if heads_up else 0.55
            return {"action": "raise", "amount": _bet_or_raise_pct(state, size)}
        # Thin value / protection — only HU and only if we beat random clearly
        if heads_up and equity >= 0.50 and street != "river" and ctx["position_late"]:
            return {"action": "raise", "amount": _bet_or_raise_pct(state, 0.45)}

        # ---- Bluffs / c-bets: gate by explicit EV (not coin flip) ---------
        # Multiway: never pure-bluff. Reference field overfolds individually
        # but the joint fold prob collapses fast. Hard rule.
        if multiway:
            return {"action": "check"}

        # HU bluff candidates: c-bet (we were PF aggressor) and pure stab IP
        is_cbet_spot = pf_aggressor and street == "flop"
        is_stab_spot = ctx["position_late"] and street != "river" and equity <= 0.32
        if is_cbet_spot or is_stab_spot:
            frac = 0.55 if is_cbet_spot else 0.50
            target = _bet_or_raise_pct(state, frac)
            bet_amt = target - state["your_bet_this_street"]
            f_required  = f_min_bluff(pot, bet_amt, equity_if_called=equity)
            f_estimated = _estimate_fold_prob(state, ctx, bet_frac=frac)
            margin = 0.03 if is_cbet_spot else 0.05
            if f_estimated >= f_required + margin:
                return {"action": "raise", "amount": target}

        return {"action": "check"}

    # ---- Facing a bet -----------------------------------------------------
    # Monster: shove or raise huge
    if equity >= big_thr + 0.08:
        if spr <= 1.5:
            return {"action": "all_in"}
        return {"action": "raise", "amount": _bet_or_raise_pct(state, 1.0)}

    # Strong: jam if low SPR, raise river, otherwise call
    if equity >= val_thr + 0.10:
        if spr <= 1.0:
            return {"action": "all_in"}
        # v8: stop raising rivers for thin value (one-pair / weak-two-pair
        # river raises spewed into value-heavy ranges — a top bust cause).
        # Genuine monsters still raise via the Monster block above.
        return {"action": "call"}

    # Calling decision: explicit EV. Apply ρ realization for non-river streets.
    # On the river there are no future cards, so ρ = 1.
    if street == "river":
        rho = 1.0
    else:
        rho = _equity_realization(_hand_key(hole), ctx["position"])
    ev = ev_call(pot, owed, equity, rho=rho)
    # cand_disc: river calldown discipline — vs a river bet HU the bettor's range
    # is value-weighted, so equity (vs random/range) overstates a bluff-catcher.
    # Require a cushion over pot odds before calling off one pair on the river.
    # cand_river2: extend the river bluff-catch cushion to MULTIWAY too — vs 2+
    # players the river bettor's range is even more value-weighted, so demand a
    # larger cushion before calling off one pair.
    if street == "river" and owed > 0 and equity < pot_odds + (0.08 if heads_up else 0.14):
        return {"action": "fold"}
    # v9: multiway risk penalty scales with chips actually committed (owed) and
    # how big the bet is vs the pot — not a token 5% of owed. A big multiway bet
    # must clear a real EV bar before we call off one pair / weak two pair into
    # 2+ value-weighted ranges.
    if heads_up:
        multiway_penalty = 0
    else:
        bet_frac = owed / max(pot, 1)
        multiway_penalty = owed * (0.10 + 0.10 * (n_opp - 1)) * (1.0 + max(0.0, bet_frac - 0.5))
    if ev > multiway_penalty:
        return {"action": "call"}

    # v8: removed the river bluff-raise — turning a busted hand into a big
    # raise was pure spew and a bust source. Just fold when calling isn't +EV.
    return {"action": "fold"}


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------
def decide(game_state):
    # Warmup hook: 30s budget at hand 1. JIT eval7 + warm caches.
    if game_state.get("type") == "warmup":
        try:
            equity_vs_random(["As", "Ks"], [],                  1, WARMUP_SIMS)
            equity_vs_random(["7c", "2d"], ["Th", "5h", "2s"],  1, WARMUP_SIMS)
        except Exception:
            pass
        return {"action": "fold"}

    try:
        action = _decide_inner(game_state)
        # Validate output schema
        if not isinstance(action, dict) or action.get("action") not in VALID_ACTIONS:
            return {"action": "fold"}
        if action["action"] == "raise" and "amount" not in action:
            action["amount"] = game_state.get("min_raise_to", BIG_BLIND)
        if action["action"] == "check" and not game_state.get("can_check", False):
            return {"action": "fold"}
        return action
    except Exception:
        return {"action": "fold"}


def _players_yet_to_act(state):
    """Count of active opponents who haven't taken a voluntary action yet.

    Useful preflop for sizing bluff frequency: more opponents behind = lower
    fold equity for a 3-bet bluff.
    """
    me = state["seat_to_act"]
    acted = set()
    for a in state["action_log"]:
        if a.get("action") in ("small_blind", "big_blind"):
            continue
        seat = a.get("seat")
        if seat is not None and seat != me:
            acted.add(seat)
    return sum(
        1 for p in state["players"]
        if not p.get("is_folded", False) and p["seat"] != me and p["seat"] not in acted
    )


def _decide_inner(state):
    position, btn = _position(state)
    stats = _opponent_stats(state)

    ctx = {
        "position":      position,
        "position_late": position in ("BTN", "CO", "HJ"),
        "btn_seat":      btn,
        "bluff_freq_ok": _bluff_ok(state, state.get("hand_id", ""), state.get("street", ""), stats),
        "stats":         stats,
        "players_to_act":   _players_yet_to_act(state),
        "was_pf_aggressor": _i_was_last_raiser(state),
    }

    if state.get("street") == "preflop":
        return _preflop_decision(state, ctx)
    return _postflop_decision(state, ctx)
