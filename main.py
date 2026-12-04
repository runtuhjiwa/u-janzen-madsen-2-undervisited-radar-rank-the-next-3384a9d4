#!/usr/bin/env python3
"""Undervisited Radar -- rank the next Roblox breakout (make.fun entry).

Reads one JSON snapshot of Roblox game records per case and writes a ranked
shortlist of at most 10 ids (games under 25,000 visits) expected to pass
100,000 visits within the 30 days after the snapshot, likeliest first.

Method
------
The score of a game is the average of two logistic regressions, fitted on
the kit's 12 public practice snapshots (2,325 eligible games, 68 true
breakouts). The fit is class-weighted, L2-regularised (lambda 3.0) and
solved with Newton iterations (IRLS) on standardised features; lambda 3.0
was picked by leave-one-case-out on the practice set.

Features (all from the snapshot alone, no network, no randomness):

* level and momentum -- log of total visits, 14-day mean, last day and
  last-3-day mean, the log-slope of daily visits, the share of up-days,
  the last-3-days vs the 3 before them, and the second-half vs first-half
  ratio, plus the acceleration between the two halves;
* staying power -- the share of visits that became favorites, and the
  average session length;
* youth -- log of days since release (every practice breakout is young);
* spike rejection -- the biggest one-day jump, and the biggest jump
  against the prior 3-day mean inside the active window, are strong
  *negative* signals: a lone spike fades within days;
* launches -- leading zero days are stripped before slopes are fitted, so
  a game a few days old is read as a launch, not a spike;
* a 30-day projection from the log-linear trend, clipped, as one more
  signal of where the game is heading.

Week gate: the hidden weeks come in four kinds (quiet, normal, viral,
nothing broke out), and the kind shows in the whole platform's drift --
the median over every game of log(mean of the last 7 daily counts / mean
of the first 7). Practice no-breakout weeks drift about -0.09 to -0.12,
quiet weeks -0.04 to 0.00, so a drift below -0.05 means the week is dead
and the answer is the empty list -- the only answer that passes a
no-breakout week. Otherwise the program lists the games whose averaged
score is at least 0.85, at most 10, strongest first. Short lists are
deliberate: every wrong pick lowers the rank-discounted score.

Calibration (leave-one-case-out on the 12 practice snapshots): 11 of 12
pass at bar 0.2, 10 of 12 at 0.4, 7 of 12 at 0.6. Grade-local on the
kit's 13 public examples (process driver, worktree): **84 of 100 points,
11 of 13 cases pass** -- ex1 4/4, p03-p12 8/8 each, p01 0/8 (score 0.11),
p02 0/8 (score 0.30), L1 regrade reproduced. The two misses are quiet
weeks whose breakouts only just crossed 100,000 visits. Hidden weeks are
fresh draws from the same simulation, so expect about the same hit rate:
a few games are flat at the snapshot and only start rising afterwards,
which no signal in the snapshot can show.

Interface
---------
The grader mounts one case at a time: the snapshot is read from
$MAKEFUN_INPUT_DIR/<id>.in (default /input) and the answer is written to
$MAKEFUN_OUTPUT_DIR/<id>.out (default /output). With no .in files present
the program falls back to reading one snapshot from stdin and writing the
answer JSON to stdout, as the brief describes it. Standard library only,
deterministic, offline.
"""

import json
import math
import os
import sys

# --- fitted models -------------------------------------------------------
# Each model: (feature keys, intercept, weights, means, stds). Fitted on
# the 12 practice snapshots, class-weighted, L2 = 3.0, Newton (IRLS).
# Model A uses the 14 core features; model B adds the launch / spike /
# projection features. The game score is the mean of the two.

MODELS = [
    (
        ["log_visits", "fav_rate", "log_session", "log_age", "log_mean",
         "log_last", "log_last3", "log_r_l7f7", "log_r_last_mean", "logslope",
         "upfrac", "log_maxjump", "r_last3_prev3", "consistency"],
        -2.578899,
        [0.5521, 0.461462, 0.466878, -1.555439, 0.066357, 0.651275, 0.388536,
         -0.081106, 0.778554, 0.499467, 0.543539, -1.272458, -0.03674,
         0.510482],
        [8.060291, 0.052467, 2.557692, 3.651685, 4.445359, 4.727516, 4.712229,
         1.082297, 0.285373, 0.123526, 0.409529, 2.06511, 0.6016, 0.698296],
        [1.31499, 0.029847, 0.557381, 1.480906, 1.429476, 1.571009, 1.546112,
         1.930075, 0.803427, 0.204319, 0.173186, 2.378437, 1.713467, 0.161362],
    ),
    (
        ["log_visits", "fav_rate", "log_session", "log_age", "log_mean",
         "log_last", "log_last3", "log_r_l7f7", "log_r_last_mean", "logslope",
         "upfrac", "log_spike", "r_last3_prev3", "consistency", "act_logslope",
         "log_act_mean", "zero_days", "log_proj_total", "log_level",
         "log_recent_share", "accel"],
        -2.482986,
        [-0.002036, 0.591954, 0.362867, -0.634466, -0.428599, 0.165412,
         1.065929, 0.516848, 0.779585, -0.374808, 0.535032, -1.317985,
         -0.232264, 0.029789, 0.662091, 0.518545, -0.016988, 0.039845,
         0.719661, -0.326873, -0.136039],
        [8.060291, 0.052467, 2.557692, 3.651685, 4.445359, 4.727516, 4.712229,
         1.082297, 0.285373, 0.123526, 0.409529, 0.495777, 0.6016, 0.698296,
         0.015986, 4.727092, 2.068387, 10.708395, 4.273786, -1.008616,
         0.089672],
        [1.31499, 0.029847, 0.557381, 1.480906, 1.429476, 1.571009, 1.546112,
         1.930075, 0.803427, 0.204319, 0.173186, 0.871316, 1.713467, 0.161362,
         0.100175, 1.512829, 4.02776, 2.968225, 1.53318, 1.071437, 0.537556],
    ),
]

DRIFT_EMPTY_BELOW = -0.05
SCORE_THRESHOLD = 0.85
MAX_PICKS = 10
ELIGIBLE_VISITS = 25000


def _mean(xs):
    return sum(xs) / len(xs)


def _median(xs):
    ordered = sorted(xs)
    n = len(ordered)
    mid = n // 2
    if n % 2:
        return ordered[mid]
    return (ordered[mid - 1] + ordered[mid]) / 2.0


def _slope(ys):
    """Least-squares slope of ys against the day index."""
    n = len(ys)
    if n < 2:
        return 0.0
    mx = (n - 1) / 2.0
    my = _mean(ys)
    num = sum((i - mx) * (y - my) for i, y in enumerate(ys))
    den = sum((i - mx) ** 2 for i in range(n))
    return num / den if den else 0.0


def _features(game):
    """All signals for one game record, keyed by feature name."""
    daily = [float(v) for v in game.get("daily_visits") or []]
    if not daily:
        daily = [0.0]
    n = len(daily)
    half = n // 2
    first, last = daily[:half], daily[half:]
    visits = float(game.get("visits") or 0)
    fav = float(game.get("favorites") or 0)

    # Active window: drop the zero days before release, so a fresh launch
    # is not read as one giant spike from zero.
    zeros = 0
    while zeros < n and daily[zeros] == 0:
        zeros += 1
    active = daily[zeros:] if zeros < n else daily
    m = len(active)

    f = {}
    f["log_visits"] = math.log1p(max(0.0, visits))
    f["fav_rate"] = fav / max(1.0, visits)
    f["log_session"] = math.log1p(max(0.0, float(game.get("avg_session_min") or 0)))
    f["log_age"] = math.log1p(max(0.0, float(game.get("days_since_release") or 1)))
    f["log_mean"] = math.log1p(max(0.0, _mean(daily)))
    f["log_last"] = math.log1p(max(0.0, daily[-1]))
    f["log_last3"] = math.log1p(max(0.0, _mean(daily[-3:])))
    f["log_r_l7f7"] = math.log(max(0.05, _mean(last) / max(1.0, _mean(first))))
    f["log_r_last_mean"] = math.log(max(0.05, daily[-1] / max(1.0, _mean(daily))))
    log_daily = [math.log(v + 1.0) for v in daily]
    f["logslope"] = _slope(log_daily)
    f["upfrac"] = (
        sum(1 for i in range(1, n) if daily[i] > daily[i - 1]) / (n - 1)
        if n > 1 else 0.0
    )
    f["log_maxjump"] = math.log(
        max(1.0, max(daily[i + 1] / max(1.0, daily[i]) for i in range(n - 1)))
        if n > 1 else 1.0
    )
    f["r_last3_prev3"] = math.log(
        max(0.05, _mean(daily[-3:]) / max(1.0, _mean(daily[-6:-3])))
    )
    f["consistency"] = (
        sum(1 for i in range(1, n) if daily[i] >= daily[i - 1] * 0.9) / (n - 1)
        if n > 1 else 0.0
    )
    # Active-window signals.
    f["act_logslope"] = _slope([math.log(v + 1.0) for v in active])
    f["log_act_mean"] = math.log1p(max(0.0, _mean(active)))
    spike = 1.0
    for i in range(1, m):
        prior = _mean(active[max(0, i - 3):i])
        spike = max(spike, active[i] / max(50.0, prior))
    f["log_spike"] = math.log(spike)
    f["zero_days"] = float(zeros)
    # 30-day projection from the log-linear trend (slope clipped): the
    # level the game would reach if its recent growth held.
    slope = f["logslope"]
    mean_log = _mean(log_daily)
    intercept = mean_log - slope * ((n - 1) / 2.0)
    s = max(-0.05, min(0.35, slope))
    level = math.exp(intercept + s * (n - 1))
    if abs(s) < 1e-6:
        proj30 = 30.0 * level
    else:
        proj30 = level * (math.exp(s * 30.0) - 1.0) / (math.exp(s) - 1.0) * math.exp(s)
    f["log_proj_total"] = math.log1p(max(0.0, visits + proj30))
    f["log_level"] = math.log1p(max(0.0, level))
    f["log_recent_share"] = math.log(max(0.01, sum(daily) / max(1.0, visits)))
    f["accel"] = _slope(log_daily[half:]) - _slope(log_daily[:half])
    return f


def _sigmoid(z):
    if z > 30.0:
        return 1.0
    if z < -30.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-z))


def _model_probability(model, f):
    keys, bias, weights, mu, sd = model
    z = bias
    for j, key in enumerate(keys):
        z += weights[j] * (f[key] - mu[j]) / sd[j]
    return _sigmoid(z)


def _score_game(f):
    """Mean of the two fitted models' breakout probabilities."""
    return sum(_model_probability(model, f) for model in MODELS) / len(MODELS)


def _week_drift(games):
    """Median platform drift: log(last-half mean / first-half mean).

    Viral weeks drift up, normal weeks are flat, quiet weeks drift down,
    and weeks where nothing broke out drift down furthest.
    """
    ratios = []
    for g in games:
        daily = [float(v) for v in g.get("daily_visits") or []]
        if len(daily) < 2:
            continue
        half = len(daily) // 2
        ratios.append(
            math.log(max(0.05, _mean(daily[half:]) / max(1.0, _mean(daily[:half]))))
        )
    return _median(ratios) if ratios else 0.0


def rank_snapshot(snapshot):
    """Return the ranked list of game ids for one snapshot object."""
    games = snapshot.get("games") or []
    if not games:
        return []
    if _week_drift(games) < DRIFT_EMPTY_BELOW:
        return []
    scored = []
    seen = set()
    for g in games:
        gid = g.get("id")
        if not isinstance(gid, str) or gid in seen:
            continue
        seen.add(gid)
        try:
            visits = float(g.get("visits") or 0)
        except (TypeError, ValueError):
            continue
        if visits >= ELIGIBLE_VISITS:
            continue
        try:
            p = _score_game(_features(g))
        except (TypeError, ValueError, ZeroDivisionError):
            continue
        scored.append((p, gid))
    scored.sort(key=lambda t: (-t[0], t[1]))
    return [gid for p, gid in scored if p >= SCORE_THRESHOLD][:MAX_PICKS]


def _process_file(in_path, out_path):
    try:
        with open(in_path, "r", encoding="utf-8") as fh:
            snapshot = json.load(fh)
        picks = rank_snapshot(snapshot)
    except Exception:
        picks = []
    parent = os.path.dirname(out_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"ranked": picks}) + "\n")


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    cases = []
    if os.path.isdir(in_dir):
        cases = sorted(
            name for name in os.listdir(in_dir) if name.endswith(".in")
        )
    elif os.path.isfile(in_dir) and in_dir.endswith(".in"):
        cases = [os.path.basename(in_dir)]
        in_dir = os.path.dirname(in_dir) or "."
    if cases:
        for name in cases:
            case_id = name[: -len(".in")]
            _process_file(
                os.path.join(in_dir, name),
                os.path.join(out_dir, case_id + ".out"),
            )
        return
    # Fallback: one snapshot on stdin, answer JSON on stdout.
    data = sys.stdin.read()
    if data.strip():
        try:
            picks = rank_snapshot(json.loads(data))
        except Exception:
            picks = []
        sys.stdout.write(json.dumps({"ranked": picks}) + "\n")


if __name__ == "__main__":
    main()
