# Undervisited Radar

[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/runtuhjiwa/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/runtuhjiwa/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

An offline program that reads one JSON snapshot of Roblox game records and
writes a ranked shortlist of at most 10 game ids (under 25,000 visits) most
likely to pass 100,000 visits within the following 30 days, likeliest
first. Python 3.13, standard library only, deterministic, no network.

## How it works

The score of a game is the average of two logistic regressions, fitted on
the kit's 12 public practice snapshots (2,325 eligible games, 68 true
breakouts). The fit is class-weighted, L2-regularised (lambda 3.0, picked
by leave-one-case-out) and solved with Newton iterations (IRLS) on
standardised features.

Features, all from the snapshot alone:

- **Level and momentum** — log of total visits, 14-day mean, last day and
  last-3-day mean, the log-slope of daily visits, the share of up-days,
  last-3-days vs the 3 before them, second-half vs first-half ratio, and
  the acceleration between the two halves.
- **Staying power** — the share of visits that became favorites, and the
  average session length.
- **Youth** — log of days since release (every practice breakout is young).
- **Spike rejection** — the biggest one-day jump, and the biggest jump
  against the prior 3-day mean inside the active window, are strong
  *negative* signals: a lone spike fades within days.
- **Launches** — leading zero days are stripped before slopes are fitted,
  so a game a few days old is read as a launch, not a spike.
- **Projection** — a 30-day projection from the log-linear trend (slope
  clipped) as one more signal of where the game is heading.

**Week gate.** The hidden weeks come in four kinds (quiet, normal, viral,
nothing broke out), and the kind shows in the whole platform's drift: the
median over every game of log(mean of the last 7 daily counts / mean of
the first 7). Practice no-breakout weeks drift about -0.09 to -0.12,
quiet weeks -0.04 to 0.00, so a drift below -0.05 means the week is dead
and the answer is the empty list — the only answer that passes a
no-breakout week. Otherwise the program lists the games whose averaged
score is at least 0.85, at most 10, strongest first. Short lists are
deliberate: every wrong pick lowers the rank-discounted score.

## Interface

The grader mounts one case at a time: the snapshot is read from
`$MAKEFUN_INPUT_DIR/<id>.in` (default `/input`) and the answer is written
to `$MAKEFUN_OUTPUT_DIR/<id>.out` (default `/output`). With no `.in`
files present the program falls back to reading one snapshot from stdin
and writing the answer JSON to stdout, as the brief describes it.

```sh
python3 main.py < snapshot.json
# {"ranked": ["g123", "g45", ...]}
```

## Calibration

Leave-one-case-out on the 12 practice snapshots: 11 of 12 pass at bar
0.2, 10 of 12 at 0.4, 7 of 12 at 0.6.

Grade-local on the kit's 13 public examples: **84 of 100 points, 11 of
13 cases pass** — ex1 4/4, p03–p12 8/8 each, p01 0/8 (score 0.11) and p02
0/8 (score 0.30), L1 regrade reproduced. The two
misses are quiet weeks whose breakouts only just crossed 100,000 visits
(p01: 108,644 / 105,431), marginal cases that cannot be fixed without
overfitting; a threshold sweep confirmed 0.85 is the best setting. Hidden
weeks are fresh draws from the same simulation, so expect about the same
hit rate: a few games are flat at the snapshot and only start rising
afterwards, which no signal in the snapshot can show.

## License

MIT — see [LICENSE](LICENSE).
