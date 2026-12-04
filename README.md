# Undervisited Radar — Rank the Next Roblox Breakout

[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/runtuhjiwa/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/runtuhjiwa/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

A make.fun bounty entry. `main.py` (Python 3.13, standard library only) reads
one JSON snapshot of Roblox game records and writes a ranked shortlist of at
most 10 game ids expected to pass 100,000 total visits within the 30 days
after the snapshot. Only games under 25,000 visits can be picked.

## Run it

```sh
# the way the grader runs it: one case per file
MAKEFUN_INPUT_DIR=/input MAKEFUN_OUTPUT_DIR=/output python3 main.py
# each /input/<id>.in produces /output/<id>.out containing {"ranked": [...]}
```

With no `.in` files present, it falls back to reading one snapshot from stdin
and writing the answer JSON to stdout. Deterministic, offline, no network,
well under the 2-second per-case limit.

## The idea

The hidden snapshots are simulated, so names, creators and ids carry no
signal — only the numbers do. The program scores every eligible game with
the average of two logistic regressions fitted on the kit's 12 practice
snapshots (2,325 eligible games, 68 true breakouts). The signals, all
defensible from the practice data:

- **Sustained growth, not a spike.** The log-slope of daily visits, the
  share of up-days, and how often a day keeps at least 90% of the day
  before. The biggest one-day jump is a strong *negative* signal — a single
  spike fades within days — as is a jump measured against the prior 3-day
  mean inside the game's active window.
- **Staying power.** The share of visits that became favorites, and the
  average session length. Games people favorite and stay in keep growing.
- **Youth.** Every breakout in the practice set is under 60 days old, and
  the age weight is the largest in the model.
- **Launches read as launches.** Leading zero days are stripped before any
  slope is fitted, so a 3-day-old game with 3 big days is not read as one
  giant spike from zero. A clipped 30-day projection of the log-linear
  trend is one more feature.
- **The week itself.** Hidden weeks come in four kinds: quiet, normal,
  viral, and nothing broke out. The kind shows in the whole platform's
  drift — the median over all games of log(last-7-day mean / first-7-day
  mean). Below −0.05 the week is dead and the program answers `[]`, the
  only answer that passes a no-breakout week.

A game is listed only if its averaged score is at least 0.85, at most 10
games, strongest first. Wrong picks lower the rank-discounted score, so
borderline games are left out on purpose.

## Calibration

Leave-one-case-out on the 12 practice snapshots (same bars as the hidden
tests): **11 of 12 pass at 0.2, 10 of 12 at 0.4, 7 of 12 at 0.6**.
Run on the practice set itself: 11 of 13 cases pass (ex1 plus 10 of 12;
the two misses are quiet weeks whose breakouts only just crossed 100k).
The kit's `grade-local` reproduces this: **84 of 100 points, 11 of 13
tests passed** (ex1 4/4; p03–p12 8/8 each; p01 and p02 0/8), and the
L1 regrade reproduced the result byte for byte. The hidden weeks are new
draws from the same simulation, so expect roughly that hit rate. Known limit: a game that is flat at the snapshot and only
starts rising afterwards has no signal in the snapshot — no program can
catch it.

## Files

- `main.py` — the whole program: features, the two fitted models, the
  week-drift gate, and the file/stdin interface.
- `LICENSE` — MIT.
