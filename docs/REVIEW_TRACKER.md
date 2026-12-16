# Review tracker

Tracks each recommendation from the 17 Dec 2026 review: what was promised, how to check it, and what happened.

**Status:** Done = the check passes. Partial = some of it is fixed. Open = not started. Only mark an item Done after running its check.

## How to check

Run these from the repo root. None of them needs a network connection.

```bash
# 1. Tests
.venv/bin/python -m pytest -q

# 2. Numbers for the current code
.venv/bin/python scripts/audit_strategy.py --until 2026-12-12

# 3. Numbers for the code before the review
git worktree add ../equity-baseline 6002c68
.venv/bin/python scripts/audit_strategy.py --until 2026-12-12 --src ../equity-baseline/src
git worktree remove ../equity-baseline
```

The audit redoes the prior-decline and stop-distance checks from raw prices. Trade results come from each version's own backtester. Keep `--until` the same when comparing versions. Numbers can move slightly after a data refresh, because Yahoo re-adjusts old prices for dividends.

## Recommendations

| # | Recommendation | Passes when | Check | Status |
|---|---|---|---|---|
| 1 | Use completed weeks only | A week still in progress at download time is never used | `pytest -k "completed_weeks or weekly_close"` | Done |
| 2 | Match signals to the right week | Dropped weeks never shift a signal | `pytest -k "align_bars or dropped_bars"` | Done |
| 3 | Trail the stop under the rising 30-week SMA | Stop is 3% under a rising SMA, and at the 3-week low otherwise | `pytest -k trail` | Done |
| 4 | Handle stops and shorts correctly in the backtest | Stops work in the entry week, trailing stops are used, shorts are valued correctly | `pytest -k "entry_bar or trailing_stop or pending_exit or short"` | Done |
| 5 | Block buys when index data is missing | Audit shows 0 buys without index data | `pytest -k missing_index`, audit | Done |
| 6 | Show buy signals in the scanner | Current BUYs rank first, and old ones never show as current | `pytest -k "latest_signal or buys_first"` | Done |
| 7 | Tighten the entry stop | Audit shows 0 buys with a stop more than 15% away | `pytest -k "distant_stop or initial_stop"`, audit | Done |
| 8 | Require a real decline and base before a Stage 1 buy | Audit with `--max-stop-pct 0.99` shows Stage 1 buys, and 0 without a prior decline | `pytest -k "prior_decline or loose_base or flat_ma"`, audit | Done |
| 9 | Use the ASX index for `.AX` backtests | `--index` can be left out | Run a `.AX` backtest and read its first line | Done |
| 10 | Retry failed downloads and warn about old data | A failed download is retried, then flagged | - | Open |
| 11 | Compare stocks and indexes on the same dividend basis | Both are price-only or both include dividends | - | Open |
| 12 | Require rising relative strength | Falling RS blocks a buy | - | Open |
| 13 | Check overhead resistance | Nearby resistance blocks or downgrades a buy | - | Open |
| 14 | Check sector health | A weak sector blocks or downgrades a buy | - | Open |

## Results

36 cached stocks, data to 11 Dec 2026, 100,000 starting equity per stock.

| Measure | Before review | After items 1-3 | After items 1-9 |
|---|---|---|---|
| Buy signals | 48 | 46 | 8 |
| Stage 1 buys | 11 | 11 | 0 |
| Stage 1 buys with no prior decline | 10 | 10 | 0 (0 of 10 with the stop cap off) |
| Buys with stop more than 15% away | 45 | 43 | 0 |
| Median stop distance | 33.7% | 34.2% | 12.4% |
| Buys when index data is missing | 60 | 55 | 0 |
| Median weeks held | 7 | 23 | 38 |
| Win rate | 40% | 39% | 62% |
| Average return per trade | -2.3% | +26.2% | +21.1% |
| Median return per trade | -3.3% | -7.7% | +5.6% |
| Total profit, all stocks | -803 | +45,544 | +14,119 |

The middle column was an uncommitted version, so it cannot be re-run from git.

**These results do not show that the strategy makes money.** Eight trades is far too few, the stocks are mostly tickers starting with "A" plus the watchlist, and failed companies are under-represented. The two earlier columns also come from a backtester that mishandled stops.

## Decided: keep the 15% stop cap

The cap now blocks every Stage 1 buy in this sample. All 30 breakouts that passed the stage, volume, index and RS checks had stops 17% or more away, because the strategy waits for a weekly close and a rising SMA, by which time the price has moved well clear of support.

| Cap | Buys | Stage 1 buys | Total profit |
|---|---|---|---|
| 15% (current) | 8 | 0 | +14,119 |
| 20% | 16 | 1 | +21,025 |
| 25% | 22 | 5 | +23,157 |
| None | 45 | 10 | +45,678 |

Kept at 15%, the guideline in the book (see the full-market results below). Picking the most profitable row from 36 stocks would be fitting the rule to the sample.

## Wide test: all NASDAQ, NYSE and ASX companies

Decision rule, written before seeing any results:

- Only stocks trading at least 1 million a week (local currency) count.
- The measure is average profit per trade minus the index, as a percentage of the account, with 1% risked per trade.
- Change the 15% cap only if another cap beats it both before 2019 and from 2019 on, and still does without its best 1% of trades.
- Otherwise keep 15%.

### Buy-stop entry

A standing order 0.1% above the 20-week high, paying at most 1% more, replaces buying after the weekly close. A fill on less than 2x volume is sold at the next open. It is an option (`entry_mode="buy_stop"`) and off by default.

Decision rule, written before seeing any results:

- Compare both entries at whichever stop cap the rule above selects, on the same stocks and measure.
- Switch only if buy-stop has the higher average per trade and the higher total, both before 2019 and from 2019 on, and the higher average still holds without its best 1% of trades.
- Otherwise keep the current entry.

### Results, 17 Dec 2026

`.venv/bin/python scripts/wide_test.py --until 2026-12-12 --entry close buy_stop`

7,210 companies: 6,322 tested, 618 without enough history (including 217 ASX codes with no Yahoo data), 270 dropped for suspected price errors. Figures are the average per trade minus the index, as a percentage of the account, after slippage and commission.

| Entry | Stop cap | Trades before 2019 | Result | Without best 1% | Trades from 2019 | Result | Without best 1% |
|---|---|---|---|---|---|---|---|
| Next open | 10% | 107 | +0.204 | +0.089 | 64 | -0.235 | -0.289 |
| **Next open (current)** | **15%** | 415 | +0.226 | +0.126 | 296 | -0.097 | -0.151 |
| Next open | 20% | 832 | +0.289 | +0.149 | 658 | -0.060 | -0.127 |
| Next open | 25% | 1,196 | +0.301 | +0.150 | 1,090 | -0.055 | -0.126 |
| Next open | None | 2,066 | +0.221 | +0.084 | 2,987 | -0.070 | -0.142 |
| Buy-stop | 15% | 12,651 | -0.050 | -0.094 | 8,813 | -0.063 | -0.092 |
| Buy-stop | 20% | 18,746 | -0.035 | -0.082 | 15,288 | -0.050 | -0.079 |

- **Stop cap:** 20% and 25% both meet the rule for replacing 15%. The gaps are within chance: 20% minus 15% is +0.062 (95% range -0.097 to +0.235) before 2019 and +0.037 (-0.066 to +0.136) since. The rule set no minimum gap and did not say how to choose between two passing caps. Decision by the owner: follow the book's guideline and keep 15%, overriding the rule.
- **Buy-stop entry:** fails the rule, so the current entry stays. About 95% of its trades were closed by a sell signal within a week, the pattern the weak-volume rule produces (exit reasons were not counted separately).
- **Since 2019 no version beat the index on average.**
- The first run left out commission. It was fixed and rerun before these figures were recorded; neither verdict changed.

## Breakout study: do 80% pull back, and what do the rest have in common?

Run `.venv/bin/python scripts/breakout_study.py --until 2026-12-12`. Exploratory: it changes no rule. Run on 17 Dec 2026 with every company Yahoo had data for. Stocks trading under 1 million a week are excluded.

| Group | Breakouts | Reached +50% before -15% | Median best gain in a year | Median one-year return |
|---|---|---|---|---|
| All | 9,592 | 20% | +27% | +9.6% |
| Pulled back within 13 weeks | 8,763 | 17% | +25% | +8.3% |
| Never pulled back | 829 | 53% | +57% | +31.2% |

- 84% fell back to the exact breakout level within 13 weeks, and 91% to within 2% of it.
- 440 of the 1,897 that reached +50% first (23%) never pulled back.
- High breakout volume and a close well above the breakout level made "no pullback" more likely, both before 2019 and since, at similar volatility.
- No trait improved the one-year return against the index in both periods, once stocks of similar volatility were compared.
- Returns assume buying at the next week's open and holding a year with no stop, before costs. Delisted companies are missing.

## Settings chosen by judgement

Not fixed by Weinstein's book and not tuned: 3% gap under the SMA, 0.1% trigger and 1% limit for buy-stop orders, 1% gap under the pullback low, 4 weeks to confirm an advance or decline, 5-week minimum base, 50% maximum base height.

## Log

| Date | Items | Note |
|---|---|---|
| 2026-12-17 | 1-3 | Done |
| 2026-12-17 | 4-9 | Done. Found that the stop cap blocks all Stage 1 buys in the sample |
| 2026-12-17 | - | Added the buy-stop entry (off by default, not yet judged) and the breakout study |
| 2026-12-17 | - | Ran the full-market tests. Buy-stop rejected. 20% and 25% stop caps pass the rule narrowly, but the owner chose to keep the book's 15% |
