# Snowgum macro dashboard: methods and current test results

Rewritten by the pipeline at every refresh. This copy: 2026-12-22 03:49 UTC. 23 of 23 data checks passed.

Written for an economist who wants to check the work. The code is in this repository; every rule named here can be read there.

## 1. GDP estimate

**Target.** Quarterly growth in ABS chain-volume GDP, seasonally adjusted.

**Models.** Several are run each week, out of sample and with only data published at each date. For each quarter the page uses the one with the smallest past error, pandemic quarters left out, and always shows a simple trend beside it.

| Quarter | Target | Model | Quarters tested | Error (RMSE) | Trend's error | Ratio | p (Diebold-Mariano) |
|---|---|---|---|---|---|---|---|
| now | 2026Q4 | `trend_adj` | 99 | 0.431 | 0.430 | 1.00 | 0.94 |
| next | 2027Q1 | `trend_adj` | 99 | 0.431 | 0.431 | 1.00 | 0.83 |

**Read this as it is:** a ratio near 1 means the point estimate is about as accurate as a simple trend. No model has yet beaten trend by a margin that could not be luck.

**Range.** The middle 68% of the model's own latest 40 out-of-sample errors, scaled for the point in the quarter. A wider range for weak quarters was tested on 22 December 2026 with rules fixed in advance. It did not improve accuracy, so it was not adopted (`pipeline/risk.py`).

## 2. Odds of a fall in GDP

A logistic curve in one index of surveys, jobs, housing and credit data, refitted at every run on published quarters since 1985, pandemic left out. A fall is growth the ABS prints as below zero. The rules and pass marks were committed before the first run; the designer had already seen which past quarters had falls, which is why each rule also had to pass with whole five-year blocks held out.

| Test | Quarters | Falls | Brier score against the benchmark | Area under the ROC curve |
|---|---|---|---|---|
| Real time, 1991Q1 to 2026Q3 | 135 | 6 | 15% better | 0.89 |
| Five-year blocks held out | 159 | 10 | 9% better | 0.72 |

| Odds given at the time | Quarters | GDP fell in |
|---|---|---|
| 0% to 10% | 78 | 0 |
| 10% to 20% | 43 | 2 |
| 20% to 100% | 14 | 4 |

**Limits.** There are only 6 falls in the real-time test, so the odds are uncertain and are rounded to 5 points. The past figures use today's version of GDP and of the surveys the RBA republishes, not the first prints. The test is re-scored at every run. If the odds stop beating the benchmark, or the held-out area drops below 0.70, they come off the page by themselves.

## 3. Taylor Rule

Balanced approach: r* + inflation + 0.5 x (inflation - 2.5) + Okun coefficient x (NAIRU - unemployment). The card shows the answer across the RBA's range for r*.

- **nairu = 4.9** (sourced). Derived from RBA primary sources: the RBA Technical Note 'Update on the RBA's Approach to Assessing Full Employment' (Feb 2026) puts the model-based unemployment gap for the December quarter 2025 at -0.8 to -0.6 percentage points (one-standard-error band -1.4 to 0). The ABS unemployment rate averaged 4.24% that quarter (Oct 4.30, Nov 4.30, Dec 4.11, seasonally adjusted). Implied NAIRU = 4.24 + 0.6 to 0.8 = 4.8 to 5.0; 4.9 is the midpoint. The RBA itself states no single NAIRU figure. https://www.rba.gov.au/publications/technical-notes/2026/update-on-the-rbas-approach-to-assessing-full-employment.html
- **rstar = 1.0** (sourced). RBA speech, David Jacobs (Head of Domestic Markets), 'Real Interest Rates - Restrictive Amid Cross-Currents', 25 November 2026, first section and footnote 7: estimates put the real neutral rate at around 0.5 to 1.5 per cent, with wide uncertainty bands. 1.0 is the midpoint of that range and is our choice; the RBA does not name a single figure. The page leads with the full range. https://www.rba.gov.au/speeches/2026/sp-so-2026-11-25.html
- **pit = 2.5** (sourced). Midpoint of the RBA 2-3% inflation target
- **okun = 2.0** (a convention, not an Australian estimate). Conventional Taylor-rule mapping from the unemployment gap to the output gap (Okun coefficient 2, as in Rudebusch 2009 and the Atlanta Fed Taylor Rule utility). It is a convention, not an Australian estimate. Australian evidence, found 22 December 2026: RBA Research Discussion Paper 2015-14 (Lancaster and Tulip, 'Okun's Law and Potential Output', Table 1 and text) puts the long-run effect of 1 per cent more output on unemployment at -0.27 points with constant coefficients and about -0.35 to -0.36 at the end of its sample. Turned over, that is 2.8 to 3.7 points of output for each point of unemployment, given here as low and high. The page shows what that range would do to the answer. Turning a regression over overstates the link, so it is an upper guide. https://www.rba.gov.au/publications/rdp/2015/2015-14/estimation.html

Using Australian estimates of the Okun coefficient (2.8 to 3.7) in place of 2.0 would change the central answer from 5.59% to between 5.64% and 5.71%.

## 4. Core inflation trend

Local-level model of the quarterly trimmed mean, re-estimated by maximum likelihood at each date. As a forecast of the next four quarters (1992Q1 to 2025Q3, 135 forecasts) its error is 0.86 points, against 0.95 for last year's rate (p 0.22) and 1.01 for the 2.5% target (p 0.28). The gain is not conclusive.

## 5. Sahm rule for Australia

Three-month average unemployment less its 12-month low. The threshold of 1.00 is fitted on 4 downturns; anything from 0.60 to 1.15 works almost as well; leaving each downturn out in turn, it caught 4 of 4.

## 6. Data

Official series come from the ABS Data API and the RBA statistical tables. Private surveys (NAB, Westpac-Melbourne Institute, S&P Global) are blended in a separate private system. Their values are not published here, and only pooled results leave it.

| File | Contents |
|---|---|
| [gdp_estimates_by_day.csv](https://raw.githubusercontent.com/SnowgumFS/Snowgum-macro/main/docs/data/csv/gdp_estimates_by_day.csv) | Every daily GDP estimate the page has shown |
| [gdp_backtest.csv](https://raw.githubusercontent.com/SnowgumFS/Snowgum-macro/main/docs/data/csv/gdp_backtest.csv) | Out-of-sample estimates beside published GDP |
| [gdp_fall_odds.csv](https://raw.githubusercontent.com/SnowgumFS/Snowgum-macro/main/docs/data/csv/gdp_fall_odds.csv) | Odds of a fall in GDP as they would have been given at the time |
| [core_inflation_trend.csv](https://raw.githubusercontent.com/SnowgumFS/Snowgum-macro/main/docs/data/csv/core_inflation_trend.csv) | Core inflation trend, real time |
| [sahm_rule.csv](https://raw.githubusercontent.com/SnowgumFS/Snowgum-macro/main/docs/data/csv/sahm_rule.csv) | Sahm rule reading for Australia |
| [taylor_rule_inputs.csv](https://raw.githubusercontent.com/SnowgumFS/Snowgum-macro/main/docs/data/csv/taylor_rule_inputs.csv) | Taylor Rule inputs in use |

Snowgum Financial Services. General information only, not personal financial advice.
