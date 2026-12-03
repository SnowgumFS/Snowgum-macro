# Installing the Snowgum macro dashboard on snowgumfs.com (internal, password-protected page)

## What gets installed
One Squarespace page containing a Code Block with two lines. Everything else (data, models, the page itself) lives in the
GitHub repository and refreshes itself:

| What | Where | When it updates |
|---|---|---|
| Data and model results (`docs/data/dashboard.json`) | GitHub, written by the `daily-macro-refresh` Action | Every morning, 08:30 AEDT (07:30 AEST) |
| Model selection, ranges, component pass-through (`docs/data/nowcast_backtest.json`) | GitHub, `nowcast-backtest` Action | Weekly, Monday morning Sydney time |
| The dashboard page (`docs/dashboard.html`) | GitHub, rebuilt by every daily run | Daily; served through the jsDelivr CDN |
| The Squarespace page | Squarespace | Never needs editing |

## Before you start
1. **Plan check.** Squarespace runs JavaScript in Code Blocks only on plans that allow custom code. If the preview shows the code
   as text, or nothing at all, check the plan in Settings → Billing.
2. **Run the daily refresh once** (`daily-macro-refresh` in GitHub Actions) so `docs/dashboard.html` exists. It does after
   2 Dec 2026.

## Blending in the private survey indicators (one-off, about 5 minutes)
The GDP nowcast is richer with the private survey indicators (NAB sub-indexes, Westpac-Melbourne Institute sub-indexes, S&P Global flash
PMIs). Those values stay in the private repository. A daily job there (`gdp-blended`, 07:43 Sydney time) computes the estimate with them
and publishes ONLY the blended estimates (no survey values, no input names; enforced by an allow-list in `pipeline/gdp_live.py`) to this
repository as `docs/data/gdp_blended.json`. The 08:30 public refresh uses that file when it is less than two days old and otherwise falls
back to public inputs; the GDP tile says which.

It needs one token, which only you should create:
1. GitHub → your profile picture → **Settings** → **Developer settings** → **Personal access tokens** → **Fine-grained tokens** → **Generate new token**.
2. Resource owner **SnowgumFS**; Repository access **Only select repositories** → **SnowgumFS/Snowgum-macro** (the public one only);
   Permissions → Repository → **Contents: Read and write**. Set an expiry you are comfortable with (and a reminder to renew it).
3. Copy the token, then in the **private** repository **SnowgumFS/snowgum-macro-private** → **Settings** → **Secrets and variables** →
   **Actions** → **New repository secret**: name `PUBLIC_REPO_TOKEN`, value the token.
4. Run `gdp-blended` once from the private repository's Actions tab, then `daily-macro-refresh` in this one.
If the token expires, `gdp-blended` fails with a clear message and the dashboard simply shows the public-input estimate until it is renewed.

## Steps
1. In Squarespace, go to **Pages** and add a page in the **Not linked** section, so it does not appear in the site navigation.
   Suggested title "Macro (internal)", URL slug `/macro-internal`. A blank page layout is best.
2. Open the page's **settings** (the gear icon next to the page) and set a **page password**. Only people with the password can open it.
3. Edit the page, add a **Code Block**, choose HTML, and paste exactly:

   ```html
   <div id="snowgum-macro"></div>
   <script src="https://cdn.jsdelivr.net/gh/SnowgumFS/Snowgum-macro@main/web/embed.js"></script>
   ```

   Turn **Display Source** off. Save the page.
4. Open the page in a private browser window, enter the password, and run the checks below.

The loader puts the dashboard in an isolated frame, so Squarespace's fonts and styles cannot interfere with it. The frame sizes itself to the content.

## Checks after installing
- The grey status bar under the four tiles starts with **"Live. Data as of …"** and shows today's date (or the latest business day), with all integrity checks passed.
- The four tiles show values: GDP nowcast, Taylor Rule rate, Core inflation trend, Australian Sahm rule.
- Clicking a tile opens its panel. In the GDP panel, the chart and the component table appear.
- If the status bar says **"Preview mode"**, the data file could not be loaded. Check that the latest `daily-macro-refresh` run succeeded.

## Updates and caching
- **Data** refreshes daily with no action. The page reads the data file from GitHub at view time, with about a 5-minute cache.
- **Page design changes** reach the site within about 5 minutes: the loader reads the page from GitHub's raw file server first and
  uses jsDelivr only as a fallback. The jsDelivr copy is cleared automatically (`purge-cdn` workflow on every change, and after each
  daily refresh). The loader script itself (`web/embed.js`) is served by jsDelivr; if it ever seems stale, run `purge-cdn` from the
  Actions tab, or open `https://purge.jsdelivr.net/gh/SnowgumFS/Snowgum-macro@main/web/embed.js` in a browser.
- To freeze the page at an approved version, replace `@main` in both the Code Block and `web/embed.js` with a release tag (for example `@v1.0`).

## Privacy and confidentiality
- The **page password** controls who can open the page on snowgumfs.com.
- The **repository is public**, so the data file and the page are also readable directly on GitHub by anyone who finds them. They contain only
  results built from public ABS and RBA data (including NAB and Westpac-MI headlines as published by the RBA). **No private survey values** (NAB
  confidence and forward orders, Flash PMI) are in the public repository; those live only in the private repository and its internal report.
- If the results themselves must be private, the next step is to make the repository private and serve the data through an access-controlled
  endpoint (for example a Cloudflare Worker that checks a token). That is a separate piece of work.

## Compliance
Before showing the page to anyone outside Snowgum, have it reviewed against your AFSL obligations (AFSL 229302): the page presents general
economic information and model estimates, not advice. The model accuracy statements on the page (error against trend, significance tests) are
generated from the backtests and update automatically. Review them as part of that sign-off.

## If something breaks
| Symptom | Likely cause | Fix |
|---|---|---|
| Code shows as text | Plan does not allow custom code, or Display Source is on | Check the plan, and turn Display Source off |
| "The macro dashboard could not be loaded" | jsDelivr or GitHub unreachable, or `docs/dashboard.html` missing | Run `daily-macro-refresh`; retry later |
| "Preview mode" in the status bar | Data file missing or the daily run failed | Open the latest `daily-macro-refresh` run in GitHub Actions |
| GDP tile says "Awaiting first backtest" | `nowcast_backtest.json` missing | Run `nowcast-backtest`, then `daily-macro-refresh` |
| Status bar says the backtest is stale | Weekly backtest failed for more than 45 days | Run `nowcast-backtest` and check its log |
