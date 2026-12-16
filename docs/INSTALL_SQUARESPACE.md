# The macro dashboard on snowgumfs.com

The dashboard is live on a public page, https://www.snowgumfs.com/macro-dashboard. The page holds one Code Block with two lines. Everything else
lives in GitHub and updates itself.

```html
<div id="snowgum-macro"></div>
<script src="https://cdn.jsdelivr.net/gh/SnowgumFS/Snowgum-macro@main/web/embed.js"></script>
```

If the block ever has to be rebuilt: edit the page, add a Code Block, choose HTML, paste those two lines, turn **Display Source** off and save.
Squarespace runs scripts in Code Blocks only on plans that allow custom code.

## What updates, and when (Sydney time)
| What | When |
|---|---|
| Data, estimates and wording | 8:30 am daily (7:30 am in winter), weekdays about 11:45 am and 2:45 pm, and whenever new survey data change the GDP estimate. GitHub usually starts these 40 minutes to 2 hours late. On jobs, inflation, GDP and Reserve Bank days a separate job waits for the figure and refreshes within minutes |
| Model tests and ranges | Monday morning |
| Page design | Only when you approve a new release (next section) |
| The Squarespace page | Never needs editing |

## Approving a new page design
The site shows one saved version of the design, named once in `web/embed.js` (the `RELEASE` line). It can be a release tag, such as `v1.1.0`, or a
full 40-character commit number. The first approved design (16 December 2026) is named by its commit. Changes merged to `main` do not alter the live design until that line changes.

1. **Look at the new design.** Every refresh builds it as `docs/dashboard.html` on `main`. To see it on your own site, use a hidden Squarespace page
   with this Code Block:
   ```html
   <div id="snowgum-macro" data-src="https://raw.githubusercontent.com/SnowgumFS/Snowgum-macro/main/docs/dashboard.html"></div>
   <script src="https://cdn.jsdelivr.net/gh/SnowgumFS/Snowgum-macro@main/web/embed.js"></script>
   ```
2. **Tag it.** In GitHub: **Releases** → **Draft a new release** → **Choose a tag** → type the next number (for example `v1.1.0`) → **Create new
   tag** → target `main` → **Publish release**. Never move or reuse an old tag.
3. **Switch to it.** Change the `RELEASE` line in `web/embed.js` on `main`. The site follows within about five minutes, because the page reads
   that line fresh each time. (A browser still holding a loader saved before 17 December 2026 can take up to a week.)
4. **To go back**, put the earlier tag or commit in that line.

No Squarespace change is needed. One small file, `web/embed.js`, is still read from `main`, because that is what lets you approve a design without
editing Squarespace. For a complete freeze, replace `@main` with the tag in the Squarespace Code Block too; you would then have to edit
Squarespace for every new design.

A design that is frozen still reads live data, so fields it uses must not be removed. `pipeline/contract.py` lists them and every refresh checks them.

## The token that publishes the blended GDP estimate
`gdp-blended` in the private repository uses the private survey values and publishes only the resulting estimates here. It needs one token:

1. GitHub → your profile picture → **Settings** → **Developer settings** → **Personal access tokens** → **Fine-grained tokens** → **Generate new token**.
2. Resource owner **SnowgumFS**. **Only select repositories** → **Snowgum-macro** (the public one only). Permissions → Repository →
   **Contents: Read and write**. Set an expiry date.
3. In **snowgum-macro-private** → **Settings** → **Secrets and variables** → **Actions**, save it as `PUBLIC_REPO_TOKEN`.
4. Run `gdp-blended` once from the private repository's Actions tab. The public refresh follows by itself.

The watchdog reminds you 30, 14, 7, 3 and 1 days before it expires. If it lapses, the page falls back to public data after two days and says so.

## Alerts
The `watchdog` job in the private repository checks both repositories twice a day. It keeps one GitHub issue, "Dashboard alert: action needed",
assigned to you. GitHub emails you when it opens and when something new is added, as long as email is on under GitHub → **Settings** →
**Notifications**. It closes itself when everything is clear.

## Usage counts
When someone opens a card or uses the print button, the page passes a fixed name to your site's own Google Analytics, if it is running:
`macro_card_open` (with `gdp`, `tay`, `mct` or `sah`) and `macro_print`. In Google Analytics look under **Reports** → **Engagement** → **Events**. Each
card is counted once per visit to the page. No cookie is set, nothing is stored and nothing about the visitor is sent by this code.

## What is public
The page and this repository can be read by anyone. They hold results built from official data, and GDP estimates that also use private surveys.
Survey values themselves are never published here.

## Compliance
The page gives general economic information and model estimates, not advice. Snowgum Financial Services is a Corporate Authorised Representative
(No. 001001581) of Peter Vickers Insurance Brokers Pty Ltd, AFSL 229302. The licensee has approved the dashboard. That approval does not cover
the survey publishers' rights in their data. Have material changes to the wording or the models reviewed again.

## If something breaks
| What you see | Likely cause | What to do |
|---|---|---|
| Code shows as text | Display Source is on, or the plan does not allow custom code | Turn Display Source off; check the plan |
| "The macro dashboard could not be loaded" | GitHub and jsDelivr both unreachable, or the version named in `web/embed.js` does not exist | Check the `RELEASE` line; try again later |
| "Preview mode" in the status bar | The data file could not be read | Open the latest `daily-macro-refresh` run |
| The GDP note says "Public data only today" | `gdp-blended` has not published for more than two days | Open its latest run in the private repository; check the token |
| The status bar says the backtest is stale | The Monday test has failed for more than 45 days | Run `nowcast-backtest` and read its log |
| Old design still showing after a switch | The CDN copy of `web/embed.js` | Run `purge-cdn` from the Actions tab |
