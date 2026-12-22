"""The short test set, run at every data refresh when the full suite has already passed on the same code (pipeline/tested.py).

Why it is safe. Between two refreshes only three things can change: the data, the date, and the hand-kept files. The models' code cannot, because any
change to it runs the full suite (.github/workflows/tests.yml) and a refresh runs the full suite itself until that has passed. Library versions
cannot, because constraints.txt fixes them. So the short set covers what can change or do harm on the day:
  build_e2e        a whole refresh from start to finish, and that a failed critical check publishes nothing
  gdp_live         the filter that keeps survey values and model internals out of public files
  plain, describe  the words follow the numbers, including the real calendar and statement files as they stand today
  controls         the official pre-release estimate, the alerts and the pinned page design
  history_compare  the estimate history and the expiry of other forecasts
  timeliness       release-day logic and the rate decision
  risk, self_running   the odds of a fall and their self-check, the self-updating dates, the verdict and the downloads
  models, sahm_check, rba, sources, inputs, input_labels, render_page      the Taylor and Sahm arithmetic, reading the sources, and the page
Left to the full suite: the backtests and the research models (nowcast, component, adjustment, regimes, method 2, inflation trend, survey readers).
Their code is fixed between refreshes, and their output is covered by the integrity checks that run on every refresh, none of which is skipped."""
import pytest

ESSENTIAL = {"test_" + n for n in ("build_e2e", "gdp_live", "plain", "describe", "controls", "history_compare", "timeliness", "models", "sahm_check", "rba", "sources", "inputs", "input_labels", "render_page", "risk", "self_running")}

def pytest_collection_modifyitems(items):
    for i in items:
        if i.path.stem in ESSENTIAL: i.add_marker(pytest.mark.essential)
