"""Decides whether a data refresh may use the short test set. It may only if this exact code, with these exact tests, settings and library versions,
has already passed the FULL suite in the `tests` workflow. Otherwise, or if that cannot be established, the refresh runs the full suite itself.
    python -m pipeline.tested       prints tested=true or tested=false   (standard library only; run as a module, because pipeline/http.py would
                                    otherwise hide Python's own http package)"""
import json, os, subprocess, sys, urllib.request

REPO = "SnowgumFS/Snowgum-macro"
CODE = ["pipeline", "tests", "config", "web", "pytest.ini", "requirements.txt", "constraints.txt", ":(exclude)config/pinned.json", ":(exclude)config/release_calendar.yaml"]      # the bot itself updates these two

def passed(token):
    """Commits on which the full suite passed, newest first."""
    r = urllib.request.Request(f"https://api.github.com/repos/{REPO}/actions/workflows/tests.yml/runs?status=success&per_page=40", headers={"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"})
    return [x["head_sha"] for x in json.load(urllib.request.urlopen(r, timeout=30))["workflow_runs"]]

def same_code(sha, run=subprocess.run):
    """True only when git can see that commit and finds no difference in anything that affects the results."""
    return run(["git", "diff", "--quiet", sha, "HEAD", "--", *CODE], capture_output=True).returncode == 0

def decide(shas, same=same_code): return next((s for s in shas if same(s)), None)

if __name__ == "__main__":
    try: hit = decide(passed(os.environ.get("GITHUB_TOKEN", "")))
    except Exception as e: hit = None; print("full-suite record not readable:", type(e).__name__, file=sys.stderr)
    print("tested=" + ("true" if hit else "false")); print(f"full suite passed on identical code at {hit[:7]}" if hit else "no full pass on this exact code: running the full suite", file=sys.stderr)
