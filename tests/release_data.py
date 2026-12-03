"""which files of data/ the release ships: the stage checkpoints, the run's records and the inspection pages.

Resume folders, stale copies, console logs and anything else in data/ are not shipped.
tests/dryrun_notebooks.py checks that both notebooks run from exactly these files.
"""
import re

META  = {'00_environment.json', '_stage_fingerprints.json', '_stage_logs.json', 'config.json',
         'results.jsonl', 'results_latest.csv', '01_pipeline_counts.json'}
PAGES = re.compile(r'^01_inspect_page\d{3}\.png$')


def shipped(name, checkpoints):
    """True for a data/ file name (relative to data/) that the release ships."""
    return name in checkpoints or name in META or bool(PAGES.match(name))
