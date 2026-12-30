"""Build the Track A results table from track_a/report.py JSON files.

  python track_a/results_table.py REPORT.json [REPORT.json ...] [--readme README.md] [--names names.json]

Each REPORT.json is what `track_a/report.py LOGS --json REPORT.json` writes: one entry per run (the main log and the
two-turn log of that run counted together). Runs of the same evaluated model are averaged. Rows are sorted by overall
score. Items on hold are left out of the scores; the script names every model that has some.

--readme   replace the table between <!-- RESULTS:START --> and <!-- RESULTS:END --> in that file
--names    JSON object mapping Inspect model IDs to display names, e.g. {"openai/gpt-x": "GPT-X"}
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

START, END = '<!-- RESULTS:START -->', '<!-- RESULTS:END -->'
COLUMNS = [('Open', 'format/OPEN'), ('TF pairs', 'format/TF'), ('YN pairs', 'format/YN'), ('MCQ', 'format/MCQ')]


def pct(x):
    return '' if x is None else f'{100 * x:.1f}'


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def table(reports, names=None):
    names = names or {}
    runs = defaultdict(list)
    for report in reports:
        for run in report.values():
            runs[run['model']].append(run)
    rows = []
    for model, rs in runs.items():
        overall = [r['groups']['overall']['score'] for r in rs]
        held = sum(r['groups']['overall']['n'] - r['groups']['overall']['n_scored'] for r in rs)
        if held: print(f'[warning] {names.get(model, model)}: {held} items on hold are not in the score', file=sys.stderr)
        cells = [mean(r['groups'].get(key, {}).get('score') for r in rs) for _, key in COLUMNS]
        rows.append((mean(overall), names.get(model, model), cells))
    rows.sort(key=lambda r: -1 if r[0] is None else r[0], reverse=True)
    head = ['Evaluated model', 'Overall'] + [c for c, _ in COLUMNS]
    out = ['| ' + ' | '.join(head) + ' |', '| --- |' + ' ---: |' * (len(head) - 1)]
    for i, (overall, name, cells) in enumerate(rows):
        top = f'**{pct(overall)}**' if i == 0 and overall is not None else pct(overall)
        out.append('| ' + ' | '.join([name, top] + [pct(c) for c in cells]) + ' |')
    return '\n'.join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('reports', type=Path, nargs='+')
    ap.add_argument('--readme', type=Path)
    ap.add_argument('--names', type=Path)
    a = ap.parse_args()
    names = json.loads(a.names.read_text(encoding='utf-8')) if a.names else {}
    md = table([json.loads(p.read_text(encoding='utf-8')) for p in a.reports], names)
    if not a.readme:
        print(md)
        return
    text = a.readme.read_text(encoding='utf-8')
    if text.count(START) != 1 or text.count(END) != 1:
        sys.exit(f'{a.readme}: expected one {START} and one {END}')
    head, rest = text.split(START)
    a.readme.write_text(head + START + '\n' + md + '\n' + END + rest.split(END, 1)[1], encoding='utf-8')
    print(f'updated {a.readme}')


if __name__ == '__main__':
    main()
