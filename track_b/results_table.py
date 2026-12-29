"""Build the Track B and Overall results tables from the report JSON files.

  python track_b/results_table.py TRACK_B.json [...] [--track-a TRACK_A.json ...] [--readme README.md] [--names names.json]

TRACK_B.json is what `track_b/report.py LOG --json` prints, TRACK_A.json what `track_a/report.py LOGS --json FILE` writes.
Runs of the same evaluated model are averaged. Overall = (Track A + Track B) / 2, for models with both. Rows are sorted by score.

--readme   replace the tables between the RESULTS-B and RESULTS-OVERALL markers in that file
--names    JSON object mapping Inspect model IDs to display names
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

DOMAINS = [('CS', 'domain/cs'), ('Math', 'domain/math'), ('Medicine', 'domain/med')]


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def num(x, digits=1): return '' if x is None else f'{x:.{digits}f}'


def render(head, rows):
    """rows: (score, name, cells). The best score is bold."""
    rows = sorted(rows, key=lambda r: -1 if r[0] is None else r[0], reverse=True)
    out = ['| ' + ' | '.join(head) + ' |', '| --- |' + ' ---: |' * (len(head) - 1)]
    for i, (score, name, cells) in enumerate(rows):
        out.append('| ' + ' | '.join([name, f'**{num(score)}**' if i == 0 and score is not None else num(score), *cells]) + ' |')
    return '\n'.join(out)


def track_b(reports, names):
    runs = defaultdict(list)
    for r in reports: runs[r['model']].append(r)
    rows, scores = [], {}
    for model, rs in runs.items():
        every = [r['groups']['combined']['overall'] for r in rs]
        verdict = [num(mean(g['verdicts'].get(v, 0) for g in every), 0) for v in ('know', 'partial', 'unknown')]
        scores[model] = mean(r['score']['overall']['score'] for r in rs)
        cards = sum(r['score']['overall']['n_scored'] for r in rs), sum(r['score']['overall']['n'] for r in rs)
        rows.append((scores[model], names.get(model, model), [*(num(mean(r['score'].get(k, {}).get('score') for r in rs)) for _, k in DOMAINS),
                     num(mean(g['coverage_mean'] for g in every), 3), num(mean(g['accuracy_stage2_mean'] for g in every), 3), ' / '.join(verdict), f'{cards[0]}/{cards[1]}']))
    return render(['Evaluated model', 'Track B score', *(d for d, _ in DOMAINS), 'Atom coverage', 'Accuracy', 'know / partial / unknown', 'Cards scored'], rows), scores


def overall(reports, b, names):
    a = defaultdict(list)
    for report in reports:
        for run in report.values(): a[run['model']].append(run['groups']['overall']['score'])
    rows = []
    for model, score in b.items():
        first = mean(a.get(model, []))
        if first is not None and score is not None: rows.append(((100 * first + score) / 2, names.get(model, model), [num(100 * first), num(score)]))
    return render(['Evaluated model', 'Overall', 'Track A', 'Track B'], rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('reports', type=Path, nargs='+'); ap.add_argument('--track-a', type=Path, nargs='*', default=[])
    ap.add_argument('--readme', type=Path); ap.add_argument('--names', type=Path); a = ap.parse_args()
    load = lambda p: json.loads(p.read_text(encoding='utf-8'))
    names = load(a.names) if a.names else {}
    md, scores = track_b([load(p) for p in a.reports], names)
    tables = {'RESULTS-B': md}
    if a.track_a: tables['RESULTS-OVERALL'] = overall([load(p) for p in a.track_a], scores, names)
    if not a.readme: return print('\n\n'.join(tables.values()))
    text = a.readme.read_text(encoding='utf-8')
    for key, table in tables.items():
        start, end = f'<!-- {key}:START -->', f'<!-- {key}:END -->'
        if text.count(start) != 1 or text.count(end) != 1: sys.exit(f'{a.readme}: expected one {start} and one {end}')
        head, rest = text.split(start); text = head + start + '\n' + table + '\n' + end + rest.split(end, 1)[1]
    a.readme.write_text(text, encoding='utf-8'); print(f'updated {a.readme}')


if __name__ == '__main__':
    main()
