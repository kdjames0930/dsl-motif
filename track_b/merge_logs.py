"""Merge several Track B logs of one evaluated model into one log (one sample per card) for report.py.

<venv>/bin/python -I track_b/merge_logs.py OUT.eval --model NAME IN.eval [IN.eval ...]

Later inputs win for a card that appears twice. Each sample gets metadata['route']: the generation provider and judge
routes of the log it came from (plus the --replace routes, if that log was rescored), which report.py exports.
The merged log's eval.model is --model; its task_args judges are set to 'mixed' when the inputs differ.
"""
import argparse
import json
from pathlib import Path

from inspect_ai.log import read_eval_log, write_eval_log


def route(log):
    o = next((e.options for e in (log.eval.scorers or []) if e.name == 'track_b_score'), None) or {
        'judge_names': [], 'dedup_name': None}
    args = log.eval.task_args or {}
    return {'log': Path(log.location).parent.name + '/' + Path(log.location).name, 'generation': str(log.eval.model),
            'judges': list(o['judge_names']), 'dedup': o['dedup_name'], 'judges_at_run': [
                args.get(f'{p}_judge') for p in ('openai', 'google', 'anthropic')]}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('output', type=Path)
    ap.add_argument('--model', required=True)
    ap.add_argument('inputs', nargs='+', type=Path)
    a = ap.parse_args()
    if a.output.exists():
        ap.error(f'Output already exists: {a.output}')
    logs = [read_eval_log(str(p), resolve_attachments=True) for p in a.inputs]
    samples = {}
    for log in logs:
        r = route(log)
        for s in log.samples or []:
            if not (s.scores or {}).get('track_b_score'):
                continue
            s.metadata = {**(s.metadata or {}), 'route': r}
            samples[s.id] = s
    base = logs[0]
    args = dict(base.eval.task_args or {})
    for k in ('openai_judge', 'google_judge', 'anthropic_judge', 'dedup_judge'):
        vals = {(l.eval.task_args or {}).get(k) for l in logs}
        args[k] = vals.pop() if len(vals) == 1 else 'mixed'
    args['card_ids'] = ','.join(sorted(samples))
    base.eval = base.eval.model_copy(update={'model': a.model, 'task_args': args})
    base.samples = [samples[k] for k in sorted(samples)]
    base.results = None
    base.status = 'success'
    write_eval_log(base, str(a.output))
    print(f'{a.output}  cards {len(base.samples)}  complete '
          f"{sum(1 for s in base.samples if s.scores['track_b_score'].metadata.get('complete'))}  from {len(logs)} logs")


if __name__ == '__main__':
    main()
