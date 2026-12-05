"""Report scores and coverage from an Inspect evaluation log."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from inspect_ai.log import read_eval_log


def summarize(log):
    groups = defaultdict(list)
    concepts = {}
    for sample in log.samples or []:
        score = (sample.scores or {}).get('motif_score')
        value = score.value if score is not None else None
        decision = (score.metadata or {}).get('decision', 'ungraded') if score else 'ungraded'
        metadata = sample.metadata
        card_id = metadata['card_id']
        concepts[card_id] = {'name': metadata['concept'], 'domain': metadata['domain']}
        keys = ['overall'] + [f'{f}/{sample.metadata[f]}' for f in ('scope', 'mode', 'domain', 'format')]
        keys.append(f'concept/{card_id}')
        keys += [f'cell/{sample.metadata["scope"]}/{sample.metadata["mode"]}']
        for key in keys:
            groups[key].append((decision, value))
    report = {}
    for key, entries in sorted(groups.items()):
        values = [value for _, value in entries if isinstance(value, (int, float))]
        report[key] = {
            'n_logged': len(entries), 'n_scored': len(values), 'coverage_of_logged': len(values) / len(entries),
            'mean_over_scored': sum(values) / len(values) if values else None,
            'decisions': dict(Counter(decision for decision, _ in entries)),
        }
    return {
        'status': log.status, 'model': str(log.eval.model), 'task_args': log.eval.task_args,
        'n_expected_full_run': 600 if (log.eval.task_args or {}).get('closed_only') else 900,
        'concepts': dict(sorted(concepts.items())), 'groups': report,
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('log', type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(read_eval_log(str(args.log), resolve_attachments=True)), indent=2))
