"""Per-card Track B table from an Inspect log.

<venv>/bin/python -I track_b/report.py LOG [--json] [--reviews REVIEWS.json] [--run-tag run1]

--json prints the dashboard export (report_type "track_b", schema "track_b"): run metadata with settings_id,
aggregate groups (overall, domain, book, concept, scope) for the turn0 and combined views, and per-card detail
including per-atom decisions (for comparison with Track A on overlapping atoms).

REVIEWS.json: {"<atom_id>": "confirmed" | "overturned", ...} from the human check of contradicted atoms (B1).
With it, metrics are recomputed from the stored decisions, so no judge is called again.
"""
import argparse
import hashlib
import json
import statistics as st
import sys
from collections import Counter, defaultdict
from pathlib import Path

from inspect_ai.log import read_eval_log

sys.path.insert(0, str(Path(__file__).resolve().parent))
from judging import SCORE_WEIGHTS, card_metrics, card_score  # noqa: E402

KEYS = ('coverage', 'coverage_strict', 'coverage_lenient', 'depth_profile', 'hold_by_scope', 'depth',
        'accuracy_stage1', 'accuracy_stage2', 'extra', 'off_topic_ratio', 'errors_by_scope', 'contradicted',
        'knowledge_by_subarea', 'verdict')


def recompute(meta, reviews):
    atoms = meta['atoms']
    views = {'turn0': {}, 'combined': {}}
    for e in meta['extra_verdicts']:
        for v in e['views']:
            views[v][e['bullet_id']] = (e['stage1'], e['final'], e['off_topic'])
    return card_metrics(atoms, [a['turn0'] for a in atoms], [a['combined'] for a in atoms], meta['bullets'],
                        views['turn0'], views['combined'], reviews)


def rows(log, reviews):
    for s in log.samples or []:
        sc = (s.scores or {}).get('track_b_score')
        if not sc:
            continue
        meta = sc.metadata
        m = recompute(meta, reviews) if reviews is not None else meta['metrics']
        yield {'card_id': s.id, 'concept': s.metadata['concept'], 'domain': s.metadata['domain'],
               'book': s.metadata['source_code'], 'complete': meta['complete'],
               'counts': meta['counts'], 'breadth': m['breadth'],
               **{v: {k: m[v][k] for k in KEYS} for v in ('turn0', 'combined')},
               'partial_votes': sum(1 for a in meta['atoms'] for x in a['votes_combined'] if x and x['s'] == 'partial'),
               'atoms': [{k: at[k] for k in ('atom_id', 'item_id', 'scope', 'turn0', 'combined')} for at in meta['atoms']],
               **({'route': s.metadata['route']} if (s.metadata or {}).get('route') else {})}


VALUE = {'present': 1.0, 'partial': 0.5, 'absent': 0.0, 'contradicted': 0.0}


def mean(xs):
    xs = [x for x in xs if x is not None]
    return round(st.mean(xs), 4) if xs else None


def group_stats(cards, view):
    v = [c[view] for c in cards]
    out = {
        'n_cards': len(cards), 'n_complete': sum(c['complete'] for c in cards),
        'coverage_mean': mean(x['coverage'] for x in v),
        'coverage_strict_mean': mean(x['coverage_strict'] for x in v),
        'coverage_lenient_mean': mean(x['coverage_lenient'] for x in v),
        'accuracy_stage1_mean': mean(x['accuracy_stage1'] for x in v),
        'accuracy_stage1_n': sum(x['accuracy_stage1'] is not None for x in v),
        'accuracy_stage2_mean': mean(x['accuracy_stage2'] for x in v),
        'accuracy_stage2_n': sum(x['accuracy_stage2'] is not None for x in v),
        'depth': dict(sorted(Counter(x['depth'] for x in v).items())),
        'verdicts': dict(Counter(x['verdict'] for x in v)),
        'off_topic_ratio_mean': mean(x['off_topic_ratio'] for x in v),
        'contradicted': {k: sum(x['contradicted'][k] for x in v) for k in ('confirmed', 'pending', 'overturned')},
        'hold_atoms': sum(sum(x['hold_by_scope'].values()) for x in v),
    }
    if view == 'turn0':
        out['breadth_mean'] = mean(int(c['breadth'].split('/')[0]) for c in cards)
    return out


def scope_stats(cards, view):
    """Atom-level pooled coverage per S: sum of values / scored atoms across cards (hold atoms left out)."""
    out = {}
    for s in ('S1', 'S2', 'S3'):
        d = [a[view] for c in cards for a in c['atoms'] if a['scope'] == s]
        scored = [VALUE[x] for x in d if x in VALUE]
        out[f'scope/{s}'] = {'n_atoms': len(d), 'n_scored': len(scored), 'coverage': mean(scored),
                             'decisions': dict(Counter(d))}
    return out


def export(log, out, reviews, run_tag):
    args = log.eval.task_args or {}
    metas = [sc.metadata for s in log.samples or [] if (sc := (s.scores or {}).get('track_b_score'))]
    shas = {json.dumps(m.get('prompt_sha256'), sort_keys=True) for m in metas}
    revs = {m.get('embedding_revision') for m in metas}
    thresholds = {json.dumps(m.get('thresholds'), sort_keys=True) for m in metas}
    cards_path = Path(args.get('cards') or Path(__file__).resolve().parent.parent / 'data/track_b_cards.jsonl')
    logged = {(s.metadata or {}).get('cards_sha256') for s in log.samples or []} - {None}
    config = log.eval.model_generate_config.model_dump(mode='json', exclude_none=True)
    for key in ('max_connections', 'max_retries', 'timeout', 'attempt_timeout', 'adaptive_connections',
                'stream_idle_timeout'):
        config.pop(key, None)
    settings = {
        # cards file hash recorded at run time; older logs fall back to the current file
        'schema': 'track_b', 'cards_sha256': logged.pop() if len(logged) == 1 else (
            hashlib.sha256(cards_path.read_bytes()).hexdigest() if cards_path.exists() else None),
        'card_ids': sorted(c['card_id'] for c in out), 'model': str(log.eval.model),
        'generation_config': config,
        'judges': [args.get(f'{p}_judge') for p in ('openai', 'google', 'anthropic')],
        'dedup_judge': args.get('dedup_judge') or args.get('anthropic_judge'),
        'embedding_model': args.get('embedding_model') or 'BAAI/bge-base-en-v1.5',
        'embedding_revision': revs.pop() if len(revs) == 1 else sorted(map(str, revs)),
        'prompt_sha256': json.loads(shas.pop()) if len(shas) == 1 else None,
        'thresholds': json.loads(thresholds.pop()) if len(thresholds) == 1 else None,
    }
    routes = Counter(json.dumps(c['route'], sort_keys=True) for c in out if c.get('route'))
    if routes:  # merged run (merge_logs.py): cards came from several logs with different call routes
        settings['routes'] = [{'n_cards': n, **json.loads(r)} for r, n in sorted(routes.items())]
    for c in out:
        c['score'] = card_score(c)
    groups = {}
    keyed = defaultdict(list)
    for c in out:
        for k in ('overall', f"domain/{c['domain']}", f"book/{c['book']}", f"concept/{c['card_id']}"):
            keyed[k].append(c)
    for view in ('turn0', 'combined'):
        groups[view] = {k: group_stats(v, view) for k, v in sorted(keyed.items())}
        groups[view].update(scope_stats(out, view))
    score = {k: {'score': mean(c['score'] for c in v), 'n_scored': sum(c['score'] is not None for c in v), 'n': len(v)}
             for k, v in sorted(keyed.items()) if not k.startswith(('book/', 'concept/'))}
    return {
        'report_type': 'track_b', 'schema': 'track_b', 'status': log.status, 'model': str(log.eval.model),
        'run_id': log.eval.run_id or log.eval.eval_id, 'created_at': log.eval.created, 'run_tag': run_tag,
        'n_expected_full_run': 150, 'n_cards': len(out),
        'settings': settings,
        'settings_id': hashlib.sha256(json.dumps(settings, sort_keys=True, separators=(',', ':')).encode()).hexdigest(),
        'reviews_applied': reviews is not None, 'score_weights': SCORE_WEIGHTS, 'score': score,
        'groups': groups, 'cards': out,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('log')
    ap.add_argument('--json', action='store_true')
    ap.add_argument('--reviews')
    ap.add_argument('--run-tag', help='repeat label, e.g. run1 (B2 repeats share settings_id)')
    a = ap.parse_args()
    reviews = json.loads(Path(a.reviews).read_text(encoding='utf-8')) if a.reviews else None
    log = read_eval_log(a.log, resolve_attachments=True)
    out = list(rows(log, reviews))
    if a.json:
        print(json.dumps(export(log, out, reviews, a.run_tag), ensure_ascii=False, indent=1))
        return
    print(f'model {log.eval.model}  status {log.status}  reviews {"applied" if reviews is not None else "none"}')
    head = ('card', 'cov0', 'covAll (strict/lenient)', 'depth0/All', 'profileAll', 'breadth', 'acc1', 'acc2',
            'extra c/w/u/off', 'contra conf/pend', 'verdict0/All', 'bullets', 'dups', 'holdAtoms0/All')
    print(' | '.join(head))
    for r in out:
        t, c, n = r['turn0'], r['combined'], r['counts']
        f = c['extra']['final']
        print(' | '.join(str(x) for x in (
            f"{r['card_id']} {r['concept']}", t['coverage'],
            f"{c['coverage']} ({c['coverage_strict']}/{c['coverage_lenient']})", f"{t['depth']}/{c['depth']}",
            ' '.join(c['depth_profile'].values()), r['breadth'], c['accuracy_stage1'], c['accuracy_stage2'],
            f"{f.get('correct', 0)}/{f.get('wrong', 0)}/{f.get('unjudged', 0)}/{c['extra']['off_topic']}",
            f"{c['contradicted']['confirmed']}/{c['contradicted']['pending']}", f"{t['verdict']}/{c['verdict']}",
            '+'.join(map(str, n['n_bullets_by_turn'])), n['n_dup_removed'],
            f"{n['n_hold_atoms']['turn0']}/{n['n_hold_atoms']['combined']}")) +
            ('' if r['complete'] else '  [incomplete]'))
    print('verdicts (combined):', dict(Counter(r['combined']['verdict'] for r in out)))
    scores = [s for r in out if (s := card_score(r)) is not None]
    print(f'Track B score: {mean(scores)}  (scored {len(scores)}/{len(out)} cards, weights {SCORE_WEIGHTS})')


if __name__ == '__main__':
    main()
