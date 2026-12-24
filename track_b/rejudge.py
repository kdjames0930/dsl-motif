"""Track B judging for a saved log. Answers are never generated again.

  python track_b/rejudge.py IN.eval OUT.eval                  # score every card (log made with --no-score)
  python track_b/rejudge.py IN.eval OUT.eval --pending-only   # only cards that are incomplete, have votes from another
                                                              # judge, or have changed atoms, reusing every successful
                                                              # call with the same judge and prompt

The judges, dedup judge, and embedding model are the ones the log was run with. To move a log to another judge, name it;
only that judge's calls (and calls whose prompt changes as a result) are sent, and the new log records the new panel:

  python track_b/rejudge.py IN.eval OUT.eval --pending-only --google-judge openrouter/google/gemini-3.8-flash

Cards are judged on the atoms in data/track_b_cards.jsonl, so a log made before an atom was rewritten is brought up to date.
A log judged through a provider that is not set up here (the old Letsur route) needs all three judges named.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'common'))
sys.path.insert(0, str(ROOT / 'track_b'))
import providers  # noqa: E402,F401
from inspect_ai import score  # noqa: E402
from inspect_ai.log import read_eval_log, write_eval_log  # noqa: E402
from inspect_ai.model import get_model  # noqa: E402
from task import CARDS, JUDGES, track_b_score  # noqa: E402

SLOTS = ('openai_judge', 'google_judge', 'anthropic_judge')
# names stored in old logs -> the name the same model has now (str(model.name))
SAME_MODEL = {'letsur/gpt-6.1-terra': 'gpt-6.1-terra', 'letsur/claude-haiku-5-5': 'claude-haiku-5-5'}


def renamed(call):
    if call and call.get('model') in SAME_MODEL:
        return {**call, 'model_original': call['model'], 'model': SAME_MODEL[call['model']]}
    return call


def panel(log, args):
    """Judge IDs per slot: from the command line, else from the log, else the default panel."""
    logged = log.eval.task_args or {}
    judges = {k: getattr(args, k) or logged.get(k) or d for k, d in zip(SLOTS, JUDGES)}
    unclear = [k for k, v in judges.items() if v == 'mixed']      # merge_logs.py: the inputs had different judges
    if unclear:
        sys.exit('The log mixes judges. Set ' + ', '.join('--' + k.replace('_', '-') for k in unclear))
    dedup = logged.get('dedup_judge')
    judges['dedup_judge'] = dedup if dedup and dedup != 'mixed' else judges['anthropic_judge']
    return judges


def saved_score(sample):
    """The Track B score of a sample; logs from before the rename call it plan1_score."""
    scores = sample.scores or {}
    return scores.get('track_b_score') or scores.get('plan1_score')


def voters(judges_meta):
    """Models whose votes a saved score holds (the dedup call is not a vote)."""
    return {c['model'] for k, v in judges_meta.items() if isinstance(v, list) for c in v if c}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('input', type=Path)
    ap.add_argument('output', type=Path)
    ap.add_argument('--pending-only', action='store_true')
    ap.add_argument('--cards', type=Path, default=CARDS, help='cards file to judge against (default: data/track_b_cards.jsonl)')
    for k in SLOTS:
        ap.add_argument('--' + k.replace('_', '-'), metavar='ID', help='replace this judge of the log')
    a = ap.parse_args()
    if a.output.exists():
        ap.error(f'output already exists: {a.output}')
    log = read_eval_log(str(a.input), resolve_attachments=True)
    judges = panel(log, a)
    names = [judges[k] for k in SLOTS]
    if len(set(names)) != 3:
        ap.error(f'three distinct judges are needed: {names}')
    current = {str(get_model(n).name) for n in names}
    logged = log.eval.task_args or {}
    log.eval.task_args = {**logged, **judges}      # report.py reads the panel from here
    raw = a.cards.read_bytes()
    cards = {c['card_id']: c for c in map(json.loads, raw.decode('utf-8').splitlines())}
    selected, updated = [], 0
    for sample in log.samples or []:
        card = cards.get(str(sample.id))
        if not card or any(card[k] != sample.metadata[k] for k in ('concept', 'field')):
            sys.exit(f'{sample.id}: the log asked about another concept than {a.cards}')      # the answers would not fit
        changed = [x['statement'] for x in card['atoms']] != [x['statement'] for x in sample.metadata['atoms']]
        updated += changed
        sample.metadata.update(card, cards_sha256=hashlib.sha256(raw).hexdigest())
        prev = saved_score(sample)
        if prev:
            sample.scores = {'track_b_score': prev}      # report.py reads this name
        meta = dict((prev.metadata or {}) if prev else {})
        meta['judges'] = {k: [renamed(c) for c in v] if isinstance(v, list) else renamed(v)
                          for k, v in (meta.get('judges') or {}).items()}
        if a.pending_only and meta.get('complete', False) and voters(meta['judges']) <= current and not changed:
            continue
        copy = sample.model_copy(deep=True)
        if a.pending_only:
            copy.metadata['_reuse'] = meta
        selected.append(copy)
    if not selected:
        print('No cards to judge.')
        write_eval_log(log, str(a.output))
        return
    print(f'judging {len(selected)} cards ({updated} with changed atoms), judges {names}')
    scorer = track_b_score(names, judges['dedup_judge'], logged.get('embedding_model') or 'BAAI/bge-base-en-v1.5',
                           logged.get('embedding_python') or '')
    rescored = score(log.model_copy(update={'samples': selected}), [scorer], action='overwrite', display='plain',
                     model='none')      # the evaluated model is not called, so its provider need not be set up
    scores = {(s.id, s.epoch): s.scores for s in rescored.samples or []}
    for s in log.samples or []:
        if (s.id, s.epoch) in scores:
            s.scores = scores[s.id, s.epoch]
    log.eval.scorers = rescored.eval.scorers       # merge_logs.py reads the panel from here
    write_eval_log(log, str(a.output))
    still = sum(1 for s in log.samples or [] if not (s.scores or {}).get('track_b_score')
                or not s.scores['track_b_score'].metadata.get('complete'))
    print(f'{a.output}  incomplete cards: {still}')


if __name__ == '__main__':
    main()
