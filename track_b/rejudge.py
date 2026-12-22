"""Track B judging for a saved log. Answers are never generated again.

  python track_b/rejudge.py IN.eval OUT.eval                  # score every card (log made with --no-score)
  python track_b/rejudge.py IN.eval OUT.eval --pending-only   # retry only incomplete cards, reusing successful calls
  python track_b/rejudge.py IN.eval OUT.eval --swap-gemini    # old log judged with gemini-3.8-flash: keep the GPT/Claude
                                                         # calls (same prompt) and judge again with gemini-3.1-flash-lite

Judges are fixed for this round: codexcli/gpt-6.1-terra, openrouter/google/gemini-3.1-flash-lite (12/13: was agycli/gemini-4-hydrogen-low), claudecli/claude-haiku-5-5
(dedup = the Claude judge), embeddings BAAI/bge-base-en-v1.5 (sentence-transformers in this venv).
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'common'))
sys.path.insert(0, str(ROOT / 'track_b'))
import providers  # noqa: E402,F401
from inspect_ai import score  # noqa: E402
from inspect_ai.log import read_eval_log, write_eval_log  # noqa: E402
from task import track_b_score  # noqa: E402

JUDGES = ('codexcli/gpt-6.1-terra', 'openrouter/google/gemini-3.1-flash-lite', 'claudecli/claude-haiku-5-5')
DEDUP = 'claudecli/claude-haiku-5-5'
EMBEDDING = 'BAAI/bge-base-en-v1.5'
# names stored in old logs -> the name the same model has now (str(model.name)); old Gemini calls are not renamed,
# so they are never reused
SAME_MODEL = {'letsur/gpt-6.1-terra': 'gpt-6.1-terra', 'letsur/claude-haiku-5-5': 'claude-haiku-5-5'}


def renamed(call):
    if call and call.get('model') in SAME_MODEL:
        return {**call, 'model_original': call['model'], 'model': SAME_MODEL[call['model']]}
    return call


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('input', type=Path)
    ap.add_argument('output', type=Path)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument('--pending-only', action='store_true')
    mode.add_argument('--swap-gemini', action='store_true')
    a = ap.parse_args()
    if a.output.exists():
        ap.error(f'output already exists: {a.output}')
    log = read_eval_log(str(a.input), resolve_attachments=True)
    selected = []
    for sample in log.samples or []:
        prev = (sample.scores or {}).get('track_b_score')
        meta = dict((prev.metadata or {}) if prev else {})
        # a card judged before 12/13 with hydrogen-low counts as pending: the Gemini judge is now gemini-3.1-flash-lite
        if a.pending_only and meta.get('complete', False) and 'hydrogen' not in json.dumps(meta.get('judges') or {}):
            continue
        copy = sample.model_copy(deep=True)
        if a.pending_only or a.swap_gemini:
            meta['judges'] = {k: [renamed(c) for c in v] if isinstance(v, list) else renamed(v)
                              for k, v in (meta.get('judges') or {}).items()}
            copy.metadata['_reuse'] = meta
        selected.append(copy)
    if not selected:
        print('No cards to judge (0 incomplete).')
        write_eval_log(log, str(a.output))
        return
    print(f'judging {len(selected)} cards, judges {JUDGES}')
    scorer = track_b_score(JUDGES, DEDUP, EMBEDDING, '')
    rescored = score(log.model_copy(update={'samples': selected}), [scorer], action='overwrite', display='plain')
    scores = {(s.id, s.epoch): s.scores for s in rescored.samples or []}
    for s in log.samples or []:
        if (s.id, s.epoch) in scores:
            s.scores = scores[s.id, s.epoch]
    write_eval_log(log, str(a.output))
    still = sum(1 for s in log.samples or [] if not (s.scores or {}).get('track_b_score')
                or not s.scores['track_b_score'].metadata.get('complete'))
    print(f'{a.output}  incomplete cards: {still}')


if __name__ == '__main__':
    main()
