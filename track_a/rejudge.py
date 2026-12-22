"""Re-score only answers whose judging failed (pending). Judge votes already received are reused; answers are not regenerated.

  python track_a/rejudge.py IN.eval OUT.eval
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from task import JUDGES, motif_score  # noqa: E402
from inspect_ai import score  # noqa: E402
from inspect_ai.log import read_eval_log, write_eval_log  # noqa: E402


def main(src, dst):
    if Path(dst).exists(): sys.exit(f'output already exists: {dst}')
    log = read_eval_log(str(src), resolve_attachments=True)
    todo = []
    for s in log.samples or []:
        sc = (s.scores or {}).get('motif_score'); m = (sc.metadata or {}) if sc else {}
        if sc and m.get('decision') != 'pending': continue
        c = s.model_copy(deep=True)
        c.metadata['_motif_reusable_judges'] = {'1': m['turn1']['judges'], '2': m['turn2']['judges']} if 'turn1' in m else {'1': m.get('judges', [])}
        todo.append(c)
    print(f'answers to re-score: {len(todo)}')
    if todo:
        a = log.eval.task_args or {}
        judges = tuple(a.get(k) or d for k, d in zip(('openai_judge', 'google_judge', 'anthropic_judge'), JUDGES))
        new = score(log.model_copy(update={'samples': todo}), [motif_score(judges)], action='overwrite', display='plain')
        got = {(s.id, s.epoch): s.scores for s in new.samples or []}
        for s in log.samples or []: s.scores = got.get((s.id, s.epoch), s.scores)
    write_eval_log(log, str(dst))


if __name__ == '__main__':
    if len(sys.argv) != 3: sys.exit(__doc__)
    main(*sys.argv[1:])
