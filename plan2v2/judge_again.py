"""채점이 끝나지 않은(pending) 답만 다시 채점합니다. 이미 받은 채점관 판정은 다시 쓰고, 답변은 새로 만들지 않습니다.

  python plan2v2/judge_again.py IN.eval OUT.eval
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from motif2 import JUDGES, motif_score  # noqa: E402
from inspect_ai import score  # noqa: E402
from inspect_ai.log import read_eval_log, write_eval_log  # noqa: E402


def main(src, dst):
    if Path(dst).exists(): sys.exit(f'이미 있는 파일입니다: {dst}')
    log = read_eval_log(str(src), resolve_attachments=True)
    todo = []
    for s in log.samples or []:
        sc = (s.scores or {}).get('motif_score'); m = (sc.metadata or {}) if sc else {}
        if sc and m.get('decision') != 'pending': continue
        c = s.model_copy(deep=True)
        c.metadata['_motif_reusable_judges'] = {'1': m['turn1']['judges'], '2': m['turn2']['judges']} if 'turn1' in m else {'1': m.get('judges', [])}
        todo.append(c)
    print(f'다시 채점할 답 {len(todo)}개')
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
