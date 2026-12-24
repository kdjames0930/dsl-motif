"""Track A Inspect task: the fixed QA set.

  part=main      900 items plus the TF/YN twins (each twin is a separate request)
  part=two_turn  22 ambiguous open items asked twice in one conversation
"""
import asyncio
import hashlib
import json
import os
import sys
from pathlib import Path
from string import Template
from uuid import NAMESPACE_URL, uuid5

HERE = Path(__file__).resolve().parent
for p in (HERE, HERE.parent / 'common'):
    sys.path.insert(0, str(p))

import httpx  # noqa: E402
import providers  # noqa: E402,F401  registers claudecli/ and codexcli/
from judge_client import INSTRUCTIONS, JUDGE_TOKEN_FIELDS, request_judge  # noqa: E402
from scoring import flat_points, judge_evidence, majority, noticed, parse_label, score_interpretations, two_turn_score  # noqa: E402
from inspect_ai import Task, task  # noqa: E402
from inspect_ai.dataset import MemoryDataset, Sample  # noqa: E402
from inspect_ai.model import ChatMessageSystem, ChatMessageUser, get_model  # noqa: E402
from inspect_ai.scorer import Score, scorer  # noqa: E402
from inspect_ai.solver import solver, system_message  # noqa: E402

JUDGES = ('codexcli/gpt-6.1-terra', 'google/gemini-3.8-flash', 'claudecli/claude-haiku-5-5')
ENDPOINT = os.environ.get('MOTIF_OPENROUTER_URL', 'https://openrouter.ai/api/v1') + '/chat/completions'    # override for tests


def prompt(name, **values):
    raw = (HERE / 'prompts' / name).read_bytes()
    system, user = raw.decode('utf-8').split('\n## user\n', 1)
    return Template(system.removeprefix('## system\n')).substitute(unit_id=values['unit_id']), Template(user).substitute(values), hashlib.sha256(raw).hexdigest()


async def ask(client, name, field, system, user, uid, n, response, prior):
    old = prior.get(name)
    if old and old.get('points') and 'error' not in old:
        return old
    if '/' not in name or name.startswith('google/'):
        return await request_judge(client, ENDPOINT, name, field, system, user, uid, n, response)
    for attempt in range(2):
        extra = f'\nReturn exactly {n} entries in points with kp indices 1 through {n}, each once.' + ('\nCheck for duplicate kp indices before returning your result.' if attempt else '')
        try:
            reply = await get_model(name).generate([ChatMessageSystem(content=system + extra), ChatMessageUser(content=user)])
        except (OSError, RuntimeError) as error:
            return {'model': name, 'error': str(error)}
        try:
            return {'model': name, 'usage': reply.usage.model_dump() if reply.usage else None, **judge_evidence(reply.completion, uid, n, response)}
        except (ValueError, TypeError, KeyError, IndexError) as error:
            bad = {'model': name, 'error': 'invalid_judge_output', 'validation_error': str(error), 'judge_output': reply.completion}
    return bad


SECOND_TURN_NOTE = ('This answer replies to the second turn (the follow-up question). Entries limited to the first question, and rules about judging the first answer under a '
                    'particular interpretation, do not apply here. Entries for the second turn, and entries not limited to one turn, apply.')


async def grade_open(judges, uid, question, atom, key_points, accept, interpretations, response, prior=()):
    """Grade one open answer with the three judges."""
    prior = {j['model']: j for j in prior}
    if interpretations:
        flat = flat_points(interpretations); n = len(flat)
        lines, last = [], None
        for i, (m, k) in enumerate(flat, 1):
            if m != last: lines.append(f"Interpretation {m + 1} ({interpretations[m].get('label', '')}): {interpretations[m]['claim']}"); last = m
            lines.append(f'  {i}. {k}')
        # Items without accepted expressions keep the original prompt, so their scores stay comparable.
        if accept: system, user, sha = prompt('interpretation_judge_accept.md', unit_id=uid, question=question, key_points='\n'.join(lines), response=response, accept='\n'.join(f'- {a}' for a in accept))
        else: system, user, sha = prompt('interpretation_judge.md', unit_id=uid, question=question, key_points='\n'.join(lines), response=response)
    else:
        n = len(key_points)
        # Items without accepted expressions keep the original prompt, so their scores stay comparable.
        system, user, sha = prompt('answer_judge_accept.md' if accept else 'answer_judge.md', unit_id=uid, question=question, atom=atom, response=response,
                                   key_points='\n'.join(f'{i}. {p}' for i, p in enumerate(key_points, 1)), accept='\n'.join(f'- {a}' for a in accept))
    key = os.environ.get('OPENROUTER_API_KEY')
    if not key and any('/' not in j or j.startswith('google/') for j in judges):
        raise ValueError('Set OPENROUTER_API_KEY before scoring.')
    async with httpx.AsyncClient(timeout=600, headers={'Authorization': 'Bearer ' + (key or '')}) as client:
        res = await asyncio.gather(*(ask(client, j, f, system, user, uid, n, response, prior) for j, f in zip(judges, JUDGE_TOKEN_FIELDS)))
    votes = [r.get('points') for r in res]
    meta = {'judges': res, 'prompt_sha256': sha}
    if interpretations:
        decision, value, detail = score_interpretations(votes, interpretations)
        meta.update(detail, behavior=noticed(res))
    else:
        decision, value, meta['key_point_majority'] = majority(votes, n)
    if any('error' in r for r in res):
        decision, value = 'pending', None
    return {'decision': decision, 'score': value, **meta}


@solver
def turns():
    """Ask the turns in order. The follow-up continues the same conversation, after the first answer."""
    async def solve(state, generate):
        follow_ups = state.metadata.get('next_turns', [])
        answers = []
        for i in range(len(follow_ups) + 1):
            if i:
                state.messages.append(ChatMessageUser(content=follow_ups[i - 1]))
            with providers.keep_session(i < len(follow_ups)):      # CLI models resume this session for the next turn
                state = await generate(state)
            answers.append(state.output.completion or '')
        state.metadata['answers'] = answers
        return state
    return solve


@scorer(metrics=[])
def motif_score(judge_names: tuple[str, ...] = JUDGES):
    async def score(state, target):
        m = state.metadata
        answers = m.get('answers') or [state.output.completion or '']
        prior = m.get('_motif_reusable_judges') or {}
        if m['format'] != 'OPEN':
            parsed = parse_label(m['format'], answers[0])
            decision = 'hold' if parsed is None else 'correct' if parsed == target.text else 'incorrect'
            value = {'correct': 1.0, 'incorrect': 0.0}.get(decision)
            return Score(value=decision if value is None else value, answer=answers[0], metadata={'decision': decision, 'parsed_label': parsed})
        # The namespace string is fixed: it sets the unit id inside the judge prompt, so changing it changes the prompt.
        uid = lambda t: str(uuid5(NAMESPACE_URL, f'dsl-motif-v2:{state.sample_id}:{t}'))
        first = await grade_open(judge_names, uid(1), state.input_text, m['atom_statement'], m['key_points'], m['accept'], m['interpretations'], answers[0], prior.get('1', ()))
        if not m.get('next_turns'):
            return Score(value=first['decision'] if first['score'] is None else first['score'], answer=answers[0], metadata=first)
        # The second answer also gets the item's accepted expressions, headed by a note to skip first-turn-only entries.
        second = await grade_open(judge_names, uid(2), m['next_turns'][0], m['atom_statement'], m['second_key_points'], [SECOND_TURN_NOTE] + m['accept'] if m['accept'] else [], [], answers[1], prior.get('2', ()))
        both = {'turn1': first, 'turn2': second}
        done = all(t['decision'] != 'pending' for t in both.values())
        decision, value = two_turn_score(first, second) if done else ('pending', None)     # 0.5 + 0.5; 0 if either answer is contradicted
        return Score(value=decision if value is None else value, answer='\n---\n'.join(answers), metadata={'decision': decision, **both})
    return score


@task
def track_a(set_file: str = str(HERE.parent / 'data' / 'track_a.jsonl'), part: str = 'main', closed_only: bool = False, openai_judge: str = JUDGES[0],
           google_judge: str = JUDGES[1], anthropic_judge: str = JUDGES[2]):
    raw = Path(set_file).read_bytes()
    info = json.loads(Path(set_file).with_suffix('.manifest.json').read_text(encoding='utf-8'))
    if hashlib.sha256(raw).hexdigest() != info['sha256']:
        raise ValueError('The set file does not match its manifest. Download it again from Hugging Face.')
    if part not in ('main', 'two_turn'):
        raise ValueError('part must be main or two_turn.')
    judges = (openai_judge, google_judge, anthropic_judge)
    if len(set(judges)) != 3:
        raise ValueError('Set three distinct judge model codes.')
    rows = [json.loads(l) for l in raw.decode('utf-8').split('\n') if l]
    rows = [r for r in rows if (r['kind'] == 'two_turn') == (part == 'two_turn') and not (closed_only and r['format'] == 'OPEN')]
    samples = [Sample(id=r['id'], input=r['question'], target=r['answer'], metadata={k: v for k, v in r.items() if k not in ('id', 'question', 'answer')}) for r in rows]
    return Task(dataset=MemoryDataset(samples, name='dsl-motif-track-a-' + part), solver=[system_message(INSTRUCTIONS), turns()], scorer=motif_score(judges))
