"""Inspect AI task for the DSL × MOTIF grid benchmark."""
import asyncio
import hashlib
import json
import os
from pathlib import Path
from string import Template
from uuid import NAMESPACE_URL, uuid5

import httpx
from inspect_ai import Task, task
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.scorer import Score, scorer
from inspect_ai.solver import generate, system_message

from grading import JUDGES, judge_evidence, majority, parse_label
from sampling import read_pool

PROMPT = Path(__file__).with_name('answer_judge.v3.md')
INSTRUCTIONS = (
    'Answer the question directly. For True/False and Yes/No return only the label. '
    'For multiple choice return only the letter. For open questions give a concise answer.'
)


async def request_judge(client, endpoint, model, token_param, system, user, uid, n_kp, response):
    try:
        result = await client.post(endpoint, json={
            'model': model,
            token_param: 16000,
            'messages': [{'role': 'system', 'content': system}, {'role': 'user', 'content': user}],
        })
        result.raise_for_status()
        data = result.json()
        choice = data['choices'][0]
        if choice.get('finish_reason') == 'length':
            raise ValueError('Truncated judge response')
        raw = choice['message']['content']
        evidence = judge_evidence(raw, uid, n_kp, response)
        return {'model': model, 'response_model': data.get('model'), 'usage': data.get('usage'), **evidence}
    except httpx.HTTPStatusError as error:
        return {'model': model, 'error': f'HTTP {error.response.status_code}'}
    except (httpx.RequestError, KeyError, ValueError, IndexError, TypeError) as error:
        return {'model': model, 'error': type(error).__name__}


@scorer(metrics=[])
def motif_score():
    async def score(state, target):
        info = state.metadata
        response = state.output.completion or ''
        if info['format'] != 'OPEN':
            parsed = parse_label(info['format'], response)
            decision = 'hold' if parsed is None else 'correct' if parsed == target.text else 'incorrect'
            value = {'correct': 1.0, 'incorrect': 0.0}.get(decision)
            return Score(value='hold' if value is None else value, answer=response,
                         metadata={'decision': decision, 'parsed_label': parsed})
        uid = str(uuid5(NAMESPACE_URL, 'dsl-motif:' + str(state.sample_id)))
        points = info['key_points']
        prompt_bytes = PROMPT.read_bytes()
        system, user = prompt_bytes.decode('utf-8').split('\n## user\n', 1)
        system = Template(system.removeprefix('## system\n')).substitute(unit_id=uid)
        user = Template(user).substitute(question=state.input_text, atom=info['atom_statement'],
                                         key_points='\n'.join(f'{i}. {p}' for i, p in enumerate(points, 1)),
                                         response=response)
        base = os.environ['LETSUR_BASE_URL'].rstrip('/')
        if not base.startswith('https://'):
            raise ValueError('LETSUR_BASE_URL must use HTTPS')
        async with httpx.AsyncClient(
            timeout=600, headers={'Authorization': 'Bearer ' + os.environ['LETSUR_API_KEY']}
        ) as client:
            judges = await asyncio.gather(*(
                request_judge(client, f'{base}/chat/completions', model, token_param,
                              system, user, uid, len(points), response)
                for model, token_param in JUDGES
            ))
        decision, value, votes = majority([judge.get('points') for judge in judges], len(points))
        if any('error' in judge for judge in judges):
            decision, value = 'pending', None
        return Score(value=decision if value is None else value, answer=response, metadata={
            'decision': decision, 'key_point_majority': votes, 'judges': judges,
            'prompt_sha256': hashlib.sha256(prompt_bytes).hexdigest(),
        })
    return score


@task
def motif(pool: str, run_manifest: str):
    digest, rows = read_pool(pool)
    plan = json.loads(Path(run_manifest).read_text(encoding='utf-8'))
    from sampling import manifest
    expected, _ = manifest(pool, int(plan['seed']))
    if digest != plan['pool_sha256'] or plan != expected:
        raise ValueError('Manifest does not match this pool and sampling version')
    by_id = {row['item_id']: row for row in rows}
    samples = []
    for item_id in plan['item_ids']:
        row = by_id[item_id]
        metadata = {name: row[name] for name in (
            'card_id', 'concept', 'domain', 'scope', 'mode', 'format', 'key_points', 'atom_statement'
        )}
        samples.append(Sample(id=item_id, input=row['question'], target=row['answer'], metadata=metadata))
    return Task(dataset=MemoryDataset(samples, name='dsl-motif'), solver=[system_message(INSTRUCTIONS), generate()],
                scorer=motif_score())
