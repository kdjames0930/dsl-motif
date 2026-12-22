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
from inspect_ai.model import ChatMessageSystem, ChatMessageUser, get_model
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'kit'))
import providers  # noqa: E402,F401  registers claudecli/ codexcli/ agycli/ skip/

from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.scorer import Score, scorer
from inspect_ai.solver import generate, system_message

from grading import judge_evidence, majority, parse_label
from sampling import manifest

PROMPT = Path(__file__).with_name('answer_judge.v3.md')
INSTRUCTIONS = (
    'Answer the question directly. For True/False and Yes/No return only the label. '
    'For multiple choice return only the letter. For open questions give a concise answer.'
)


JUDGE_TOKEN_FIELDS = ('max_completion_tokens', 'max_completion_tokens', 'max_tokens')


async def request_judge_once(client, endpoint, model, token_field, system, user, uid, n_kp, response):
    try:
        payload = {
            'model': model,
            token_field: 16000,
            'messages': [{'role': 'system', 'content': system}, {'role': 'user', 'content': user}],
        }
        if model in {'gemini-3.8-flash', 'google/gemini-3.8-flash'}:
            payload['response_format'] = {'type': 'json_object'}
        result = await client.post(endpoint, json=payload)
        result.raise_for_status()
        data = result.json()
        choice = data['choices'][0]
        if choice.get('finish_reason') == 'length':
            return {'model': model, 'error': 'truncated_response'}
        raw = choice['message'].get('content')
        if not isinstance(raw, str) or not raw.strip():
            return {'model': model, 'error': 'empty_response'}
        try:
            evidence = judge_evidence(raw, uid, n_kp, response)
        except json.JSONDecodeError as error:
            return {'model': model, 'error': type(error).__name__, 'json_error_offset': error.pos,
                    'judge_output': raw}

        return {'model': model, 'response_model': data.get('model'), 'usage': data.get('usage'), **evidence}
    except httpx.HTTPStatusError as error:
        return {'model': model, 'error': f'HTTP {error.response.status_code}'}
    except (httpx.RequestError, KeyError, ValueError, IndexError, TypeError) as error:
        return {'model': model, 'error': type(error).__name__}


async def request_judge(client, endpoint, model, token_field, system, user, uid, n_kp, response):
    result = await request_judge_once(client, endpoint, model, token_field, system, user, uid, n_kp, response)
    if result.get('error') not in {'truncated_response', 'empty_response', 'JSONDecodeError',
                                   'KeyError', 'ValueError', 'IndexError', 'TypeError'}:
        return result
    compact = system + (
        '\nThe previous output was incomplete or invalid JSON. Return the complete JSON object '
        'with every key point. Use an empty "why" and the shortest verbatim evidence for each vote.'
    )
    retry = await request_judge_once(client, endpoint, model, token_field, compact, user, uid, n_kp, response)
    return {**retry, 'first_attempt_error': result['error']}


@scorer(metrics=[])
def motif_score(judge_names: tuple[str, ...]):
    api_key = os.environ.get('OPENROUTER_API_KEY')
    endpoint = 'https://openrouter.ai/api/v1/chat/completions'
    cli_judges = {name: get_model(name) for name in judge_names if '/' in name and not name.startswith('google/')}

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
        prior = {}
        for entry in info.get('_motif_reusable_judges', ()):
            if entry.get('points') and 'error' not in entry:
                prior[entry['model']] = entry
            elif entry.get('judge_output'):
                try:
                    evidence = judge_evidence(entry['judge_output'], uid, len(points), response)
                except (KeyError, ValueError, IndexError, TypeError):
                    continue
                prior[entry['model']] = {'model': entry['model'], **evidence}

        async def resolve_judge(client, name, token_field):
            if name in prior:
                return prior[name]
            if name not in cli_judges:
                if not api_key:
                    raise ValueError('Set OPENROUTER_API_KEY before scoring.')
                return await request_judge(client, endpoint, name, token_field, system, user, uid, len(points), response)

            for attempt in range(2):
                compact = system + f'\nReturn exactly {len(points)} entries in points with kp indices 1 through {len(points)}, each once.'
                if attempt:
                    compact += '\nCheck for duplicate kp indices before returning your result.'
                try:
                    reply = await cli_judges[name].generate([
                        ChatMessageSystem(content=compact), ChatMessageUser(content=user)
                    ])
                except (OSError, RuntimeError) as error:
                    return {'model': name, 'error': str(error)}
                try:
                    evidence = judge_evidence(reply.completion, uid, len(points), response)
                except (ValueError, TypeError, KeyError, IndexError) as error:
                    if attempt:
                        return {'model': name, 'error': 'invalid_judge_output',
                                'validation_error': str(error), 'judge_output': reply.completion}
                    continue
                return {'model': name, 'usage': reply.usage.model_dump() if reply.usage else None, **evidence}
            return {'model': name, 'error': 'invalid_judge_output'}

        async with httpx.AsyncClient(
            timeout=600, headers={'Authorization': 'Bearer ' + (api_key or '')}
        ) as client:
            results = await asyncio.gather(*(
                resolve_judge(client, name, token_field)
                for name, token_field in zip(judge_names, JUDGE_TOKEN_FIELDS)
            ))
        decision, value, votes = majority([judge.get('points') for judge in results], len(points))
        if any('error' in judge for judge in results):
            decision, value = 'pending', None
        return Score(value=decision if value is None else value, answer=response, metadata={
            'decision': decision, 'key_point_majority': votes, 'judges': results,
            'prompt_sha256': hashlib.sha256(prompt_bytes).hexdigest(),
        })
    return score


@task
def motif(
    pool: str, run_manifest: str, closed_only: bool = False,
    openai_judge: str = 'codexcli/gpt-6.1-terra', google_judge: str = 'google/gemini-3.8-flash',
    anthropic_judge: str = 'claudecli/claude-haiku-5-5',
):
    plan = json.loads(Path(run_manifest).read_text(encoding='utf-8'))
    expected, rows = manifest(pool, int(plan['seed']))
    if plan != expected:
        raise ValueError('Manifest does not match this pool and sampling version')

    judge_names = ()
    if not closed_only:
        judge_names = (openai_judge, google_judge, anthropic_judge)
        if any(not name.strip() for name in judge_names) or len(set(judge_names)) != 3:
            raise ValueError('Set three distinct judge model codes.')

    samples = []
    for row in rows:
        if closed_only and row['format'] == 'OPEN':
            continue
        metadata = {name: row[name] for name in (
            'card_id', 'concept', 'domain', 'scope', 'mode', 'format', 'key_points', 'atom_statement'
        )}
        samples.append(Sample(id=row['item_id'], input=row['question'], target=row['answer'], metadata=metadata))
    return Task(dataset=MemoryDataset(samples, name='dsl-motif'), solver=[system_message(INSTRUCTIONS), generate()],
                scorer=motif_score(judge_names))
