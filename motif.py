"""Inspect AI task for the DSL × MOTIF grid benchmark."""
import asyncio
import hashlib
import json
from pathlib import Path
from string import Template
from uuid import NAMESPACE_URL, uuid5

from inspect_ai import Task, task
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.model import ChatMessageSystem, ChatMessageUser, GenerateConfig, get_model
from inspect_ai.scorer import Score, scorer
from inspect_ai.solver import generate, system_message

from grading import judge_evidence, majority, parse_label
from sampling import manifest

PROMPT = Path(__file__).with_name('answer_judge.v3.md')
INSTRUCTIONS = (
    'Answer the question directly. For True/False and Yes/No return only the label. '
    'For multiple choice return only the letter. For open questions give a concise answer.'
)


async def request_judge(model, system, user, uid, n_kp, response):
    name = str(model.name)
    try:
        output = await model.generate(
            [ChatMessageSystem(content=system), ChatMessageUser(content=user)],
            config=GenerateConfig(max_tokens=16000, max_retries=0, timeout=600),
            cache=False,
        )
        if output.stop_reason == 'max_tokens':
            raise ValueError('Truncated judge response')
        evidence = judge_evidence(output.completion, uid, n_kp, response)
        return {'model': name, 'response_model': output.model,
                'usage': output.usage.model_dump() if output.usage else None, **evidence}
    except Exception as error:
        return {'model': name, 'error': type(error).__name__}


@scorer(metrics=[])
def motif_score(judge_names: tuple[str, ...]):
    judges = tuple(get_model(name) for name in judge_names)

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
        results = await asyncio.gather(*(
            request_judge(model, system, user, uid, len(points), response)
            for model in judges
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
    openai_judge: str = '', google_judge: str = '', anthropic_judge: str = '',
):
    plan = json.loads(Path(run_manifest).read_text(encoding='utf-8'))
    expected, rows = manifest(pool, int(plan['seed']))
    if plan != expected:
        raise ValueError('Manifest does not match this pool and sampling version')

    judge_names = ()
    if not closed_only:
        judge_names = (openai_judge, google_judge, anthropic_judge)
        for provider, name in zip(('openai', 'google', 'anthropic'), judge_names):
            prefix, _, model_id = name.partition('/')
            if prefix != provider or not model_id:
                raise ValueError(f'Set -T {provider}_judge={provider}/MODEL_ID, or use -T closed_only=true.')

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
