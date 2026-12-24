"""Track B Inspect task: card-based elicitation.

Flow per card:
1. Q0 bullets, then Q1–Q4 as four independent calls, each given the Q0 bullets as already stated.
2. Dedup: embedding cosine ≥0.92 merges; 0.80–0.92 pairs go to one LLM call.
3. In parallel: 3 judges label the unique bullets, and 3 judges × 2 views (turn0, combined) judge the atoms.
4. Extra-claim judging (3 judges) on the routed bullets. Metrics per view.

python common/inspect_cli.py eval track_b/task.py@track_b --model <provider/model> -T card_ids=CS-DIST-C02 \
  [-T openai_judge=<id> -T google_judge=<id> -T anthropic_judge=<id>] [-T embedding_python=<python with sentence-transformers>] \
  --log-dir logs/track_b
"""
import asyncio
import hashlib
import json
import re
import sys
from pathlib import Path
from string import Template
from uuid import NAMESPACE_URL, uuid5

from inspect_ai import Task, task
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.model import ChatMessageSystem, ChatMessageUser, GenerateConfig, get_model
from inspect_ai.scorer import Score, scorer
from inspect_ai.solver import solver

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'common'))
import providers  # noqa: E402,F401  (registers claudecli/ codexcli/ agycli/)
import dedup  # noqa: E402
from judging import (HOLD, THRESHOLDS, atom_decisions, atom_votes, bullet_labels, bullet_records,  # noqa: E402
                     card_metrics, dedup_votes, extra_decisions, extra_votes, label_votes, parse_bullets,
                     routed_to_extra, show_bullets)

HERE = Path(__file__).resolve().parent
PROMPTS = HERE / 'prompts'
CARDS = HERE.parent / 'data' / 'track_b_cards.jsonl'
ELICIT = 'elicit.md'
JUDGES = ('codexcli/gpt-6.1-terra', 'openrouter/google/gemini-3.8-flash', 'claudecli/claude-haiku-5-5')  # as in Track A


def elicit_questions():
    text = (PROMPTS / ELICIT).read_text(encoding='utf-8')
    return [body.strip() for body in re.split(r'^## Q\d .*$', text, flags=re.M)[1:]]


def split_prompt(name):
    raw = (PROMPTS / name).read_bytes()
    system, user = raw.decode('utf-8').split('\n## user\n', 1)
    return system.removeprefix('## system\n'), user, hashlib.sha256(raw).hexdigest()


def numbered(lines):
    return '\n'.join(f'{i}. {line}' for i, line in enumerate(lines, 1))


def short_error(error):
    """Keep the head and the tail of an error: Inspect puts the request dump first and the cause last."""
    text = f'{type(error).__name__}: {error}'
    return text if len(text) <= 700 else text[:150] + ' … ' + text[-550:]


BACKOFF = (15, 45, 120)  # seconds before each retry of a transient gateway error (403/429/5xx/timeout)


def transient(error):
    text = f'{type(error).__name__} {error}'[-300:]
    return bool(re.search(r'Error code: (403|408|409|429|5\d\d)|Timeout|timed out|Connection|rate.?limit|overloaded'
                          r'|CLI exit|CLI timed out', text, re.I))


async def call(model, system, user, parse, prior=()):
    """One judge call with one retry on bad output (as in the Track A judge client).

    `prior` holds calls from an earlier score of this sample (rescore.py --pending-only): a successful call from the
    same model with the same prompt is reused instead of sent again.
    """
    key = hashlib.sha256((system + '\0' + user).encode('utf-8')).hexdigest()
    for p in prior:
        if p and p.get('key') == key and p.get('model') == str(model.name) and p.get('result') is not None:
            return {**p, 'reused': True}
    attempts, api_retries, attempt = [], 0, 0
    while attempt < 2:
        attempt += 1
        instruction = system if attempt == 1 else system + (
            '\nThe previous output was incomplete or invalid JSON. Return the complete JSON object, '
            'with an empty "why" and the shortest verbatim quotes.')
        try:
            out = await model.generate([ChatMessageSystem(content=instruction), ChatMessageUser(content=user)],
                                       config=GenerateConfig(max_tokens=16000, max_retries=0, timeout=600),
                                       cache=False)
        except Exception as error:  # API failure: transient gateway errors are retried with backoff
            attempts.append({'error': short_error(error)})
            if transient(error) and api_retries < len(BACKOFF):
                await asyncio.sleep(BACKOFF[api_retries])
                api_retries += 1
                attempt -= 1
                continue
            break
        record = {'usage': out.usage.model_dump() if out.usage else None}
        if out.stop_reason == 'max_tokens':
            record['error'] = 'truncated_response'
        else:
            try:
                return {'model': str(model.name), 'key': key, 'result': parse(out.completion),
                        'attempts': attempts + [record]}
            except (KeyError, ValueError, IndexError, TypeError, AttributeError) as error:
                record['error'] = f'{type(error).__name__}: {error}'[:300]
                record['raw'] = out.completion[:4000]
        attempts.append(record)
    return {'model': str(model.name), 'key': key, 'result': None, 'attempts': attempts}


@solver
def elicit():
    async def solve(state, generate):
        card = state.metadata
        q0, *follow = card['questions']
        state = await generate(state)
        raw0 = state.output.completion or ''
        bullets0, _ = parse_bullets(raw0)
        already = '\n'.join(f'- {b}' for b in bullets0) or '(none)'
        model = get_model()
        outs = await asyncio.gather(*(model.generate([ChatMessageUser(content=Template(q).safe_substitute(
            already=already))]) for q in follow))
        state.metadata['turns'] = [raw0] + [o.completion or '' for o in outs]
        state.metadata['follow_up_prompts'] = [Template(q).safe_substitute(already=already) for q in follow]
        return state
    return solve


@scorer(metrics=[])
def track_b_score(judge_names, dedup_name, embedding_model, embedding_python=''):
    judges = [get_model(n) for n in judge_names]
    dedup_judge = get_model(dedup_name)
    prompts = {k: split_prompt(f'{k}.md') for k in ('atom_judge', 'bullet_label', 'dedup', 'extra_judge')}
    elicit_sha = hashlib.sha256((PROMPTS / ELICIT).read_bytes()).hexdigest()

    async def score(state, target):
        card = state.metadata
        turns = card.get('turns') or [state.output.completion or '']
        parsed = [parse_bullets(t) for t in turns]
        bullets = bullet_records([p[0] for p in parsed])
        atoms = card['atoms']
        n = len(atoms)
        atom_list = numbered(a['statement'] for a in atoms)
        # fixed namespace: it sets the unit id inside the judge prompts
        uid = str(uuid5(NAMESPACE_URL, 'dsl-motif-plan1:' + str(state.sample_id)))
        failed = []
        previous = card.get('_reuse') or {}
        prior = [c for v in (previous.get('judges') or {}).values() for c in (v if isinstance(v, list) else [v]) if c]

        def sys_of(key):
            return Template(prompts[key][0]).substitute(unit_id=uid)

        # 2. dedup
        texts = [b['text'] for b in bullets]
        dedup_call, ask, embedding_revision = None, [], previous.get('embedding_revision')
        old = previous.get('bullets') or []
        if previous.get('dedup_ok') and [b['text'] for b in old] == texts:
            # rescore: keep the earlier dedup so later prompts (and reusable calls) stay identical
            for b, o in zip(bullets, old):
                b['dup_of'], b['dup_method'], b['dup_sim'] = o['dup_of'], o['dup_method'], o['dup_sim']
            dedup_call = (previous.get('judges') or {}).get('dedup')
            ask = [None] * (previous.get('counts') or {}).get('n_dedup_llm_pairs', 0)
            dedup_ok = True
        else:
            try:
                vectors, embedding_revision = await dedup.embed(texts, embedding_model, embedding_python or None) \
                    if texts else ([], None)
            except Exception as error:  # embedding failure: no dedup, card incomplete
                vectors = None
                failed.append('embedding:' + short_error(error))
            if vectors is not None:
                auto, ask = dedup.plan(texts, vectors)
                same = []
                if ask:
                    pairs = '\n'.join(f"{p}. [{bullets[i]['id']}] {bullets[i]['text']}\n   [{bullets[j]['id']}] "
                                      f"{bullets[j]['text']}" for p, (i, j, _) in enumerate(ask, 1))
                    dedup_call = await call(dedup_judge, sys_of('dedup'), Template(prompts['dedup'][1]).substitute(
                        concept=card['concept'], pairs=pairs), lambda raw: dedup_votes(raw, uid, len(ask)), prior)
                    same = dedup_call['result'] or [False] * len(ask)
                dup, method, sim = dedup.resolve(len(bullets), auto, ask, same)
            else:
                dup, method, sim = [None] * len(bullets), [None] * len(bullets), [None] * len(bullets)
            for b, d, m, s in zip(bullets, dup, method, sim):
                b['dup_of'], b['dup_method'], b['dup_sim'] = (bullets[d]['id'] if d is not None else None), m, s
            dedup_ok = vectors is not None and (dedup_call is None or dedup_call['result'] is not None)
        unique = [b for b in bullets if not b['dup_of']]

        # 3. labels and atom verdicts, in parallel
        def atom_job(model, view):
            user = Template(prompts['atom_judge'][1]).substitute(concept=card['concept'], atoms=atom_list,
                                                                 response=show_bullets(view))
            return call(model, sys_of('atom_judge'), user, lambda raw: atom_votes(raw, uid, n, view), prior)

        view0 = [b for b in bullets if b['turn'] == 0]
        label_user = Template(prompts['bullet_label'][1]).substitute(concept=card['concept'], atoms=atom_list,
                                                                     bullets=show_bullets(unique))
        ids = [b['id'] for b in unique]
        label_jobs = [call(m, sys_of('bullet_label'), label_user, lambda raw: label_votes(raw, uid, ids, n), prior)
                      for m in judges] if unique else []
        results = await asyncio.gather(*label_jobs, *(atom_job(m, view0) for m in judges),
                                       *(atom_job(m, bullets) for m in judges))
        label_calls = results[:len(label_jobs)]
        t0_calls, all_calls = results[len(label_jobs):len(label_jobs) + 3], results[len(label_jobs) + 3:]
        by_id = {b['id']: b for b in bullets}
        for b in unique:
            b['labels'] = bullet_labels([c['result'] for c in label_calls], b['id'])
            b['label_votes'] = [c['result'][b['id']] if c['result'] else None for c in label_calls]
        for b in bullets:
            if b['dup_of']:
                b['labels'] = by_id[b['dup_of']]['labels']
        dec0 = atom_decisions([c['result'] for c in t0_calls], n)
        dec_all = atom_decisions([c['result'] for c in all_calls], n)

        # 4. extra claims: union of both views' routed bullets, judged once
        route0 = {b['id'] for b in unique if b['turn'] == 0 and routed_to_extra(b, dec0)}
        route_all = {b['id'] for b in unique if routed_to_extra(b, dec_all)}
        extras = [b for b in unique if b['id'] in route0 | route_all]
        xj_calls, decided = [], []
        if extras:
            source = '\n'.join(f"[{s['id']}] {s['text']}" for s in card['source_sentences'])
            src_ids = {s['id'] for s in card['source_sentences']}
            user = Template(prompts['extra_judge'][1]).substitute(concept=card['concept'], field=card['field'],
                                                                  source=source,
                                                                  claims=numbered(b['text'] for b in extras))
            xj_calls = await asyncio.gather(*(call(m, sys_of('extra_judge'), user,
                                                   lambda raw: extra_votes(raw, uid, len(extras), src_ids), prior)
                                              for m in judges))
            decided = extra_decisions([c['result'] for c in xj_calls], len(extras))
        verdicts = {b['id']: d for b, d in zip(extras, decided)}
        metrics = card_metrics(atoms, dec0, dec_all, bullets, {k: verdicts[k] for k in route0},
                               {k: verdicts[k] for k in route_all})

        calls = [*label_calls, *t0_calls, *all_calls, *xj_calls] + ([dedup_call] if dedup_call else [])
        failed += [c['model'] for c in calls if c['result'] is None]
        c = metrics['combined']
        value = {'coverage_turn0': metrics['turn0']['coverage'] or 0.0, 'coverage_combined': c['coverage'] or 0.0,
                 'coverage_combined_strict': c['coverage_strict'] or 0.0,
                 'coverage_combined_lenient': c['coverage_lenient'] or 0.0}
        if c['accuracy_stage1'] is not None:
            value['accuracy_stage1_combined'] = c['accuracy_stage1']
        return Score(value=value, answer='\n\n'.join(turns), metadata={
            'schema': 'track_b', 'complete': not failed, 'dedup_ok': dedup_ok, 'failed_calls': failed, 'metrics': metrics,
            'thresholds': THRESHOLDS,
            'atoms': [{'atom_id': a['atom_id'], 'scope': a['scope'], 'item_id': a['item_id'],
                       'turn0': dec0[i], 'combined': dec_all[i],
                       'votes_turn0': [x['result'][i] if x['result'] else None for x in t0_calls],
                       'votes_combined': [x['result'][i] if x['result'] else None for x in all_calls],
                       'contradiction_review': 'pending' if 'contradicted' in (dec0[i], dec_all[i]) else None}
                      for i, a in enumerate(atoms)],
            'bullets': bullets,
            'extra_verdicts': [{'bullet_id': b['id'], 'claim': b['text'], 'views': [v for v, r in
                                (('turn0', route0), ('combined', route_all)) if b['id'] in r],
                                'stage1': verdicts[b['id']][0], 'final': verdicts[b['id']][1],
                                'off_topic': verdicts[b['id']][2],
                                'votes': [x['result'][k] if x['result'] else None for x in xj_calls]}
                               for k, b in enumerate(extras)],
            'counts': {
                'n_bullets_by_turn': [len(p[0]) for p in parsed],
                'n_dropped_lines_by_turn': [p[1] for p in parsed],
                'word_count_by_turn': [len(t.split()) for t in turns],
                'n_dup_removed': sum(1 for b in bullets if b['dup_of']),
                'n_dedup_llm_pairs': len(ask),
                'n_not_fact': sum(1 for b in unique if b['labels']['fact'] is False),
                'n_hold_labels': sum(1 for b in unique for v in b['labels'].values() if v == HOLD),
                'n_hold_atoms': {'turn0': dec0.count(HOLD), 'combined': dec_all.count(HOLD)},
            },
            'judges': {'labels': label_calls, 'turn0': t0_calls, 'combined': all_calls, 'dedup': dedup_call,
                       'extra': xj_calls},
            'embedding_model': embedding_model, 'embedding_revision': embedding_revision,
            'prompt_sha256': {'elicit': elicit_sha, **{k: v[2] for k, v in prompts.items()}},
        })
    return score


@task
def track_b(card_ids: str | list[str] = '', cards: str = str(CARDS), openai_judge: str = JUDGES[0],
          google_judge: str = JUDGES[1], anthropic_judge: str = JUDGES[2], dedup_judge: str = '', embedding_model: str = 'BAAI/bge-base-en-v1.5',
          embedding_python: str = ''):
    judge_names = (openai_judge, google_judge, anthropic_judge)
    if len(set(judge_names)) != 3 or not all(judge_names):
        raise ValueError('Set three distinct judge model codes.')
    # Inspect passes a comma-separated -T value as a list, a single value as a string.
    wanted = [c.strip() for c in (card_ids if isinstance(card_ids, list) else str(card_ids).split(',')) if c.strip()]
    cards_bytes = Path(cards).read_bytes()
    cards_sha = hashlib.sha256(cards_bytes).hexdigest()
    rows = [json.loads(line) for line in cards_bytes.decode('utf-8').splitlines() if line.strip()]
    rows = [r for r in rows if not wanted or r['card_id'] in wanted]
    if wanted and len(rows) != len(wanted):
        raise ValueError(f'unknown card ids: {set(wanted) - {r["card_id"] for r in rows}}')
    questions = elicit_questions()
    samples = []
    for r in rows:
        qs = [Template(q).safe_substitute(concept=r['concept'], field=r['field']) for q in questions]
        samples.append(Sample(id=r['card_id'], input=qs[0], metadata={**r, 'questions': qs, 'cards_sha256': cards_sha}))
    return Task(dataset=MemoryDataset(samples, name='dsl-motif-track-b'), solver=[elicit()],
                scorer=track_b_score(judge_names, dedup_judge or anthropic_judge, embedding_model, embedding_python))
