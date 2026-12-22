"""Track B bullet dedup: embedding cosine (≥0.92 merge, 0.80–0.92 LLM decides), as in Probing the Knowledge Boundary §3.3.

Default embedding: BAAI/bge-base-en-v1.5 (local sentence-transformers, normalized), the model and 0.92 threshold
used for atom generation (motif-cli-toolkit config.json). See embed() for the other options.
"""
import hashlib
import math
import os
import re

MERGE = 0.92
ASK = 0.80  # 2026-12-10: raised from the paper's 0.70 for bge-base-en-v1.5
MAX_CANDIDATES = 3  # earlier bullets sent to the LLM per bullet, highest similarity first
NEGATION = {'not', 'no', 'never', 'cannot', 'without', 'neither', 'nor', 'none', 'non', 'fails', 'unless'}


def words(text):
    return re.findall(r"[a-z0-9]+(?:'[a-z]+)?", text.lower())


def negations(text):
    n = 0
    for w in words(text):
        n += w in NEGATION or w.endswith("n't")
    return n


def negation_flip(a, b):
    """True if one bullet carries a negation the other lacks (never merged without the LLM)."""
    return negations(a) != negations(b)


def cosine(u, v):
    dot = sum(x * y for x, y in zip(u, v))
    nu, nv = math.sqrt(sum(x * x for x in u)), math.sqrt(sum(y * y for y in v))
    return dot / (nu * nv) if nu and nv else 0.0


def fake_embed(texts, dim=256):
    out = []
    for t in texts:
        v = [0.0] * dim
        for w in words(t):
            v[int(hashlib.md5(w.encode()).hexdigest(), 16) % dim] += 1.0
        out.append(v)
    return out


LOCAL_PYTHON_ENV = 'PLAN1_EMBED_PYTHON'  # a Python with sentence-transformers, if this one lacks it
_local = {}


async def embed(texts, model, python=None):
    """Return (vectors, revision). Models:
    - 'fake': hashed bag of words (offline tests)
    - 'letsur:<model>': OpenAI-compatible embeddings endpoint (LETSUR_API_KEY, LETSUR_BASE_URL)
    - anything else: a local sentence-transformers model, normalized, e.g. BAAI/bge-base-en-v1.5 (the atom
      generation model). Runs in-process if sentence-transformers imports, else via embed_local.py in `python`
      (or $PLAN1_EMBED_PYTHON).
    """
    if model == 'fake':
        return fake_embed(texts), None
    if model.startswith('letsur:'):
        from openai import AsyncOpenAI
        client = AsyncOpenAI(api_key=os.environ['LETSUR_API_KEY'], base_url=os.environ['LETSUR_BASE_URL'],
                             max_retries=2, timeout=120)
        vectors = []
        for start in range(0, len(texts), 256):
            resp = await client.embeddings.create(model=model.removeprefix('letsur:'), input=texts[start:start + 256])
            vectors += [d.embedding for d in sorted(resp.data, key=lambda d: d.index)]
        return vectors, None
    python = python or os.environ.get(LOCAL_PYTHON_ENV)
    if not python:
        import asyncio
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as error:
            raise RuntimeError(f'sentence-transformers is not installed here; set -T embedding_python= or '
                               f'${LOCAL_PYTHON_ENV} to a Python that has it') from error
        if model not in _local:
            _local[model] = SentenceTransformer(model)
        st = _local[model]
        from embed_local import revision
        vectors = await asyncio.to_thread(lambda: st.encode(texts, normalize_embeddings=True).tolist())
        return vectors, revision(model)
    import asyncio
    import json
    from pathlib import Path
    proc = await asyncio.create_subprocess_exec(
        python, '-I', str(Path(__file__).with_name('embed_local.py')), stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
    out, err = await proc.communicate(json.dumps({'model': model, 'texts': texts}).encode('utf-8'))
    if proc.returncode:
        raise RuntimeError(f'embed_local.py failed: {err.decode("utf-8", "replace")[-400:]}')
    data = json.loads(out)
    return data['vectors'], data['revision']


def plan(texts, vectors):
    """First pass over bullets in order. Returns (auto: {j: (i, sim)}, ask: [(i, j, sim)]).

    A bullet merges into the most similar earlier *kept* bullet when sim ≥ MERGE and the pair is not a
    negation flip; pairs in [ASK, MERGE), or ≥ MERGE with a negation flip, go to the LLM.
    """
    kept, auto, ask = [], {}, []
    for j, v in enumerate(vectors):
        sims = sorted(((cosine(vectors[i], v), i) for i in kept), reverse=True)
        top = [(s, i) for s, i in sims if s >= ASK][:MAX_CANDIDATES]
        if top and top[0][0] >= MERGE and not negation_flip(texts[top[0][1]], texts[j]):
            auto[j] = (top[0][1], top[0][0])
            continue
        ask += [(i, j, s) for s, i in top]
        kept.append(j)
    return auto, ask


def resolve(n, auto, ask, same):
    """dup_of per bullet index. `same` aligns with `ask`. A bullet merges into its first confirmed earlier bullet,
    followed to that bullet's own root."""
    dup = [None] * n
    method = [None] * n
    sim = [None] * n
    for j, (i, s) in auto.items():
        dup[j], method[j], sim[j] = i, 'embedding', round(s, 4)
    for (i, j, s), ok in zip(ask, same):
        if ok and dup[j] is None:
            dup[j], method[j], sim[j] = i, 'llm', round(s, 4)
    for j in range(n):  # follow chains to the kept root
        while dup[j] is not None and dup[dup[j]] is not None:
            dup[j] = dup[dup[j]]
    return dup, method, sim
