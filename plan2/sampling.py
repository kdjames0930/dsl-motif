"""Create an immutable-by-convention, balanced benchmark sample manifest."""
import argparse
from collections import Counter, defaultdict
import hashlib
import itertools
import json
import math
from pathlib import Path
import random

SCOPES = ('S1', 'S2', 'S3')
MODES = ('M1', 'M2', 'M3')
N_CONCEPTS = 150
FORMATS = {'M1': {'OPEN'}, 'M2': {'TF', 'MCQ'}, 'M3': {'YN'}}


def select(items, seed):
    cards = defaultdict(lambda: defaultdict(list))
    ids, atoms = set(), set()
    for row in sorted(items, key=lambda item: item['item_id']):
        atom = row['card_id'], row['atom_id']
        if row['item_id'] in ids or atom in atoms:
            raise ValueError(f'Duplicate item or atom: {row["item_id"]}')
        ids.add(row['item_id'])
        atoms.add(atom)
        scope, mode = row['scope'], row['mode']
        if scope not in SCOPES or row['format'] not in FORMATS.get(mode, ()):
            raise ValueError(f'Invalid grid cell: {row["item_id"]}')
        cards[row['card_id']][scope, mode].append(row)
    if len(cards) != N_CONCEPTS:
        raise ValueError(f'Expected {N_CONCEPTS} concepts, found {len(cards)}')

    selected = []
    for card_id, cells in sorted(cards.items()):
        layouts = []
        for omitted in itertools.permutations(MODES):
            layout = [(s, m) for s, skip in zip(SCOPES, omitted) for m in MODES if m != skip]
            weight = math.prod(len(cells[cell]) for cell in layout)
            if weight:
                layouts.append((layout, weight))
        if not layouts:
            raise ValueError(f'{card_id} has no valid six-item set')
        card_seed = hashlib.sha256(f'motif-grid-v1:{seed}:{card_id}'.encode()).digest()
        rng = random.Random(card_seed)
        ticket = rng.randrange(sum(weight for _, weight in layouts))
        for layout, weight in layouts:
            if ticket < weight:
                selected.extend(rng.choice(cells[cell]) for cell in layout)
                break
            ticket -= weight
    return selected


def read_pool(path):
    raw = Path(path).read_bytes()
    return hashlib.sha256(raw).hexdigest(), [json.loads(line) for line in raw.splitlines() if line.strip()]


def manifest(path, seed):
    digest, pool = read_pool(path)
    rows = select(pool, seed)
    return {
        'sampling_version': 'motif-grid-v1', 'seed': seed, 'pool_sha256': digest,
        'n_items': len(rows), 'by_scope': dict(Counter(row['scope'] for row in rows)),
        'by_mode': dict(Counter(row['mode'] for row in rows)),
        'item_ids': [row['item_id'] for row in rows],
    }, rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pool', required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    result, _ = manifest(args.pool, args.seed)
    with args.out.open('x', encoding='utf-8') as output:
        json.dump(result, output, indent=2)
        output.write('\n')
