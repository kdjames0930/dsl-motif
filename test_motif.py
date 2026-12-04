import json
import os
from collections import Counter
from pathlib import Path
import unittest

from grading import judge_evidence, majority, parse_label
from sampling import manifest, select

ROOT = Path(__file__).parent


class EvaluationTests(unittest.TestCase):
    def test_sampling(self):
        rows = [
            {'item_id': f'{c}-{s}-{m}-{i}', 'atom_id': f'{c}-{s}-{m}-{i}', 'card_id': f'C{c}',
             'scope': s, 'mode': m, 'format': f}
            for c in range(150) for s in ('S1', 'S2', 'S3')
            for m, f in (('M1', 'OPEN'), ('M2', 'TF'), ('M3', 'YN')) for i in range(2)
        ]
        selected = select(rows, 1)
        self.assertEqual(selected, select(list(reversed(rows)), 1))
        self.assertNotEqual(selected, select(rows, 2))
        self.check_balanced(selected)

    def test_release_snapshot(self):
        path = os.environ.get('MOTIF_TEST_POOL')
        if not path:
            self.skipTest('Set MOTIF_TEST_POOL to check release data')
        for seed in range(20):
            plan, selected = manifest(path, seed)
            self.assertEqual(plan['n_items'], 900)
            self.check_balanced(selected)

    def check_balanced(self, rows):
        self.assertEqual(len(rows), 900)
        self.assertEqual(len({r['item_id'] for r in rows}), 900)
        for key in ('scope', 'mode'):
            self.assertEqual(set(Counter((r['card_id'], r[key]) for r in rows).values()), {2})
        self.assertEqual(len({(r['card_id'], r['scope'], r['mode']) for r in rows}), 900)

    def test_scoring(self):
        self.assertEqual(parse_label('TF', '**False**'), 'False')
        self.assertEqual(parse_label('MCQ', 'Option B.'), 'B')
        self.assertIsNone(parse_label('YN', 'It could be yes or no.'))

        def votes(first, second):
            return [{'s': first}, {'s': second}]

        p, a, c, u = 'present', 'absent', 'contradicted', 'unverified'
        self.assertEqual(majority([votes(p,p), votes(p,a), votes(p,a)], 2)[:2], ('partial', 0.5))
        self.assertEqual(majority([votes(c,p), votes(c,a), votes(p,u)], 2)[:2], ('incorrect', 0.0))
        self.assertEqual(majority([votes(p,p), votes(p,a), votes(p,u)], 2)[:2], ('hold', None))
        raw = json.dumps({'units': {'test': {'KEYPOINTS': {'points': [
            {'kp': 1, 's': 'present', 'quote': 'verbatim'},
            {'kp': 2, 's': 'contradicted', 'quote': 'invented'},
        ]}}}})
        result = judge_evidence(raw, 'test', 2, 'A verbatim quote')
        self.assertEqual([point['s'] for point in result['points']], [p,u])
