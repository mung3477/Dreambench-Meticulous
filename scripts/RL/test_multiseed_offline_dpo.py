import unittest

from build_multiseed_pairs import build


def candidates():
    return [{'id': 'cat/a/variation_1', 'subject_id': 'cat/a', 'split': 'train', 'prompt': 'p',
             'original_reference': '/ref', 'candidate_index': i,
             'candidate_id': f'cat/a/variation_1::candidate_{i}', 'image': f'/i{i}',
             'provenance': {'kind': 'test'}} for i in range(4)]


class MultiSeedPairTest(unittest.TestCase):
    def test_reward_pairs_select_independent_unique_extrema(self):
        rows = candidates()
        mm = {r['candidate_id']: (i + 1) / 10 for i, r in enumerate(rows)}
        dino = {'by_candidate_id': {r['candidate_id']: {'score': [0.9, 0.1, 0.2, 0.8][i]}
                                    for i, r in enumerate(rows)}}
        pairs, excluded = build(rows, mm, dino)
        self.assertEqual(excluded, [])
        self.assertEqual(pairs['metmag'][0]['winner']['candidate_index'], 3)
        self.assertEqual(pairs['metmag'][0]['loser']['candidate_index'], 0)
        self.assertEqual(pairs['dinov2'][0]['winner']['candidate_index'], 0)
        self.assertEqual(pairs['dinov2'][0]['loser']['candidate_index'], 1)
        self.assertEqual(pairs['metmag'][0]['split'], 'train')

    def test_tied_extrema_audited_per_reward(self):
        rows = candidates()
        mm = {r['candidate_id']: 1.0 for r in rows}
        dino = {r['candidate_id']: i for i, r in enumerate(rows)}
        pairs, excluded = build(rows, mm, dino)
        self.assertEqual(len(pairs['metmag']), 0)
        self.assertEqual(len(pairs['dinov2']), 1)
        self.assertEqual([entry['reward'] for entry in excluded], ['metmag'])

    def test_missing_dinov2_candidate_score_fails_closed(self):
        rows = candidates()
        mm = {r['candidate_id']: i + 1 for i, r in enumerate(rows)}
        dino = {'by_candidate_id': {r['candidate_id']: 0.5 for r in rows[:-1]}}
        with self.assertRaisesRegex(ValueError, 'DINOv2'):
            build(rows, mm, dino)


if __name__ == '__main__':
    unittest.main()
