import json
import tempfile
import unittest
from pathlib import Path

from build_multiseed_rollouts import candidate_record, select_training_rows


class RolloutSelectionTest(unittest.TestCase):
    def test_selects_first_train_rows_in_manifest_order(self):
        rows = [{'id': f'cat/{i}/variation_1', 'split': split,
                 'subject_id': f'cat/{i}', 'prompt': f'prompt {i}', 'original_reference': '/ref'}
                for i, split in enumerate(('val', 'train', 'train', 'test', 'train'))]
        with tempfile.TemporaryDirectory() as temp:
            manifest = Path(temp) / 'manifest.jsonl'
            manifest.write_text(''.join(json.dumps(row) + '\n' for row in rows))
            selected = select_training_rows(manifest, 2)
        self.assertEqual([row['id'] for row in selected], ['cat/1/variation_1', 'cat/2/variation_1'])
        self.assertTrue(all(row['split'] == 'train' for row in selected))

    def test_candidate_record_preserves_stream_order_and_identity(self):
        row = {'id': 'cat/a/variation_1', 'subject_id': 'cat/a', 'prompt': 'prompt'}
        item = candidate_record(row, 2, Path('/candidate.png'), Path('/ref.jpg'), 4,
                                {'kind': 'new_sample', 'generator_seed': 12})
        self.assertEqual(item['candidate_id'], 'cat/a/variation_1::candidate_2')
        self.assertEqual(item['seed_stream_order'], 4)
        self.assertEqual(item['split'], 'train')


if __name__ == '__main__':
    unittest.main()
