import unittest

from score_dinov2 import candidate_key


class DinoV2CacheKeyTest(unittest.TestCase):
    def test_key_binds_candidate_image_reference_and_model(self):
        record = {'candidate_id': 'cat/a/variation_1::candidate_1'}
        args = ('model-sha', 'processor-sha', 'image-sha', 'reference-sha', 'transformers-v')
        key = candidate_key(record, *args)
        self.assertEqual(key, candidate_key(record, *args))
        self.assertNotEqual(key, candidate_key(record, 'model-sha', 'processor-sha', 'changed-image',
                                               'reference-sha', 'transformers-v'))
        self.assertNotEqual(key, candidate_key(record, 'model-sha', 'processor-sha', 'image-sha',
                                               'changed-reference', 'transformers-v'))
        self.assertNotEqual(key, candidate_key(record, 'changed-model', 'processor-sha', 'image-sha',
                                               'reference-sha', 'transformers-v'))
        self.assertNotEqual(key, candidate_key(record, 'model-sha', 'changed-processor', 'image-sha',
                                               'reference-sha', 'transformers-v'))


if __name__ == '__main__':
    unittest.main()
