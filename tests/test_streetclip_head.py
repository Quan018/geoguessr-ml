import unittest

import torch
from torch.nn import functional as F

from evaluate_streetclip_head import cached_head_logits


class StreetClipHeadTests(unittest.TestCase):
    def fixture(self):
        training = torch.arange(4 * 768, dtype=torch.float32).reshape(4, 768) / 100
        validation = torch.ones(3, 768) * 90
        features = torch.cat([training, validation])
        saved = {'feature_mean': training.mean(0), 'feature_std': training.std(0),
                 'classifier_state': {'weight': torch.ones(2, 768), 'bias': torch.tensor([0., 1.])}}
        return saved, features

    def test_cached_predictions_use_validation_rows_and_training_only_scaling(self):
        saved, features = self.fixture()
        observed = cached_head_logits(saved, features, 4)
        expected = F.linear((features[4:] - saved['feature_mean']) / saved['feature_std'],
                            saved['classifier_state']['weight'], saved['classifier_state']['bias'])
        self.assertEqual(observed.shape, (3, 2))
        self.assertTrue(torch.equal(observed, expected))

    def test_scaling_contaminated_by_validation_is_rejected(self):
        saved, features = self.fixture()
        saved['feature_mean'] = features.mean(0)
        saved['feature_std'] = features.std(0)
        with self.assertRaisesRegex(ValueError, 'training-only'):
            cached_head_logits(saved, features, 4)

    def test_missing_training_or_corrupt_features_are_rejected(self):
        saved, features = self.fixture()
        for count in (1, len(features)):
            with self.assertRaises(ValueError):
                cached_head_logits(saved, features, count)
        features[0, 0] = float('nan')
        with self.assertRaises(ValueError):
            cached_head_logits(saved, features, 4)
