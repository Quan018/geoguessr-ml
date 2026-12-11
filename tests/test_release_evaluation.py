from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import evaluate_release


class FrozenReleaseTests(unittest.TestCase):
    def test_second_test_attempt_is_rejected_before_model_or_images_are_opened(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / 'artifacts/streetclip_head/release_test_v0_2').mkdir(parents=True)
            with patch.object(evaluate_release, 'ROOT', root), patch.object(evaluate_release, 'Predictor') as model:
                with self.assertRaises(FileExistsError):
                    evaluate_release.main()
                model.assert_not_called()

    def test_changed_checkpoint_is_rejected_before_any_test_image_is_opened(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); run = root / 'artifacts/streetclip_head'
            run.mkdir(parents=True)
            (run / 'country_classifier.pt').write_bytes(b'unapproved candidate')
            with patch.object(evaluate_release, 'ROOT', root), patch.object(evaluate_release, 'Predictor') as model:
                with self.assertRaisesRegex(ValueError, 'frozen'):
                    evaluate_release.main()
                model.assert_not_called()
            self.assertFalse((run / 'release_test_v0_2').exists())
