import copy
import unittest

from evaluate_live import score_pairs, submitted_pairs


def scene(index, first='US', combined='CA'):
    return [
        {'event': 'prediction_locked', 'time': f'2026-12-09T18:{index:02d}:00Z',
         'model_id': 'checkpoint', 'view_count': 4,
         'image_sha256': [f'{index}-{i}' for i in range(4)],
         'first_view_predictions': [{'code': first}, {'code': 'JP'}, {'code': 'GB'}],
         'predictions': [{'code': combined}, {'code': 'GB'}, {'code': 'JP'}]},
        {'event': 'submission_clicked'},
        {'event': 'result_transition_observed', 'time': f'2026-12-09T18:{index:02d}:02Z'},
    ]


def label(item, truth):
    return {'model_id': item['model_id'], 'scene_sha256': item['image_sha256'][0],
            'prediction_time': item['time'], 'actual_code': truth,
            'label_source': 'visible_game_result'}


class LiveEvaluationTests(unittest.TestCase):
    def test_overlapping_exports_do_not_inflate_sample(self):
        events = scene(1)
        self.assertEqual(len(submitted_pairs([events, copy.deepcopy(events)])), 1)

    def test_unsubmitted_and_stopped_predictions_are_not_results(self):
        events = scene(1)
        self.assertEqual(submitted_pairs([[events[0], events[2]]]), {})
        self.assertEqual(submitted_pairs([[events[0], events[1], {'event': 'user_stopped'}, events[2]]]), {})

    def test_paired_gains_losses_and_unlabeled_denominator(self):
        events = scene(1) + scene(2) + scene(3)
        pairs = submitted_pairs([events])
        result = score_pairs(pairs, [label(events[0], 'CA'), label(events[3], 'US')])
        self.assertEqual((result['labeled_scenes'], result['unlabeled_scenes']), (2, 1))
        self.assertEqual((result['four_view_gains'], result['four_view_losses']), (1, 1))
        self.assertEqual(result['metrics']['first']['top1'], 0.5)
        self.assertEqual(result['metrics']['combined']['top1'], 0.5)

    def test_wrong_label_join_and_repeated_predictions_are_rejected(self):
        events = scene(1)
        pairs = submitted_pairs([events])
        annotation = label(events[0], 'CA')
        annotation['prediction_time'] = '2026-12-10T18:00:00Z'
        with self.assertRaises(ValueError):
            score_pairs(pairs, [annotation])
        changed = copy.deepcopy(events)
        changed[0]['predictions'][0]['code'] = 'GB'
        with self.assertRaises(ValueError):
            submitted_pairs([events, changed])


if __name__ == '__main__':
    unittest.main()
