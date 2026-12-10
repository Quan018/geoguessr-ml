import copy
import contextlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import torch
from evaluate_ensemble import equal_probability_ensemble, metrics, paired_summary, validate_reports
from evaluate_streetclip import similarity_logits
from fusion_predictor import fusion_distributions


class EnsembleTests(unittest.TestCase):
    def test_fixed_fusion_can_recover_complementary_rankings(self):
        a=torch.tensor([[3.,2.9,0.],[0.,4.,1.],[0.,1.,4.],[4.,0.,0.]])
        b=torch.tensor([[0.,4.,0.],[0.,2.,1.],[0.,1.,3.],[4.,0.,0.]])
        y=torch.tensor([1,1,2,0])
        fused=equal_probability_ensemble(a,b)
        self.assertEqual(fused.argmax(1).tolist(),[1,1,2,0])
        self.assertTrue(torch.allclose(fused.sum(1),torch.ones(4)))
        self.assertEqual(metrics(fused,y)['top1'],1.)
        p=paired_summary(a,b,fused,y)
        self.assertEqual(p['ensemble_gains_over_reference'],1)
        self.assertEqual(p['ensemble_losses_against_reference'],0)

    def test_nonfinite_and_misaligned_scores_are_rejected(self):
        for b in [torch.zeros(2,4),torch.tensor([[float('nan'),0.,0.],[0.,0.,0.]])]:
            with self.assertRaises(ValueError):equal_probability_ensemble(torch.zeros(2,3),b)

    def test_country_order_and_protected_row_order_must_match(self):
        report={'countries':['US','JP'],'splits':{name:[{'panoid':name+str(i)} for i in range(2)] for name in ('train','validation','test')}}
        validate_reports([report,copy.deepcopy(report)])
        for change in ('countries','validation','test'):
            other=copy.deepcopy(report)
            (other['countries'] if change=='countries' else other['splits'][change]).reverse()
            with self.assertRaises(ValueError):validate_reports([report,other])
        other=copy.deepcopy(report);other['splits']['train']=other['splits']['test']
        with self.assertRaises(ValueError):validate_reports([other,other])

    def test_zero_shot_scores_use_normalized_features_and_label_order(self):
        images=torch.tensor([[20.,0.],[0.,3.]])
        text=torch.tensor([[0.,7.],[5.,0.]])
        scores=similarity_logits(images,text,torch.tensor(10.))
        self.assertTrue(torch.allclose(scores,torch.tensor([[0.,10.],[10.,0.]])))
        with self.assertRaises(ValueError):similarity_logits(images,torch.zeros(2,3),1.)

    def test_training_accepts_new_feature_width_and_excludes_test_rows_from_scaling(self):
        import train_classifier as training
        rows=[{'panoid':str(i),'country_code':['US','JP','IE'][i%3]} for i in range(12)]
        report={'countries':['US','JP','IE'],'splits':{'train':rows[:6],'validation':rows[6:9],'test':rows[9:]}}
        train=torch.arange(42).reshape(6,7).float()
        features=torch.cat([train,torch.full((3,7),1000.)])
        seen=[]
        def extract(records,batch):seen.extend(records);return features
        with tempfile.TemporaryDirectory() as root,contextlib.redirect_stdout(io.StringIO()):
            output=Path(root);(output/'data_splits.json').write_text(json.dumps(report))
            with patch.object(training,'OUTPUT',output):
                training.train(SimpleNamespace(seed=42,batch_size=3,epochs=1),report,extract,
                               encoder_name='fixture-frozen',encoder_revision='pinned')
            saved=torch.load(output/'country_classifier.pt',weights_only=True)
        self.assertEqual(seen,rows[:9])
        self.assertEqual(saved['classifier_state']['weight'].shape,(3,7))
        self.assertTrue(torch.equal(saved['feature_mean'],train.mean(0)))
        self.assertEqual(saved['encoder_revision'],'pinned')

    def test_runtime_fusion_matches_validation_and_keeps_first_camera_result(self):
        a=torch.tensor([[4.,0.,0.],[0.,1.,4.]])
        b=torch.tensor([[0.,5.,0.],[0.,1.,3.]])
        scene,views=fusion_distributions([a,b])
        self.assertTrue(torch.allclose(views[0],equal_probability_ensemble(a[:1],b[:1])[0]))
        expected=(a.mean(0).softmax(0)+b.mean(0).softmax(0))/2
        self.assertTrue(torch.allclose(scene,expected))
        single,_=fusion_distributions([a[:1],b[:1]])
        self.assertTrue(torch.allclose(single,equal_probability_ensemble(a[:1],b[:1])[0]))
