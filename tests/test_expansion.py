import unittest
from collections import Counter
from plan_expansion import allocate, protected, expanded_training_report


class ExpansionSelectionTests(unittest.TestCase):
    def test_budget_goes_to_weak_supported_countries_without_exceeding_supply(self):
        rows = [{'code':'AA','validation_count':20,'correct':2},
                {'code':'BB','validation_count':20,'correct':15},
                {'code':'CC','validation_count':3,'correct':0},
                {'code':'DD','validation_count':20,'correct':0}]
        result = allocate(rows, Counter({'AA':200,'BB':200,'DD':44}),
                          {'AA':205,'BB':1000,'CC':1000,'DD':44}, target=500,budget=20)
        self.assertEqual(result, {'AA':5,'BB':15})
        self.assertNotIn('CC', result)  # Tiny validation samples do not set priorities.
        self.assertNotIn('DD', result)  # An exhausted source cannot supply more data.

    def test_geographic_exclusion_crosses_country_and_dateline(self):
        heldout = [{'latitude':0.,'longitude':179.999,'country_code':'AA'}]
        self.assertTrue(protected({'latitude':0.,'longitude':-179.999,'country_code':'BB'},heldout))
        self.assertFalse(protected({'latitude':1.,'longitude':179.999},heldout))

    def test_same_cell_and_invalid_coordinates_are_excluded(self):
        heldout = [{'latitude':10.01,'longitude':20.01}]
        self.assertTrue(protected({'latitude':10.09,'longitude':20.09},heldout))
        self.assertTrue(protected({'latitude':float('nan'),'longitude':20},heldout))
        self.assertTrue(protected({'latitude':91,'longitude':20},heldout))

    def test_training_expansion_preserves_evaluation_and_requires_complete_download(self):
        def row(name, lat):
            return {'panoid':name,'file':name+'.jpg','country_code':'AA','latitude':lat,'longitude':20.}
        train, val, test, new = [row(name, lat) for name,lat in [('train',1.),('val',2.),('test',3.),('new',4.)]]
        reference = {'countries':['AA'],'splits':{'train':[train],'validation':[val],'test':[test]}}
        result = expanded_training_report(reference,[train,val,test,new],[new])
        self.assertEqual(result['splits']['train'],[train,new])
        self.assertEqual(result['splits']['validation'],[val])
        self.assertEqual(result['splits']['test'],[test])
        self.assertEqual(reference['splits']['train'],[train])
        with self.assertRaisesRegex(ValueError,'incomplete'):
            expanded_training_report(reference,[train,val,test],[new])
        changed = dict(test, latitude=9.)
        with self.assertRaisesRegex(ValueError,'protected reference'):
            expanded_training_report(reference,[train,val,changed,new],[new])
        near = row('near',3.001)
        with self.assertRaisesRegex(ValueError,'geographic boundary'):
            expanded_training_report(reference,[train,val,test,near],[near])


if __name__ == '__main__': unittest.main()
