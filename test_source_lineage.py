import unittest
from source_lineage import build


class LineageTest(unittest.TestCase):
    def test_shared_and_transitive_sources_are_review_signals_only(self):
        rows=[{'id':'org/a','status':'candidate','declared_sources':['base/data','original'],'flags':'','card_signals':[]},
              {'id':'org/b','status':'hold','declared_sources':['base/data'],'flags':'possible_benchmark','card_signals':[]},
              {'id':'org/c','status':'candidate','declared_sources':['org/a'],'flags':'','card_signals':[]},
              {'id':'org/d','status':'candidate','declared_sources':[],'flags':'','card_signals':[]},
              {'id':'org/e','status':'candidate','declared_sources':['org/b'],'flags':'','card_signals':[]}]
        records,stats=build(rows);by_id={r['id']:r for r in records}
        self.assertEqual(by_id['org/a']['component_sha256'],by_id['org/c']['component_sha256'])
        self.assertNotEqual(by_id['org/a']['component_sha256'],by_id['org/d']['component_sha256'])
        self.assertEqual(by_id['org/a']['component_inventory_datasets'],4)
        self.assertTrue(by_id['org/c']['component_has_possible_benchmark_signal'])
        self.assertFalse(by_id['org/a']['upstream_has_possible_benchmark_signal'])
        self.assertTrue(by_id['org/e']['upstream_has_possible_benchmark_signal'])
        self.assertEqual(by_id['org/c']['status'],'candidate')
        self.assertEqual(stats['candidates_in_benchmark_signalled_components'],3)
        self.assertEqual(stats['candidates_with_benchmark_signalled_upstream'],1)
        self.assertEqual(stats['ignored_non_repo_declarations'],1)
        self.assertNotIn('org/a',str(stats))

    def test_duplicate_inventory_ids_are_rejected(self):
        row={'id':'org/a','status':'candidate','declared_sources':[]}
        with self.assertRaisesRegex(ValueError,'Duplicate'):build([row,row])

    def test_cycles_terminate_and_follow_upstream_direction(self):
        rows=[{'id':'org/a','status':'candidate','declared_sources':['org/b']},
              {'id':'org/b','status':'hold','declared_sources':['org/a'],'flags':'possible_benchmark'}]
        records,_=build(rows)
        self.assertTrue(records[0]['upstream_has_possible_benchmark_signal'])
