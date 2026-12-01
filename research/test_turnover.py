import unittest
import pandas as pd
from turnover_study import buffered,make_targets

class BufferTests(unittest.TestCase):
    def pool(self):
        return pd.DataFrame({'index_code':['a','b','c','d','e'],'flow':[-5.,-4.,-3.,-2.,1.],'broad':[True]*5}).set_index('index_code',drop=False)
    def test_retains_incumbent_within_buffer(self):
        out=buffered(self.pool(),{'a':.2,'b':.2},{'c':.2},1,dict.fromkeys('abcde',True))
        self.assertEqual(set(out),{'a','c'})
    def test_releases_outside_buffer_and_positive_flow(self):
        out=buffered(self.pool(),{'a':.2,'b':.2},{'d':.2,'e':.2},1,dict.fromkeys('abcde',True))
        self.assertEqual(set(out),{'a','b'})
    def test_category_and_slot_reduction(self):
        p=self.pool();p.loc['d','broad']=False;broad=dict.fromkeys('abce',True);broad['d']=False
        out=buffered(p,{'a':.2,'d':.2},{'b':.2,'c':.2,'d':.2},2,broad)
        self.assertEqual(set(out),{'b','d'});self.assertAlmostEqual(sum(out.values()),.4)
    def test_skip_identical_targets_but_execute_changed_weights(self):
        d=pd.date_range('2020-01-01',periods=3,freq='MS');base={d[0]:{'a':.2},d[1]:{'a':.2},d[2]:{'a':.4}}
        candidates=pd.DataFrame(columns=['trade_date','index_code','flow','broad'])
        _,ex,_=make_targets(candidates,base,{'a':True},skip=True)
        self.assertEqual(set(ex),{d[0],d[2]})
if __name__=='__main__':unittest.main(verbosity=2)
