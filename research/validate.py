"""Behavioral tests and independently replay exported transaction ledgers."""
import json,hashlib,unittest
import numpy as np
import pandas as pd
from upgrade import engine,prepare_panel,targets_from_panel,read,ROOT,OUT,observed_flows,available_holder_series

class AccountingTests(unittest.TestCase):
    def test_flow_gap_is_unknown_not_zero(self):
        shares=pd.DataFrame({'a':[100.,100.,np.nan,120.,125.]});prices=pd.DataFrame({'a':[1.,1.,np.nan,1.,1.]})
        _,_,size,flow=observed_flows(shares,prices)
        self.assertEqual(flow.a.iloc[1],0.);self.assertTrue(flow.a.iloc[2:4].isna().all());self.assertEqual(flow.a.iloc[4],5.)
        self.assertEqual(size.a.iloc[2],100.)
        self.assertTrue(flow.T.sum(min_count=1).iloc[2:4].isna().all())
    def test_holder_proxy_never_backfills(self):
        reports=pd.DataFrame({'report_date':pd.to_datetime(['2020-06-30','2020-12-31']),'inst_ratio':[.4,.8]})
        cal=pd.DatetimeIndex(pd.to_datetime(['2020-08-28','2020-08-31','2021-02-26','2021-03-01']))
        s=available_holder_series(reports,cal,2)
        self.assertTrue(pd.isna(s.iloc[0]));np.testing.assert_allclose(s.iloc[1:],[.4,.4,.8])
    def test_fee_self_financing(self):
        d=pd.date_range('2020-01-01',periods=2);p=pd.DataFrame({'a':[100.,110.]},index=d)
        a,t,_=engine(p,{d[0]:{'a':1.}},.01,details=True)
        self.assertAlmostEqual(a.nav.iloc[0],1/1.01,12);self.assertAlmostEqual(a.nav.iloc[1],1.1/1.01,12)
        self.assertAlmostEqual(t.fee.sum(),1-1/1.01,12)
    def test_missing_quote_cannot_sell(self):
        d=pd.date_range('2020-01-01',periods=4);p=pd.DataFrame({'a':[100.,np.nan,120.,120.]},index=d)
        a,t,_=engine(p,{d[0]:{'a':1.},d[1]:{},d[3]:{}},0,details=True)
        np.testing.assert_allclose(a.nav,[1,1,1.2,1.2],atol=1e-10)
        self.assertFalse((t.trade_date==d[1]).any());self.assertEqual(a.frozen_count.iloc[1],1)
    def test_close_trade_no_same_day_return(self):
        d=pd.date_range('2020-01-01',periods=3);p=pd.DataFrame({'a':[100.,200.,220.]},index=d)
        a,_,_=engine(p,{d[1]:{'a':1.}},0);np.testing.assert_allclose(a.nav,[1,1,1.1],atol=1e-10)
    def test_future_price_invariance(self):
        d=pd.date_range('2020-01-01',periods=4);p=pd.DataFrame({'a':[100.,110.,120.,130.]},index=d)
        a,_,_=engine(p,{d[0]:{'a':.8}},.001);p.loc[d[2]:,'a']*=5
        b,_,_=engine(p,{d[0]:{'a':.8}},.001);np.testing.assert_allclose(a.nav.iloc[:2],b.nav.iloc[:2])
    def test_short_proxy_accounting(self):
        d=pd.date_range('2020-01-01',periods=2);p=pd.DataFrame({'a':[100.,110.],'000300':[100.,110.]},index=d)
        a,_,_=engine(p,{d[0]:{'a':.8,'HEDGE':-.4}},0,hedge=True)
        self.assertAlmostEqual(a.nav.iloc[1]/a.nav.iloc[0]-1,.04,10)

def main():
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(AccountingTests));assert result.wasSuccessful()
    cal,px,size,flow,coverage,inst,broad,old=prepare_panel()
    # Future suffix of *every input* cannot change prior decisions (including monthly schedules).
    full,_,_=targets_from_panel(cal,px,size,flow,inst,broad)
    cut=pd.Timestamp('2023-12-29');c=cal[cal<=cut]
    part,_,_=targets_from_panel(c,px.loc[c],size.loc[c],flow.loc[c],{k:v.loc[c] for k,v in inst.items()},broad)
    assert {d:t for d,t in full['clean_A'].items() if d<=cut}==part['clean_A']
    assert not broad['399989'] and not broad['399975']
    diag=pd.read_csv(OUT/'monthly_diagnostics.csv',parse_dates=['trade_date','signal_date']);assert (diag.signal_date<diag.trade_date).all()
    # Replay only exported transactions, with independent cash arithmetic (no target engine).
    checks=[]
    original=read('index_prices_local').pivot(index='trade_date',columns='index_code',values='close').reindex(cal)
    for path in OUT.glob('*_trades.csv'):
        name=path.stem.removesuffix('_trades');p=(original if name=='legacy_A_new_engine' else px).copy()
        if name.startswith('hedge'):p['HEDGE']=p['000300']
        p=p.ffill();trades=pd.read_csv(path,dtype={'index_code':str},parse_dates=['trade_date'])
        a=pd.read_csv(OUT/(name+'_account.csv'),parse_dates=['trade_date']).set_index('trade_date')
        cash=1.;shares=pd.Series(0.,index=p.columns);maxerr=0.
        groups={d:g for d,g in trades.groupby('trade_date')}
        for d,row in a.iterrows():
            cash-=row['carry']
            if d in groups:
                for tr in groups[d].itertuples():
                    cash-=tr.notional+tr.fee;shares[tr.index_code]+=tr.shares_delta
            nav=cash+(shares*p.loc[d]).sum();maxerr=max(maxerr,abs(nav-row.nav))
            assert abs(cash-row.cash)<1e-9
        assert maxerr<1e-9;checks.append({'strategy':name,'nav_max_absolute_error':maxerr})
    pd.DataFrame(checks).to_csv(OUT/'independent_ledger_replay.csv',index=False)
    source=json.loads((ROOT/'research/source_snapshot.json').read_text());orig=ROOT
    for folder,key in [('raw_data','raw_sha256'),('', 'source_sha256')]:
        for path,h in source[key].items():assert hashlib.sha256((orig/folder/path.replace('\\','/')).read_bytes()).hexdigest()==h,path
    # Every common control matches both category target budgets, every month.
    t=read('upgraded_targets');tested=0
    for d in sorted(t.trade_date.unique()):
        g=t[t.trade_date==d];base=g[g.strategy=='clean_A']
        for name in ['equal_matched','reversal_matched','residual_matched']+[f'random_{i:03}' for i in range(100)]:
            q=g[g.strategy==name]
            for b in [True,False]:
                v1=base.loc[base.index_code.map(broad).fillna(False)==b,'weight'].sum();v2=q.loc[q.index_code.map(broad).fillna(False)==b,'weight'].sum();assert abs(v1-v2)<1e-9
            tested+=1
    audit={'accounting_unit_tests':result.testsRun,'prefix_invariance_cutoff':str(cut.date()),'prefix_invariance_passed':True,'signal_dates_strictly_prior':True,'independent_ledgers_replayed':len(checks),'matched_control_month_checks':tested,'local_input_and_legacy_source_hashes_verified':True,'archive_max_error':json.loads((OUT/'preparation_audit.json').read_text())['archive_max_error']}
    (OUT/'validation.json').write_text(json.dumps(audit,indent=2),encoding='utf-8');print(json.dumps(audit),flush=True)
if __name__=='__main__':main()
