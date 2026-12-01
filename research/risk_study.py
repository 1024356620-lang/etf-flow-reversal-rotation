"""Past-only monthly exposure controls. Preserve previous code and results."""
import json,hashlib,unittest
import numpy as np
import pandas as pd
from upgrade import ROOT,OUT,read,engine,metrics
DEST=ROOT/'results/risk';DEST.mkdir(exist_ok=True)
RULES=['baseline','fixed90','fixed80','vol15','vol20','vol25','fast_vol20','trend120','vol20_trend']

def multipliers(shadow_returns,index_close):
    v60=shadow_returns.rolling(60,min_periods=40).std(ddof=1)*np.sqrt(252)
    v20=shadow_returns.rolling(20,min_periods=20).std(ddof=1)*np.sqrt(252)
    fast=pd.concat([v20,v60],axis=1).max(axis=1,skipna=False)
    ma=index_close.rolling(120,min_periods=120).mean()
    signals=pd.DataFrame(index=shadow_returns.index)
    signals['baseline']=1.;signals['fixed90']=.9;signals['fixed80']=.8
    for n,t in [('vol15',.15),('vol20',.20),('vol25',.25)]:signals[n]=(t/v60).clip(.4,1).shift(1).fillna(1.)
    signals['fast_vol20']=(.2/fast).clip(.4,1).shift(1).fillna(1.)
    trend=pd.Series(np.where(ma.notna()&index_close.notna()&(index_close<ma),.5,1.),index=index_close.index)
    signals['trend120']=trend.shift(1).fillna(1.)
    signals['vol20_trend']=signals[['vol20','trend120']].min(axis=1)
    audit=pd.DataFrame({'prior_vol60':v60.shift(1),'prior_vol20':v20.shift(1),'prior_index_close':index_close.shift(1),'prior_sma120':ma.shift(1)})
    return signals,audit

class RiskTests(unittest.TestCase):
    def test_no_current_day_information(self):
        d=pd.bdate_range('2020-01-01',periods=160);r=pd.Series(.01*np.sin(np.arange(160)),index=d);p=pd.Series(100.+np.arange(160),index=d)
        a,_=multipliers(r,p);r.iloc[130:]=.8;p.iloc[130:]=1.;b,_=multipliers(r,p)
        pd.testing.assert_frame_equal(a.iloc[:131],b.iloc[:131])
    def test_warmup_floor_and_no_leverage(self):
        d=pd.bdate_range('2020-01-01',periods=180);r=pd.Series([.9,-.9]*90,index=d);p=pd.Series(100.,index=d);m,_=multipliers(r,p)
        self.assertTrue((m.vol20.iloc[:40]==1).all());self.assertAlmostEqual(m.vol20.iloc[-1],.4);self.assertTrue(((m>=.4)&(m<=1)).all().all())
    def test_trend_uses_prior_close(self):
        d=pd.bdate_range('2020-01-01',periods=122);p=pd.Series([100.]*120+[50.,50.],index=d);r=pd.Series(0.,index=d);m,_=multipliers(r,p)
        self.assertEqual(m.trend120.iloc[120],1.);self.assertEqual(m.trend120.iloc[121],.5)

def main():
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(RiskTests));assert result.wasSuccessful()
    protected={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for folder in [OUT,ROOT/'results/turnover'] for p in folder.glob('*') if p.is_file()}
    cal=pd.DatetimeIndex(pd.read_csv(OUT/'calendar.csv',parse_dates=['trade_date']).trade_date)
    raw=read('index_prices_local');px=raw.pivot(index='trade_date',columns='index_code',values='close').reindex(cal).drop(columns=['399300','399905'],errors='ignore')
    rawtarget=read('upgraded_targets');base={d:dict(zip(g.index_code,g.weight)) for d,g in rawtarget[rawtarget.strategy=='clean_A'].groupby('trade_date')}
    dates=cal[pd.Series(cal.to_period('M')).ne(pd.Series(cal.to_period('M')).shift()).to_numpy()]
    for d in dates:base.setdefault(d,{})
    shadow,_,_=engine(px,base,0.);m,audit=multipliers(shadow.net_ret,px['000300'])
    shadow.to_csv(DEST/'unscaled_zero_cost_shadow.csv');pd.concat([m,audit],axis=1).to_csv(DEST/'daily_risk_signals.csv')
    truncated=multipliers(shadow.net_ret.iloc[:1000],px['000300'].iloc[:1000])[0];pd.testing.assert_frame_equal(m.iloc[:1000],truncated)
    targets={n:{d:{c:w*m.loc[d,n] for c,w in t.items()} for d,t in base.items()} for n in RULES}
    # Match only average multiplier, not actual exposures/volatility; hindsight control.
    for n in ['vol15','vol20','vol25','fast_vol20','trend120','vol20_trend']:
        avg=float(m[n].reindex(dates).reindex(cal).ffill().mean());targets['hindsight_constant_'+n]={d:{c:w*avg for c,w in t.items()} for d,t in base.items()}
    rows=[]
    for n,plan in targets.items():
        for d,t in plan.items():
            assert sum(t.values())<=sum(base[d].values())+1e-10
            for c,w in t.items():rows.append({'strategy':n,'trade_date':d,'signal_date':cal[cal.get_loc(d)-1] if cal.get_loc(d) else pd.NaT,'index_code':c,'weight':w})
    pd.DataFrame(rows).to_csv(DEST/'targets.csv',index=False)
    stats=[];periods=[];yearly=[];ledgers=[];accounts={}
    for n,plan in targets.items():
        for bps in ([10] if n.startswith('hindsight') else [0,10,25,50]):
            a,tr,pos=engine(px,plan,bps/10000,details=bps==10)
            stats.append({'strategy':n,'cost_bps':bps,**metrics(a)})
            a.to_csv(DEST/f'{n}_{bps}bps_account.csv')
            if bps==10:
                accounts[n]=a;tr.to_csv(DEST/f'{n}_trades.csv',index=False);pos.to_csv(DEST/f'{n}_positions.csv',index=False)
                # Rebuild cash and units directly from exported trading fields.
                tr=pd.read_csv(DEST/f'{n}_trades.csv',dtype={'index_code':str},parse_dates=['trade_date'])
                cash=1.;units=pd.Series(0.,index=px.columns);marks=px.ffill();bydate={d:g for d,g in tr.groupby('trade_date')};err=0.
                for d,r in a.iterrows():
                    for trade in bydate.get(d,pd.DataFrame()).itertuples():cash-=trade.notional+trade.fee;units[trade.index_code]+=trade.shares_delta
                    err=max(err,abs(cash+(units*marks.loc[d]).sum()-r.nav));assert abs(cash-r.cash)<1e-9
                assert err<1e-9;ledgers.append({'strategy':n,'max_error':err})
                for period,mask in [('full',np.ones(len(a),bool)),('2019_2024',a.index.year<=2024),('2025_2026Jan',a.index.year>=2025),('exclude2025',a.index.year!=2025)]:
                    q=metrics(a[mask]);
                    if period=='exclude2025':q['max_drawdown']=np.nan
                    periods.append({'strategy':n,'period':period,**q})
                for y,g in a.groupby(a.index.year):yearly.append({'strategy':n,'year':y,'days':len(g),**metrics(g)})
        print('DONE',n,flush=True)
    summary=pd.DataFrame(stats);baseline=summary[(summary.strategy=='baseline')&(summary.cost_bps==10)].iloc[0]
    bycost=summary[summary.strategy=='baseline'].set_index('cost_bps')
    summary['annual_loss_pp']=(summary.cost_bps.map(bycost.annual_return)-summary.annual_return)*100;summary['drawdown_improvement_pp']=(summary.max_drawdown-summary.cost_bps.map(bycost.max_drawdown))*100
    summary['meets_predeclared_tradeoff']=(summary.annual_loss_pp<=2)&(summary.drawdown_improvement_pp>=5)&(summary.cost_bps==10)&(~summary.strategy.str.startswith('hindsight'))
    summary.to_csv(DEST/'performance.csv',index=False);pd.DataFrame(periods).to_csv(DEST/'periods.csv',index=False);pd.DataFrame(yearly).to_csv(DEST/'yearly.csv',index=False)
    old=pd.read_csv(OUT/'clean_A_account.csv',parse_dates=['trade_date']).set_index('trade_date');err=float((old.nav-accounts['baseline'].nav).abs().max());assert err<1e-10
    for path,h in protected.items():assert hashlib.sha256(__import__('pathlib').Path(path).read_bytes()).hexdigest()==h
    validation={'risk_behavior_tests':result.testsRun,'signal_prefix_invariance':True,'baseline_nav_max_error':err,'independent_ledgers':ledgers,'prior_results_unchanged':True,'frozen_events':sum(int(a.frozen_count.sum()) for a in accounts.values()),'protocol_sha256':hashlib.sha256((ROOT/'research/risk_protocol.json').read_bytes()).hexdigest()}
    (DEST/'validation.json').write_text(json.dumps(validation,indent=2),encoding='utf-8')
    print(summary[summary.cost_bps==10].to_string(index=False));print('VALIDATED',flush=True)
if __name__=='__main__':main()
