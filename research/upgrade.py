"""Frozen ETF-flow attribution study; local snapshot only. Run from any directory."""
from pathlib import Path
import json, sys
import numpy as np
import pandas as pd
from scipy.stats import norm
ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/'results/upgrade'
ALIAS={'399300':'000300','399905':'000905'}
def canon(c):return ALIAS.get(str(c),str(c))
def read(n):return pd.read_parquet(OUT/(n+'.parquet'))

def observed_flows(shares,prices):
    observed=(shares>0)&(prices>0);pair=observed & observed.shift(1,fill_value=False)
    size=(shares*prices).where(observed).ffill()
    flow=((shares-shares.shift(1))*prices).where(pair)
    return observed,pair,size,flow

def available_holder_series(reports,calendar,lag):
    g=reports.sort_values('report_date').copy();g['available']=g.report_date+pd.DateOffset(months=lag)
    series=g.drop_duplicates('available',keep='last').set_index('available').inst_ratio
    return series.reindex(series.index.union(calendar)).sort_index().ffill().reindex(calendar)

def prepare_panel():
    cal=pd.DatetimeIndex(pd.read_csv(OUT/'calendar.csv',parse_dates=['trade_date']).trade_date)
    mapping=read('mapping').drop_duplicates('etf_code').copy();mapping['index_code']=mapping.index_code.map(canon)
    raw=read('etf_raw_local'); codes=mapping.etf_code.tolist()
    shares=raw.pivot(index='trade_date',columns='etf_code',values='shares').reindex(index=cal,columns=codes)
    prices=raw.pivot(index='trade_date',columns='etf_code',values='close').reindex(index=cal,columns=codes)
    observed,pair,size,flow=observed_flows(shares,prices);prev=size.shift(1)
    groups=mapping.set_index('etf_code').index_code
    def aggregate(x):return x.T.groupby(groups).sum(min_count=1).T
    total=aggregate(size);den=aggregate(prev);numer=aggregate(flow)
    coverage=aggregate(prev.where(pair))/den
    strength=(numer/den).where((coverage>=.8)&(den>0))
    idx=read('index_prices_local');px=idx.pivot(index='trade_date',columns='index_code',values='close').reindex(cal)
    px=px.loc[:,~px.columns.isin(ALIAS)].where(lambda x:x>0)
    labels=pd.read_csv(OUT/'index_label_source.csv',dtype={'index_code':str});labels['canonical']=labels.index_code.map(canon)
    broad=labels.groupby('canonical').old_broad.max().to_dict();old=broad.copy()
    broad.update({'399989':False,'399975':False})
    labels['new_broad']=labels.canonical.map(broad);labels['note']=np.where(labels.old_broad!=labels.new_broad,'confirmed sector index; removed from broad','inherited; classification not fully independently verified')
    labels.to_csv(OUT/'index_label_audit.csv',index=False,encoding='utf-8-sig')
    holder=read('holders_local');holder['index_code']=holder.etf_code.map(groups)
    institutions={}
    for lag in [2,3,4]:
        values=pd.DataFrame(index=cal,columns=codes,dtype=float)
        for c,g in holder.groupby('etf_code'):
            if c not in values:continue
            values[c]=available_holder_series(g,cal,lag)
        institutions[lag]=values.where(size.notna()).T.groupby(groups).mean().T
    audit={'observed_etf_day_pairs':int(pair.sum().sum()),'observed_rows_without_adjacent_pair':int((observed&~pair).sum().sum()),
      'index_days_below_80pct_coverage':int(((coverage<.8)&total.notna()).sum().sum()),'missing_coverage_index_days_with_size':int((coverage.isna()&total.notna()).sum().sum()),
      'canonical_indices':len(total.columns),'corrected_broad_codes':['399989','399975']}
    (OUT/'data_quality.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
    return cal,px,total,strength,coverage,institutions,broad,old

def choose(pool,key='flow',quota=True,negative=True):
    p=pool[pool.flow<=0] if negative else pool
    p=p.sort_values([key,'index_code'],kind='stable')
    if not quota:return p.head(5).index.tolist()
    b=p[p.broad].head(3).index.tolist()
    rest=p.drop(index=b)
    if len(b)<3:rest=rest[~rest.broad].head(2)
    return b+rest.head(5-len(b)).index.tolist()

def targets_from_panel(cal,px,total,strength,institutions,broad,lag=1,holder_lag=2,min_obs=5,controls=False):
    factor=strength.rolling(10,min_periods=min_obs).sum();ret20=px/px.shift(20)-1
    validprice=px.notna().rolling(21,min_periods=21).sum().eq(21)
    dates=cal[pd.Series(cal.to_period('M')).ne(pd.Series(cal.to_period('M')).shift()).to_numpy()]
    names=['clean_A','equal_matched','reversal_matched','residual_matched','equal_gross','B_no_threshold','B_gross_matched','noquota_matched'] if controls else ['clean_A']
    if controls:names += [f'random_{i:03}' for i in range(100)]
    targets={n:{} for n in names};rows=[];diagnostics=[]
    for d in dates:
        pos=cal.get_loc(d)
        if pos<lag:
            for n in names:targets[n][d]={}
            continue
        sig=cal[pos-lag]
        p=pd.DataFrame({'flow':factor.loc[sig],'size':total.loc[sig],'inst':institutions[holder_lag].loc[sig],'ret20':ret20.loc[sig],'price_ok':validprice.loc[sig]})
        p=p[(p['size']>5e8)&(p.inst<.7)&p.price_ok.fillna(False)&p.flow.notna()&p.ret20.notna()].copy()
        p.index.name=None;p['index_code']=p.index;p['broad']=[bool(broad.get(c,False)) for c in p.index]
        if len(p):
            x=np.column_stack([np.ones(len(p)),p.ret20.rank(pct=True).values]);y=p.flow.rank(pct=True).values
            p['residual']=y-x@np.linalg.lstsq(x,y,rcond=None)[0]
        else:p['residual']=pd.Series(dtype=float)
        a=choose(p);targets['clean_A'][d]={c:.2 for c in a};counts={b:sum(bool(broad.get(c,False))==b for c in a) for b in [True,False]}
        diagnostics.append({'trade_date':d,'signal_date':sig,'eligible':len(p),'broad_eligible':int(p.broad.sum()),'selected':len(a),'broad_selected':counts[True]})
        if controls:
            gross=len(a)*.2
            targets['equal_gross'][d]={c:gross/len(p) for c in p.index} if len(p) else {}
            for n in ['equal_matched','reversal_matched','residual_matched']+[f'random_{i:03}' for i in range(100)]:
                t={}
                for b,k in counts.items():
                    sub=p[p.broad==b]
                    if not k:continue
                    if n=='equal_matched':t.update({c:k*.2/len(sub) for c in sub.index})
                    elif n.startswith('random_'):
                        rng=np.random.default_rng(np.random.SeedSequence([int(n[-3:]),int(d.strftime('%Y%m%d'))]))
                        t.update({c:.2 for c in rng.choice(sub.index,size=k,replace=False)})
                    else:
                        key='ret20' if n=='reversal_matched' else 'residual'
                        t.update({c:.2 for c in sub.sort_values([key,'index_code']).head(k).index})
                targets[n][d]=t
                assert abs(sum(t.values())-gross)<1e-10
                assert abs(sum(w for c,w in t.items() if broad.get(c,False))-counts[True]*.2)<1e-10
            b=choose(p,negative=False);targets['B_no_threshold'][d]={c:.2 for c in b}
            targets['B_gross_matched'][d]={c:gross/len(b) for c in b} if b else {}
            no=choose(p,quota=False);targets['noquota_matched'][d]={c:gross/len(no) for c in no} if no else {}
            for c,r in p.iterrows():rows.append({'trade_date':d,'signal_date':sig,'index_code':c,'flow':r.flow,'ret20':r.ret20,'residual':r.residual,'broad':r.broad,'size':r['size'],'inst':r.inst})
    return targets,pd.DataFrame(rows),pd.DataFrame(diagnostics)

def engine(px,targets,cost=.001,hedge=False,drag=0.,details=False):
    """Close execution, actual shares/cash, fees deducted before post-cost targets.
    Missing quote: retain shares at past mark, do not execute at stale price.
    Optional virtual short index has separate transaction cost; no futures claim.
    """
    px=px.copy()
    if hedge:px['HEDGE']=px['000300']
    columns=px.columns;loc={c:i for i,c in enumerate(columns)};raw=px.to_numpy(float);marks=px.ffill().to_numpy(float)
    units=np.zeros(len(columns));cash=1.;last=1.;records=[];trades=[];positions=[]
    rates=np.full(len(columns),cost)
    if hedge:rates[loc['HEDGE']]=.0002
    for j,d in enumerate(px.index):
        mark=np.nan_to_num(marks[j]);v=units*mark;carry=0.
        if hedge and j:
            carry=abs(units[loc['HEDGE']]*np.nan_to_num(marks[j-1,loc['HEDGE']]))*drag*(d-px.index[j-1]).days/365.25;cash-=carry
        pre=cash+v.sum();fee=0.;turn=0.;frozen=0
        if d in targets:
            w=np.zeros(len(columns))
            for c,weight in targets[d].items():
                if c in loc:w[loc[c]]=weight
                elif abs(weight)>1e-12:raise ValueError('missing price column '+c)
            tradable=np.isfinite(raw[j])&(raw[j]>0);blocked=(~tradable)&(units!=0);fixed=v[blocked].sum();frozen=int(blocked.sum())
            assert fixed>=-1e-9 and pre>0
            def desired(nav):
                value=np.zeros(len(columns));value[blocked]=v[blocked];value[tradable]=w[tradable]*nav
                # Frozen long positions consume cash; scale buys when necessary.
                if value.sum()>nav+1e-13:
                    positive=tradable&(value>0);room=max(0.,nav-value[~positive].sum());s=value[positive].sum()
                    if s:value[positive]*=room/s
                return value
            low=max(fixed,0.);high=pre
            for _ in range(45):
                mid=(low+high)/2;value=desired(mid);f=mid+np.dot(abs(value-v),rates)-pre
                if f>0:high=mid
                else:low=mid
            post=(low+high)/2;value=desired(post);delta=value-v;fee=float(np.dot(abs(delta),rates));turn=abs(delta).sum()/pre
            cash-=delta.sum()+fee
            nz=np.flatnonzero(abs(delta)>1e-14)
            if details:
                for i in nz:trades.append({'trade_date':d,'index_code':columns[i],'price':raw[j,i],'shares_delta':delta[i]/raw[j,i],'notional':delta[i],'fee':abs(delta[i])*rates[i]})
            units[tradable]=value[tradable]/raw[j,tradable]
            assert abs(cash+(units*mark).sum()-post)<1e-9 and cash>-1e-9
        nav=cash+(units*mark).sum();ret=nav/last-1
        records.append({'trade_date':d,'nav':nav,'net_ret':ret,'cash':cash,'gross':abs(units*mark).sum()/nav,'fee':fee,'carry':carry,'turnover':turn,'frozen_count':frozen})
        if details and d in targets:
            for i in np.flatnonzero(units):positions.append({'trade_date':d,'index_code':columns[i],'shares':units[i],'weight':units[i]*mark[i]/nav})
        last=nav
    return pd.DataFrame(records).set_index('trade_date'),pd.DataFrame(trades),pd.DataFrame(positions)

def metrics(a):
    r=a.net_ret;nav=(1+r).cumprod();n=len(a);days=(a.index[-1]-a.index[0]).days
    ann=nav.iloc[-1]**(252/n)-1
    dd=nav/np.maximum.accumulate(np.r_[1.,nav.values])[1:]-1
    return {'annual_return':ann,'cumulative_return':nav.iloc[-1]-1,'max_drawdown':dd.min(),'sharpe':r.mean()/r.std(ddof=1)*np.sqrt(252) if r.std()>0 else 0.,'avg_gross':a['gross'].mean() if 'gross' in a else np.nan,'turnover':a.turnover.sum() if 'turnover' in a else np.nan}

def paired_stats(accounts):
    comparisons=[('clean_A','equal_matched'),('clean_A','reversal_matched'),('residual_matched','reversal_matched')];res=[]
    for a,b in comparisons:
        x=((1+accounts[a].net_ret).resample('ME').prod()-(1+accounts[b].net_ret).resample('ME').prod()).values;n=len(x);z=x-x.mean();var=np.dot(z,z)/n
        for k in range(1,4):var+=2*(1-k/4)*np.dot(z[k:],z[:-k])/n
        se=np.sqrt(max(var,0)/n);t=x.mean()/se if se else 0.;p=2*norm.sf(abs(t))
        rng=np.random.default_rng(20261202);boots=[]
        for _ in range(2000):
            starts=rng.integers(0,n-2,size=(n+2)//3);sample=np.concatenate([x[s:s+3] for s in starts])[:n];boots.append(sample.mean()*12)
        lo,hi=np.quantile(boots,[.025,.975]);res.append({'a':a,'b':b,'months':n,'annualized_mean_difference':x.mean()*12,'hac_t':t,'p_raw':p,'bootstrap_low':lo,'bootstrap_high':hi})
    order=np.argsort([r['p_raw'] for r in res]);last=0
    for k,i in enumerate(order):last=max(last,min(1,res[i]['p_raw']*(len(res)-k)));res[i]['p_holm']=last
    return pd.DataFrame(res)

def main():
    cal,px,total,strength,coverage,inst,broad,old=prepare_panel();print('PANELS BUILT',flush=True)
    ts,candidates,diag=targets_from_panel(cal,px,total,strength,inst,broad,controls=True)
    candidates.to_parquet(OUT/'candidates.parquet',index=False);diag.to_csv(OUT/'monthly_diagnostics.csv',index=False)
    for name,kwargs in [('holder_lag3',{'holder_lag':3}),('holder_lag4',{'holder_lag':4}),('signal_lag2',{'lag':2}),('min_obs8',{'min_obs':8})]:
        t,_,_=targets_from_panel(cal,px,total,strength,inst,broad,**kwargs);ts[name]=t['clean_A']
    t,_,_=targets_from_panel(cal,px,total,strength,inst,old);ts['clean_oldlabels']=t['clean_A']
    legacy=read('legacy_targets');dates=list(ts['clean_A'])
    # Legacy aliases need their own quoted index series for accounting-only bridge.
    originalpx=read('index_prices_local').pivot(index='trade_date',columns='index_code',values='close').reindex(cal)
    ts['legacy_A_new_engine']={d:dict(zip(g.index_code,g.weight)) for d,g in legacy[legacy.strategy=='A'].groupby('trade_date')}
    for d in dates:ts['legacy_A_new_engine'].setdefault(d,{})
    for name,scale,hedge in [('A80',.8,False),('hedge_proxy',.8,True),('hedge_drag2',.8,True),('hedge_drag4',.8,True)]:
        ts[name]={d:{**{c:w*scale for c,w in t.items()},**({'HEDGE':-.5*scale*sum(t.values())} if hedge else {})} for d,t in ts['clean_A'].items()}
    targetrows=[{'strategy':name,'trade_date':d,'index_code':c,'weight':w} for name,bydate in ts.items() for d,t in bydate.items() for c,w in t.items()]
    pd.DataFrame(targetrows).to_parquet(OUT/'upgraded_targets.parquet',index=False)
    summaries=[];accounts={};yearly=[]
    core=['clean_A','equal_matched','reversal_matched','residual_matched','equal_gross','B_no_threshold','B_gross_matched','noquota_matched']
    for name,targets in ts.items():
        costs=[0.,.001,.0025,.005] if name in core else [.001]
        for cost in costs:
            hedge=name.startswith('hedge');drag=.02 if name=='hedge_drag2' else .04 if name=='hedge_drag4' else 0.
            acc,trades,positions=engine(originalpx if name=='legacy_A_new_engine' else px,targets,cost,hedge,drag,details=cost==.001 and not name.startswith('random'))
            summaries.append({'strategy':name,'cost_bps':cost*10000,**metrics(acc)})
            if cost==.001:
                accounts[name]=acc
                for year,g in acc.groupby(acc.index.year):yearly.append({'strategy':name,'year':year,'days':len(g),**metrics(g)})
                if not name.startswith('random'):
                    acc.to_csv(OUT/(name+'_account.csv'));trades.to_csv(OUT/(name+'_trades.csv'),index=False);positions.to_csv(OUT/(name+'_positions.csv'),index=False)
        if not name.startswith('random') or name.endswith('99'):print('DONE',name,flush=True)
    for name in ['A','B','C']:
        a=pd.read_csv(OUT/f'legacy_{name}_reproduced.csv',parse_dates=['trade_date']).set_index('trade_date');summaries.append({'strategy':'original_'+name,'cost_bps':10.,**metrics(a)})
    summary=pd.DataFrame(summaries);summary.to_csv(OUT/'performance_summary.csv',index=False);pd.DataFrame(yearly).to_csv(OUT/'yearly_performance.csv',index=False)
    paired_stats(accounts).to_csv(OUT/'paired_statistics.csv',index=False)
    random=summary[summary.strategy.str.startswith('random')];actual=summary[(summary.strategy=='clean_A')&(summary.cost_bps==10)].iloc[0]
    (OUT/'random_control.json').write_text(json.dumps({'n':len(random),'annual_return_percentile':float((random.annual_return<actual.annual_return).mean()),'random_return_p05':float(random.annual_return.quantile(.05)),'random_return_median':float(random.annual_return.median()),'random_return_p95':float(random.annual_return.quantile(.95)),'interpretation':'descriptive conditional on flow-derived position counts; not an independent statistical p-value'},indent=2),encoding='utf-8')
    print(summary[~summary.strategy.str.startswith('random')].to_string(index=False),flush=True)
if __name__=='__main__':main()
