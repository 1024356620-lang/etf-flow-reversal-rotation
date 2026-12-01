"""Pre-fixed low-turnover extension. Does not mutate prior study outputs."""
import json,hashlib
import numpy as np
import pandas as pd
from scipy.stats import norm
from upgrade import ROOT,OUT,read,engine,metrics
DEST=ROOT/'results/turnover';DEST.mkdir(exist_ok=True)
VARIANTS=['baseline','buffer1','buffer2','skip_same','buffer1_skip']

def buffered(pool,base,previous,extra,broad):
    selected={};p=pool[pool.flow<=0].copy();p.index.name=None
    for category in [True,False]:
        k=sum(broad.get(c,False)==category for c in base)
        if not k:continue
        eligible=p[p.broad==category].sort_values(['flow','index_code'],kind='stable')
        order=eligible.index.tolist();allowed=set(order[:k+extra])
        keep=[c for c in order if c in previous and c in allowed][:k]
        chosen=keep+[c for c in order if c not in keep][:k-len(keep)]
        assert len(chosen)==k
        selected.update({c:.2 for c in chosen})
    return selected

def make_targets(candidates,base,broad,extra=0,skip=False):
    chosen={};executed={};last={};diag=[]
    grouped={d:g.set_index('index_code',drop=False) for d,g in candidates.groupby('trade_date')}
    for d,t in sorted(base.items()):
        pool=grouped.get(d,pd.DataFrame(columns=['index_code','flow','broad']))
        new=buffered(pool,t,last,extra,broad) if extra else t.copy()
        do_trade=not skip or new!=last
        chosen[d]=new
        if do_trade:executed[d]=new
        diag.append({'trade_date':d,'selected_count':len(new),'retained_count':len(set(new)&set(last)),'new_entries':len(set(new)-set(last)),'scheduled_execution':do_trade})
        last=new
    return chosen,executed,pd.DataFrame(diag)

def annual(r):return np.prod(1+r)**(252/len(r))-1

def inference(accounts):
    rows=[]
    pairs=[(n,c) for n in VARIANTS for c in ['equal_matched','reversal_matched']]+[(n,'baseline') for n in VARIANTS if n!='baseline']
    for window in ['full','exclude2025']:
        for a,b in pairs:
            x=(1+accounts[a].net_ret).resample('ME').prod()-(1+accounts[b].net_ret).resample('ME').prod()
            if window=='exclude2025':x=x[x.index.year!=2025]
            # HAC pairs are restricted to actual consecutive calendar lags;
            # do not make Dec2024 and Jan2026 adjacent after removing2025.
            n=len(x);z=x-x.mean();variance=float(np.dot(z,z)/n)
            periods=x.index.to_period('M').astype('int64').to_numpy()
            for lag in range(1,4):
                lookup=dict(zip(periods,z.values));cross=sum(val*lookup.get(p-lag,0.) for p,val in zip(periods,z.values));variance+=2*(1-lag/4)*cross/n
            se=np.sqrt(max(0,variance)/n);t=x.mean()/se if se else 0.
            rows.append({'window':window,'strategy':a,'control':b,'months':n,'annualized_monthly_difference':12*x.mean(),'hac_t':t,'p_raw':float(2*norm.sf(abs(t)))})
    order=np.argsort([r['p_raw'] for r in rows]);adjusted=0
    for k,i in enumerate(order):adjusted=max(adjusted,min(1.,rows[i]['p_raw']*(len(rows)-k)));rows[i]['p_holm_all28']=adjusted
    return pd.DataFrame(rows)

def main():
    protected={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in OUT.glob('*') if p.is_file()}
    cal=pd.DatetimeIndex(pd.read_csv(OUT/'calendar.csv',parse_dates=['trade_date']).trade_date)
    raw=read('index_prices_local');px=raw.pivot(index='trade_date',columns='index_code',values='close').reindex(cal).drop(columns=['399300','399905'],errors='ignore')
    candidates=read('candidates');labels=pd.read_csv(OUT/'index_label_audit.csv',dtype={'index_code':str,'canonical':str});broad=labels.groupby('canonical').new_broad.max().to_dict()
    target=read('upgraded_targets');base={d:dict(zip(g.index_code,g.weight)) for d,g in target[target.strategy=='clean_A'].groupby('trade_date')}
    first=cal[pd.Series(cal.to_period('M')).ne(pd.Series(cal.to_period('M')).shift()).to_numpy()]
    for d in first:base.setdefault(d,{})
    plans={};executions={};checks=[];diags=[];export=[]
    for name,extra,skip in [('baseline',0,False),('buffer1',1,False),('buffer2',2,False),('skip_same',0,True),('buffer1_skip',1,True)]:
        selected,executed,diag=make_targets(candidates,base,broad,extra,skip);plans[name]=selected;executions[name]=executed;diag['strategy']=name;diags.append(diag)
        for d,weights in selected.items():
            for category in [True,False]:assert abs(sum(w for c,w in weights.items() if broad.get(c,False)==category)-sum(w for c,w in base[d].items() if broad.get(c,False)==category))<1e-10
            for c,w in weights.items():export.append({'strategy':name,'trade_date':d,'index_code':c,'target_weight':w,'executed_date':d in executed})
        cut=pd.Timestamp('2023-12-29');part,execpart,_=make_targets(candidates[candidates.trade_date<=cut],{d:t for d,t in base.items() if d<=cut},broad,extra,skip)
        assert part=={d:t for d,t in selected.items() if d<=cut};assert execpart=={d:t for d,t in executed.items() if d<=cut}
    pd.concat(diags).to_csv(DEST/'rebalance_diagnostics.csv',index=False);pd.DataFrame(export).to_csv(DEST/'targets.csv',index=False)
    summaries=[];accounts={};cost_accounts={}
    for name in VARIANTS:
        for bps in [0,10,25,50]:
            a,trades,pos=engine(px,executions[name],bps/10000,details=bps==10)
            summaries.append({'strategy':name,'cost_bps':bps,**metrics(a),'executed_months':len(executions[name]),'transaction_fees_absolute':a.fee.sum()})
            cost_accounts[name,bps]=a
            a.to_csv(DEST/f'{name}_{bps}bps_account.csv')
            if bps==10:
                accounts[name]=a;trades.to_csv(DEST/f'{name}_trades.csv',index=False);pos.to_csv(DEST/f'{name}_positions.csv',index=False)
                # Independent transaction replay with the past-only valuation table.
                units=pd.Series(0.,index=px.columns);cash=1.;error=0.;marks=px.ffill();groups={d:g for d,g in trades.groupby('trade_date')}
                for d,row in a.iterrows():
                    for tr in groups.get(d,pd.DataFrame()).itertuples():cash-=tr.notional+tr.fee;units[tr.index_code]+=tr.shares_delta
                    actual=cash+(units*marks.loc[d]).sum();error=max(error,abs(actual-row.nav));assert abs(cash-row.cash)<1e-9
                assert error<1e-9;checks.append({'strategy':name,'ledger_error':error})
        print('COMPLETED',name,flush=True)
    old=pd.read_csv(OUT/'clean_A_account.csv',parse_dates=['trade_date']).set_index('trade_date');error=float((old.nav-accounts['baseline'].nav).abs().max());assert error<1e-10
    for control in ['equal_matched','reversal_matched']:
        accounts[control]=pd.read_csv(OUT/(control+'_account.csv'),parse_dates=['trade_date']).set_index('trade_date')
    pd.DataFrame(summaries).to_csv(DEST/'performance.csv',index=False)
    omit=[];periods=[];years=[];contrib=[]
    for name,a in accounts.items():
        for y in sorted(a.index.year.unique()):
            r=a.net_ret[a.index.year!=y];eq=accounts['equal_matched'].net_ret.loc[r.index];rev=accounts['reversal_matched'].net_ret.loc[r.index]
            omit.append({'strategy':name,'omitted_year':y,'remaining_days':len(r),'annual_return':annual(r),'vs_equal_annual_pp':annual(r)-annual(eq),'vs_reversal_annual_pp':annual(r)-annual(rev)})
            part=a[a.index.year==y];years.append({'strategy':name,'year':y,'days':len(part),'return':np.prod(1+part.net_ret)-1,'log_return':np.log1p(part.net_ret).sum()})
            for control in ['equal_matched','reversal_matched']:
                difference=np.log1p(part.net_ret).sum()-np.log1p(accounts[control].net_ret.loc[part.index]).sum();total=np.log1p(a.net_ret).sum()-np.log1p(accounts[control].net_ret).sum()
                contrib.append({'strategy':name,'control':control,'year':y,'relative_log_return':difference,'full_relative_log_return':total,'share_of_full_relative_log_return':difference/total if abs(total)>1e-12 else np.nan})
        masks={'full':np.ones(len(a),dtype=bool),'2019_2024':a.index.year<=2024,'2025_2026Jan':a.index.year>=2025,'exclude2025':a.index.year!=2025}
        for period,mask in masks.items():
            r=a.net_ret[mask];periods.append({'strategy':name,'period':period,'days':len(r),'annual_return':annual(r),'cumulative_return':np.prod(1+r)-1})
    pd.DataFrame(omit).to_csv(DEST/'leave_one_year_out.csv',index=False);pd.DataFrame(years).to_csv(DEST/'yearly.csv',index=False);pd.DataFrame(periods).to_csv(DEST/'periods.csv',index=False);pd.DataFrame(contrib).to_csv(DEST/'year_contribution.csv',index=False)
    inference(accounts).to_csv(DEST/'paired_statistics.csv',index=False)
    # Stored target portfolios are all selected from strictly prior-day candidates.
    assert (candidates.signal_date<candidates.trade_date).all()
    for p in OUT.glob('*'):
        if p.is_file():assert hashlib.sha256(p.read_bytes()).hexdigest()==protected[p.name]
    validation={'baseline_nav_max_error':error,'prefix_invariance':True,'matched_category_checks':len(base)*len(VARIANTS)*2,'previous_outputs_unchanged':True,'signal_dates_strictly_prior':True,'independent_ledgers':checks,'total_frozen_events':sum(int(a.frozen_count.sum()) for a in cost_accounts.values()),'protocol_sha256':hashlib.sha256((ROOT/'research/turnover_protocol.json').read_bytes()).hexdigest()}
    (DEST/'validation.json').write_text(json.dumps(validation,indent=2),encoding='utf-8')
    print(pd.DataFrame(summaries).query('cost_bps==10').to_string(index=False));print(pd.DataFrame(periods).pivot(index='strategy',columns='period',values='annual_return').to_string());print('VALIDATED',json.dumps(validation),flush=True)
if __name__=='__main__':main()
