"""Read local CSMAR snapshot and reproduce archived strategy A/B/C before changes."""
import sys,json,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from config import StrategyConfig
from data_loader import load_real_data
from factor import compute_index_flow,compute_flow_factor
from universe import build_universe
from selector import select_holdings,_is_broad
from pipeline import _apply_signal_lag,_monthly_pools,_c_holdings
from backtest import run_backtest
from dataclasses import replace

def main():
    out=ROOT/'results/upgrade';cfg=replace(StrategyConfig(),min_etf_size=5e8,signal_lag='t1')
    data=load_real_data(cfg);flow=compute_index_flow(data.etf_daily,data.mapping)
    raw_factor=compute_flow_factor(flow,data.trading_calendar,10,5)
    lagged=_apply_signal_lag(raw_factor,cfg,data.trading_calendar)
    universe=build_universe(flow,data.index_daily,data.inst_ratio,data.mapping,data.index_name,cfg)
    names=dict(zip(data.index_name.index_code,data.index_name.index_name))
    pools_a=_monthly_pools(universe,lagged,cfg,data.trading_calendar)
    pools_b=_monthly_pools(universe,lagged,replace(cfg,flow_filter_mode='relative'),data.trading_calendar)
    h_a={d:select_holdings(g,cfg,names)[0] for d,g in pools_a.items()}
    h_b={d:select_holdings(g,cfg,names)[0] for d,g in pools_b.items()}
    h_c,gross_c=_c_holdings(pools_b,pools_a,cfg,names,data.full_returns)
    relevant=set(data.mapping.index_code)|{'000300','000985','000001'}
    prices=data.index_daily[data.index_daily.index_code.isin(relevant)]
    px=prices.pivot_table(index='trade_date',columns='index_code',values='close')
    checks=[];targets=[]
    for name,hold,gross in [('A',h_a,None),('B',h_b,None),('C',h_c,gross_c)]:
        account=run_backtest(hold,data.full_returns,data.trading_calendar,cost_rate=.001,top_n=5,gross_override=gross,strict_missing=name!='C',price_panel=px)
        old=pd.read_csv(ROOT/'original_results'/f'results_{name}'/'account.csv',parse_dates=['trade_date']).set_index('trade_date')
        assert account.index.equals(old.index)
        for col in ['market_ret','cost','net_ret','cash_weight','n_holdings']:
            err=float((account[col]-old[col]).abs().max());checks.append({'strategy':name,'field':col,'max_error':err})
            if err>1e-9:raise ValueError(f'Archive mismatch {name}/{col}: {err}')
        old_hold=pd.read_csv(ROOT/'original_results'/f'results_{name}'/'holdings.csv',parse_dates=['trade_date']).fillna('')
        for row in old_hold.itertuples():assert ','.join(hold[row.trade_date])==row.holdings
        account.to_csv(out/f'legacy_{name}_reproduced.csv')
        for date,codes in hold.items():
            g=(gross[date] if gross is not None else min(len(codes)/5,1.))
            for code in codes:targets.append({'strategy':name,'trade_date':date,'index_code':code,'weight':g/len(codes)})
        print('ARCHIVE VERIFIED',name,flush=True)
    pd.DataFrame(checks).to_csv(out/'archive_reconciliation.csv',index=False)
    pd.DataFrame(targets).to_parquet(out/'legacy_targets.parquet',index=False)
    for name,frame in [('etf_filled_local',data.etf_daily),('index_prices_local',prices),('holders_local',data.inst_ratio),('mapping',data.mapping),('index_names',data.index_name),('legacy_index_flow',flow),('legacy_factor',raw_factor),('legacy_universe',universe)]:
        frame.to_parquet(out/f'{name}.parquet',index=False)
    pd.DataFrame({'trade_date':data.trading_calendar}).to_csv(out/'calendar.csv',index=False)
    parts=[]
    for path in sorted((ROOT/'raw_data').glob('FUND_MKT_Quotation*.csv')):
        f=pd.read_csv(path,dtype={'Symbol':str}).rename(columns={'Symbol':'etf_code','TradingDate':'trade_date','ClosePrice':'close','CirculatedShare':'shares'})
        f.etf_code=f.etf_code.str.zfill(6);f=f[f.etf_code.isin(data.mapping.etf_code)];f['trade_date']=pd.to_datetime(f.trade_date)
        parts.append(f[f.trade_date.between(cfg.start_date,cfg.end_date)])
    raw=pd.concat(parts,ignore_index=True).drop_duplicates(['etf_code','trade_date'],keep='last').sort_values(['etf_code','trade_date'])
    for col in ['close','shares']:raw[col]=pd.to_numeric(raw[col],errors='coerce')
    raw.to_parquet(out/'etf_raw_local.parquet',index=False)
    info=pd.read_excel(ROOT/'raw_data/ETF.csv').rename(columns={'证券代码':'etf_code','拟合指数':'raw_index_name'})
    info['etf_code']=info.etf_code.astype(str).str.zfill(6)
    labels=data.mapping.merge(info[['etf_code','raw_index_name']],on='etf_code',how='left').groupby('index_code').raw_index_name.first().reset_index()
    labels['old_broad']=[_is_broad(c,names.get(c,'')) for c in labels.index_code]
    labels.to_csv(out/'index_label_source.csv',index=False,encoding='utf-8-sig')
    audit={'calendar_days':len(data.trading_calendar),'first_date':str(data.trading_calendar.min().date()),'last_date':str(data.trading_calendar.max().date()),
      'mapped_etfs':data.mapping.etf_code.nunique(),'mapped_indices':data.mapping.index_code.nunique(),'raw_etf_rows':len(raw),
      'missing_raw_share_rows':int(raw.shares.isna().sum()),'missing_raw_close_rows':int(raw.close.isna().sum()),
      'holder_actual_publication_date_available':False,'holder_date_proxy':'report end + 2 calendar months; sensitivity at 3 and 4 months planned',
      'mapping_scope':'Current ETF metadata snapshot; historical tracking-index changes and delisted ETF completeness unverified',
      'archive_max_error':max(x['max_error'] for x in checks),'base_config':cfg.__dict__}
    (out/'preparation_audit.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
    print(json.dumps(audit),flush=True)

if __name__=='__main__':main()
