# ETF 资金流反转与指数轮动风险控制

将 ETF 份额变化聚合至对应指数，研究净流出强度排序与后续收益的关系；统一 T−1 信息时点，按月构建指数轮动组合，并比较波动率与趋势仓位控制。本项目使用价格指数模拟组合，不等同于真实 ETF 成交或期货实盘。

## 当前成果与简历一致

**当前采用方案：`vol20_trend`，20%波动率目标与120日趋势仓位控制。**

区间 2019-01-02—2026-01-30，1719个交易日；单边交易成本10bps，年化按252/交易日数，无风险利率0。2026仅含1月。

| 方案 | 年化收益 | 日频夏普 | 最大回撤 |
|---|---:|---:|---:|
| 修订后的无风控主策略 `baseline` | 13.31% | 0.658 | 49.52% |
| **波动率＋趋势 `vol20_trend`** | **11.65%** | **0.741** | **39.11%** |
| 固定八成仓位 | 11.16% | 0.664 | 41.69% |
| 15%波动率目标（备选） | 12.80% | 0.763 | 43.88% |

当前方案年化减少1.66个百分点，回撤改善10.41个百分点。它不是收益最高的方案，也不保证未来回撤上限。[完整风险方案及成本结果](results/risk/performance.csv)全部保留。

旧首页的10.43%、8.04%、代理对冲结果与季度/旧候选口径不属于当前方案。旧研究保留在 [README_legacy.md](README_legacy.md)，不要混用。

## 关键实现

- 份额增量×当日价格作为资金流，按此前已知规模标准化；10日窗口至少5个有效观测、单日规模覆盖率至少80%。缺失份额不当作零流量，也不把跨缺失日的差额归到恢复日。
- 合并沪深重复指数代码；修正医疗399989、证券399975误作宽基的问题，其余宽基标签仍继承旧规则，未完成全部官方分类核验。
- 以前一交易日信息筛选候选：规模5亿元、机构比例低于70%；优先宽基、最多5个20%仓位，候选不足留现金。机构比例先对每只ETF取最近可用报告再聚合。
- 月初交易日收盘调仓，真实股数/现金、自融资扣费；缺报价仅估值、不允许按旧报价成交。指数模拟不含ETF跟踪误差、分红和真实盘口执行。
- 波动率以未缩放零成本主策略过去60日收益估计（至少40日），系数为`clip(20% / 年化波动率, 0.4, 1)`；沪深300前一交易日收盘低于120日均线时趋势系数0.5，否则1；最终取两个系数的较小值，按月调整。暖启动数据不足时系数1。

## 对照与研究边界

无风控主策略对照采用同总仓位、同宽基/非宽基配额的等权和20日反转，另做残差、100组随机选仓、费用与披露滞后检验。[原主策略归因结果](results/upgrade/performance_summary.csv)、[配对检验](results/upgrade/paired_statistics.csv)。归因检验不能自动证明加入风控后的稳定Alpha。

持仓缓冲1名/2名降低换手却降低净收益，未采用；[换手研究](results/turnover/performance.csv)与[逐年剔除](results/turnover/leave_one_year_out.csv)完整保留。

机构数据只有报告期末，没有真实公告日期；报告期后2个月只是可用日代理，并提供3/4个月敏感性。静态ETF映射、退市样本完整性和部分分类未完整验证。所有历史已观察，风险方案比较属于探索性研究，不能当成新的前瞻样本外。

## 无需原始行情的核验

```bash
python project.py report
python project.py verify
```

仅需Python标准库。核验公开的组合日收益、净值、夏普、回撤、简历数字及发布文件哈希；不会把“结果核验”冒充全链路数据复现。

- [当前组合逐日数据](results/current/daily.csv) / [当前汇总](results/current/summary.csv)
- [风险规则](research/risk_protocol.json) / [信号与候选规则](research/protocol.json)
- [历史全量核验记录](results/risk/validation.json)

## 完整研究重跑

Python3.12，`pip install -r requirements.txt`。自行准备 `raw_data/ETF.csv`（实际为Excel格式）、`FUND_MKT_Quotation*.csv`、`csmar_index_daily_clean.csv`、`Fund_HolderStructure.csv`。字段与加载逻辑见 [src/data_loader.py](src/data_loader.py)。原始行情和运行缓存未公开，见[数据说明](docs/DATA_POLICY.md)。

```bash
python research/prepare.py
python research/upgrade.py
python research/risk_study.py
python research/turnover_study.py
python research/validate.py
python -m unittest discover -s research -p risk_study.py -v
python research/test_turnover.py
```

`src/strategy.py` 是旧版复现入口，当前方案从 `research/` 执行。主风险研究以原目标为基础，不改动选仓来美化风控结果。固定数据快照可能与新下载数据不同；完整原始数据核验需相同数据快照。
