import numpy as np, pandas as pd, json
import hybrid as Hy, ai_meta as AM
from sma200_opt import COINS
DF = pd.read_pickle("/tmp/ai_meta_df.pkl")
def qm_for(coin, variant):
    c = Hy.coin_data(coin); q = np.ones(len(c["H"]))
    d = DF[(DF.coin == coin) & DF.p.notna()]
    lo = d.p < d.q_lo; hi = d.p >= d.q_hi
    if variant in ("거르기", "거르기+키우기"): q[d.t[lo].to_numpy()] = 0.0
    if variant == "거르기+키우기": q[d.t[hi].to_numpy()] = 1.5
    return q
def monthly(cv):
    return np.array([s.resample("ME").last().pipe(lambda x: x / x.shift(1, fill_value=1.0) - 1).to_numpy() for s in cv])
res = {}
if __name__ == "__main__":
  for per_name, per in [("18개월(25.06~26.11)", ("2025-06-01", "2026-12-01")), ("하락장 1년(25.12~26.11)", Hy.TEST)]:
      for v in ["AI 없음", "거르기", "거르기+키우기"]:
          cv = [Hy.curve_B(c, per, Hy_p, AM.REGP, qm_for(c, v))[0] for c, Hy_p in zip(COINS, [AM.BP]*5)]
          port, fin, dd, cdd = Hy.stats(cv); R = monthly(cv).mean(0)
          res[(per_name, v)] = R
          print(f"{per_name} B {v}: 1000만→{fin*1000:,.0f}만 | 월평균 {R.mean()*100:+.2f}% | 플러스 달 {(R>0).mean()*100:.0f}% | 최악의 달 {R.min()*100:+.1f}% | 일별 최대낙폭 {dd*100:.0f}% | 코인 최악 {cdd*100:.0f}%")
  np.save("/tmp/ai_eval_B.npy", {f"{k[0]}|{k[1]}": v for k, v in res.items()}, allow_pickle=True)
