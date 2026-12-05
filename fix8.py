# 8배 파산 보완 시험: (1) 자산 기준 손절 (2) 변동성 맞춤 크기 — 앞 6개월로 고르고 뒤 12개월로 확인
import itertools, numpy as np, pandas as pd
import hybrid as Hy, ai_meta as AM
from ai_eval import qm_for, monthly
from sma200_opt import COINS
MM = 0.005                                  # 거래소 유지증거금 0.5%: 자산이 포지션의 0.5% 아래면 강제청산
H1 = ("2025-06-01", "2025-12-01"); H2 = ("2025-12-01", "2026-12-01"); ALL = ("2025-06-01", "2026-12-01")
def atr_pct(coin):
    c = Hy.coin_data(coin); op, hi, lo, cl = c["h"]
    tr = np.maximum(hi - lo, np.maximum(abs(hi - np.roll(cl, 1)), abs(lo - np.roll(cl, 1)))) / cl
    return pd.Series(tr, index=c["H"].index).rolling(24 * 30, min_periods=24 * 7).mean().to_numpy()   # 지난 30일 평균 (과거만)
ATR = {c: atr_pct(c) for c in COINS}
H_idx = Hy.coin_data("BTC")["H"].index
ref = np.nanmedian(np.concatenate([ATR[c][(Hy.coin_data(c)["H"].index >= "2025-01-01") & (Hy.coin_data(c)["H"].index < "2025-06-01")] for c in COINS]))
def qm(coin, vol):
    q = qm_for(coin, "거르기+키우기")
    if vol: q = q * np.clip(ref / np.nan_to_num(ATR[coin], nan=ref), 0.25, 1.5)
    return q
def run(per, scale, estop, vol):
    p = AM.BP[:3] + (4.0 * scale,) + AM.BP[4:]
    cv, stops = [], 0
    for c in COINS:
        out = Hy.curve_B(c, per, p, AM.REGP, qm(c, vol), estop=estop, mm=MM)
        cv.append(out[0]); stops += out[1][1]
    dead = sum(float(s.min()) <= 0 for s in cv)
    R = monthly(cv).mean(0); R = R[~np.isnan(R)]
    eq = np.cumprod(1 + R); e0 = np.concatenate([[1], eq])
    return dict(fin=float(np.mean([s.iloc[-1] for s in cv])), R=R, dead=dead, stops=stops,
                worst=float(R.min()), mdd=float((e0 / np.maximum.accumulate(e0) - 1).min()),
                cdd=min(float((s / s.cummax() - 1).min()) for s in cv))
def line(tag, r):
    return (f"{tag}: 1000만→{r['fin']*1000:,.0f}만 | 월평균 {r['R'].mean()*100:+.1f}% | 플러스 달 {(r['R']>0).sum()}/{len(r['R'])} | 최악의 달 {r['worst']*100:+.0f}%"
            f" | 최대낙폭 {r['mdd']*100:.0f}% | 코인 최악 {r['cdd']*100:.0f}% | 파산 {r['dead']}/5 | 손절 {r['stops']}번")
if __name__ == "__main__":
  print(f"(변동성 기준값 = 25.01~25.05 1시간 평균 변동폭 {ref*100:.2f}%)")
  print("== 보완 전 8배 (유지증거금 반영) ==")
  print(line("18개월", run(ALL, 8, 1.0, False)))
  print("== 앞 6개월(25.06~25.11)로 보완 설정 고르기 ==")
  best, bv = None, -1e9
  for estop, vol in itertools.product([0.10, 0.15, 0.20, 0.30, 0.40, 1.0], [False, True]):
      r = run(H1, 8, estop, vol)
      sc = np.log(max(r["fin"], 1e-6)) - 0.5 * abs(r["cdd"]) - (1.0 if r["dead"] else 0)
      print(line(f"  손절 {'없음' if estop>=1 else f'{estop*100:.0f}%'} / 변동성크기 {'켬' if vol else '끔'}", r))
      if sc > bv: bv, best = sc, (estop, vol)
  print("선택:", best)
  print("== 뒤 12개월(25.12~26.11) 새 계좌로 확인 ==")
  for scale in [4, 6, 8]:
      print(line(f"  {scale}배 보완 전", run(H2, scale, 1.0, False)))
      print(line(f"  {scale}배 보완 후", run(H2, scale, *best)))
  print("== 참고: 18개월 전체, 8배 보완 후 ==")
  print(line("18개월", run(ALL, 8, *best)))
