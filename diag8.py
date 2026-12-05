import numpy as np, pandas as pd
import hybrid as Hy, ai_meta as AM
from ai_eval import qm_for
from sma200_opt import COINS
PER = ("2025-06-01", "2026-12-01")
for scale in [8, 12]:
    p = AM.BP[:3] + (4.0 * scale,) + AM.BP[4:]
    for c in COINS:
        d = Hy.curve_B(c, PER, p, AM.REGP, qm_for(c, "거르기+키우기"), diag=True)
        if d.equity.min() > 0:
            continue
        td = d.index[np.argmax(d.equity.to_numpy() <= 0)]
        # 파산한 에피소드 시작 찾기
        w = d.loc[:td].iloc[:-1]; z = np.where(w.side.to_numpy() == 0)[0]; st = w.index[z[-1]] if len(z) else w.index[0]
        ep = d.loc[st:td]
        side = int(ep.side.iloc[-2]); first = ep[ep.side != 0].index[0]
        print(f"\n[{scale}배] {c} 파산 {td:%Y-%m-%d %H시} | 방향 {'롱' if side==1 else '숏'} | 첫 진입 {first:%m-%d %H시} 가격 {ep.loc[first,'avg']:.4g}"
              f" | 물타기 {int(ep.ntr.max())}번, 최종 평단 {ep.avg.iloc[-2]:.4g} | 파산 봉 고가 {ep.high.iloc[-1]:.4g} 저가 {ep.low.iloc[-1]:.4g}"
              f" | 평단 대비 {(ep.high.iloc[-1] if side==-1 else ep.low.iloc[-1])/ep.avg.iloc[-2]*100-100:+.1f}% | 보유 {len(ep)}시간")
        print("   4h 추세(봉별):", "".join({1:"↑",-1:"↓",0:"·"}[int(x)] for x in ep.reg.to_numpy()[-48:]), "(마지막 48시간)")
        print("   자산 흐름(6시간마다):", " ".join(f"{x:.2f}" for x in ep.equity.to_numpy()[::6][-16:]))
        # 같은 시점 가장 큰 1시간 움직임
        mv = (ep.high/ep.low - 1).max()*100; print(f"   에피소드 중 최대 1시간 변동폭 {mv:.1f}%")
