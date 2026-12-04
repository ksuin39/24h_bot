import numpy as np
from martin_opt import COINS, TFS, RSI_MIN, MULT, TPRED, MAXEXP
res = np.load("/tmp/martin_res.npy", allow_pickle=True).item()
months = res[("1h","BTC")]["months"]; S0 = months.index("2025-01"); T0 = months.index("2025-12")
pr = lambda p: f"RSI≥{RSI_MIN[p[0]]}/배수{MULT[p[1]]}/축소{TPRED[p[2]]}"
print("== 원본 그대로 (BTC 0.1개씩, 자본 1만달러, RSI50/배수2.5/축소0.8) 2024-11~2026-11 ==")
for tf in TFS:
    L = res[(tf,"BTC_literal")]; meq = L["meq"]
    dm = next((months[i] for i in range(len(meq)) if meq[i] == 0), None)
    print(f" [{tf}] 최종 {meq[-1]*10000:,.0f}달러 | 청산(파산) {'예 '+dm if L['dead'] else '아니오'} | 최대낙폭 {L['mdd']*100:.0f}% | 익절 {int(L['ntp'].sum())}번 | 4번 다 물탐 {int(L['nfull'].sum())}번 | 최장 보유 {int(L['mh'])}봉")
for a, me in enumerate(MAXEXP):
    print(f"\n== 자산 비율로 크기 조정: 4번 다 물타면 총 {me:g}배 ==")
    allR = {}
    for tf in TFS:
        R = np.stack([res[(tf,c)]["R"][a] for c in COINS]); allR[tf] = R
        DEAD = np.stack([res[(tf,c)]["DEAD"][a] for c in COINS]); MDD = np.stack([res[(tf,c)]["MDD"][a] for c in COINS])
        d = tuple([RSI_MIN.index(50), MULT.index(2.5), TPRED.index(0.8)])
        dft = R[(slice(None),)+d][:, T0:]
        full = R[..., S0:].sum(axis=(0,-1)); b = np.unravel_index(np.argmax(full), full.shape)
        wf = []; pk = []
        for m in range(T0, len(months)):
            sc = R[..., S0:m].sum(axis=(0,-1)); p = np.unravel_index(np.argmax(sc), sc.shape); pk.append(pr(p)); wf.append(R[(slice(None),)+p][:, m])
        wf = np.array(wf).T
        port = lambda x: 1000*np.prod(1+np.expm1(x).mean(0))
        print(f" [{tf}] 기본설정 시험12개월 1000만→{port(dft):,.0f}만 (파산 코인 {int(DEAD[(slice(None),)+d].sum())}/5, 최대낙폭 {MDD[(slice(None),)+d].min()*100:.0f}%)"
              f" | 전체최적 {pr(b)} 학습월평균 {np.expm1(R[(slice(None),)+b][:,S0:].mean())*100:+.2f}%"
              f" | 걸어가며 1000만→{port(wf):,.0f}만 (월평균 {np.expm1(wf.mean())*100:+.2f}%, 플러스 코인-달 {(wf>0).mean()*100:.0f}%)"
              f" | 전체조합 파산비율 {DEAD.mean()*100:.0f}% | 마지막 고른 설정 {pk[-1]}")
    hold = np.stack([res[("1h",c)]["hold"] for c in COINS])[:, T0:]
    print(f" 보유 1000만→{1000*np.prod(1+np.expm1(hold).mean(0)):,.0f}만")
