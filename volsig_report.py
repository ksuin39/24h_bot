import numpy as np
from volsig_opt import COINS, TFS, FILTERS, TPK, SLK, HOLD
res = np.load("/tmp/volsig_res.npy", allow_pickle=True).item()
months = res[("1h","BTC")]["months"]; S0 = months.index("2025-01"); T0 = months.index("2025-12")
pr = lambda p: f"{FILTERS[p[0]]}/익절x{TPK[p[1]]}/손절x{'없음' if SLK[p[2]]>1e6 else SLK[p[2]]}/최대{HOLD[p[3]]}봉"
port = lambda x: 1000*np.prod(1+np.expm1(x).mean(0))
for tf in TFS:
    R = np.stack([res[(tf,c)]["R"] for c in COINS]); NT = np.stack([res[(tf,c)]["NT"] for c in COINS]); NW = np.stack([res[(tf,c)]["NW"] for c in COINS])
    full = R[..., S0:].sum(axis=(0,-1)); b = np.unravel_index(np.argmax(full), full.shape)
    wf, pk = [], []
    for m in range(T0, len(months)):
        sc = R[..., S0:m].sum(axis=(0,-1)); p = np.unravel_index(np.argmax(sc), sc.shape); pk.append(p); wf.append(R[(slice(None),)+p][:, m])
    wf = np.array(wf).T
    allc = np.expm1(R[..., T0:].mean(axis=(0,-1)))*100
    print(f"[{tf}] 전체기간 1등 {pr(b)}: 학습 월평균 {np.expm1(R[(slice(None),)+b][:,S0:].mean())*100:+.2f}%  (시험기간 1000만→{port(R[(slice(None),)+b][:,T0:]):,.0f}만, 결과 보고 고른 값)")
    print(f"      걸어가며(이전 데이터로만 선택): 1000만→{port(wf):,.0f}만, 월평균 {np.expm1(wf.mean())*100:+.2f}%, 플러스 코인-달 {(wf>0).mean()*100:.0f}% | 마지막 선택 {pr(pk[-1])}")
    print(f"      전체 {allc.size}개 규칙 시험기간 월평균: 플러스 {(allc>0).mean()*100:.0f}%, 중앙값 {np.median(allc):+.2f}%")
    for fi, fn in enumerate(FILTERS):
        x = np.expm1(R[fi][..., T0:].mean(axis=(0,-1))) * 100  # 코인축 없음 주의
    fbest = {fn: f"{np.median(np.expm1(R[:,fi][..., T0:].mean(axis=(0,-1)))*100):+.2f}" for fi, fn in enumerate(FILTERS)}
    print("      필터별 시험기간 월평균 중앙값:", fbest)
hold = np.stack([res[("1h",c)]["hold"] for c in COINS])[:, T0:]; print("보유 1000만→", round(port(hold)), "만 / 그냥 숏 ≈", round(port(-hold)), "만(월 리밸런싱)")
