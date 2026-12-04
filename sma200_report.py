import numpy as np, itertools, json
from sma200_opt import COINS, TFS, SMA_L, EMA_L, CONF, THR
res = np.load("/tmp/sma_res.npy", allow_pickle=True).item()
months = res[("1h","BTC","fee0")]["months"]
START = months.index("2025-01"); TEST0 = months.index("2025-12")
def pr(p): return f"SMA{SMA_L[p[0]]}/EMA{EMA_L[p[1]]}/확정{CONF[p[2]]}/익절{'끔' if THR[p[3]]>1e6 else THR[p[3]]}"
DEF = (SMA_L.index(200), EMA_L.index(9), CONF.index(2), THR.index(0.5))
out = {}
for fk in ["fee005", "fee0"]:
    print(f"\n===== 수수료 {'0.05%' if fk=='fee005' else '0%'} =====")
    allR = {}
    for tf in TFS:
        R = np.stack([res[(tf,c,fk)]["R"] for c in COINS])   # coin, a,b,c,d, month
        allR[tf] = R
        H = np.stack([res[(tf,c,fk)]["hold"] for c in COINS])
        test = slice(TEST0, len(months)); full = slice(START, len(months))
        # 기본값
        dft = R[(slice(None),)+DEF][:, test]
        # 전체기간 최적 (공통)
        tot = R[..., full].sum(axis=(0, -1)); best = np.unravel_index(np.argmax(tot), tot.shape)
        ins = R[(slice(None),)+best][:, full]
        # 걸어가며 (공통 설정, 이전 달들로만 선택)
        wf, picks = [], []
        for m in range(TEST0, len(months)):
            sc = R[..., START:m].sum(axis=(0, -1)); p = np.unravel_index(np.argmax(sc), sc.shape)
            picks.append(pr(p)); wf.append(R[(slice(None),)+p][:, m])
        wf = np.array(wf).T
        # 걸어가며 (코인별 설정)
        wfc = np.array([[R[(ci,)+np.unravel_index(np.argmax(R[ci][..., START:m].sum(-1)), R[ci].shape[:-1])][m]
                         for m in range(TEST0, len(months))] for ci in range(len(COINS))])
        f = lambda x: f"{np.expm1(x.mean())*100:+.2f}%"
        print(f"[{tf}] 기본값 시험12개월 월평균 {f(dft)} | 전체기간 최적({pr(best)}) 학습 월평균 {f(ins)} | "
              f"걸어가며 공통 {f(wf)} | 걸어가며 코인별 {f(wfc)} | 보유 {f(H[:, test])}")
        print("   걸어가며 코인별 12개월 누적:", {c: f"{np.expm1(wf[i].sum())*100:+.1f}%" for i, c in enumerate(COINS)},
              "| 고른 설정 예:", picks[0], "→", picks[-1])
        out[(fk, tf)] = dict(dft=dft, ins=ins, wf=wf, wfc=wfc, hold=H[:, test], best=pr(best), picks=picks)
    # 시간봉까지 자동 선택
    wfa, pk = [], []
    for m in range(TEST0, len(months)):
        bestv, bp = -1e9, None
        for tf, R in allR.items():
            sc = R[..., START:m].sum(axis=(0, -1)); p = np.unravel_index(np.argmax(sc), sc.shape)
            if sc[p] > bestv: bestv, bp = sc[p], (tf, p)
        pk.append(bp[0]+" "+pr(bp[1])); wfa.append(allR[bp[0]][(slice(None),)+bp[1]][:, m])
    wfa = np.array(wfa).T
    print(f"[시간봉까지 자동선택] 걸어가며 월평균 {np.expm1(wfa.mean())*100:+.2f}%, 플러스 달 {(wfa>0).mean()*100:.0f}%,",
          "코인별 12개월 누적", {c: f"{np.expm1(wfa[i].sum())*100:+.1f}%" for i, c in enumerate(COINS)})
    print("   월별 5코인 평균:", [f"{months[TEST0+j][2:]} {np.expm1(wfa[:, j].mean())*100:+.1f}%" for j in range(wfa.shape[1])])
    print("   고른 설정:", pk)
    out[(fk, "auto")] = dict(wf=wfa, picks=pk)
np.save("/tmp/sma_out.npy", out, allow_pickle=True)
