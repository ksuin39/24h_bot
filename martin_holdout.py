# 한 번만 보는 시험: 2025-01~2025-11 로 설정 고르고 → 2025-12~2026-11 을 '새 계좌'로 처음부터 돌림 (파산·낙폭 그대로 반영)
import numpy as np, itertools
import martin_opt as M
res = np.load("/tmp/martin_res.npy", allow_pickle=True).item()
months = res[("1h","BTC")]["months"]; S0 = months.index("2025-01"); T0 = months.index("2025-12")
def run_test(tf, coin, a, p, literal=0.0):
    D = M.load_tf(coin, M.TFS[tf]); op,hi,lo,cl = (D[k].to_numpy(float) for k in ["open","high","low","close"])
    rsi = M.rsi_pine(cl, 14)
    i0 = int((D.index < "2025-12-01").sum())
    mk = D.index[i0:].strftime("%Y-%m"); ms = sorted(set(mk)); mon = np.array([ms.index(m) for m in mk])
    rmin, mult, red = M.RSI_MIN[p[0]], M.MULT[p[1]], M.TPRED[p[2]]
    bf = M.MAXEXP[a] / (1 + mult + mult**2 + mult**3)
    meq, ntp, nfull, mdd, dead, mh = M.sim(op[i0:],hi[i0:],lo[i0:],cl[i0:],rsi[i0:],rmin,mult,red,bf,literal,M.FEE,mon,len(ms))
    return meq[-1], mdd, dead, int(ntp.sum()), int(nfull.sum())
pr = lambda p: f"RSI≥{M.RSI_MIN[p[0]]}/배수{M.MULT[p[1]]}/축소{M.TPRED[p[2]]}"
print("원본 그대로 BTC(0.1개, 1만달러) 2025-12부터 새로 시작:")
for tf in M.TFS:
    e, mdd, dead, ntp, nf = run_test(tf, "BTC", 0, (0, M.MULT.index(2.5), M.TPRED.index(0.8)), literal=0.1/10000)
    print(f"  {tf}: {e*10000:,.0f}달러, 파산 {'예' if dead else '아니오'}, 최대낙폭 {mdd*100:.0f}%, 익절 {ntp}번, 4번다물탐 {nf}번")
DEF = (M.RSI_MIN.index(50), M.MULT.index(2.5), M.TPRED.index(0.8))
for a, me in enumerate(M.MAXEXP):
    for tf in M.TFS:
        R = np.stack([res[(tf,c)]["R"][a] for c in M.COINS]); sc = R[..., S0:T0].sum(axis=(0,-1))
        best = np.unravel_index(np.argmax(sc), sc.shape)
        for name, p in [("기본", DEF), ("학습선택", best)]:
            rs = [run_test(tf, c, a, p) for c in M.COINS]
            tot = 1000*np.mean([r[0] for r in rs])
            print(f"[총 {me:g}배][{tf}] {name} {pr(p)}: 1000만→{tot:,.0f}만 | 코인별 " +
                  " ".join(f"{c}{(r[0]-1)*100:+.0f}%{'💀' if r[2] else ''}" for c, r in zip(M.COINS, rs)) +
                  f" | 최대낙폭 최악 {min(r[1] for r in rs)*100:.0f}%")
