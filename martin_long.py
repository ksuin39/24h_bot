"""
martin_long.py — 마틴 전략을 롱으로 뒤집은 버전 (거울 대칭) + 숏/롱 반반 비교. 모의 백테스트.
- 신호: 지금 양봉 + 직전 3봉 음봉 + 직전 3봉 RSI <= rsi_max
- 진입: 롱 '스탑' 주문 @ 첫 음봉 시가 (가격이 거기까지 올라오면 체결), 수량 = 기본 x 배수^보유건수, 최대 4번
- 익절: 평단 + 음봉 3개 몸통 합 x (물타기 했으면 축소비율), 손절 없음, 수수료 0.04%
"""
import numpy as np, itertools
from numba import njit
import martin_opt as M

RSI_MAX = [50, 45, 40, 35, 30]


@njit(cache=True)
def sim_long(op, hi, lo, cl, rsi, rmax, mult, tpred, base_frac, literal_units, fee, mon, nmon):
    n = len(cl)
    meq = np.ones(nmon); ntp = np.zeros(nmon); nfull = np.zeros(nmon)
    cash = 1.0; U = 0.0; cost = 0.0; ntr = 0
    pend = False; S = 0.0; pq = 0.0; exit_on = False; L = 0.0; tot_body = 0.0
    peak = 1.0; mdd = 0.0; dead = False; maxhold = 0; hold = 0; under = 0
    for t in range(n):
        if dead:
            meq[mon[t]] = 0.0; continue
        low_first = (op[t] - lo[t]) < (hi[t] - op[t])
        if low_first and U > 0 and cash + U * lo[t] <= 0:
            dead = True; meq[mon[t]] = 0.0; continue
        for _ in range(3):
            ce = S if pend else 1e300
            ct = L if (exit_on and U > 0) else 1e300
            if ce > 1e299 and ct > 1e299:
                break
            if ce <= ct:
                if ce <= hi[t]:
                    p = max(op[t], ce)
                    cash -= pq * p * (1 + fee); U += pq; cost += pq * p; ntr += 1; pend = False
                    if ntr == 4: nfull[mon[t]] += 1
                else:
                    break
            else:
                if ct <= hi[t]:
                    p = max(op[t], ct)
                    cash += U * p * (1 - fee); U = 0.0; cost = 0.0; ntr = 0; exit_on = False
                    ntp[mon[t]] += 1
                else:
                    break
        if U > 0 and cash + U * lo[t] <= 0:
            dead = True; meq[mon[t]] = 0.0; continue
        eq = cash + U * cl[t]; worst = cash + U * lo[t]
        peak = max(peak, eq); mdd = min(mdd, worst / peak - 1)
        hold = hold + 1 if U > 0 else 0; maxhold = max(maxhold, hold)
        if U > 0 and eq < peak: under += 1
        if t >= 3 and not np.isnan(rsi[t - 3]):
            sig = (cl[t] > op[t] and cl[t-1] < op[t-1] and cl[t-2] < op[t-2] and cl[t-3] < op[t-3]
                   and rsi[t-1] <= rmax and rsi[t-2] <= rmax and rsi[t-3] <= rmax)
            if sig:
                S = op[t - 3]
                tot_body = (op[t-1] - cl[t-1]) + (op[t-2] - cl[t-2]) + (op[t-3] - cl[t-3])
                if ntr < 4:
                    m = mult ** ntr
                    pq = literal_units * m if literal_units > 0 else eq * base_frac * m / cl[t]
                    pend = True
        if U > 0:
            L = cost / U + tot_body * (tpred if ntr > 1 else 1.0); exit_on = True
        else:
            exit_on = False
        meq[mon[t]] = eq
    return meq, ntp, nfull, mdd, dead, maxhold


DATA = {}
def arr(tf, coin):
    if (tf, coin) not in DATA:
        D = M.load_tf(coin, M.TFS[tf]); DATA[(tf, coin)] = (D, *(D[k].to_numpy(float) for k in ["open", "high", "low", "close"]), M.rsi_pine(D.close.to_numpy(float), 14))
    return DATA[(tf, coin)]


def run(side, tf, coin, a_from, a_to, rth, mult, red, maxexp, literal=0.0):
    D, op, hi, lo, cl, rsi = arr(tf, coin)
    i0 = int((D.index < a_from).sum()); i1 = int((D.index < a_to).sum())
    mk = D.index[i0:i1].strftime("%Y-%m"); ms = sorted(set(mk)); mon = np.array([ms.index(m) for m in mk])
    bf = maxexp / (1 + mult + mult ** 2 + mult ** 3)
    f = sim_long if side == "long" else M.sim
    meq, ntp, nfull, mdd, dead, mh = f(op[i0:i1], hi[i0:i1], lo[i0:i1], cl[i0:i1], rsi[i0:i1], rth, mult, red, bf, literal, M.FEE, mon, len(ms))
    return dict(end=meq[-1], meq=meq, tp=int(ntp.sum()), full=int(nfull.sum()), mdd=mdd, dead=bool(dead), mh=mh,
                posm=float((np.diff(np.concatenate([[1.0], meq])) > 0).mean()))


PERIODS = {"오르내린 해 (25.01~25.11)": ("2025-01-01", "2025-12-01"), "하락장 1년 (25.12~26.11)": ("2025-12-01", "2026-12-01")}

if __name__ == "__main__":
    print("== 원본 크기 그대로 (BTC 0.1개씩, 자본 1만달러, 배수2.5, 축소0.8, RSI 50 기준) ==")
    for pn, (a, b) in PERIODS.items():
        for tf in M.TFS:
            L = run("long", tf, "BTC", a, b, 50.0, 2.5, 0.8, 0, literal=0.1 / 10000)
            Sx = run("short", tf, "BTC", a, b, 50.0, 2.5, 0.8, 0, literal=0.1 / 10000)
            print(f" {pn} {tf}: 롱 {L['end']*10000:>8,.0f}달러{'💀' if L['dead'] else ''} (익절 {L['tp']}번, 최대낙폭 {L['mdd']*100:.0f}%) | 숏 {Sx['end']*10000:>8,.0f}달러{'💀' if Sx['dead'] else ''}")
    for me in M.MAXEXP:
        print(f"\n== 자산 비율 크기: 4번 다 물타면 총 {me:g}배 ==")
        for tf in M.TFS:
            # 오르내린 해에서 롱 설정 고르기 (5코인 합)
            best, bv = None, -1e9
            for r, m, red in itertools.product(range(len(RSI_MAX)), M.MULT, M.TPRED):
                v = sum(np.log(max(run("long", tf, c, *PERIODS["오르내린 해 (25.01~25.11)"], RSI_MAX[r], m, red, me)["end"], 1e-6)) for c in M.COINS)
                if v > bv: bv, best = v, (RSI_MAX[r], m, red)
            for pn, (a, b) in PERIODS.items():
                for name, (r, m, red) in [("기본", (50.0, 2.5, 0.8)), ("학습선택", best)]:
                    if name == "학습선택" and pn.startswith("오르내린"):
                        continue   # 고른 기간에서 성적 매기면 부풀려짐
                    Ls = [run("long", tf, c, a, b, r, m, red, me) for c in M.COINS]
                    Ss = [run("short", tf, c, a, b, 100 - r if name == "기본" else 50.0, 2.5 if name == "학습선택" else m, 0.8 if name == "학습선택" else red, me) for c in M.COINS]
                    lo_ = 1000 * np.mean([x["end"] for x in Ls]); sh_ = 1000 * np.mean([x["end"] for x in Ss])
                    print(f" [{tf}] {pn} {name}(RSI≤{r:g}/배수{m}/축소{red}): 롱 1000만→{lo_:,.0f}만 "
                          + " ".join(f"{c}{(x['end']-1)*100:+.0f}%{'💀' if x['dead'] else ''}" for c, x in zip(M.COINS, Ls))
                          + f" | 최대낙폭 최악 {min(x['mdd'] for x in Ls)*100:.0f}% | 플러스 달 {np.mean([x['posm'] for x in Ls])*100:.0f}% | 익절 {sum(x['tp'] for x in Ls)}번"
                          + (f" || 숏 {sh_:,.0f}만, 롱+숏 반반 {(lo_+sh_)/2:,.0f}만" if name == "기본" else ""))
