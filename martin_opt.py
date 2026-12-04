"""
martin_opt.py — 사용자 Pine 전략 '음봉 전 양봉 3개 숏 마틴 가중 전략' 파이썬 이식 + 최적화 + 걸어가며 검증 (모의 백테스트)

Pine 동작:
- 봉 마감: 지금 음봉 + 직전 3봉 양봉 + 직전 3봉 RSI >= rsi_min → 신호
  entry_price = 첫 양봉 시가(open[3]), total_body = 양봉 3개 몸통 합
  보유 건수 < 4 이면 숏 '스탑' 주문 (가격이 entry_price 이하로 내려오면 체결), 수량 = 기본 x 배수^보유건수
  체결 안 된 주문은 다음 신호가 올 때까지 남아 있음 (같은 ID → 수정)
- 숏 보유 중 봉 마감: 익절 지정가 = 평단 - 몸통합 x (물타기 했으면 축소비율), 전체 청산
- 손절 없음, 수수료 0.04%
- 봉 안 가격 경로: TradingView 규칙 (시가에서 고가가 더 가까우면 시가→고가→저가→종가)
"""
import sys, itertools, time
import numpy as np, pandas as pd
from numba import njit
sys.path.insert(0, "/home/claude/24h_bot")
import evolve2 as E

COINS = ["BTC", "ETH", "SOL", "XRP", "DOGE"]
TFS = {"5m": None, "15m": "15min", "1h": "1h", "4h": "4h"}
RSI_MIN = [50, 55, 60, 65, 70]
MULT = [1.0, 1.5, 2.0, 2.5, 3.0]
TPRED = [0.5, 0.65, 0.8, 1.0]
MAXEXP = [1.0, 3.0]          # 4번 다 물탔을 때 총 노출 = 자산의 1배 / 3배
FEE = 0.0004


def load_tf(coin, rule):
    d = E.read_coin_5m(coin)
    d = d.assign(open=d["close"].shift(1).fillna(d["close"]))
    if rule is None:
        return d[["open", "high", "low", "close"]]
    return d.resample(rule).agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()


def rsi_pine(c, n):
    d = np.diff(c, prepend=np.nan)
    up = pd.Series(np.where(d > 0, d, 0.0)); dn = pd.Series(np.where(d < 0, -d, 0.0))
    up[0] = np.nan; dn[0] = np.nan
    ru = up.ewm(alpha=1 / n, adjust=False, min_periods=n).mean(); rd = dn.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    return (100 - 100 / (1 + ru / rd)).to_numpy()


@njit(cache=True)
def sim(op, hi, lo, cl, rsi, rmin, mult, tpred, base_frac, literal_units, fee, mon, nmon):
    n = len(cl)
    meq = np.ones(nmon); ntp = np.zeros(nmon); nfull = np.zeros(nmon)
    cash = 1.0; U = 0.0; cost = 0.0; ntr = 0          # U = 숏 수량, cost = 숏 판매대금 합(평단 계산)
    pend = False; S = 0.0; pq = 0.0                    # 대기 중인 숏 스탑 주문
    exit_on = False; L = 0.0
    tot_body = 0.0
    peak = 1.0; mdd = 0.0; dead = False; maxhold = 0; hold = 0
    for t in range(n):
        if dead:
            meq[mon[t]] = 0.0
            continue
        # ---- 봉 안 체결 (아래쪽 주문들: 높은 가격부터) ----
        high_first = (hi[t] - op[t]) < (op[t] - lo[t])
        if high_first and U > 0 and cash - U * hi[t] <= 0:
            dead = True; meq[mon[t]] = 0.0; continue
        for _ in range(3):
            ce = S if pend else -1.0
            ct = L if (exit_on and U > 0) else -1.0
            if ce < 0 and ct < 0:
                break
            if ce >= ct:
                if ce >= lo[t]:
                    p = min(op[t], ce)
                    cash += pq * p * (1 - fee); U += pq; cost += pq * p; ntr += 1; pend = False
                    if ntr == 4: nfull[mon[t]] += 1
                else:
                    break
            else:
                if ct >= lo[t]:
                    p = min(op[t], ct)
                    cash -= U * p * (1 + fee); U = 0.0; cost = 0.0; ntr = 0; exit_on = False
                    ntp[mon[t]] += 1
                else:
                    break
        if U > 0 and cash - U * hi[t] <= 0:
            dead = True; meq[mon[t]] = 0.0; continue
        # ---- 봉 마감 ----
        eq = cash - U * cl[t]
        worst = cash - U * hi[t]
        peak = max(peak, eq); mdd = min(mdd, worst / peak - 1)
        hold = hold + 1 if U > 0 else 0; maxhold = max(maxhold, hold)
        if t >= 3 and not np.isnan(rsi[t - 3]):
            sig = (cl[t] < op[t] and cl[t-1] > op[t-1] and cl[t-2] > op[t-2] and cl[t-3] > op[t-3]
                   and rsi[t-1] >= rmin and rsi[t-2] >= rmin and rsi[t-3] >= rmin)
            if sig:
                S = op[t - 3]
                tot_body = (cl[t-1] - op[t-1]) + (cl[t-2] - op[t-2]) + (cl[t-3] - op[t-3])
                if ntr < 4:
                    m = mult ** ntr
                    pq = literal_units * m if literal_units > 0 else eq * base_frac * m / cl[t]
                    pend = True
        if U > 0:
            avg = cost / U
            L = avg - tot_body * (tpred if ntr > 1 else 1.0)
            exit_on = True
        else:
            exit_on = False
        meq[mon[t]] = eq
    return meq, ntp, nfull, mdd, dead, maxhold


def main():
    t0 = time.time(); res = {}
    for tf, rule in TFS.items():
        for coin in COINS:
            D = load_tf(coin, rule)
            op, hi, lo, cl = (D[k].to_numpy(float) for k in ["open", "high", "low", "close"])
            rsi = rsi_pine(cl, 14)
            mk = D.index.strftime("%Y-%m"); months = sorted(set(mk)); mi = {m: i for i, m in enumerate(months)}
            mon = np.array([mi[m] for m in mk], dtype=np.int64)
            shp = (len(MAXEXP), len(RSI_MIN), len(MULT), len(TPRED))
            R = np.zeros(shp + (len(months),)); TP = np.zeros_like(R); FULL = np.zeros_like(R)
            MDD = np.zeros(shp); DEAD = np.zeros(shp); MH = np.zeros(shp)
            for a, b, c, d in itertools.product(*[range(k) for k in shp]):
                m = MULT[c]; bf = MAXEXP[a] / (1 + m + m * m + m ** 3)
                meq, ntp, nfull, mdd, dead, mh = sim(op, hi, lo, cl, rsi, RSI_MIN[b], m, TPRED[d], bf, 0.0, FEE, mon, len(months))
                prev = np.concatenate([[1.0], meq[:-1]])
                R[a, b, c, d] = np.log(np.maximum(meq, 1e-6) / np.maximum(prev, 1e-6))
                TP[a, b, c, d] = ntp; FULL[a, b, c, d] = nfull; MDD[a, b, c, d] = mdd; DEAD[a, b, c, d] = dead; MH[a, b, c, d] = mh
            hold = np.log(D.groupby(mk)["close"].last().to_numpy() / D.groupby(mk)["open"].first().to_numpy())
            res[(tf, coin)] = dict(months=months, R=R, TP=TP, FULL=FULL, MDD=MDD, DEAD=DEAD, MH=MH, hold=hold)
            # 원본 그대로 (BTC 0.1개, 자본 1만 달러, 기본 설정)
            if coin == "BTC":
                meq, ntp, nfull, mdd, dead, mh = sim(op, hi, lo, cl, rsi, 50.0, 2.5, 0.8, 0.0, 0.1 / 10000, FEE, mon, len(months))
                res[(tf, "BTC_literal")] = dict(meq=meq, ntp=ntp, nfull=nfull, mdd=mdd, dead=dead, mh=mh)
            print(tf, coin, f"{time.time()-t0:.0f}s", flush=True)
    np.save("/tmp/martin_res.npy", res, allow_pickle=True)


if __name__ == "__main__":
    main()
