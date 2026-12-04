"""
sma200_opt.py — 사용자 Pine 전략 'SMA200 전환 및 꺾임 익절 (롱 & 숏)' 파이썬 이식 + 설정값 최적화(학습) + 걸어가며 검증
모의 백테스트 전용 (실제 주문 없음)

Pine 동작을 그대로 따름:
- 신호는 봉 마감에서 계산, 주문은 다음 봉 시가에 체결 (TradingView 기본)
- 자산 100% 1배, 롱/숏, 진입은 포지션 없을 때만
- 롱: EMA(smooth) 가 SMA(len) 위에 정확히 confirm 봉째 → 진입
       익절: 괴리율 기울기<=0 이고 보유 중 최고 괴리율 대비 thresh%p 하락 / 청산: EMA 가 SMA 아래로 교차
- 숏: 대칭
"""
import sys, json, itertools, time
import numpy as np, pandas as pd
from numba import njit

sys.path.insert(0, "/home/claude/24h_bot")
import evolve2 as E

COINS = ["BTC", "ETH", "SOL", "XRP", "DOGE"]
TFS = {"15m": "15min", "1h": "1h", "4h": "4h"}
SMA_L = [50, 100, 150, 200, 250, 300]
EMA_L = [1, 3, 5, 9, 14, 21]
CONF = [1, 2, 3, 5]
THR = [0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 1e9]   # 1e9 = 익절 끔(교차 청산만)
FEES = {"fee0": 0.0, "fee005": 0.0005}                      # 수수료 0% (TV 기본) / 0.05% (선물 시장가)


def sma(x, n):
    return pd.Series(x).rolling(n).mean().to_numpy()


def ema_pine(x, n):
    """Pine ta.ema: 처음 n개 단순평균으로 시작"""
    out = np.full(len(x), np.nan)
    if n == 1:
        return x.astype(float).copy()
    a = 2.0 / (n + 1)
    out[n - 1] = x[:n].mean()
    for i in range(n, len(x)):
        out[i] = a * x[i] + (1 - a) * out[i - 1]
    return out


@njit(cache=True)
def sim(op, cl, s, e, conf, thr, fee, mon, nmon):
    n = len(cl)
    meq = np.ones(nmon)
    mtr = np.zeros(nmon)
    eq = 1.0
    pos = 0          # 1 롱, -1 숏
    entry = 0.0
    pend = 0         # 다음 봉 시가 주문: 1 롱진입, -1 숏진입, 2 청산
    cnt_up = 0; cnt_dn = 0
    peak = np.nan; trough = np.nan
    prev_d = np.nan
    prev_above = False; prev_below = False; prev_valid = False
    base = 1.0       # 포지션 진입 시점 자산
    for t in range(n):
        # 1) 시가 체결
        if pend != 0:
            if pend == 2 and pos != 0:
                r = (op[t] / entry - 1.0) * pos
                eq = base * (1.0 + r) * (1.0 - fee)
                pos = 0
                mtr[mon[t]] += 1
            elif (pend == 1 or pend == -1) and pos == 0:
                pos = pend
                entry = op[t]
                base = eq * (1.0 - fee)
                eq = base
            pend = 0
        # 2) 지표
        valid = not (np.isnan(s[t]) or np.isnan(e[t]))
        above = valid and e[t] > s[t]
        below = valid and e[t] < s[t]   # Pine: not is_above → 같을 때도 포함되지만 거의 없음
        d = (e[t] - s[t]) / s[t] * 100.0 if valid else np.nan
        slope = d - prev_d
        cnt_up = cnt_up + 1 if above else 0
        cnt_dn = cnt_dn + 1 if (valid and not above) else 0
        # 3) 고점/저점 추적
        if pos > 0:
            peak = d if np.isnan(peak) else max(peak, d)
        else:
            peak = np.nan
        if pos < 0:
            trough = d if np.isnan(trough) else min(trough, d)
        else:
            trough = np.nan
        # 4) 조건 → 다음 봉 주문
        if valid:
            xunder = prev_valid and prev_above and not above      # crossunder: e<s 이전 e>=s
            xover = prev_valid and (not prev_above) and above
            if pos > 0:
                tp = slope <= 0 and (peak - d) >= thr
                if tp or xunder:
                    pend = 2
            elif pos < 0:
                tp = slope >= 0 and (d - trough) >= thr
                if tp or xover:
                    pend = 2
            else:
                if cnt_up == conf:
                    pend = 1
                elif cnt_dn == conf:
                    pend = -1
        # 5) 마감 자산
        cur = base * (1.0 + (cl[t] / entry - 1.0) * pos) if pos != 0 else eq
        meq[mon[t]] = cur
        prev_d = d; prev_above = above; prev_valid = valid
    return meq, mtr


def load_tf(coin, rule):
    df5 = E.read_coin_5m(coin)
    df5 = df5.set_index("ts") if "ts" in df5.columns else df5
    df5 = df5.assign(open=df5["close"].shift(1).fillna(df5["close"]))   # 5분봉 시가 = 직전 종가 (24시간 시장)
    o = df5.resample(rule).agg({"open": "first", "close": "last"}).dropna()
    return o


def main():
    t0 = time.time()
    res = {}   # (tf, coin) -> dict(months, combos -> monthly returns)
    for tf, rule in TFS.items():
        for coin in COINS:
            D = load_tf(coin, rule)
            op, cl = D["open"].to_numpy(float), D["close"].to_numpy(float)
            mk = D.index.strftime("%Y-%m")
            months = sorted(set(mk)); mi = {m: i for i, m in enumerate(months)}
            mon = np.array([mi[m] for m in mk], dtype=np.int64)
            S = {L: sma(cl, L) for L in SMA_L}; EM = {L: ema_pine(cl, L) for L in EMA_L}
            for fk, fee in FEES.items():
                R = np.zeros((len(SMA_L), len(EMA_L), len(CONF), len(THR), len(months)))
                T = np.zeros_like(R)
                for a, b, c, d in itertools.product(range(len(SMA_L)), range(len(EMA_L)), range(len(CONF)), range(len(THR))):
                    meq, mtr = sim(op, cl, S[SMA_L[a]], EM[EMA_L[b]], CONF[c], THR[d], fee, mon, len(months))
                    prev = np.concatenate([[1.0], meq[:-1]])
                    R[a, b, c, d] = np.log(meq / prev)
                    T[a, b, c, d] = mtr
                res[(tf, coin, fk)] = {"months": months, "R": R, "T": T,
                                       "hold": np.log(D.groupby(mk)["close"].last().to_numpy() /
                                                      D.groupby(mk)["open"].first().to_numpy())}
            print(tf, coin, f"{time.time()-t0:.0f}s", flush=True)
    np.save("/tmp/sma_res.npy", res, allow_pickle=True)


if __name__ == "__main__":
    main()
