"""
volsig_opt.py — 사용자 지표 'Buy&Sell 볼륨 + 순볼륨 + 시그널1' 을 매매 규칙으로 바꿔 시험 (모의 백테스트)

지표 이식:
- 매수/매도 볼륨: 하위 봉(5분봉)이 양봉이면 매수, 음봉이면 매도, 보합이면 반반 → 합계 (지표의 request.security_lower_tf 방식)
  (우리 데이터 최소 단위가 5분봉이라 15분/1시간/4시간 차트만 시험. 지표는 1시간 이하에 1분봉을 쓰므로 근사)
- 시그널1: 지금 음봉 + 직전 3봉 양봉
- 주황 ▼: 그 양봉들 중 매도볼륨 > 매수볼륨 인 봉 (양봉인데 매도세가 더 셈 = 거짓 상승)

매매 규칙 (숏, 자산 1배):
- 신호 봉 마감 → 다음 봉 시가 숏 진입, 포지션 없을 때만
- 익절 = 진입가 - 양봉3개 몸통합 x TP, 손절 = 진입가 + 몸통합 x SL, 최대 보유 H봉 후 종가 청산
- 같은 봉에서 익절·손절 둘 다 닿으면 손절로 (보수적), 수수료 0.04%
필터: 기본 / 주황 1개 이상 / 주황 2개 이상 / 추세(SMA200 아래) / 주황1+추세
"""
import sys, itertools, time
import numpy as np, pandas as pd
from numba import njit
sys.path.insert(0, "/home/claude/24h_bot")
import evolve2 as E

COINS = ["BTC", "ETH", "SOL", "XRP", "DOGE"]
TFS = {"15m": "15min", "1h": "1h", "4h": "4h"}
FILTERS = ["기본", "주황1+", "주황2+", "추세", "주황1+추세"]
TPK = [0.5, 1.0, 1.5, 2.0, 3.0]
SLK = [0.5, 1.0, 2.0, 3.0, 1e9]
HOLD = [3, 6, 12, 24, 48]
FEE = 0.0004


def load(coin, rule):
    d = E.read_coin_5m(coin)
    d = d.assign(open=d["close"].shift(1).fillna(d["close"]))
    up = np.where(d.close > d.open, d.volume, np.where(d.close < d.open, 0.0, d.volume / 2))
    dn = np.where(d.close < d.open, d.volume, np.where(d.close > d.open, 0.0, d.volume / 2))
    d = d.assign(buy=up, sell=dn)
    D = d.resample(rule).agg({"open": "first", "high": "max", "low": "min", "close": "last", "buy": "sum", "sell": "sum"}).dropna()
    return D


def signals(D):
    o, c = D.open.to_numpy(), D.close.to_numpy()
    bull = c > o; bear = c < o
    red = (D.sell > D.buy).to_numpy()
    sh = lambda x, k: np.concatenate([np.zeros(k, bool), x[:-k]])
    s1 = bear & sh(bull, 1) & sh(bull, 2) & sh(bull, 3)
    norange = sum((sh(bull, k) & sh(red, k)).astype(int) for k in (1, 2, 3))
    body = sum(np.concatenate([np.zeros(k), (c - o)[:-k]]) for k in (1, 2, 3))
    trend = c < pd.Series(c).rolling(200).mean().to_numpy()
    F = {"기본": s1, "주황1+": s1 & (norange >= 1), "주황2+": s1 & (norange >= 2),
         "추세": s1 & trend, "주황1+추세": s1 & (norange >= 1) & trend}
    return F, body, s1, norange


@njit(cache=True)
def sim(op, hi, lo, cl, sig, body, tpk, slk, H, fee, mon, nmon):
    n = len(cl); meq = np.ones(nmon); ntr = np.zeros(nmon); nwin = np.zeros(nmon)
    eq = 1.0; pos = False; ent = 1.0; tp = 0.0; sl = 0.0; held = 0; base = 1.0; go = False; body_e = 0.0
    for t in range(n):
        if go and not pos:
            pos = True; ent = op[t]; base = eq * (1 - fee); held = 0
            tp = ent - body_e * tpk; sl = ent + body_e * slk
            go = False
        if pos:
            held += 1
            ex = -1.0
            if hi[t] >= sl:
                ex = max(op[t], sl)
            elif lo[t] <= tp:
                ex = min(op[t], tp)
            elif held >= H:
                ex = cl[t]
            if ex > 0:
                eq = base * (1 - (ex / ent - 1)) * (1 - fee); pos = False
                ntr[mon[t]] += 1
                if ex < ent: nwin[mon[t]] += 1
        if not pos and sig[t] and body[t] > 0 and t + 1 < n:
            go = True; body_e = body[t]
        meq[mon[t]] = base * (1 - (cl[t] / ent - 1)) if pos else eq
    return meq, ntr, nwin


def main():
    t0 = time.time(); res = {}; study = []
    for tf, rule in TFS.items():
        for coin in COINS:
            D = load(coin, rule)
            F, body, s1, nr = signals(D)
            op, hi, lo, cl = (D[k].to_numpy(float) for k in ["open", "high", "low", "close"])
            mk = D.index.strftime("%Y-%m"); months = sorted(set(mk)); mon = np.array([months.index(m) for m in mk])
            # 신호 뒤 가격이 정말 내려가나 (다음 봉 시가 → H봉 뒤 종가, 숏 기준 수익, 수수료 전)
            for H in (3, 12):
                fwd = -(np.roll(cl, -H) / np.roll(op, -1) - 1); fwd[-H - 1:] = np.nan
                for fn, s in F.items():
                    study.append({"tf": tf, "coin": coin, "H": H, "filter": fn, "n": int(np.nansum(s[~np.isnan(fwd)])),
                                  "sig_mean": float(np.nanmean(fwd[s])), "all_mean": float(np.nanmean(fwd)),
                                  "sig_win": float(np.nanmean(fwd[s] > 0))})
            shp = (len(FILTERS), len(TPK), len(SLK), len(HOLD))
            R = np.zeros(shp + (len(months),)); NT = np.zeros_like(R); NW = np.zeros_like(R)
            for a, b, c, d in itertools.product(*[range(k) for k in shp]):
                meq, ntr, nwin = sim(op, hi, lo, cl, F[FILTERS[a]], body, TPK[b], SLK[c], HOLD[d], FEE, mon, len(months))
                prev = np.concatenate([[1.0], meq[:-1]])
                R[a, b, c, d] = np.log(meq / prev); NT[a, b, c, d] = ntr; NW[a, b, c, d] = nwin
            res[(tf, coin)] = dict(months=months, R=R, NT=NT, NW=NW,
                                   hold=np.log(D.groupby(mk).close.last().to_numpy() / D.groupby(mk).open.first().to_numpy()))
            print(tf, coin, f"{time.time()-t0:.0f}s", flush=True)
    np.save("/tmp/volsig_res.npy", res, allow_pickle=True)
    pd.DataFrame(study).to_csv("/tmp/volsig_study.csv", index=False)


if __name__ == "__main__":
    main()
