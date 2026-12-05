"""
hybrid.py — 세 전략의 장점을 합친 통합 전략 (모의 백테스트, 실제 주문 없음)

[A] 추세 슬리브 (SMA 전환 전략, 4시간봉): EMA 가 SMA 위 → 롱, 아래 → 숏, 넓은 익절
[B] 눌림목 슬리브 (마틴 전략 개량, 1시간봉):
    - 방향은 4시간봉 추세가 정함: 상승 추세면 '음봉3 뒤 양봉' 눌림목에서 롱만, 하락 추세면 '양봉3 뒤 음봉' 반등에서 숏만
      (마틴의 약점 = 추세 반대로 버티다 파산 → 추세 방향으로만 물타기)
    - 물타기 최대 4번, 크기는 자산 비율 (4번 다 물타도 총 노출 maxexp 배)
    - 비상 손절: 평단 대비 stop% 역행하면 전부 청산 (마틴의 '손절 없음' 보완)
    - 추세가 뒤집히면 다음 봉 시가에 청산 (선택)
[제외] 볼륨 시그널1: 앞 시험에서 예측력 없음(적중 48~53%)
최종 = A 와 B 에 자본 반반, 5코인 균등
"""
import itertools, sys
import numpy as np, pandas as pd
from numba import njit
sys.path.insert(0, "/home/claude/24h_bot")
import martin_opt as M
import sma200_opt as SO

COINS = M.COINS
FEE_A = 0.0005          # 추세 슬리브: 시장가 0.05%
FEE_B = 0.0004          # 눌림목 슬리브: 0.04% (원본 스크립트 값)
TRAIN = ("2025-01-01", "2025-12-01")
TEST = ("2025-12-01", "2026-12-01")


# ---------------- A: 추세 슬리브 (봉별 자산 곡선) ----------------
@njit(cache=True)
def sma_curve(op, cl, s, e, conf, thr, fee, i0):
    n = len(cl); out = np.ones(n)
    eq = 1.0; pos = 0; entry = 1.0; pend = 0; cnt_up = 0; cnt_dn = 0
    peak = np.nan; trough = np.nan; prev_d = np.nan; prev_above = False; prev_valid = False; base = 1.0
    for t in range(n):
        if t >= i0 and pend != 0:
            if pend == 2 and pos != 0:
                eq = base * (1.0 + (op[t] / entry - 1.0) * pos) * (1.0 - fee); pos = 0
            elif (pend == 1 or pend == -1) and pos == 0:
                pos = pend; entry = op[t]; base = eq * (1.0 - fee); eq = base
            pend = 0
        valid = not (np.isnan(s[t]) or np.isnan(e[t]))
        above = valid and e[t] > s[t]
        d = (e[t] - s[t]) / s[t] * 100.0 if valid else np.nan
        slope = d - prev_d
        cnt_up = cnt_up + 1 if above else 0
        cnt_dn = cnt_dn + 1 if (valid and not above) else 0
        if pos > 0: peak = d if np.isnan(peak) else max(peak, d)
        else: peak = np.nan
        if pos < 0: trough = d if np.isnan(trough) else min(trough, d)
        else: trough = np.nan
        if valid and t >= i0:
            if pos > 0:
                if (slope <= 0 and (peak - d) >= thr) or (prev_valid and prev_above and not above): pend = 2
            elif pos < 0:
                if (slope >= 0 and (d - trough) >= thr) or (prev_valid and (not prev_above) and above): pend = 2
            else:
                if cnt_up == conf: pend = 1
                elif cnt_dn == conf: pend = -1
        out[t] = base * (1.0 + (cl[t] / entry - 1.0) * pos) if pos != 0 else eq
        prev_d = d; prev_above = above; prev_valid = valid
    return out


# ---------------- B: 눌림목 슬리브 ----------------
@njit(cache=True)
def hyb_curve(op, hi, lo, cl, rsi, reg, qm, thr, mult, red, maxexp, stop, flip_exit, fee, i0, estop=1.0, mm=0.0):
    n = len(cl); out = np.ones(n)
    bf = maxexp / (1 + mult + mult ** 2 + mult ** 3)
    cash = 1.0; side = 0; U = 0.0; cost = 0.0; ntr = 0
    pend = False; pside = 0; S = 0.0; pq = 0.0
    exit_on = False; L = 0.0; body = 0.0; pexit = False; dead = False
    n_tp = 0; n_stop = 0; n_flip = 0; eq_ep = 1.0
    sides = np.zeros(n); ntrs = np.zeros(n); avgs = np.zeros(n)
    seg = np.zeros(4)
    for t in range(i0, n):
        if dead:
            out[t] = 0.0; continue
        if pexit and side != 0:
            p = op[t]
            cash += side * U * p - fee * U * p
            side = 0; U = 0.0; cost = 0.0; ntr = 0; exit_on = False; n_flip += 1
        pexit = False
        seg[0] = op[t]
        if (hi[t] - op[t]) < (op[t] - lo[t]):
            seg[1] = hi[t]; seg[2] = lo[t]
        else:
            seg[1] = lo[t]; seg[2] = hi[t]
        seg[3] = cl[t]
        for k in range(3):
            a = seg[k]; b = seg[k + 1]
            up = b >= a
            for _ in range(8):
                best = -1.0; kind = 0
                # 후보: 1 진입, 2 익절, 3 손절
                if up:
                    if pend and pside == 1 and S <= b:
                        best = S; kind = 1
                    if side == 1 and exit_on and L <= b and (kind == 0 or L < best):
                        best = L; kind = 2
                    if side == -1 and (stop < 1.0 or estop < 1.0):
                        sp = cost / U * (1 + stop) if stop < 1.0 else 1e300
                        if estop < 1.0:
                            sp = min(sp, (cash - eq_ep * (1 - estop)) / U)
                        if sp <= b and (kind == 0 or sp < best):
                            best = sp; kind = 3
                    if kind == 0: break
                    p = max(a, best)
                else:
                    if pend and pside == -1 and S >= b:
                        best = S; kind = 1
                    if side == -1 and exit_on and L >= b and (kind == 0 or L > best):
                        best = L; kind = 2
                    if side == 1 and (stop < 1.0 or estop < 1.0):
                        sp = cost / U * (1 - stop) if stop < 1.0 else -1e300
                        if estop < 1.0:
                            sp = max(sp, (eq_ep * (1 - estop) - cash) / U)
                        if sp >= b and (kind == 0 or sp > best):
                            best = sp; kind = 3
                    if kind == 0: break
                    p = min(a, best)
                if kind == 1:
                    if side == 0: eq_ep = cash
                    cash -= pside * pq * p + fee * pq * p
                    side = pside; U += pq; cost += pq * p; ntr += 1; pend = False
                else:
                    cash += side * U * p - fee * U * p
                    side = 0; U = 0.0; cost = 0.0; ntr = 0; exit_on = False
                    if kind == 2: n_tp += 1
                    else: n_stop += 1
            if side != 0 and cash + side * U * b <= mm * U * b:
                dead = True; break
        if dead:
            out[t] = 0.0; continue
        eq = cash + side * U * cl[t]
        sides[t] = side; ntrs[t] = ntr; avgs[t] = cost / U if U > 0 else 0.0
        r = reg[t]
        if side != 0 and flip_exit and r != side:
            pexit = True
        if pend and pside != r:
            pend = False
        if t >= 3 and not np.isnan(rsi[t - 3]) and r != 0:
            if r == 1:
                sig = (cl[t] > op[t] and cl[t-1] < op[t-1] and cl[t-2] < op[t-2] and cl[t-3] < op[t-3]
                       and rsi[t-1] <= 100 - thr and rsi[t-2] <= 100 - thr and rsi[t-3] <= 100 - thr)
                bd = (op[t-1] - cl[t-1]) + (op[t-2] - cl[t-2]) + (op[t-3] - cl[t-3])
            else:
                sig = (cl[t] < op[t] and cl[t-1] > op[t-1] and cl[t-2] > op[t-2] and cl[t-3] > op[t-3]
                       and rsi[t-1] >= thr and rsi[t-2] >= thr and rsi[t-3] >= thr)
                bd = (cl[t-1] - op[t-1]) + (cl[t-2] - op[t-2]) + (cl[t-3] - op[t-3])
            if sig and qm[t] > 0 and (side == 0 or side == r) and ntr < 4 and not pexit:
                body = bd
                S = op[t - 3]; pside = r; pq = eq * bf * mult ** ntr / cl[t] * qm[t]; pend = True
        if side != 0:
            avg = cost / U
            L = avg + side * body * (red if ntr > 1 else 1.0); exit_on = True
        out[t] = eq
    return out, n_tp, n_stop, n_flip, sides, ntrs, avgs


# ---------------- 데이터 ----------------
CACHE = {}
REG = {}
def coin_data(coin):
    if coin in CACHE: return CACHE[coin]
    D4 = SO.load_tf(coin, "4h"); H = M.load_tf(coin, "1h")
    cl4 = D4.close.to_numpy(float)
    CACHE[coin] = dict(D4=D4, op4=D4.open.to_numpy(float), cl4=cl4,
                       S={L: SO.sma(cl4, L) for L in SO.SMA_L}, EM={L: SO.ema_pine(cl4, L) for L in SO.EMA_L},
                       H=H, h=[H[k].to_numpy(float) for k in ["open", "high", "low", "close"]],
                       rsi=M.rsi_pine(H.close.to_numpy(float), 14))
    return CACHE[coin]


def regime_1h(coin, sl, el):
    """4시간봉 추세(EMA vs SMA)를 1시간봉에 — 4시간봉이 '끝난 뒤'부터 적용 (미래 정보 없음)"""
    c = coin_data(coin)
    s, e = c["S"][sl], c["EM"][el]
    r = np.where(np.isnan(s), 0, np.where(e > s, 1, -1))
    ser = pd.Series(r, index=c["D4"].index + pd.Timedelta(hours=4))     # 4h 봉 마감 시각
    H = c["H"]
    return ser.reindex(H.index + pd.Timedelta(hours=1), method="ffill").fillna(0).to_numpy(np.int64)


def curve_A(coin, period, p):
    c = coin_data(coin); D4 = c["D4"]
    i0 = int((D4.index < period[0]).sum()); i1 = int((D4.index < period[1]).sum())
    sl, el, conf, thr = p
    out = sma_curve(c["op4"][:i1], c["cl4"][:i1], c["S"][sl][:i1], c["EM"][el][:i1], conf, thr, FEE_A, i0)
    return pd.Series(out[i0:i1], index=D4.index[i0:i1] + pd.Timedelta(hours=4))


def curve_B(coin, period, p, reg_p, qm=None, estop=1.0, mm=0.0, diag=False):
    c = coin_data(coin); H = c["H"]; op, hi, lo, cl = c["h"]
    i0 = int((H.index < period[0]).sum()); i1 = int((H.index < period[1]).sum())
    key = (coin,) + tuple(reg_p)
    if key not in REG: REG[key] = regime_1h(coin, *reg_p)
    reg = REG[key]
    thr, mult, red, maxexp, stop, flip = p
    if qm is None: qm = np.ones(len(cl))
    out, ntp, nst, nfl, sd, nt, av = hyb_curve(op[:i1], hi[:i1], lo[:i1], cl[:i1], c["rsi"][:i1], reg[:i1], qm[:i1], thr, mult, red, maxexp, stop, flip, FEE_B, i0, estop, mm)
    if diag:
        return pd.DataFrame({"equity": out[i0:i1], "side": sd[i0:i1], "ntr": nt[i0:i1], "avg": av[i0:i1], "close": cl[i0:i1],
                             "high": hi[i0:i1], "low": lo[i0:i1], "reg": reg[i0:i1]}, index=H.index[i0:i1] + pd.Timedelta(hours=1))
    return pd.Series(out[i0:i1], index=H.index[i0:i1] + pd.Timedelta(hours=1)), (ntp, nst, nfl)


def stats(curves):
    """코인별 자산 곡선(시작 1) → 5코인 균등 포트폴리오 일별 곡선, 최종, 최대낙폭"""
    daily = pd.concat([c.resample("1D").last() for c in curves], axis=1).ffill().fillna(1.0)
    port = daily.mean(axis=1)
    dd = (port / port.cummax() - 1).min()
    coin_dd = min(((c / c.cummax()) - 1).min() for c in curves)
    return port, float(port.iloc[-1]), float(dd), float(coin_dd)


def score(curves):
    _, fin, dd, cdd = stats(curves)
    return np.log(max(fin, 1e-6)) - 0.5 * abs(cdd)      # 수익 - 0.5 x 코인별 최악 낙폭
