"""
ai_meta.py — 통합 전략 위에 AI 얹기 (모의 백테스트)

1) 거래 골라내기 (메타 라벨링)
   B(추세 눌림목 마틴)의 신호가 날 때마다 그 순간의 시장 상태 15가지를 보고
   'Pine 규칙대로 들어가면 이 거래가 수익으로 끝날까'를 AI(그라디언트 부스팅)가 예측
   → 확률 낮은 40%: 건너뜀 / 중간: 기본 크기 / 높은 20%: 1.5배
   매달 '그 달 시작 전에 결과가 확정된 신호'로만 다시 학습 (미래 정보 없음)
2) 크기 자동 조절 (변동성 목표)
   지난 6개월 월수익 변동성으로 이번 달 레버리지 결정 (1~상한배)
"""
import json, sys, time
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
sys.path.insert(0, "/home/claude/24h_bot")
import hybrid as Hy, evolve2 as E

PICK = json.load(open("/tmp/hybrid_pick2.json")); BP = tuple(PICK["B"]); REGP = PICK["reg"]
THR, MULT = BP[0], BP[1]
FEE = Hy.FEE_B
FEATS = ["추세강도", "추세기울기", "RSI", "RSI3평균", "몸통/ATR", "변동성", "24h수익", "72h수익", "168h수익",
         "진입거리/ATR", "3봉 매수비율", "24h 매수비율", "거래량수준", "시각sin", "시각cos"]


def vol_1h(coin):
    d = E.read_coin_5m(coin)
    d = d.assign(open=d["close"].shift(1).fillna(d["close"]))
    up = np.where(d.close > d.open, d.volume, np.where(d.close < d.open, 0.0, d.volume / 2))
    return pd.DataFrame({"buy": up, "vol": d.volume}, index=d.index).resample("1h").sum()


def build(coin):
    c = Hy.coin_data(coin); H = c["H"]; op, hi, lo, cl = c["h"]; rsi = c["rsi"]
    reg = Hy.regime_1h(coin, *REGP)
    V = vol_1h(coin).reindex(H.index).fillna(0)
    buy, vol = V["buy"].to_numpy(), V["vol"].to_numpy()
    s4 = pd.Series(c["S"][REGP[0]], index=c["D4"].index + pd.Timedelta(hours=4))
    e4 = pd.Series(c["EM"][REGP[1]], index=c["D4"].index + pd.Timedelta(hours=4))
    disp = ((e4 - s4) / s4).reindex(H.index + pd.Timedelta(hours=1), method="ffill").to_numpy()
    disp_sl = (((e4 - s4) / s4).diff(6)).reindex(H.index + pd.Timedelta(hours=1), method="ffill").to_numpy()
    tr = np.maximum(hi - lo, np.maximum(abs(hi - np.roll(cl, 1)), abs(lo - np.roll(cl, 1))))
    atr = pd.Series(tr).ewm(alpha=1 / 14, adjust=False).mean().to_numpy()
    lc = np.log(cl)
    rows = []
    n = len(cl)
    for t in range(200, n - 1):
        r = reg[t]
        if r == 0 or np.isnan(rsi[t - 3]):
            continue
        if r == 1:
            sig = cl[t] > op[t] and cl[t-1] < op[t-1] and cl[t-2] < op[t-2] and cl[t-3] < op[t-3] and max(rsi[t-1], rsi[t-2], rsi[t-3]) <= 100 - THR
            body = (op[t-1] - cl[t-1]) + (op[t-2] - cl[t-2]) + (op[t-3] - cl[t-3])
        else:
            sig = cl[t] < op[t] and cl[t-1] > op[t-1] and cl[t-2] > op[t-2] and cl[t-3] > op[t-3] and min(rsi[t-1], rsi[t-2], rsi[t-3]) >= THR
            body = (cl[t-1] - op[t-1]) + (cl[t-2] - op[t-2]) + (cl[t-3] - op[t-3])
        if not sig or body <= 0:
            continue
        S = op[t - 3]
        # ---- 라벨: 스탑 진입(24봉 안) → 익절(진입가 ± 몸통) / 추세 반전 / 72봉 중 먼저 ----
        ent, ex, te = None, None, None
        for u in range(t + 1, min(n, t + 25)):
            if (r == 1 and hi[u] >= S) or (r == -1 and lo[u] <= S):
                ent = max(op[u], S) if r == 1 else min(op[u], S); te = u; break
        if ent is None:
            continue
        tp = ent + r * body; xt = None
        for u in range(te, min(n, te + 72)):
            if u > te and reg[u - 1] != r:
                ex = op[u]; xt = u; break
            if (r == 1 and hi[u] >= tp) or (r == -1 and lo[u] <= tp):
                ex = tp; xt = u; break
        if ex is None:
            u = min(n - 1, te + 71); ex = cl[u]; xt = u
        ret = r * (ex / ent - 1) - 2 * FEE
        f = [r * disp[t], r * disp_sl[t], rsi[t] if r == 1 else 100 - rsi[t],
             (rsi[t-1] + rsi[t-2] + rsi[t-3]) / 3 if r == 1 else 100 - (rsi[t-1] + rsi[t-2] + rsi[t-3]) / 3,
             body / atr[t], atr[t] / cl[t],
             r * (lc[t] - lc[t-24]), r * (lc[t] - lc[t-72]), r * (lc[t] - lc[max(0, t-168)]),
             r * (S - cl[t]) / atr[t],
             (buy[t-3:t].sum() / max(vol[t-3:t].sum(), 1e-9)) if r == 1 else 1 - buy[t-3:t].sum() / max(vol[t-3:t].sum(), 1e-9),
             (buy[t-24:t].sum() / max(vol[t-24:t].sum(), 1e-9)) if r == 1 else 1 - buy[t-24:t].sum() / max(vol[t-24:t].sum(), 1e-9),
             vol[t-24:t].sum() / max(vol[max(0, t-720):t].mean() * 24, 1e-9),
             np.sin(2 * np.pi * H.index[t].hour / 24), np.cos(2 * np.pi * H.index[t].hour / 24)]
        rows.append([coin, t, H.index[t], H.index[xt], ret] + f)
    return pd.DataFrame(rows, columns=["coin", "t", "time", "exit_time", "ret"] + FEATS)


def walk_forward(DF, months):
    """각 시험 달: 그 달 시작 전에 끝난 신호로만 학습 → 그 달 신호 점수"""
    DF = DF.copy(); DF["p"] = np.nan; DF["q_lo"] = np.nan; DF["q_hi"] = np.nan
    imp = []
    for m in months:
        st = pd.Timestamp(m + "-01", tz=DF.time.dt.tz); en = st + pd.offsets.MonthBegin(1)
        tr = DF[DF.exit_time < st]; te = DF[(DF.time >= st) & (DF.time < en)]
        if len(tr) < 300 or len(te) == 0:
            continue
        y = (tr.ret > 0).astype(int)
        mdl = lambda: HistGradientBoostingClassifier(max_depth=3, max_iter=150, learning_rate=0.05, min_samples_leaf=40, l2_regularization=1.0, random_state=0)
        # 기준 확률 분포는 '학습 안 쓴 앞부분 → 뒷부분' 예측으로 (과대평가 방지)
        k = int(len(tr) * 0.7)
        oof = mdl().fit(tr[FEATS].iloc[:k], y.iloc[:k]).predict_proba(tr[FEATS].iloc[k:])[:, 1]
        model = mdl().fit(tr[FEATS], y)
        DF.loc[te.index, "p"] = model.predict_proba(te[FEATS])[:, 1]
        DF.loc[te.index, "q_lo"] = np.quantile(oof, 0.4); DF.loc[te.index, "q_hi"] = np.quantile(oof, 0.8)
    return DF


if __name__ == "__main__":
    t0 = time.time()
    DF = pd.concat([build(c) for c in Hy.COINS], ignore_index=True).sort_values("time").reset_index(drop=True)
    print(f"신호 {len(DF)}개, 수익으로 끝난 비율 {(DF.ret>0).mean()*100:.0f}%, {time.time()-t0:.0f}s", flush=True)
    months = [str(p) for p in pd.period_range("2025-06", "2026-11", freq="M")]
    DF = walk_forward(DF, months)
    DF.to_pickle("/tmp/ai_meta_df.pkl")
    te = DF.dropna(subset=["p"])
    # AI 가 거른/키운 신호의 실제 결과 (단순 1회 거래 기준)
    lo_ = te[te.p < te.q_lo]; mid = te[(te.p >= te.q_lo) & (te.p < te.q_hi)]; hi_ = te[te.p >= te.q_hi]
    for nm, x in [("AI 하위40% (건너뜀)", lo_), ("중간", mid), ("AI 상위20% (1.5배)", hi_), ("전체", te)]:
        print(f"{nm}: {len(x)}개, 수익 비율 {(x.ret>0).mean()*100:.0f}%, 평균 {x.ret.mean()*100:+.3f}%")
    print(f"{time.time()-t0:.0f}s")
