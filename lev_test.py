# 월 10% 가능성: B 는 실제 가격 경로로 크기(총 노출) 키워 재시뮬, A 는 월수익 x 배수(근사, 실제보다 낙관적)
import json, numpy as np, pandas as pd
import hybrid as Hy
pick = json.load(open("/tmp/hybrid_pick2.json")); bB = tuple(pick["B"]); reg = pick["reg"]
out = np.load("/tmp/sma_out.npy", allow_pickle=True).item()
A1 = np.expm1(out[("fee005", "4h")]["wf"])    # 코인 x 12개월 (1배)
def B_month(maxexp, per=Hy.TEST):
    p = bB[:3] + (maxexp,) + bB[4:]
    cv = [Hy.curve_B(c, per, p, reg)[0] for c in Hy.COINS]
    m = np.array([s.resample("ME").last().pipe(lambda x: x / x.shift(1, fill_value=1.0) - 1).to_numpy()[:12] for s in cv])
    dead = sum(float(s.min()) <= 0 for s in cv); cdd = min(float((s / s.cummax() - 1).min()) for s in cv)
    return m, dead, cdd
def summ(tag, R, extra=""):
    pm = R.mean(0); eq = np.cumprod(1 + pm)
    print(f"{tag}: 월평균 {pm.mean()*100:+.1f}% | 10% 이상인 달 {(pm>=0.10).sum()}/12 | 최악의 달 {pm.min()*100:+.0f}% | 1000만→{eq[-1]*1000:,.0f}만 | 월말 최대낙폭 {(np.concatenate([[1],eq])/np.maximum.accumulate(np.concatenate([[1],eq]))-1).min()*100:.0f}% {extra}")
print("== B (추세 눌림목 마틴), 실제 경로로 크기 키움 ==")
for me in [4, 8, 16, 24, 32, 48]:
    R, dead, cdd = B_month(me); summ(f"총노출 {me}배", R, f"| 파산 코인 {dead}/5 | 코인 최악낙폭 {cdd*100:.0f}%")
print("== A (추세 추종) 레버리지 (월수익 x 배수, 실제는 이보다 나쁨) ==")
for L in [1, 2, 3, 5, 8]:
    R = np.maximum(A1 * L, -1.0); summ(f"{L}배", R, f"| 코인-달 중 -50% 이하 {(R<=-0.5).sum()}개")
print("== 통합 A+B 반반, 둘 다 같은 비율로 키움 ==")
for L in [1, 2, 4, 6, 8]:
    RB, dead, _ = B_month(4 * L); R = 0.5 * np.maximum(A1 * L, -1.0) + 0.5 * RB; summ(f"{L}배", R, f"| B 파산 코인 {dead}/5")
