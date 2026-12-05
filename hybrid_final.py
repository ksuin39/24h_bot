import itertools, json
import numpy as np, pandas as pd
import hybrid as Hy
pick = json.load(open("/tmp/hybrid_pick.json")); reg_p = pick["reg"]
# B 크기 범위 넓혀서 학습 기간으로 다시 고르기
grid = list(itertools.product([50, 60, 70], [1.0, 1.5, 2.0, 2.5], [0.8, 1.0], [1.0, 2.0, 3.0, 4.0], [0.03, 0.05, 0.08, 0.12, 1.0], [0, 1]))
sc = [Hy.score([Hy.curve_B(c, Hy.TRAIN, p, reg_p)[0] for c in Hy.COINS]) for p in grid]
bB = grid[int(np.argmax(sc))]; print("B 재선택:", bB)
# 추세 반전 청산 없음 / 추세 필터 효과 확인용
def show(tag, per, p):
    cv = [Hy.curve_B(c, per, p, reg_p)[0] for c in Hy.COINS]; port, fin, dd, cdd = Hy.stats(cv)
    print(f"{tag}: 1000만→{fin*1000:,.0f}만 | 포트낙폭 {dd*100:.0f}% | 코인최악 {cdd*100:.0f}% | " + " ".join(f"{c}{(x.iloc[-1]-1)*100:+.0f}%" for c, x in zip(Hy.COINS, cv)))
    return cv
for pn, per in [("학습", Hy.TRAIN), ("시험", Hy.TEST)]:
    show(f"{pn} B 재선택", per, bB)
    show(f"{pn} B 추세청산 끔(비교)", per, bB[:5] + (0,))
# 월별 걸어가며 고른 추세 슬리브(A, 앞 시험 결과) + B 월별 반반
out = np.load("/tmp/sma_out.npy", allow_pickle=True).item()
A_wf = np.expm1(out[("fee005", "4h")]["wf"])                      # 코인 x 12개월
Bcv = [Hy.curve_B(c, Hy.TEST, bB, reg_p)[0] for c in Hy.COINS]
B_m = np.array([cv.resample("ME").last().pipe(lambda s: s / s.shift(1, fill_value=1.0) - 1).to_numpy()[:12] for cv in Bcv])
for name, R in [("A 걸어가며", A_wf), ("B", B_m), ("A 걸어가며 + B 반반(매달 재조정)", 0.5 * A_wf + 0.5 * B_m)]:
    port = np.cumprod(1 + R.mean(0)); eq = np.concatenate([[1], port])
    print(f"시험 {name}: 1000만→{port[-1]*1000:,.0f}만 | 월말 최대낙폭 {(eq/np.maximum.accumulate(eq)-1).min()*100:.0f}% | 플러스 달 {(R.mean(0)>0).mean()*100:.0f}% | 월별 " +
          " ".join(f"{x*100:+.1f}" for x in R.mean(0)))
json.dump({"B": list(bB), "reg": reg_p}, open("/tmp/hybrid_pick2.json", "w"))
