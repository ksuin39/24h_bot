import itertools, time, json
import numpy as np
import hybrid as Hy, sma200_opt as SO
t0 = time.time()
# 1) 추세 슬리브 A: 학습 기간으로 설정 고르기
bestA, bv = None, -1e9
for p in itertools.product(SO.SMA_L, SO.EMA_L, SO.CONF, SO.THR):
    v = Hy.score([Hy.curve_A(c, Hy.TRAIN, p) for c in Hy.COINS])
    if v > bv: bv, bestA = v, p
print("A 선택", bestA, f"{time.time()-t0:.0f}s", flush=True)
reg_p = bestA[:2]
# 2) 눌림목 슬리브 B
grid = list(itertools.product([50, 60, 70], [1.0, 1.5, 2.0, 2.5], [0.8, 1.0], [1.0, 2.0], [0.03, 0.05, 0.08, 0.12, 1.0], [0, 1]))
scores = []
for p in grid:
    scores.append(Hy.score([Hy.curve_B(c, Hy.TRAIN, p, reg_p)[0] for c in Hy.COINS]))
order = np.argsort(scores)[::-1]
bestB = grid[order[0]]
print("B 선택", bestB, "상위5:", [grid[i] for i in order[:5]], f"{time.time()-t0:.0f}s", flush=True)
json.dump({"A": list(bestA), "B": list(bestB), "reg": list(reg_p)}, open("/tmp/hybrid_pick.json", "w"))
# 3) 결과: 학습 기간(참고) / 시험 기간(정직)
rows = {}
for pn, per in [("학습(25.01~25.11)", Hy.TRAIN), ("시험(25.12~26.11)", Hy.TEST)]:
    A = [Hy.curve_A(c, per, bestA) for c in Hy.COINS]
    Bc = [Hy.curve_B(c, per, bestB, reg_p) for c in Hy.COINS]; B = [x[0] for x in Bc]
    AB = [(a.resample("1D").last() * 0.5).add(b.resample("1D").last() * 0.5, fill_value=np.nan).ffill() for a, b in zip(A, B)]
    for name, cv in [("A 추세", A), ("B 눌림목", B), ("통합 A+B 반반", AB)]:
        port, fin, dd, cdd = Hy.stats(cv)
        per_coin = {c: f"{(x.iloc[-1]-1)*100:+.0f}%" for c, x in zip(Hy.COINS, cv)}
        print(f"{pn} {name}: 1000만→{fin*1000:,.0f}만 | 포트 최대낙폭 {dd*100:.0f}% | 코인 최악낙폭 {cdd*100:.0f}% | {per_coin}")
        rows[(pn, name)] = port
    print("   B 익절/손절/추세청산 횟수:", [x[1] for x in Bc])
np.save("/tmp/hybrid_ports.npy", {f"{k[0]}|{k[1]}": v for k, v in rows.items()}, allow_pickle=True)
