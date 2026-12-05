# 추세 슬리브 A 가 학습 기간에 과적합 → 미리 정한 두 가지 '덜 과적합되는' 고르기 방법을 학습 기간만으로 적용
import itertools, json
import numpy as np, pandas as pd
import hybrid as Hy, sma200_opt as SO
dims = [SO.SMA_L, SO.EMA_L, SO.CONF, SO.THR]
shape = tuple(len(d) for d in dims)
sc = np.zeros(shape)
for idx in itertools.product(*[range(k) for k in shape]):
    p = tuple(d[i] for d, i in zip(dims, idx))
    sc[idx] = Hy.score([Hy.curve_A(c, Hy.TRAIN, p) for c in Hy.COINS])
# 방법1: 고원(plateau) — 이웃 설정들 평균 점수가 가장 높은 곳
from scipy.ndimage import uniform_filter
sm = uniform_filter(sc, size=3, mode="nearest")
pl = tuple(d[i] for d, i in zip(dims, np.unravel_index(np.argmax(sm), shape)))
# 방법2: 학습 상위 10개 설정에 자본 나눠 담기
top = [tuple(d[i] for d, i in zip(dims, np.unravel_index(j, shape))) for j in np.argsort(sc.ravel())[::-1][:10]]
pick = json.load(open("/tmp/hybrid_pick.json")); bestB = tuple(pick["B"])
print("고원 선택:", pl, "| 상위10:", top[:3], "...")
def A_ens(per, plist):
    out = []
    for c in Hy.COINS:
        cs = [Hy.curve_A(c, per, p) for p in plist]
        out.append(pd.concat(cs, axis=1).mean(axis=1))
    return out
for pn, per in [("학습", Hy.TRAIN), ("시험", Hy.TEST)]:
    for name, A in [("A 고원", [Hy.curve_A(c, per, pl) for c in Hy.COINS]), ("A 상위10 분산", A_ens(per, top))]:
        for reg_name, reg_p in [("", pick["reg"])]:
            B = [Hy.curve_B(c, per, bestB, reg_p)[0] for c in Hy.COINS]
            AB = [(a.resample("1D").last()*0.5).add(b.resample("1D").last()*0.5).ffill() for a, b in zip(A, B)]
            for nm, cv in [(name, A), (name + " + B 반반", AB)]:
                port, fin, dd, cdd = Hy.stats(cv)
                print(f"{pn} {nm}: 1000만→{fin*1000:,.0f}만 | 포트 최대낙폭 {dd*100:.0f}% | 코인 최악 {cdd*100:.0f}% | " +
                      " ".join(f"{c}{(x.iloc[-1]-1)*100:+.0f}%" for c, x in zip(Hy.COINS, cv)))
# 참고: 시험 기간 전체 설정 분포 (A 단독)
te = np.array([np.log(Hy.stats([Hy.curve_A(c, Hy.TEST, tuple(d[i] for d, i in zip(dims, idx))) for c in Hy.COINS])[1]) for idx in itertools.product(*[range(k) for k in shape])])
print("시험기간 A 1440개 설정: 플러스 비율", round((te > 0).mean(), 2), "중앙값 1000만→", round(1000*np.exp(np.median(te))))
