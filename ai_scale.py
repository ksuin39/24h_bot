import numpy as np, pandas as pd
import hybrid as Hy, ai_meta as AM, ai_eval as AE
from sma200_opt import COINS
# A: 매달 과거 전체로 재최적화 (4h, 수수료 0.05%), 25.06~26.11
res = np.load("/tmp/sma_res.npy", allow_pickle=True).item()
months = res[("4h","BTC","fee005")]["months"]; S0 = months.index("2025-01")
R4 = np.stack([res[("4h",c,"fee005")]["R"] for c in COINS])
idx = [months.index(m) for m in [str(p) for p in pd.period_range("2025-06","2026-11",freq="M")]]
A = []
for m in idx:
    sc = R4[..., S0:m].sum(axis=(0,-1)); p = np.unravel_index(np.argmax(sc), sc.shape); A.append(np.expm1(R4[(slice(None),)+p][:, m]))
A = np.array(A).T.mean(0)                                    # 18개월 5코인 평균 (1배)
# B + AI(거르기+키우기), 실제 경로로 크기별
def B_path(scale):
    p = AM.BP[:3] + (4.0*scale,) + AM.BP[4:]
    cv = [Hy.curve_B(c, ("2025-06-01","2026-12-01"), p, AM.REGP, AE.qm_for(c, "거르기+키우기"))[0] for c in COINS]
    dead = sum(float(s.min()) <= 0 for s in cv)
    return AE.monthly(cv).mean(0)[:18], dead, min(float((s/s.cummax()-1).min()) for s in cv)
def show(tag, R, extra=""):
    eq = np.cumprod(1+R); e0 = np.concatenate([[1],eq])
    print(f"{tag}: 월평균 {R.mean()*100:+.1f}% | 중앙값 {np.median(R)*100:+.1f}% | 10%↑ 달 {(R>=0.1).sum()}/18 | 플러스 달 {(R>0).sum()}/18 | 최악 {R.min()*100:+.0f}% | 1000만→{eq[-1]*1000:,.0f}만 | 최대낙폭 {(e0/np.maximum.accumulate(e0)-1).min()*100:.0f}% {extra}")
print("== B + AI, 실제 경로 ==")
Bs = {}
for s in [1, 2, 4, 6, 8, 12]:
    R, dead, cdd = B_path(s); Bs[s] = R; show(f"B+AI {s}배", R, f"| 파산 {dead}/5 | 코인 최악낙폭 {cdd*100:.0f}%")
show("A 1배(참고)", A)
print("== 통합: A(재최적화) + B+AI 반반, 같은 배수 (A는 월수익 x 배수 근사) ==")
for s in [1, 2, 4, 6, 8]:
    show(f"통합 {s}배", 0.5*np.maximum(A*s,-1) + 0.5*Bs[s])
print("== 변동성 목표: 지난 6개월 통합(1배) 변동성으로 이번 달 배수 결정 ==")
base = 0.5*A + 0.5*Bs[1]
# 앞 6개월(25.06~25.11)로 시작 변동성 → 25.12~26.11 12개월에 적용
for tgt, cap in [(0.05, 4), (0.08, 6), (0.12, 8)]:
    L = []; R = []
    for j in range(6, 18):
        vol = base[j-6:j].std() + 1e-9; l = float(np.clip(tgt/vol, 1, cap)); L.append(l)
        R.append(0.5*max(A[j]*l, -1) + 0.5*Bs[min(Bs, key=lambda s: abs(s-l))][j])
    R = np.array(R); eq = np.cumprod(1+R); e0 = np.concatenate([[1],eq])
    print(f"목표변동 {tgt*100:.0f}% (상한 {cap}배): 배수 {np.round(L,1).tolist()} | 월평균 {R.mean()*100:+.1f}% | 10%↑ 달 {(R>=0.1).sum()}/12 | 최악 {R.min()*100:+.0f}% | 1000만→{eq[-1]*1000:,.0f}만 | 최대낙폭 {(e0/np.maximum.accumulate(e0)-1).min()*100:.0f}%")
