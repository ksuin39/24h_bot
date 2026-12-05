from fix8 import run, line, H2, ALL
print("== (결과 본 뒤 확인) 느슨한 '사고 방지용' 손절, 8배 ==")
for estop in [0.3, 0.4]:
    for vol in [False, True]:
        print(line(f"뒤12개월 손절{int(estop*100)}% 변동성{'켬' if vol else '끔'}", run(H2, 8, estop, vol)))
        print(line(f"18개월   손절{int(estop*100)}% 변동성{'켬' if vol else '끔'}", run(ALL, 8, estop, vol)))
