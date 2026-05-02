"""
빠른 동작 검증 스크립트.
① QS 정상상태 수렴 확인
② Amp 정상상태 수렴 확인
③ 가우시안 테스트 펄스로 증폭기 시간 도메인 확인  (QS 시간 도메인 생략)
④ 결과 그래프 출력

QS 시간 도메인 (100M step) 은 별도로 실행.
"""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
from params import QSwitchParams, AmplifierParams
from mopa import MOPASimulator

# ── 파라미터 (기본값 = 2차년도와 동일) ───────────────────────────────────────
qs_p = QSwitchParams(
    lambda_s      = 1064e-9,   # [m]  신호 파장
    lambda_p      = 940e-9,    # [m]  펌프 파장
    pump_power    = 25.0,      # [W]
    fiber_L       = 5.0,       # [m]
    dx_num        = 240,
    prf           = 10_000,    # [Hz]  10 kHz (1 kHz ~ 100 kHz 가변)
    pulse_count   = 3,
)

amp_p = AmplifierParams(
    lambda_s           = 1064e-9,
    lambda_p           = 915e-9,
    pump_power         = 40.0,
    fiber_L            = 10.0,
    dx_num             = 480,
    pulse_target_count = 3,
)

print("=== MOPA 시뮬레이터 동작 검증 ===")
print(f"QS  : λ_s={qs_p.lambda_s*1e9:.0f}nm, λ_p={qs_p.lambda_p*1e9:.0f}nm, Pp={qs_p.pump_power}W, L={qs_p.fiber_L}m")
print(f"Amp : λ_s={amp_p.lambda_s*1e9:.0f}nm, λ_p={amp_p.lambda_p*1e9:.0f}nm, Pp={amp_p.pump_power}W, L={amp_p.fiber_L}m")
print(f"PRF = {qs_p.prf/1e3:.1f} kHz  |  period = {1/qs_p.prf*1e6:.1f} us  ({qs_p.switch_period} steps)")
print(f"dt  = {qs_p.delta_t*1e9:.4f} ns  |  rising={qs_p.rising_ns:.0f} ns  switch_on={qs_p.switch_on_ns/1e3:.0f} us")
print()

sim = MOPASimulator(qs_params=qs_p, amp_params=amp_p)

result = sim.run(verbose=True, skip_qs_timedomain=False)

print("\n=== 수치 결과 ===")
print(f"QS   피크: {result.peak_qs_power():.3f} W  (테스트 펄스)")
print(f"Amp  피크: {result.peak_amp_power():.3f} W")
print(f"이득: {result.gain_db():.1f} dB")
print(f"QS  에너지: {result.qs_pulse_energy()*1e9:.3f} nJ")
print(f"Amp 에너지: {result.amp_pulse_energy()*1e9:.3f} nJ")

# 그래프 (matplotlib 있을 때만)
try:
    result.plot()
except Exception as e:
    print(f"그래프 오류: {e}")
