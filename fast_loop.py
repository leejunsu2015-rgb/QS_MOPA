"""
Numba-accelerated inner loops (선택적 의존성).

numba 가 설치되지 않은 경우 자동으로 순수 numpy 버전으로 폴백.
설치: pip install numba

성능 비교 (QS 시간 도메인, switch_period=10M, pulse_count=10):
  numpy-only (벡터화) : ~180-300 s
  numba @njit         : ~15-30 s

사용:
  from fast_loop import qs_timedomain_loop, amp_timedomain_loop
"""

from __future__ import annotations
import numpy as np

try:
    from numba import njit as _njit
    _NUMBA = True
    print("[fast_loop] numba 사용 (JIT 컴파일)")
except ImportError:
    # numba 없을 때: @_njit 을 identity decorator 로 대체
    def _njit(*args, **kwargs):
        def _wrap(fn):
            return fn
        if len(args) == 1 and callable(args[0]):
            return args[0]
        return _wrap
    _NUMBA = False
    print("[fast_loop] numba 없음 – numpy 버전 사용")


# ─── Q-switch 시간 도메인 루프 ────────────────────────────────────────────────
@_njit(cache=True)
def qs_timedomain_loop(
    pump: np.ndarray,           # [dx_num]
    sig_p: np.ndarray,          # [dx_num]
    sig_b: np.ndarray,          # [dx_num]
    N2: np.ndarray,             # [dx_num]
    # 물리 파라미터 (스칼라)
    sigma_ap, sigma_ep, sigma_as, sigma_es,
    alpha_p, alpha_s,
    gamma_p, gamma_s,
    A21, N_total,
    A_co, h, v_p, usedW, G,
    delta_x, delta_t,
    pump_power,
    R1, R2,
    # Q-switch 타이밍
    rising_time, falling_time, switch_period, switch_off, save_time,
    pulse_count,
    # 출력 버퍼
    pulse_output: np.ndarray,   # [save_time]
) -> tuple:
    """
    Q-switch 시간 도메인 루프 (numba JIT 컴파일 대상).
    반환: (pump, sig_p, sig_b, N2)  – 마지막 시간 스텝 상태
    """
    N = len(pump)
    N1 = N_total - N2.copy()

    mirrior_rate     = R2 / rising_time
    fall_mirror_rate = R2 / falling_time
    rising_cnt = 0
    fall_cnt   = falling_time
    flag       = True
    offtime    = False
    cycle      = 1
    count      = 0

    pump_new  = np.empty(N)
    sig_p_new = np.empty(N)
    sig_b_new = np.empty(N)
    N2_new    = np.empty(N)
    N1_new    = np.empty(N)

    while cycle <= pulse_count:
        if count == switch_off - fall_cnt:
            flag = False

        if count >= switch_period:
            count      = 0
            rising_cnt = 0
            offtime    = False
            flag       = True
            fall_cnt   = falling_time
            cycle     += 1
            if cycle > pulse_count:
                break
            continue

        # N2 Euler 업데이트
        for j in range(N):
            R12 = (sigma_ap * pump[j] * gamma_p) / (A_co * h * v_p)
            R21 = (sigma_ep * pump[j] * gamma_p) / (A_co * h * v_p)
            W12 = (sigma_as * (sig_b[j] + sig_p[j]) * gamma_s) / usedW
            W21 = (sigma_es * (sig_b[j] + sig_p[j]) * gamma_s) / usedW
            n2 = N2[j] + ((R12+W12)*N1[j] - (R21+W21+A21)*N2[j]) * delta_t
            if n2 < 0.0: n2 = 0.0
            if n2 > N_total: n2 = N_total
            N2_new[j] = n2
            N1_new[j] = N_total - n2

        # 내부 격자 신호/펌프 전파
        for j in range(1, N-1):
            gf = gamma_s * (sigma_es * N2[j-1] - sigma_as * N1[j-1])
            gb = gamma_s * (sigma_es * N2[j+1] - sigma_as * N1[j+1])
            gp = gamma_p * (sigma_ep * N2[j-1] - sigma_ap * N1[j-1])

            sig_p_new[j] = (sig_p[j-1]
                            + gf * sig_p[j-1] * delta_x
                            + gamma_s * N2[j-1] * G
                            - alpha_s * sig_p[j-1] * delta_x)
            sig_b_new[j] = (sig_b[j+1]
                            + gb * sig_b[j+1] * delta_x
                            + gamma_s * N2[j+1] * G
                            - alpha_s * sig_b[j+1] * delta_x)
            pump_new[j]  = (pump[j-1]
                            + gp * pump[j-1] * delta_x
                            - alpha_p * pump[j-1] * delta_x)

        # 경계 j = 0
        g1 = gamma_s * (sigma_es * N2[1] - sigma_as * N1[1])
        sig_b_new[0] = (sig_b[1]
                        + g1 * sig_b[1] * delta_x
                        + gamma_s * N2[1] * G
                        - alpha_s * sig_b[1] * delta_x)
        sig_p_new[0] = sig_b_new[0] * R1
        pump_new[0]  = pump_power

        if count < save_time and cycle == pulse_count:
            pulse_output[count] = sig_b_new[0] * (1.0 - R1)

        # 경계 j = N-1 (Q-switch 거울)
        j = N - 1
        gj = gamma_s * (sigma_es * N2[j-1] - sigma_as * N1[j-1])
        gj_p = gamma_p * (sigma_ep * N2[j-1] - sigma_ap * N1[j-1])
        sig_p_new[j] = (sig_p[j-1]
                        + gj * sig_p[j-1] * delta_x
                        + gamma_s * N2[j-1] * G
                        - alpha_s * sig_p[j-1] * delta_x)

        if rising_cnt < rising_time:
            rising_cnt += 1
            sig_b_new[j] = sig_p_new[j] * (mirrior_rate * rising_cnt)
        elif flag and not offtime:
            sig_b_new[j] = sig_p_new[j] * R2
        elif not flag:
            fall_cnt -= 1
            rc = fall_cnt if fall_cnt > 0 else 0
            sig_b_new[j] = sig_p_new[j] * (fall_mirror_rate * rc)
            if fall_cnt <= 0:
                fall_cnt = falling_time
                flag     = True
                offtime  = True
        else:
            sig_b_new[j] = 0.0

        pump_new[j] = (pump[j-1]
                       + gj_p * pump[j-1] * delta_x
                       - alpha_p * pump[j-1] * delta_x)

        # 버퍼 교환
        for j in range(N):
            pump[j]  = pump_new[j]
            sig_p[j] = sig_p_new[j]
            sig_b[j] = sig_b_new[j]
            N2[j]    = N2_new[j]
            N1[j]    = N1_new[j]

        count += 1

    return pump, sig_p, sig_b, N2


# ─── Amplifier 시간 도메인 루프 ───────────────────────────────────────────────
@_njit(cache=True)
def amp_timedomain_loop(
    pump: np.ndarray,
    sig: np.ndarray,
    N2: np.ndarray,
    # 파라미터
    sigma_ap, sigma_ep, sigma_as, sigma_es,
    alpha_p, alpha_s, rayleigh,
    gamma_p, gamma_s,
    A21, N_total,
    usedR, usedW, lambda_s, G_ase,
    delta_x, delta_t,
    pump_power,
    # 타이밍
    switch_period, save_time, pulse_target_count,
    # 입력 펄스
    pulse_input: np.ndarray,
    # 출력 버퍼
    amplified: np.ndarray,
) -> tuple:
    N = len(pump)
    N1 = N_total - N2.copy()

    pump_new = np.empty(N)
    sig_new  = np.empty(N)
    N2_new   = np.empty(N)
    N1_new   = np.empty(N)

    total_steps    = switch_period * pulse_target_count
    pulse_count    = 0
    time_in_cycle  = 0
    injecting      = True
    pulse_idx      = 0

    for t in range(total_steps):
        if time_in_cycle == 0:
            injecting = True
            pulse_idx = 0

        # N2 Euler
        for j in range(N):
            R12 = (sigma_ap * pump[j] * gamma_p) / usedR
            R21 = (sigma_ep * pump[j] * gamma_p) / usedR
            W12 = (sigma_as * lambda_s * sig[j] * gamma_s) / usedW
            W21 = (sigma_es * lambda_s * sig[j] * gamma_s) / usedW
            n2 = N2[j] + ((R12+W12)*N1[j] - (R21+W21+A21)*N2[j]) * delta_t
            if n2 < 0.0: n2 = 0.0
            if n2 > N_total: n2 = N_total
            N2_new[j] = n2
            N1_new[j] = N_total - n2

        # 신호 순방향 전파 (내부)
        for j in range(1, N):
            g     = gamma_s * (sigma_es * N2[j-1] - sigma_as * N1[j-1])
            g_p   = gamma_p * (sigma_ep * N2[j-1] - sigma_ap * N1[j-1])
            sig_new[j]  = (sig[j-1]
                           + g * sig[j-1] * delta_x
                           + gamma_s * N2[j-1] * G_ase
                           - (alpha_s + rayleigh) * sig[j-1] * delta_x)
            pump_new[j] = (pump[j-1]
                           + g_p * pump[j-1] * delta_x
                           - alpha_p * pump[j-1] * delta_x)

        # 경계 j=0
        if injecting and pulse_idx < save_time:
            sig_new[0]  = pulse_input[pulse_idx]
            if pulse_count == pulse_target_count - 1:
                amplified[pulse_idx] = sig_new[N-1]
            pulse_idx += 1
            if pulse_idx >= save_time:
                injecting = False
        else:
            sig_new[0] = 0.0
        pump_new[0] = pump_power

        # 버퍼 교환
        for j in range(N):
            pump[j] = pump_new[j]
            sig[j]  = sig_new[j]
            N2[j]   = N2_new[j]
            N1[j]   = N1_new[j]

        time_in_cycle += 1
        if time_in_cycle >= switch_period:
            time_in_cycle = 0
            pulse_count  += 1

    return pump, sig, N2
