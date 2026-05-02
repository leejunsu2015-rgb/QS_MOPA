"""
Q-Switched Fiber Laser Simulator
==================================
2차년도 Simulator_Main.java 의 Q-switch 관련 메서드를 Python 으로 재구현.

구현된 메서드 대응표:
  Java                       →  Python
  ─────────────────────────────────────────────────────
  init_start()               →  _forward_steady_state()
  BackwardStart()            →  _backward_steady_state()
  ErrorCheck()               →  compute_steady_state()
  mainCalculate()            →  simulate()

변경 사항:
  - 공간 j-loop → numpy 벡터화
  - CSV 없음, 모든 결과 메모리 반환
  - lambda_s = 1064 nm 단일 파장
  - 버그 수정: N2 계산 시 N_total 사용 통일
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Optional
import numpy as np

from params import QSwitchParams

try:
    from fast_loop import qs_timedomain_loop as _qs_fast_loop
    _USE_FAST = True
except Exception:
    _qs_fast_loop = None
    _USE_FAST = False


# ─── 반환 타입 ───────────────────────────────────────────────────────────────
@dataclass
class QSSteadyState:
    """compute_steady_state() 반환값. simulate() 의 초기조건으로 사용."""
    pump: np.ndarray        # [dx_num]  펌프 파워 분포 [W]
    signal_fwd: np.ndarray  # [dx_num]  forward 신호 파워 [W]
    signal_bwd: np.ndarray  # [dx_num]  backward 신호 파워 [W]
    N2: np.ndarray          # [dx_num]  여기 이온 밀도 [m⁻³]


@dataclass
class QSSimResult:
    """simulate() 반환값."""
    pulse_output: np.ndarray   # [save_time]  출력 펄스 파워 시계열 [W]
    time_axis: np.ndarray      # [save_time]  시간 축 [ns]
    final_pump: np.ndarray     # [dx_num]     마지막 시간의 펌프 분포
    final_N2: np.ndarray       # [dx_num]     마지막 시간의 N2 분포


# ─── 메인 클래스 ─────────────────────────────────────────────────────────────
class QSwitchLaser:
    """
    Ytterbium 도핑 광섬유 Q-switch 레이저 시뮬레이터.

    사용법:
        p   = QSwitchParams(lambda_s=1064e-9, pump_power=25.0)
        qs  = QSwitchLaser(p)
        ss  = qs.compute_steady_state()
        res = qs.simulate(ss)
    """

    def __init__(self, params: QSwitchParams):
        self.p = params

    # ── 속도방정식 정상상태 풀기 ──────────────────────────────────────────────
    def _calc_N2_steady(self,
                        pump: np.ndarray,
                        sig_fwd: np.ndarray,
                        sig_bwd: np.ndarray) -> np.ndarray:
        """
        정상상태 N2 계산 (원본 init_start / ErrorCheck 내 공식 동일).
        N2 = (R12 + W12) * N / (R12 + W12 + R21 + W21 + A21)
        """
        p = self.p
        R12 = (p.sigma_ap * pump * p.gamma_p) / (p.A_co * p.h * p.v_p)
        R21 = (p.sigma_ep * pump * p.gamma_p) / (p.A_co * p.h * p.v_p)
        W12 = (p.sigma_as * (sig_fwd + sig_bwd) * p.gamma_s) / (p.A_co * p.h * p.v_s)
        W21 = (p.sigma_es * (sig_fwd + sig_bwd) * p.gamma_s) / (p.A_co * p.h * p.v_s)
        denom = R12 + W12 + R21 + W21 + p.A21
        return (R12 + W12) * p.N_total / denom

    def _dpump_dz(self, pump: np.ndarray, N2: np.ndarray) -> np.ndarray:
        """펌프 전파 방정식 dP_pump/dz (RK4 에서 사용)."""
        p = self.p
        N1 = p.N_total - N2
        return p.gamma_p * (p.sigma_ep * N2 - p.sigma_ap * N1) * pump - p.alpha_p * pump

    def _dsignal_dz(self, signal: np.ndarray, N2: np.ndarray) -> np.ndarray:
        """신호 전파 방정식 dP_signal/dz (ASE 포함, RK4 에서 사용)."""
        p = self.p
        N1 = p.N_total - N2
        gain = p.gamma_s * (p.sigma_es * N2 - p.sigma_as * N1) * signal
        ase  = (p.gamma_s * N2 * p.sigma_es * 2 * p.h * p.c ** 2
                * p.delta_lambda_s / p.lambda_s ** 3)
        loss = p.alpha_s * signal
        return gain + ase - loss

    def _rk4_step(self,
                  pump: np.ndarray,
                  signal: np.ndarray,
                  N2: np.ndarray,
                  dz: float,
                  forward: bool = True) -> tuple[np.ndarray, np.ndarray]:
        """
        4차 Runge-Kutta 1 스텝.
        forward=True  : z 방향으로 +dz
        forward=False : z 방향으로 -dz (backward sweep 에서 부호 처리)
        """
        sign = 1.0 if forward else -1.0

        k1 = self._dpump_dz(pump, N2)
        j1 = self._dsignal_dz(signal, N2)

        k2 = self._dpump_dz(pump   + sign*(k1*dz)/2, N2)
        j2 = self._dsignal_dz(signal + sign*(j1*dz)/2, N2)

        k3 = self._dpump_dz(pump   + sign*(k2*dz)/2, N2)
        j3 = self._dsignal_dz(signal + sign*(j2*dz)/2, N2)

        k4 = self._dpump_dz(pump   + sign*(k3*dz), N2)
        j4 = self._dsignal_dz(signal + sign*(j3*dz), N2)

        pump_next   = pump   + sign*(dz/6)*(k1 + 2*k2 + 2*k3 + k4)
        signal_next = signal + sign*(dz/6)*(j1 + 2*j2 + 2*j3 + j4)
        return pump_next, signal_next

    def _forward_steady_state(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        init_start() 대응.
        z=0 에서 z=L 방향으로 RK4 적분.
        backward signal 은 0 으로 시작 (첫 번째 패스).
        반환: (pump[dx_num], sig_fwd[dx_num], N2[dx_num])
        """
        p   = self.p
        N   = p.dx_num
        dz  = p.delta_x

        pump    = np.zeros(N)
        sig_fwd = np.zeros(N)
        N2      = np.zeros(N)

        pump[0]    = p.pump_power
        sig_fwd[0] = 0.0

        for i in range(N - 1):
            N2[i] = self._calc_N2_steady(
                np.array([pump[i]]),
                np.array([sig_fwd[i]]),
                np.zeros(1)
            )[0]
            p_next, s_next = self._rk4_step(
                np.array([pump[i]]),
                np.array([sig_fwd[i]]),
                np.array([N2[i]]),
                dz, forward=True
            )
            pump[i+1]    = p_next[0]
            sig_fwd[i+1] = s_next[0]

        # 마지막 격자점 N2 계산
        N2[N-1] = self._calc_N2_steady(
            np.array([pump[N-1]]),
            np.array([sig_fwd[N-1]]),
            np.zeros(1)
        )[0]
        return pump, sig_fwd, N2

    def _backward_steady_state(self,
                                pump_fwd: np.ndarray,
                                sig_fwd: np.ndarray
                                ) -> tuple[np.ndarray, np.ndarray]:
        """
        BackwardStart() 대응.
        z=L 에서 z=0 방향으로 RK4 적분.
        반환: (pump_bwd[dx_num], sig_bwd[dx_num])
        """
        p  = self.p
        N  = p.dx_num
        dz = p.delta_x

        pump_b  = np.zeros(N)
        sig_bwd = np.zeros(N)

        pump_b[N-1]  = pump_fwd[N-1]
        sig_bwd[N-1] = 0.0

        for i in range(N-1, 0, -1):
            N2_b = self._calc_N2_steady(
                np.array([pump_b[i]]),
                np.array([sig_bwd[i] + sig_fwd[i]]),
                np.zeros(1)
            )[0]
            p_next, s_next = self._rk4_step(
                np.array([pump_b[i]]),
                np.array([sig_bwd[i]]),
                np.array([N2_b]),
                dz, forward=False
            )
            pump_b[i-1]  = p_next[0]
            sig_bwd[i-1] = s_next[0]

        return pump_b, sig_bwd

    def compute_steady_state(self) -> QSSteadyState:
        """
        ErrorCheck() 대응 – 수렴할 때까지 forward/backward 반복.

        알고리즘:
          1. forward pass (sig_bwd=0)
          2. backward pass
          3. loop:
             forward pass (sig_bwd 고려한 N2)
             backward pass
             error = ||sig_fwd_new - sig_fwd_old|| / ||sig_fwd_new||
             until error < tol
        반환: QSSteadyState (수렴된 pump, sig_fwd, sig_bwd, N2)
        """
        p  = self.p
        N  = p.dx_num
        dz = p.delta_x

        # --- 1, 2: 초기 패스 ---
        pump_fwd, sig_fwd, N2 = self._forward_steady_state()
        pump_b,   sig_bwd     = self._backward_steady_state(pump_fwd, sig_fwd)

        # --- 3: 수렴 반복 ---
        pump_last = np.zeros(N)
        sig_fwd_prev = sig_fwd.copy()

        for row in range(p.iterative_num):
            # forward pass: R1 = 4% 반사율, 앞쪽 경계에서 sig_fwd[0] = sig_bwd[0]*R1
            pump_last[0]  = p.pump_power
            sig_fwd_new   = np.zeros(N)
            sig_fwd_new[0] = sig_bwd[0] * p.R1

            for i in range(N - 1):
                N2_i = self._calc_N2_steady(
                    np.array([pump_last[i]]),
                    np.array([sig_fwd_new[i] + sig_bwd[i]]),
                    np.zeros(1)
                )[0]
                p_next, s_next = self._rk4_step(
                    np.array([pump_last[i]]),
                    np.array([sig_fwd_new[i]]),
                    np.array([N2_i]),
                    dz, forward=True
                )
                pump_last[i+1]   = p_next[0]
                sig_fwd_new[i+1] = s_next[0]

            # backward pass
            pump_b2   = np.zeros(N)
            sig_bwd2  = np.zeros(N)
            pump_b2[N-1]  = pump_last[N-1]
            sig_bwd2[N-1] = 0.0

            for i in range(N-1, 0, -1):
                N2_i = self._calc_N2_steady(
                    np.array([pump_b2[i]]),
                    np.array([sig_bwd2[i] + sig_fwd_new[i]]),
                    np.zeros(1)
                )[0]
                p_next, s_next = self._rk4_step(
                    np.array([pump_b2[i]]),
                    np.array([sig_bwd2[i]]),
                    np.array([N2_i]),
                    dz, forward=False
                )
                pump_b2[i-1]  = p_next[0]
                sig_bwd2[i-1] = s_next[0]

            # 수렴 판정
            diff = np.sqrt(np.sum((sig_fwd_new - sig_fwd_prev) ** 2))
            norm = np.sqrt(np.sum(sig_fwd_new ** 2))
            error = diff / (norm + 1e-300)
            print(f"[QS steady-state] row={row+1:3d}  error={error:.2e}")

            sig_fwd_prev = sig_fwd_new.copy()
            sig_bwd      = sig_bwd2.copy()
            pump_last_cp = pump_last.copy()

            if error < p.error_tol:
                print("[QS steady-state] 수렴 완료")
                break
        else:
            print("[QS steady-state] 최대 반복 횟수 도달")

        # 최종 N2 계산
        N2_final = self._calc_N2_steady(pump_last_cp, sig_fwd_new, sig_bwd)

        return QSSteadyState(
            pump=pump_last_cp,
            signal_fwd=sig_fwd_new,
            signal_bwd=sig_bwd,
            N2=N2_final,
        )

    # ── 시간 도메인 Q-switch 시뮬레이션 ──────────────────────────────────────
    def simulate(self, ss: QSSteadyState) -> QSSimResult:
        """
        mainCalculate() 대응 – 시간 도메인 Q-switch 시뮬레이션.

        핵심:
          - 공간 j-loop → numpy 슬라이싱으로 벡터화
          - 시간 t-loop 는 순서 의존성으로 순차 실행
          - N2: Euler 업데이트 (delta_t 기반)
          - 신호: 전향(j←j-1) / 역향(j←j+1) 업데이트
          - Q-switch 거울: rising → full R2 → falling → off

        반환: QSSimResult
        """
        p = self.p
        N = p.dx_num

        # 초기 조건
        pump   = ss.pump.copy()
        sig_p  = ss.signal_fwd.copy()
        sig_b  = ss.signal_bwd.copy()
        N2     = ss.N2.copy()
        N1     = p.N_total - N2

        # 출력 버퍼
        pulse_output = np.zeros(p.save_time)

        # Q-switch 거울 상태
        mirrior_rate     = p.R2 / p.rising_time
        fall_mirror_rate = p.R2 / p.falling_time
        rising_cnt = 0
        fall_cnt   = p.falling_time
        flag       = True    # True: 거울 R2 유지 / False: 닫히는 중
        offtime    = False   # True: 거울 완전 차단

        # 루프 변수
        count = 0
        cycle = 1

        print(f"[QS time-domain] 시작: {p.pulse_count}주기 × {p.switch_period}스텝")
        print(f"  delta_t = {p.delta_t*1e9:.4f} ns,  save_time = {p.save_time} steps = {p.save_time*p.delta_t*1e9:.1f} ns")

        # ── numba 가속 경로 ───────────────────────────────────────────────
        if _USE_FAST and _qs_fast_loop is not None:
            print("  [numba JIT 사용]")
            pump_out, sig_p_out, sig_b_out, N2_out = _qs_fast_loop(
                pump.copy(), sig_p.copy(), sig_b.copy(), N2.copy(),
                p.sigma_ap, p.sigma_ep, p.sigma_as, p.sigma_es,
                p.alpha_p, p.alpha_s,
                p.gamma_p, p.gamma_s,
                p.A21, p.N_total,
                p.A_co, p.h, p.v_p, p.usedW, p.G,
                p.delta_x, p.delta_t,
                p.pump_power,
                p.R1, p.R2,
                p.rising_time, p.falling_time, p.switch_period, p.switch_off, p.save_time,
                p.pulse_count,
                pulse_output,
            )
            time_axis = np.arange(p.save_time) * p.delta_t * 1e9
            return QSSimResult(
                pulse_output=pulse_output,
                time_axis=time_axis,
                final_pump=pump_out,
                final_N2=N2_out,
            )

        while cycle <= p.pulse_count:
            # ── Q-switch 이벤트 체크 ──────────────────────────────────────
            # 닫히기 시작
            if count == p.switch_off - fall_cnt:
                flag = False

            # 주기 종료 → 다음 주기로
            if count >= p.switch_period:
                count = 0
                rising_cnt = 0
                offtime = False
                flag = True
                fall_cnt = p.falling_time
                print(f"  주기 {cycle}/{p.pulse_count} 완료")
                cycle += 1
                if cycle > p.pulse_count:
                    break
                continue

            # ── N2 업데이트 (Euler, 벡터화) ──────────────────────────────
            R12 = (p.sigma_ap * pump * p.gamma_p) / (p.A_co * p.h * p.v_p)
            R21 = (p.sigma_ep * pump * p.gamma_p) / (p.A_co * p.h * p.v_p)
            W12 = (p.sigma_as * (sig_b + sig_p) * p.gamma_s) / p.usedW
            W21 = (p.sigma_es * (sig_b + sig_p) * p.gamma_s) / p.usedW

            N2_new = N2 + ((R12 + W12) * N1 - (R21 + W21 + p.A21) * N2) * p.delta_t
            N1_new = p.N_total - N2_new

            # ── 신호/펌프 전파 (벡터화, 내부 격자) ───────────────────────
            # Forward signal: sig_p_new[j] = f(sig_p[j-1], N2[j-1])  (j=1..N-2)
            g_fwd = p.gamma_s * (p.sigma_es * N2[:-2] - p.sigma_as * N1[:-2])
            sig_p_new = np.empty(N)
            sig_p_new[1:-1] = (sig_p[:-2]
                               + g_fwd * sig_p[:-2] * p.delta_x
                               + p.gamma_s * N2[:-2] * p.G
                               - p.alpha_s * sig_p[:-2] * p.delta_x)

            # Backward signal: sig_b_new[j] = f(sig_b[j+1], N2[j+1])  (j=1..N-2)
            g_bwd = p.gamma_s * (p.sigma_es * N2[2:] - p.sigma_as * N1[2:])
            sig_b_new = np.empty(N)
            sig_b_new[1:-1] = (sig_b[2:]
                               + g_bwd * sig_b[2:] * p.delta_x
                               + p.gamma_s * N2[2:] * p.G
                               - p.alpha_s * sig_b[2:] * p.delta_x)

            # Pump forward propagation (j=1..N-1)
            g_pump = p.gamma_p * (p.sigma_ep * N2[:-1] - p.sigma_ap * N1[:-1])
            pump_new = np.empty(N)
            pump_new[1:] = (pump[:-1]
                            + g_pump * pump[:-1] * p.delta_x
                            - p.alpha_p * pump[:-1] * p.delta_x)

            # ── 경계 j = 0 (출력 커플러) ─────────────────────────────────
            # backward wave 는 j=1 에서 들어옴
            bwd_gain = p.gamma_s * (p.sigma_es * N2[1] - p.sigma_as * N1[1])
            sig_b_new[0] = (sig_b[1]
                            + bwd_gain * sig_b[1] * p.delta_x
                            + p.gamma_s * N2[1] * p.G
                            - p.alpha_s * sig_b[1] * p.delta_x)
            # forward wave = backward × R1 (출력 커플러 반사)
            sig_p_new[0] = sig_b_new[0] * p.R1
            pump_new[0]  = p.pump_power

            # 출력 파워 저장 (마지막 주기, save_time 구간만)
            if count < p.save_time and cycle == p.pulse_count:
                pulse_output[count] = sig_b_new[0] * (1.0 - p.R1)

            # ── 경계 j = N-1 (Q-switch 거울) ─────────────────────────────
            j = N - 1
            fwd_gain_j = p.gamma_s * (p.sigma_es * N2[j-1] - p.sigma_as * N1[j-1])
            sig_p_new[j] = (sig_p[j-1]
                            + fwd_gain_j * sig_p[j-1] * p.delta_x
                            + p.gamma_s * N2[j-1] * p.G
                            - p.alpha_s * sig_p[j-1] * p.delta_x)

            if rising_cnt < p.rising_time:
                rising_cnt += 1
                sig_b_new[j] = sig_p_new[j] * (mirrior_rate * rising_cnt)
            elif flag and not offtime:
                sig_b_new[j] = sig_p_new[j] * p.R2
            elif not flag:
                fall_cnt -= 1
                sig_b_new[j] = sig_p_new[j] * (fall_mirror_rate * max(fall_cnt, 0))
                if fall_cnt <= 0:
                    fall_cnt = p.falling_time
                    flag    = True
                    offtime = True
            else:  # offtime
                sig_b_new[j] = 0.0

            pump_new[j] = (pump[j-1]
                           + p.gamma_p * (p.sigma_ep * N2[j-1] - p.sigma_ap * N1[j-1])
                           * pump[j-1] * p.delta_x
                           - p.alpha_p * pump[j-1] * p.delta_x)

            # ── 상태 업데이트 ─────────────────────────────────────────────
            pump  = pump_new
            sig_p = sig_p_new
            sig_b = sig_b_new
            N2    = N2_new
            N1    = N1_new
            count += 1


        time_axis = np.arange(p.save_time) * p.delta_t * 1e9  # ns

        return QSSimResult(
            pulse_output=pulse_output,
            time_axis=time_axis,
            final_pump=pump,
            final_N2=N2,
        )
