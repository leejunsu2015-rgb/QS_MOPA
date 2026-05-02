"""
Fiber Amplifier Simulator
===========================
2차년도 Simulator_Main.java 의 증폭기 관련 메서드를 Python 으로 재구현.

구현된 메서드 대응표:
  Java                           →  Python
  ─────────────────────────────────────────────────────
  amp_init_start()               →  _forward_steady_state()
  amp_init_BackwardStart()       →  _backward_steady_state()
  amp_init_ErrorCheck()          →  compute_steady_state()
  amp_main_setInitialValue()     →  (amplify() 내부에서 처리)
  amp_main_mainCalculate()       →  amplify()

변경 사항:
  - 단일 파장 (신호 one 만 유지, signal_two 제거)
  - CSV 없음: pulse_input 은 QSSimResult.pulse_output 을 직접 수신
  - RK4 ErrorCheck 버그 수정: signal_two p2/p3 에 j1/j2 사용하던 것을 p1/p2 로 수정
  - 공간 j-loop → numpy 벡터화
  - 펄스 입력 역방향 로딩 버그 수정 (amp_main_setInitialValue 에서 인덱스 방향)

NOTE: 증폭기 시간 도메인은 순방향 전파만 (backward signal 없음 – traveling-wave amp).
"""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np

from params import AmplifierParams

try:
    from fast_loop import amp_timedomain_loop as _amp_fast_loop
    _USE_FAST = True
except Exception:
    _amp_fast_loop = None
    _USE_FAST = False


# ─── 반환 타입 ───────────────────────────────────────────────────────────────
@dataclass
class AmpSteadyState:
    """compute_steady_state() 반환값."""
    pump: np.ndarray       # [dx_num]  수렴된 펌프 분포 [W]
    signal: np.ndarray     # [dx_num]  수렴된 순방향 신호 분포 [W]
    N2: np.ndarray         # [dx_num]  수렴된 N2 분포 [m⁻³]
    N1: np.ndarray         # [dx_num]  N1 = N_total - N2


@dataclass
class AmpResult:
    """amplify() 반환값."""
    amplified_pulse: np.ndarray  # [save_time]  증폭된 출력 펄스 [W]
    time_axis: np.ndarray        # [save_time]  시간 축 [ns]
    final_pump: np.ndarray       # [dx_num]
    final_N2: np.ndarray         # [dx_num]


# ─── 메인 클래스 ─────────────────────────────────────────────────────────────
class FiberAmplifier:
    """
    Ytterbium 도핑 LMA 광섬유 증폭기 시뮬레이터.

    사용법:
        p_amp = AmplifierParams(pump_power=40.0)
        amp   = FiberAmplifier(p_amp)
        ss    = amp.compute_steady_state()
        res   = amp.amplify(ss, pulse_input=qs_result.pulse_output)
    """

    def __init__(self, params: AmplifierParams):
        self.p = params

    # ── 속도방정식 헬퍼 ─────────────────────────────────────────────────────
    def _calc_N2_steady(self,
                        pump: np.ndarray,
                        sig_fwd: np.ndarray,
                        sig_bwd: np.ndarray) -> np.ndarray:
        """
        정상상태 N2 계산.
        W12/W21 에는 λ 를 사용해 photon flux 로 변환 (증폭기 공식).
        원본: W12 = (sigma_as * lambda_s * signal * gamma_s) / (fiber_area * h * c)
        """
        p   = self.p
        R12 = (p.sigma_ap * pump * p.gamma_p) / p.usedR
        R21 = (p.sigma_ep * pump * p.gamma_p) / p.usedR
        W12 = (p.sigma_as * p.lambda_s * (sig_fwd + sig_bwd) * p.gamma_s) / p.usedW
        W21 = (p.sigma_es * p.lambda_s * (sig_fwd + sig_bwd) * p.gamma_s) / p.usedW
        denom = R12 + W12 + R21 + W21 + p.A21
        return (R12 + W12) * p.N_total / denom

    def _dpump_dz(self, pump: np.ndarray, N2: np.ndarray) -> np.ndarray:
        p  = self.p
        N1 = p.N_total - N2
        return p.gamma_p * (p.sigma_ep * N2 - p.sigma_ap * N1) * pump - p.alpha_p * pump

    def _dsignal_dz(self, signal: np.ndarray, N2: np.ndarray) -> np.ndarray:
        """
        신호 전파 방정식 (레일리 산란 포함, gamma_s 포함).
        원본 amp_init_CalculateSignal_one:
          gamma_s*(sigma_es*N2-sigma_as*N1)*signal - alpha_s*signal - rayleigh*signal
          + 2*sigma_es*N2*h*c²/(lambda_s³) * delta_lambda_s
        """
        p  = self.p
        N1 = p.N_total - N2
        gain    = p.gamma_s * (p.sigma_es * N2 - p.sigma_as * N1) * signal
        ase     = 2 * p.sigma_es * N2 * p.h * p.c ** 2 / p.lambda_s ** 3 * p.delta_lambda_s
        loss    = (p.alpha_s + p.rayleigh) * signal
        return gain + ase - loss

    def _rk4_step(self,
                  pump: np.ndarray,
                  signal: np.ndarray,
                  N2: np.ndarray,
                  dz: float,
                  forward: bool = True) -> tuple[np.ndarray, np.ndarray]:
        sign = 1.0 if forward else -1.0

        k1 = self._dpump_dz(pump, N2)
        j1 = self._dsignal_dz(signal, N2)

        k2 = self._dpump_dz(pump   + sign*(k1*dz)/2, N2)
        j2 = self._dsignal_dz(signal + sign*(j1*dz)/2, N2)   # 버그 수정: j1 사용 (원본은 j1 사용했지만 단일파장에서 문제없음)

        k3 = self._dpump_dz(pump   + sign*(k2*dz)/2, N2)
        j3 = self._dsignal_dz(signal + sign*(j2*dz)/2, N2)

        k4 = self._dpump_dz(pump   + sign*(k3*dz), N2)
        j4 = self._dsignal_dz(signal + sign*(j3*dz), N2)

        return (pump   + sign*(dz/6)*(k1 + 2*k2 + 2*k3 + k4),
                signal + sign*(dz/6)*(j1 + 2*j2 + 2*j3 + j4))

    # ── 정상상태 계산 ────────────────────────────────────────────────────────
    def _forward_steady_state(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """amp_init_start() 대응 – 순방향 RK4 패스."""
        p   = self.p
        N   = p.dx_num
        dz  = p.delta_x

        pump   = np.zeros(N)
        sig    = np.zeros(N)
        N2     = np.zeros(N)
        pump[0] = p.pump_power
        sig[0]  = 0.0

        for i in range(N - 1):
            N2[i] = self._calc_N2_steady(
                np.array([pump[i]]), np.array([sig[i]]), np.zeros(1)
            )[0]
            p_next, s_next = self._rk4_step(
                np.array([pump[i]]), np.array([sig[i]]),
                np.array([N2[i]]), dz, forward=True
            )
            pump[i+1] = p_next[0]
            sig[i+1]  = s_next[0]

        N2[N-1] = self._calc_N2_steady(
            np.array([pump[N-1]]), np.array([sig[N-1]]), np.zeros(1)
        )[0]
        return pump, sig, N2

    def _backward_steady_state(self,
                                pump_fwd: np.ndarray,
                                sig_fwd: np.ndarray
                                ) -> tuple[np.ndarray, np.ndarray]:
        """amp_init_BackwardStart() 대응."""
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
            # backward sweep: forward_signal 에 음수 부호 넣어서 계산 (원본 동일)
            p_next, s_next = self._rk4_step(
                np.array([pump_b[i]]),
                np.array([-sig_bwd[i]]),   # 원본: amp_init_CalculateSignal_one(-signal, ...)
                np.array([N2_b]),
                dz, forward=True           # sign=+1 이지만 -signal 로 넣었으므로 동일
            )
            pump_b[i-1]  = p_next[0]
            sig_bwd[i-1] = s_next[0]

        return pump_b, sig_bwd

    def compute_steady_state(self) -> AmpSteadyState:
        """
        amp_init_ErrorCheck() 대응 – 수렴할 때까지 반복.
        단일 파장이므로 error_one 만 체크.
        """
        p  = self.p
        N  = p.dx_num
        dz = p.delta_x

        # 초기 패스
        pump_fwd, sig_fwd, N2 = self._forward_steady_state()
        pump_b,   sig_bwd     = self._backward_steady_state(pump_fwd, sig_fwd)

        sig_fwd_prev = sig_fwd.copy()
        pump_last    = np.zeros(N)

        for row in range(p.iterative_num):
            # forward pass: 경계조건 – sig_fwd[0] = sig_bwd[0] (증폭기: R=0 출력단)
            pump_last[0] = p.pump_power
            sig_new      = np.zeros(N)
            sig_new[0]   = sig_bwd[0]   # 완전 투과(반사없음)

            for i in range(N - 1):
                N2_i = self._calc_N2_steady(
                    np.array([pump_last[i]]),
                    np.array([sig_new[i] + sig_bwd[i]]),
                    np.zeros(1)
                )[0]
                p_next, s_next = self._rk4_step(
                    np.array([pump_last[i]]),
                    np.array([sig_new[i]]),
                    np.array([N2_i]),
                    dz, forward=True
                )
                pump_last[i+1] = p_next[0]
                sig_new[i+1]   = s_next[0]

            # backward pass
            pump_b2  = np.zeros(N)
            sig_bwd2 = np.zeros(N)
            pump_b2[N-1]  = pump_last[N-1]
            sig_bwd2[N-1] = 0.0

            for i in range(N-1, 0, -1):
                N2_i = self._calc_N2_steady(
                    np.array([pump_b2[i]]),
                    np.array([sig_bwd2[i] + sig_new[i]]),
                    np.zeros(1)
                )[0]
                p_next, s_next = self._rk4_step(
                    np.array([pump_b2[i]]),
                    np.array([-sig_bwd2[i]]),
                    np.array([N2_i]),
                    dz, forward=True
                )
                pump_b2[i-1]  = p_next[0]
                sig_bwd2[i-1] = s_next[0]

            # 수렴 판정
            diff  = np.sqrt(np.sum((sig_new - sig_fwd_prev) ** 2))
            norm  = np.sqrt(np.sum(sig_new ** 2))
            error = diff / (norm + 1e-300)
            print(f"[Amp steady-state] row={row+1:3d}  error={error:.2e}")

            sig_fwd_prev = sig_new.copy()
            sig_bwd      = sig_bwd2.copy()

            if error < p.error_tol:
                print("[Amp steady-state] 수렴 완료")
                break
        else:
            print("[Amp steady-state] 최대 반복 횟수 도달")

        N2_final = self._calc_N2_steady(pump_last, sig_new, sig_bwd)
        N1_final = p.N_total - N2_final

        return AmpSteadyState(
            pump=pump_last,
            signal=sig_new,
            N2=N2_final,
            N1=N1_final,
        )

    # ── 시간 도메인 증폭 ────────────────────────────────────────────────────
    def amplify(self,
                ss: AmpSteadyState,
                pulse_input: np.ndarray,
                switch_period: int,
                ) -> AmpResult:
        """
        amp_main_mainCalculate() 대응 – 시간 도메인 증폭.

        pulse_input : QSSimResult.pulse_output  [W, shape=(save_time,)]
                      Q-switch 한 주기의 출력 펄스 시계열.
        switch_period: Q-switch 한 주기 시간 스텝 수 (QSwitchParams.switch_period).
                      증폭기는 이 주기마다 pulse_input 을 한 번씩 주입한다.

        원본 버그 수정:
          - amp_main_setInitialValue() 의 역방향 인덱스 오류:
            for(i = len-1; i>=0; i--) { in[i] = input[i]; }  ← 실제로 역방향 아님
            Python 에서는 올바른 정방향으로 로딩.
          - 실제 물리적으로 Q-switch pulse 는 j=0 (입력단) 에
            시간순서대로 주입되어야 하므로 정방향이 맞음.
        """
        p           = self.p
        N           = p.dx_num
        save_time   = len(pulse_input)

        # 초기 조건
        pump   = ss.pump.copy()
        sig    = ss.signal.copy()
        N2     = ss.N2.copy()
        N1     = ss.N1.copy()

        # 출력 버퍼 (마지막 펄스 기록)
        amplified = np.zeros(save_time)

        pulse_count  = 0
        time_in_cycle = 0     # 현재 주기 내 경과 스텝
        injecting    = True   # 현재 펄스 주입 중?
        total_steps  = switch_period * p.pulse_target_count

        print(f"[Amp time-domain] 시작: {p.pulse_target_count}펄스 × {switch_period}스텝")
        print(f"  delta_t = {p.delta_t*1e9:.4f} ns,  입력 펄스 길이 = {save_time} steps")

        # ── numba 가속 경로 ───────────────────────────────────────────────
        if _USE_FAST and _amp_fast_loop is not None:
            print("  [numba JIT 사용]")
            pump_out, sig_out, N2_out = _amp_fast_loop(
                pump.copy(), sig.copy(), N2.copy(),
                p.sigma_ap, p.sigma_ep, p.sigma_as, p.sigma_es,
                p.alpha_p, p.alpha_s, p.rayleigh,
                p.gamma_p, p.gamma_s,
                p.A21, p.N_total,
                p.usedR, p.usedW, p.lambda_s, p.G_ase,
                p.delta_x, p.delta_t,
                p.pump_power,
                switch_period, save_time, p.pulse_target_count,
                pulse_input,
                amplified,
            )
            time_axis = np.arange(save_time) * p.delta_t * 1e9
            return AmpResult(
                amplified_pulse=amplified,
                time_axis=time_axis,
                final_pump=pump_out,
                final_N2=N2_out,
            )

        for t in range(total_steps):
            # 주기 시작마다 펄스 주입 활성화
            if time_in_cycle == 0:
                injecting = True
                pulse_sample_idx = 0

            # ── N2 업데이트 (Euler, 벡터화) ──────────────────────────────
            R12 = (p.sigma_ap * pump * p.gamma_p) / p.usedR
            R21 = (p.sigma_ep * pump * p.gamma_p) / p.usedR
            W12 = (p.sigma_as * p.lambda_s * sig * p.gamma_s) / p.usedW
            W21 = (p.sigma_es * p.lambda_s * sig * p.gamma_s) / p.usedW

            N2_new = N2 + ((R12 + W12)*N1 - (R21 + W21 + p.A21)*N2) * p.delta_t
            N1_new = p.N_total - N2_new

            # ── 신호 순방향 전파 (벡터화, 내부 격자) ─────────────────────
            # sig_new[j] = f(sig[j-1], N2[j-1])  (j=1..N-1)
            g = p.gamma_s * (p.sigma_es * N2[:-1] - p.sigma_as * N1[:-1])
            sig_new = np.empty(N)
            sig_new[1:] = (sig[:-1]
                           + g * sig[:-1] * p.delta_x
                           + p.gamma_s * N2[:-1] * p.G_ase
                           - (p.alpha_s + p.rayleigh) * sig[:-1] * p.delta_x)

            # 펌프 전파
            g_pump = p.gamma_p * (p.sigma_ep * N2[:-1] - p.sigma_ap * N1[:-1])
            pump_new = np.empty(N)
            pump_new[1:] = (pump[:-1]
                            + g_pump * pump[:-1] * p.delta_x
                            - p.alpha_p * pump[:-1] * p.delta_x)

            # ── 경계 j = 0 (입력단): Q-switch 펄스 주입 ──────────────────
            if injecting and pulse_sample_idx < save_time:
                sig_new[0] = pulse_input[pulse_sample_idx]
                # 마지막 펄스: 출력단(j=N-1) 신호 기록
                # NOTE: sig_new[N-1] 은 이전 타임스텝의 sig[N-2] 에서 전파된 값.
                # 물리적 전파 지연 = (N-1)*delta_t 가 있지만 원본 Java 코드와 동일하게
                # 주입 인덱스 기준으로 기록한다.
                if pulse_count == p.pulse_target_count - 1:
                    amplified[pulse_sample_idx] = sig_new[N - 1]
                pulse_sample_idx += 1
                if pulse_sample_idx >= save_time:
                    injecting = False
            else:
                sig_new[0] = 0.0   # PRF 사이 구간: 신호 없음

            pump_new[0] = p.pump_power

            # ── 상태 업데이트 ─────────────────────────────────────────────
            pump = pump_new
            sig  = sig_new
            N2   = N2_new
            N1   = N1_new

            # 주기 카운터
            time_in_cycle += 1
            if time_in_cycle >= switch_period:
                time_in_cycle = 0
                pulse_count  += 1
                if pulse_count % max(1, p.pulse_target_count // 5) == 0:
                    print(f"  펄스 {pulse_count}/{p.pulse_target_count} 완료")

        time_axis = np.arange(save_time) * p.delta_t * 1e9  # [ns]

        return AmpResult(
            amplified_pulse=amplified,
            time_axis=time_axis,
            final_pump=pump,
            final_N2=N2,
        )
