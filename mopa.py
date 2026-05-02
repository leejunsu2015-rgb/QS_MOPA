"""
MOPA Simulator – Top-level Orchestrator
=========================================
QSwitchLaser + FiberAmplifier 를 메모리에서 직접 연결.
CSV 중간 파일 없음.

사용법:
    from mopa import MOPASimulator
    from params import QSwitchParams, AmplifierParams

    sim = MOPASimulator()                   # 기본 파라미터
    result = sim.run()
    result.plot()                           # matplotlib 그래프

파라미터 변경 예:
    qs_p = QSwitchParams(pump_power=30.0, lambda_s=1064e-9)
    amp_p = AmplifierParams(pump_power=50.0)
    sim = MOPASimulator(qs_params=qs_p, amp_params=amp_p)
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional
import time
import numpy as np

from params import QSwitchParams, AmplifierParams
from qswitch import QSwitchLaser, QSSimResult, QSSteadyState
from amplifier import FiberAmplifier, AmpResult, AmpSteadyState


@dataclass
class MOPAResult:
    """MOPASimulator.run() 반환값."""
    # Q-switch 레이저 결과
    qs_pulse: np.ndarray        # [save_time]  Q-switch 출력 [W]
    qs_time: np.ndarray         # [save_time]  시간 축 [ns]

    # 증폭기 결과
    amp_pulse: np.ndarray       # [save_time]  증폭 출력 [W]
    amp_time: np.ndarray        # [save_time]  시간 축 [ns]

    # 정상상태 분포
    qs_steady: QSSteadyState
    amp_steady: AmpSteadyState

    # 파라미터 (재현성)
    qs_params: QSwitchParams
    amp_params: AmplifierParams

    def peak_qs_power(self) -> float:
        return float(np.max(self.qs_pulse))

    def peak_amp_power(self) -> float:
        return float(np.max(self.amp_pulse))

    def qs_pulse_energy(self) -> float:
        """Q-switch 펄스 에너지 [J]."""
        dt = self.qs_params.delta_t
        return float(np.trapezoid(self.qs_pulse, dx=dt))

    def amp_pulse_energy(self) -> float:
        dt = self.amp_params.delta_t
        return float(np.trapezoid(self.amp_pulse, dx=dt))

    def gain_db(self) -> float:
        """단순 피크 기준 이득 [dB]."""
        p_in  = self.peak_qs_power()
        p_out = self.peak_amp_power()
        if p_in <= 0:
            return 0.0
        return 10 * np.log10(p_out / p_in)

    def summary(self) -> str:
        lines = [
            "=" * 50,
            "MOPA Simulation Summary",
            "=" * 50,
            f"Q-switch laser:",
            f"  Signal wavelength : {self.qs_params.lambda_s*1e9:.1f} nm",
            f"  Pump wavelength   : {self.qs_params.lambda_p*1e9:.0f} nm",
            f"  Pump power        : {self.qs_params.pump_power:.1f} W",
            f"  Peak output power : {self.peak_qs_power():.2f} W",
            f"  Pulse energy      : {self.qs_pulse_energy()*1e9:.3f} nJ",
            f"",
            f"Fiber amplifier:",
            f"  Signal wavelength : {self.amp_params.lambda_s*1e9:.1f} nm",
            f"  Pump wavelength   : {self.amp_params.lambda_p*1e9:.0f} nm",
            f"  Pump power        : {self.amp_params.pump_power:.1f} W",
            f"  Peak output power : {self.peak_amp_power():.2f} W",
            f"  Pulse energy      : {self.amp_pulse_energy()*1e9:.3f} nJ",
            f"  Gain (peak)       : {self.gain_db():.1f} dB",
            "=" * 50,
        ]
        return "\n".join(lines)

    def plot(self):
        """
        matplotlib 으로 결과 시각화.
        GUI 구현 전 빠른 확인용.
        """
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            print("matplotlib 이 설치되어 있지 않습니다. pip install matplotlib")
            return

        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        fig.suptitle("MOPA Simulation Results", fontsize=14)

        # ── Q-switch 출력 펄스 ──
        ax = axes[0, 0]
        ax.plot(self.qs_time, self.qs_pulse, 'b-', linewidth=1)
        ax.set_xlabel("Time (ns)")
        ax.set_ylabel("Power (W)")
        ax.set_title(f"Q-Switch Output  (peak: {self.peak_qs_power():.1f} W)")
        ax.grid(True, alpha=0.3)

        # ── 증폭기 출력 펄스 ──
        ax = axes[0, 1]
        ax.plot(self.amp_time, self.amp_pulse, 'r-', linewidth=1)
        ax.set_xlabel("Time (ns)")
        ax.set_ylabel("Power (W)")
        ax.set_title(f"Amplified Output  (peak: {self.peak_amp_power():.1f} W)")
        ax.grid(True, alpha=0.3)

        # ── 정상상태 펌프 & 신호 분포 (QS) ──
        ax = axes[1, 0]
        z = np.linspace(0, self.qs_params.fiber_L, self.qs_params.dx_num)
        ax.plot(z, self.qs_steady.pump, 'g-', label="Pump")
        ax.plot(z, self.qs_steady.signal_fwd, 'b-', label="Signal fwd")
        ax.plot(z, self.qs_steady.signal_bwd, 'b--', label="Signal bwd")
        ax.set_xlabel("z (m)")
        ax.set_ylabel("Power (W)")
        ax.set_title("QS Steady-State Distribution")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

        # ── 정상상태 N2 분포 (증폭기) ──
        ax = axes[1, 1]
        z_amp = np.linspace(0, self.amp_params.fiber_L, self.amp_params.dx_num)
        ax.plot(z_amp, self.amp_steady.N2 / self.amp_params.N_total * 100, 'r-')
        ax.set_xlabel("z (m)")
        ax.set_ylabel("N2 / N_total (%)")
        ax.set_title("Amplifier Steady-State Inversion")
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.show()


# ─── MOPA 오케스트레이터 ──────────────────────────────────────────────────────
class MOPASimulator:
    """
    Q-switch 레이저 + 광섬유 증폭기 통합 시뮬레이터.

    계산 파이프라인:
      1. QS 정상상태 수렴 계산
      2. QS 시간 도메인 시뮬레이션 → pulse_output
      3. Amp 정상상태 수렴 계산
      4. Amp 시간 도메인 시뮬레이션 (pulse_output 직접 주입)
    """

    def __init__(self,
                 qs_params:  Optional[QSwitchParams]  = None,
                 amp_params: Optional[AmplifierParams] = None):
        self.qs_p  = qs_params  if qs_params  is not None else QSwitchParams()
        self.amp_p = amp_params if amp_params is not None else AmplifierParams()

        # lambda_s 일치 검증
        if abs(self.qs_p.lambda_s - self.amp_p.lambda_s) > 1e-12:
            raise ValueError(
                f"QS lambda_s ({self.qs_p.lambda_s*1e9:.1f} nm) 와 "
                f"Amp lambda_s ({self.amp_p.lambda_s*1e9:.1f} nm) 가 다릅니다."
            )

        self._qs  = QSwitchLaser(self.qs_p)
        self._amp = FiberAmplifier(self.amp_p)

    def run(self,
            verbose: bool = True,
            skip_qs_timedomain: bool = False,
            pulse_override: Optional[np.ndarray] = None,
            ) -> MOPAResult:
        """
        전체 MOPA 시뮬레이션 실행.

        Parameters
        ----------
        skip_qs_timedomain:
            True 이면 QS 시간 도메인 생략, pulse_override 를 입력 펄스로 사용.
            테스트용.
        pulse_override:
            외부에서 Q-switch 펄스를 직접 제공할 때 사용.
        """
        t_total = time.time()

        # ─── 1. QS 정상상태 ────────────────────────────────────────────────
        if verbose:
            print("\n[MOPA] ① Q-switch 정상상태 계산 중...")
        t0 = time.time()
        qs_ss = self._qs.compute_steady_state()
        if verbose:
            print(f"  완료: {time.time()-t0:.1f}s")

        # ─── 2. QS 시간 도메인 ────────────────────────────────────────────
        if pulse_override is not None:
            qs_pulse  = pulse_override
            qs_time   = np.arange(len(qs_pulse)) * self.qs_p.delta_t * 1e9
            qs_result = None
        elif skip_qs_timedomain:
            # Gaussian 테스트 펄스
            qs_pulse = _gaussian_test_pulse(self.qs_p.save_time, self.qs_p.delta_t)
            qs_time  = np.arange(self.qs_p.save_time) * self.qs_p.delta_t * 1e9
            qs_result = None
            if verbose:
                print("[MOPA] QS 시간 도메인 생략 (테스트 펄스 사용)")
        else:
            if verbose:
                print("\n[MOPA] ② Q-switch 시간 도메인 시뮬레이션 중...")
                print(f"  예상 스텝 수: {self.qs_p.pulse_count * self.qs_p.switch_period:,}")
            t0 = time.time()
            qs_result = self._qs.simulate(qs_ss)
            qs_pulse  = qs_result.pulse_output
            qs_time   = qs_result.time_axis
            if verbose:
                print(f"  완료: {time.time()-t0:.1f}s")
                print(f"  피크 파워: {np.max(qs_pulse):.2f} W")

        # ─── 3. Amp 정상상태 ────────────────────────────────────────────────
        if verbose:
            print("\n[MOPA] ③ 증폭기 정상상태 계산 중...")
        t0 = time.time()
        amp_ss = self._amp.compute_steady_state()
        if verbose:
            print(f"  완료: {time.time()-t0:.1f}s")

        # ─── 4. Amp 시간 도메인 ────────────────────────────────────────────
        if verbose:
            print("\n[MOPA] ④ 증폭기 시간 도메인 시뮬레이션 중...")
        t0 = time.time()
        amp_result = self._amp.amplify(
            ss=amp_ss,
            pulse_input=qs_pulse,
            switch_period=self.qs_p.switch_period,
        )
        if verbose:
            print(f"  완료: {time.time()-t0:.1f}s")
            print(f"  피크 파워: {np.max(amp_result.amplified_pulse):.2f} W")

        if verbose:
            print(f"\n[MOPA] 전체 소요: {time.time()-t_total:.1f}s")

        result = MOPAResult(
            qs_pulse=qs_pulse,
            qs_time=qs_time,
            amp_pulse=amp_result.amplified_pulse,
            amp_time=amp_result.time_axis,
            qs_steady=qs_ss,
            amp_steady=amp_ss,
            qs_params=self.qs_p,
            amp_params=self.amp_p,
        )

        if verbose:
            print(result.summary())

        return result


# ─── 유틸리티 ──────────────────────────────────────────────────────────────
def _gaussian_test_pulse(n: int, dt: float, peak_power: float = 10.0,
                          fwhm_ns: float = 20.0) -> np.ndarray:
    """테스트용 가우시안 펄스."""
    t = np.arange(n) * dt * 1e9  # ns
    t0 = t[-1] / 2
    sigma = fwhm_ns / (2 * np.sqrt(2 * np.log(2)))
    return peak_power * np.exp(-0.5 * ((t - t0) / sigma) ** 2)
