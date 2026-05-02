"""
MOPA Simulator – Physical Parameters
=====================================
2차년도 Two_wavelength_Simulator 코드를 기반으로 단일 파장(1064 nm) 정리.
dataclass 로 분리해 나중에 GUI TextField 값을 직접 주입 가능하도록 설계.

파라미터 값 출처:
  - Q-switch  : Variable_definition.java (2차년도)
  - Amplifier : Variable_definition.java amp_init_* 필드 (2차년도)
"""

from dataclasses import dataclass, field
import numpy as np


# ─────────────────────────────────────────────────────────────────────────────
# Q-Switched Fiber Laser Parameters
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class QSwitchParams:
    # ── 광섬유 물성 ──────────────────────────────────────────────────────────
    n: float = 1.45                 # 굴절률
    fiber_L: float = 5.0            # [m] 광섬유 길이
    dx_num: int = 240               # 공간 격자 수  (Δz = fiber_L/dx_num)

    # ── 파장 ────────────────────────────────────────────────────────────────
    lambda_p: float = 940e-9        # [m] 펌프 파장
    lambda_s: float = 1064e-9       # [m] 신호 파장 (1064 nm 고정)

    # ── 흡수/방출 단면적 [m²] (2차년도 EO 파라미터) ─────────────────────────
    sigma_ap: float = 3.30094e-25   # 펌프 흡수
    sigma_ep: float = 5.22716e-26   # 펌프 방출
    sigma_as: float = 5.52004e-27   # 신호 흡수
    sigma_es: float = 3.27279e-25   # 신호 유도방출

    # ── 광섬유 손실 [1/m] ────────────────────────────────────────────────────
    alpha_p: float = 3e-3
    alpha_s: float = 5e-3

    # ── 레이저 매질 ──────────────────────────────────────────────────────────
    lifetime: float = 1e-3          # [s] 상위 준위 수명 τ (1 ms)
    delta_lambda_s: float = 20e-9   # [m] ASE 스펙트럼 폭
    gamma_s: float = 0.75           # 신호-코어 중첩 인자
    gamma_p: float = 0.0016         # 펌프-코어 중첩 인자 (단일클래드)
    N_total: float = 4e25           # [m⁻³] 전체 도핑 이온 밀도

    # ── 코어 형상 ────────────────────────────────────────────────────────────
    R_co: float = 8e-6              # [m] 코어 반경
    h: float = 6.34e-34             # [J·s] 플랑크 상수 (원본 코드 값 유지)

    # ── 공진기 ───────────────────────────────────────────────────────────────
    R1: float = 0.04                # 출력 커플러 반사율 (4 %)
    R2: float = 0.4                 # Q-switch 거울 최대 반사율 (40 %)
    pump_power: float = 25.0        # [W] 펌프 입력 파워

    # ── Q-switch 타이밍 (물리 단위) ─────────────────────────────────────────
    # 스텝 수는 delta_t 로부터 자동 계산되는 property (아래)
    prf: float = 1_000.0            # [Hz]  펄스 반복률 (1 kHz ~ 100 kHz)
    rising_ns: float = 300.0        # [ns]  Q-switch 상승 시간
    falling_ns: float = 30.0        # [ns]  Q-switch 하강 시간
    switch_on_ns: float = 10_000.0  # [ns]  Q-switch 열려 있는 시간 (10 µs)
    save_ns: float = 1_000.0        # [ns]  출력 펄스 저장 시간 창 (1 µs)
    pulse_count: int = 10           # 시뮬레이션 반복 주기 수

    # ── 수렴 제어 ────────────────────────────────────────────────────────────
    iterative_num: int = 50         # 정상상태 반복 최대 횟수
    error_tol: float = 1e-4         # 수렴 오차 기준

    # ── 파생 물성 (읽기 전용 프로퍼티) ──────────────────────────────────────
    @property
    def c(self) -> float:
        return 3e8

    @property
    def delta_x(self) -> float:
        return self.fiber_L / self.dx_num

    @property
    def delta_t(self) -> float:
        return self.delta_x / (self.c / self.n)

    @property
    def A_co(self) -> float:
        return np.pi * self.R_co ** 2

    @property
    def v_p(self) -> float:
        return (self.c / self.lambda_p) / self.n

    @property
    def v_s(self) -> float:
        return (self.c / self.lambda_s) / self.n

    @property
    def A21(self) -> float:
        return 1.0 / self.lifetime

    @property
    def G(self) -> float:
        """
        시간 도메인 전파에서 사용하는 ASE 계수.
        signal_next[j] += gamma_s * N2[j-1] * G
        = gamma_s * N2 * (sigma_es * 2 * h * c² * delta_lambda / lambda³)
        원본: G = sigma_es*2*h*c²*delta_lambda / (lambda³ * delta_x)
              → 곱해질 때 delta_x 가 분모에 있으므로 최종적으로 dP/dz 에 해당
        """
        return (self.sigma_es * 2 * self.h * self.c ** 2 * self.delta_lambda_s
                / (self.lambda_s ** 3 * self.delta_x))

    @property
    def switch_period(self) -> int:
        """한 주기 스텝 수. PRF 로부터 자동 계산."""
        return int(1.0 / (self.prf * self.delta_t))

    @property
    def rising_time(self) -> int:
        return max(1, int(self.rising_ns * 1e-9 / self.delta_t))

    @property
    def falling_time(self) -> int:
        return max(1, int(self.falling_ns * 1e-9 / self.delta_t))

    @property
    def save_time(self) -> int:
        return max(1, int(self.save_ns * 1e-9 / self.delta_t))

    @property
    def switch_off(self) -> int:
        """Q-switch 완전히 닫히는 스텝. switch_on_ns 기반, switch_period 미만으로 클램프."""
        return min(int(self.switch_on_ns * 1e-9 / self.delta_t), self.switch_period - 1)

    @property
    def usedW(self) -> float:
        """신호 속도 방정식에서 분모로 쓰이는 에너지 스케일."""
        return self.A_co * self.h * self.v_s


# ─────────────────────────────────────────────────────────────────────────────
# Fiber Amplifier Parameters
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class AmplifierParams:
    # ── 광섬유 물성 ──────────────────────────────────────────────────────────
    n: float = 1.45
    fiber_L: float = 10.0           # [m] 증폭기 광섬유 길이
    dx_num: int = 480               # 공간 격자 수  (10 m / 480 ≈ 2.08 cm 간격)

    # ── 파장 ────────────────────────────────────────────────────────────────
    lambda_p: float = 915e-9        # [m] 증폭기 펌프 파장
    lambda_s: float = 1064e-9       # [m] 신호 파장 (QS 와 동일)

    # ── 흡수/방출 단면적 [m²] (LMA 광섬유, Yb @ 1064 nm) ─────────────────
    sigma_ap: float = 5.3051e-25    # 펌프 흡수 (915 nm 기준)
    sigma_ep: float = 2.08109e-26   # 펌프 방출
    sigma_as: float = 5.52004e-27   # 신호 흡수 (1064 nm)
    sigma_es: float = 3.27279e-25   # 신호 유도방출

    # ── 광섬유 손실 [1/m] ────────────────────────────────────────────────────
    alpha_p: float = 3e-3
    alpha_s: float = 3e-3           # LMA 는 손실이 더 낮음
    rayleigh: float = 1.2e-7        # 레일리 산란 계수 (증폭기에만 추가)

    # ── 레이저 매질 ──────────────────────────────────────────────────────────
    lifetime: float = 840e-6        # [s] 840 µs (LMA Yb 수명)
    delta_lambda_s: float = 2e-9    # [m] ASE 스펙트럼 폭 (증폭기: 더 좁게)
    gamma_s: float = 0.85           # 신호-코어 중첩 인자
    gamma_p: float = 0.01           # 펌프-클래드 중첩 인자 (클래딩 펌프)
    N_total: float = 6e25           # [m⁻³] 전체 도핑 이온 밀도 (더 높음)

    # ── 코어 형상 (LMA: 면적 직접 지정) ─────────────────────────────────────
    fiber_area: float = 3e-10       # [m²] 코어 단면적
    h: float = 6.34e-34             # [J·s]

    # ── 펌프 ────────────────────────────────────────────────────────────────
    pump_power: float = 40.0        # [W]

    # ── 증폭 시뮬레이션 제어 ────────────────────────────────────────────────
    pulse_target_count: int = 5     # 증폭할 Q-switch 펄스 수

    # ── 수렴 제어 ────────────────────────────────────────────────────────────
    iterative_num: int = 50
    error_tol: float = 1e-4

    @property
    def c(self) -> float:
        return 3e8

    @property
    def delta_x(self) -> float:
        return self.fiber_L / self.dx_num

    @property
    def delta_t(self) -> float:
        return self.delta_x / (self.c / self.n)

    @property
    def v_p(self) -> float:
        return (self.c / self.lambda_p) / self.n

    @property
    def A21(self) -> float:
        return 1.0 / self.lifetime

    @property
    def G_ase(self) -> float:
        """
        시간 도메인 ASE 계수 (증폭기 전파용).
        원본: amp_init_G_one = sigma_es*2*h*c²*delta_lambda*delta_x / lambda³
        """
        return (self.sigma_es * 2 * self.h * self.c ** 2
                * self.delta_lambda_s * self.delta_x
                / self.lambda_s ** 3)

    @property
    def usedW(self) -> float:
        return self.fiber_area * self.h * self.c

    @property
    def usedR(self) -> float:
        return self.fiber_area * self.h * self.v_p
