"""Object-oriented PID controllers, multi-joint arm dynamics, and auto-tuning."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from kinematics import Articulated3DOFArm, Planar2DOFArm, RobotArm


@dataclass(frozen=True)
class ControlOutput:
    """Detailed output of one controller step."""

    total: float
    p_term: float
    i_term: float
    d_term: float
    ff_term: float = 0.0
    saturated: bool = False


class Controller(ABC):
    """Abstract base class for single-joint feedback controllers."""

    @abstractmethod
    def reset(self) -> None:
        """Reset any internal controller state."""

    @abstractmethod
    def compute(self, setpoint: float, measurement: float, feedforward: float = 0.0) -> ControlOutput:
        """Compute control effort for one timestep."""


@dataclass
class PIDController(Controller):
    """Discrete PID controller with anti-windup and derivative low-pass filter.

    Practical improvements over a naive textbook PID:
    * Derivative acts on the measurement rather than error (avoids derivative kick).
    * Optional first-order low-pass filter on the derivative term (limits noise amplification).
    * Conditional integration anti-windup when the actuator saturates.
    """

    kp: float
    ki: float
    kd: float
    dt: float
    output_limit: float = float("inf")
    integral_limit: Optional[float] = None
    derivative_filter_tau: float = 0.0

    _integral: float = field(default=0.0, init=False, repr=False)
    _prev_measurement: Optional[float] = field(default=None, init=False, repr=False)
    _filtered_d_meas: float = field(default=0.0, init=False, repr=False)

    def reset(self) -> None:
        self._integral = 0.0
        self._prev_measurement = None
        self._filtered_d_meas = 0.0

    def compute(self, setpoint: float, measurement: float, feedforward: float = 0.0) -> ControlOutput:
        error = setpoint - measurement

        if self._prev_measurement is None:
            raw_d_meas = 0.0
            self._filtered_d_meas = 0.0
        else:
            raw_d_meas = (measurement - self._prev_measurement) / self.dt
            if self.derivative_filter_tau > 0.0:
                alpha = self.dt / (self.derivative_filter_tau + self.dt)
                self._filtered_d_meas = alpha * raw_d_meas + (1.0 - alpha) * self._filtered_d_meas
            else:
                self._filtered_d_meas = raw_d_meas
        self._prev_measurement = measurement

        p_term = self.kp * error
        d_term = -self.kd * self._filtered_d_meas

        candidate_integral = self._integral + error * self.dt
        if self.integral_limit is not None:
            candidate_integral = max(-self.integral_limit, min(self.integral_limit, candidate_integral))

        i_term = self.ki * candidate_integral
        unsaturated = p_term + i_term + d_term + feedforward
        output = max(-self.output_limit, min(self.output_limit, unsaturated))

        saturated = output != unsaturated
        if not (saturated and error * unsaturated > 0.0):
            self._integral = candidate_integral
        else:
            i_term = self.ki * self._integral

        return ControlOutput(
            total=output,
            p_term=p_term,
            i_term=i_term,
            d_term=d_term,
            ff_term=feedforward,
            saturated=saturated,
        )


class FeedforwardPIDController(PIDController):
    """PID controller that adds an explicit model-based feedforward torque."""

    def compute(self, setpoint: float, measurement: float, feedforward: float = 0.0) -> ControlOutput:
        return super().compute(setpoint=setpoint, measurement=measurement, feedforward=feedforward)


# Backward-compatible PID alias with .update()
@dataclass
class PID(PIDController):
    """Backward-compatible wrapper exposing update(setpoint, measurement) -> float."""

    def update(self, setpoint: float, measurement: float) -> float:
        return self.compute(setpoint, measurement).total


@dataclass(frozen=True)
class JointParams:
    """Controller and mechanical parameters for a single joint."""

    kp: float = 20.0
    ki: float = 0.5
    kd: float = 2.0
    inertia: float = 0.05
    damping: float = 0.1
    torque_limit: float = 8.0
    derivative_filter_tau: float = 0.01


@dataclass(frozen=True)
class ArmPhysicsConfig:
    """Rigid-body physics, sensor noise, and constraint settings."""

    gravity: float = 9.81
    link1_mass: float = 1.2
    link2_mass: float = 0.8
    gravity_compensation: bool = False
    coupled_inertia: bool = True
    disturbance_torque: float = 0.0
    encoder_noise_std: float = 0.0
    enforce_joint_limits: bool = True
    noise_seed: int = 42


@dataclass
class SimResult:
    """Single-joint simulation result (used by step_metrics and legacy callers)."""

    t: np.ndarray
    theta: np.ndarray
    omega: np.ndarray
    torque: np.ndarray
    target: float
    theta0: float
    p_term: Optional[np.ndarray] = None
    i_term: Optional[np.ndarray] = None
    d_term: Optional[np.ndarray] = None
    ff_term: Optional[np.ndarray] = None


@dataclass
class ArmSimResult:
    """Full multi-DOF arm simulation result including PID decomposition."""

    t: np.ndarray
    theta: np.ndarray          # (dof, n)
    omega: np.ndarray          # (dof, n)
    measured_theta: np.ndarray # (dof, n)
    target_theta: np.ndarray   # (dof, n)
    torque: np.ndarray         # (dof, n)
    p_term: np.ndarray         # (dof, n)
    i_term: np.ndarray         # (dof, n)
    d_term: np.ndarray         # (dof, n)
    ff_term: np.ndarray        # (dof, n)
    gravity_torque: np.ndarray # (dof, n)
    elbow_pos: Tuple[np.ndarray, ...]
    end_pos: Tuple[np.ndarray, ...]
    target_pos: Optional[np.ndarray] = None # (dim, n)

    def joint_result(self, idx: int) -> SimResult:
        return SimResult(
            t=self.t,
            theta=self.theta[idx],
            omega=self.omega[idx],
            torque=self.torque[idx],
            target=float(self.target_theta[idx, -1]),
            theta0=float(self.theta[idx, 0]),
            p_term=self.p_term[idx],
            i_term=self.i_term[idx],
            d_term=self.d_term[idx],
            ff_term=self.ff_term[idx],
        )


def auto_tune_pid(
    inertia: float,
    damping: float,
    settling_time: float = 0.8,
    damping_ratio: float = 1.0,
    include_integral: bool = True,
) -> Tuple[float, float, float]:
    """Compute (kp, ki, kd) via second-order pole placement for a joint.

    Models J * theta'' + (b + Kd) * theta' + Kp * theta = Kp * target.
    """
    settling_time = max(0.15, float(settling_time))
    damping_ratio = max(0.3, float(damping_ratio))
    wn = 5.8 / (damping_ratio * settling_time)
    kp = 2.0 * inertia * wn * wn
    kd = max(0.0, 2.0 * damping_ratio * float(np.sqrt(inertia * kp)) - damping)
    ki = 0.025 * kp / settling_time if include_integral else 0.0
    return round(kp, 2), round(ki, 2), round(kd, 2)


class ArmSimulator:
    """Multi-joint dynamic simulator for 2-DOF planar and 3-DOF articulated arms."""

    def __init__(
        self,
        arm: RobotArm,
        joint_params: Sequence[JointParams],
        physics: ArmPhysicsConfig,
        dt: float = 0.002,
    ) -> None:
        if len(joint_params) != arm.dof:
            raise ValueError(f"Expected {arm.dof} JointParams, got {len(joint_params)}.")
        self.arm = arm
        self.joint_params = tuple(joint_params)
        self.physics = physics
        self.dt = float(dt)

    def _effective_inertias(self, angles: Sequence[float]) -> np.ndarray:
        j_base = np.array([jp.inertia for jp in self.joint_params], dtype=float)
        if not self.physics.coupled_inertia:
            return j_base

        m1 = self.physics.link1_mass
        m2 = self.physics.link2_mass
        l1 = self.arm.l1
        l2 = self.arm.l2

        if isinstance(self.arm, Planar2DOFArm):
            t2 = float(angles[1])
            j_eff0 = j_base[0] + m1 * (l1 * l1 / 3.0) + m2 * (l1 * l1 + l2 * l2 / 3.0 + l1 * l2 * np.cos(t2))
            j_eff1 = j_base[1] + m2 * (l2 * l2 / 3.0)
            return np.array([max(1e-4, j_eff0), max(1e-4, j_eff1)], dtype=float)

        if isinstance(self.arm, Articulated3DOFArm):
            t1, t2 = float(angles[1]), float(angles[2])
            d_sh = self.arm.shoulder_offset
            r_c1 = 0.5 * l1 * np.cos(t1)
            r_c2 = l1 * np.cos(t1) + 0.5 * l2 * np.cos(t1 + t2)
            j_eff0 = j_base[0] + m1 * (d_sh * d_sh + r_c1 * r_c1) + m2 * (d_sh * d_sh + r_c2 * r_c2)
            j_eff1 = j_base[1] + m1 * (l1 * l1 / 3.0) + m2 * (l1 * l1 + l2 * l2 / 3.0 + l1 * l2 * np.cos(t2))
            j_eff2 = j_base[2] + m2 * (l2 * l2 / 3.0)
            return np.array([max(1e-4, j_eff0), max(1e-4, j_eff1), max(1e-4, j_eff2)], dtype=float)

        return j_base

    def _gravity_torques(self, angles: Sequence[float]) -> np.ndarray:
        if isinstance(self.arm, Planar2DOFArm) or self.physics.gravity == 0.0:
            return np.zeros(self.arm.dof, dtype=float)

        if isinstance(self.arm, Articulated3DOFArm):
            g = self.physics.gravity
            m1 = self.physics.link1_mass
            m2 = self.physics.link2_mass
            l1 = self.arm.l1
            l2 = self.arm.l2
            t1, t2 = float(angles[1]), float(angles[2])
            tau_g2 = m2 * (0.5 * l2) * g * np.cos(t1 + t2)
            tau_g1 = (m1 * (0.5 * l1) + m2 * l1) * g * np.cos(t1) + tau_g2
            return np.array([0.0, tau_g1, tau_g2], dtype=float)

        return np.zeros(self.arm.dof, dtype=float)

    def run(
        self,
        target_trajectory: np.ndarray,
        initial_angles: Optional[Sequence[float]] = None,
        initial_velocities: Optional[Sequence[float]] = None,
        target_cartesian: Optional[np.ndarray] = None,
    ) -> ArmSimResult:
        """Simulate the arm tracking ``target_trajectory`` of shape (dof, n_steps)."""
        target_arr = np.asarray(target_trajectory, dtype=float)
        if target_arr.ndim == 1:
            target_arr = target_arr[:, np.newaxis]
        dof, n = target_arr.shape
        if dof != self.arm.dof:
            raise ValueError(f"Expected trajectory for {self.arm.dof} joints, got {dof}.")

        t = np.arange(n, dtype=float) * self.dt
        theta = np.zeros((dof, n), dtype=float)
        omega = np.zeros((dof, n), dtype=float)
        measured_theta = np.zeros((dof, n), dtype=float)
        torque = np.zeros((dof, n), dtype=float)
        p_term = np.zeros((dof, n), dtype=float)
        i_term = np.zeros((dof, n), dtype=float)
        d_term = np.zeros((dof, n), dtype=float)
        ff_term = np.zeros((dof, n), dtype=float)
        grav_arr = np.zeros((dof, n), dtype=float)

        controllers: List[Controller] = []
        for jp in self.joint_params:
            cls = FeedforwardPIDController if self.physics.gravity_compensation else PIDController
            controllers.append(
                cls(
                    kp=jp.kp,
                    ki=jp.ki,
                    kd=jp.kd,
                    dt=self.dt,
                    output_limit=jp.torque_limit,
                    derivative_filter_tau=jp.derivative_filter_tau,
                )
            )

        th = np.zeros(dof, dtype=float) if initial_angles is None else np.array(initial_angles, dtype=float)
        om = np.zeros(dof, dtype=float) if initial_velocities is None else np.array(initial_velocities, dtype=float)
        rng = np.random.default_rng(self.physics.noise_seed)

        for k in range(n):
            noise = rng.normal(0.0, self.physics.encoder_noise_std, size=dof) if self.physics.encoder_noise_std > 0 else 0.0
            meas = th + noise
            measured_theta[:, k] = meas

            tau_g = self._gravity_torques(th)
            grav_arr[:, k] = tau_g
            j_eff = self._effective_inertias(th)

            for j in range(dof):
                ff = float(tau_g[j]) if self.physics.gravity_compensation else 0.0
                ctrl_out = controllers[j].compute(float(target_arr[j, k]), float(meas[j]), feedforward=ff)

                tau_motor = ctrl_out.total
                alpha = (
                    tau_motor
                    + self.physics.disturbance_torque
                    - tau_g[j]
                    - self.joint_params[j].damping * om[j]
                ) / j_eff[j]

                om[j] += alpha * self.dt
                th[j] += om[j] * self.dt

                if self.physics.enforce_joint_limits:
                    limit = self.arm.joint_limits[j]
                    clamped = limit.clamp(float(th[j]))
                    if clamped != th[j]:
                        th[j] = clamped
                        om[j] = 0.0

                theta[j, k] = th[j]
                omega[j, k] = om[j]
                torque[j, k] = tau_motor
                p_term[j, k] = ctrl_out.p_term
                i_term[j, k] = ctrl_out.i_term
                d_term[j, k] = ctrl_out.d_term
                ff_term[j, k] = ctrl_out.ff_term

        elbow_pos, end_pos = self.arm.forward_kinematics(*[theta[j] for j in range(dof)])
        return ArmSimResult(
            t=t,
            theta=theta,
            omega=omega,
            measured_theta=measured_theta,
            target_theta=target_arr,
            torque=torque,
            p_term=p_term,
            i_term=i_term,
            d_term=d_term,
            ff_term=ff_term,
            gravity_torque=grav_arr,
            elbow_pos=elbow_pos,
            end_pos=end_pos,
            target_pos=target_cartesian,
        )


def simulate_joint(
    target: float,
    kp: float,
    ki: float,
    kd: float,
    inertia: float = 0.05,
    damping: float = 0.1,
    torque_limit: float = 5.0,
    duration: float = 3.0,
    dt: float = 0.002,
    theta0: float = 0.0,
    omega0: float = 0.0,
    disturbance: float = 0.0,
    derivative_filter_tau: float = 0.0,
) -> SimResult:
    """Simulate one isolated joint driven by a PID controller toward ``target`` (rad)."""
    n = int(round(duration / dt))
    t = np.arange(n) * dt
    theta = np.zeros(n)
    omega = np.zeros(n)
    torque = np.zeros(n)
    p_arr = np.zeros(n)
    i_arr = np.zeros(n)
    d_arr = np.zeros(n)

    pid = PIDController(
        kp=kp,
        ki=ki,
        kd=kd,
        dt=dt,
        output_limit=torque_limit,
        derivative_filter_tau=derivative_filter_tau,
    )
    th, om = theta0, omega0

    for idx in range(n):
        out = pid.compute(target, th)
        alpha = (out.total + disturbance - damping * om) / inertia
        om += alpha * dt
        th += om * dt
        theta[idx], omega[idx], torque[idx] = th, om, out.total
        p_arr[idx], i_arr[idx], d_arr[idx] = out.p_term, out.i_term, out.d_term

    return SimResult(t, theta, omega, torque, target, theta0, p_arr, i_arr, d_arr)


def step_metrics(res: SimResult, band: float = 0.02) -> Dict[str, Optional[float]]:
    """Classic step-response metrics, or None where they cannot be computed."""
    step = res.target - res.theta0
    out: Dict[str, Optional[float]] = {
        "overshoot_pct": None,
        "rise_time": None,
        "settling_time": None,
        "steady_error": float(abs(res.target - res.theta[-1])),
    }
    if abs(step) < 1e-9:
        return out

    y = (res.theta - res.theta0) / step
    t = res.t

    out["overshoot_pct"] = float(max(0.0, y.max() - 1.0) * 100.0)

    above10 = np.where(y >= 0.1)[0]
    above90 = np.where(y >= 0.9)[0]
    if len(above10) and len(above90):
        out["rise_time"] = float(t[above90[0]] - t[above10[0]])

    outside = np.where(np.abs(y - 1.0) > band)[0]
    if len(outside) == 0:
        out["settling_time"] = 0.0
    elif outside[-1] < len(t) - 1:
        out["settling_time"] = float(t[outside[-1] + 1])

    return out


def simulate_joint_motion(
    start_angle: float,
    target_angle: float,
    kp: float,
    ki: float,
    kd: float,
    inertia: float = 0.5,
    damping: float = 0.1,
    torque_limit: float = 100.0,
    duration: float = 4.0,
    dt: float = 0.002,
) -> Dict[str, np.ndarray]:
    """Convenience wrapper: angles in radians in, plot-ready arrays (degrees) out."""
    res = simulate_joint(
        target_angle,
        kp,
        ki,
        kd,
        inertia=inertia,
        damping=damping,
        torque_limit=torque_limit,
        duration=duration,
        dt=dt,
        theta0=start_angle,
    )
    return {
        "time": res.t,
        "angle_deg": np.degrees(res.theta),
        "target_deg": np.full_like(res.t, np.degrees(target_angle)),
        "torque": res.torque,
    }


if __name__ == "__main__":
    res = simulate_joint(target=1.0, kp=20, ki=0.5, kd=2.5)
    print({k: (None if v is None else round(v, 4)) for k, v in step_metrics(res).items()})
