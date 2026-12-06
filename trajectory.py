"""Trajectory planning for user-defined 2-DOF and 3-DOF robotic arm paths."""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

from kinematics import RobotArm


@dataclass(frozen=True)
class TrajectoryPlan:
    """Generated joint-space and Cartesian reference trajectory."""

    t: np.ndarray
    target_theta: np.ndarray        # shape (dof, n)
    target_cartesian: np.ndarray    # shape (dim, n)
    waypoints: np.ndarray           # shape (num_waypoints, dim)
    errors: Tuple[str, ...] = ()
    warnings: Tuple[str, ...] = ()

    @property
    def is_valid(self) -> bool:
        return len(self.errors) == 0


def minimum_jerk_scalar(tau: np.ndarray) -> np.ndarray:
    """5th-order minimum-jerk scaling s(tau) in [0, 1] for tau in [0, 1]."""
    u = np.clip(tau, 0.0, 1.0)
    return 10.0 * u**3 - 15.0 * u**4 + 6.0 * u**5


def trapezoidal_scalar(tau: np.ndarray, accel_frac: float = 0.25) -> np.ndarray:
    """Symmetric trapezoidal velocity profile position scaling s(tau) in [0, 1]."""
    u = np.clip(tau, 0.0, 1.0)
    a = min(0.49, max(0.05, float(accel_frac)))
    v_peak = 1.0 / (1.0 - a)
    out = np.empty_like(u)
    m1 = u < a
    m2 = (u >= a) & (u <= 1.0 - a)
    m3 = u > 1.0 - a
    out[m1] = 0.5 * (v_peak / a) * (u[m1] ** 2)
    out[m2] = 0.5 * v_peak * a + v_peak * (u[m2] - a)
    rem = 1.0 - u[m3]
    out[m3] = 1.0 - 0.5 * (v_peak / a) * (rem**2)
    return np.clip(out, 0.0, 1.0)


def _profile_curve(tau: np.ndarray, profile: str) -> np.ndarray:
    if profile == "Minimum-Jerk":
        return minimum_jerk_scalar(tau)
    if profile == "Trapezoidal":
        return trapezoidal_scalar(tau)
    return np.clip(tau, 0.0, 1.0)


def parse_custom_waypoints(text: str, dim: int) -> Tuple[Optional[np.ndarray], Optional[str]]:
    """Parse newline-separated coordinates 'x, y' or 'x, y, z'."""
    rows: List[List[float]] = []
    for line_no, raw in enumerate(text.strip().splitlines(), start=1):
        cleaned = raw.strip()
        if not cleaned or cleaned.startswith("#"):
            continue
        parts = [p.strip() for p in cleaned.split(",")]
        # Skip optional CSV header row such as "x, y, z"
        if line_no == 1 and all(p.lower() in ("x", "y", "z", "x (m)", "y (m)", "z (m)") for p in parts):
            continue
        if len(parts) != dim:
            return None, f"Line {line_no}: expected {dim} comma-separated numbers, got {len(parts)}."
        try:
            rows.append([float(p) for p in parts])
        except ValueError:
            return None, f"Line {line_no}: invalid numeric value in '{cleaned}'."
    if not rows:
        return None, "Please enter at least one valid waypoint."
    return np.array(rows, dtype=float), None


def validate_waypoints(
    arm: RobotArm,
    waypoints: Sequence[Sequence[float]],
    elbow_up: bool = True,
    enforce_limits: bool = True,
    enforce_floor: bool = True,
    initial_angles: Optional[Sequence[float]] = None,
) -> List[str]:
    """Return a status string ('Valid' or error description) for each waypoint."""
    statuses: List[str] = []
    prev = tuple(float(a) for a in initial_angles) if initial_angles is not None else (0.0,) * arm.dof
    for pt in waypoints:
        sol = arm.inverse_kinematics(*pt, elbow_up=elbow_up, current_angles=prev)
        chk = arm.validate_pose(pt, sol, enforce_limits=enforce_limits, enforce_floor=enforce_floor)
        if not chk.reachable or sol is None:
            statuses.append("Out of workspace")
        elif not chk.within_limits:
            statuses.append("; ".join(chk.limit_violations))
        elif not chk.floor_clear:
            statuses.append("Floor collision (z < 0)")
        elif chk.singularity_warnings:
            statuses.append("Valid (near singularity)")
            prev = sol
        else:
            statuses.append("Valid")
            prev = sol
    return statuses


class TrajectoryGenerator:
    """Builds joint-space reference arrays for single targets or multi-waypoint paths."""

    def __init__(
        self,
        arm: RobotArm,
        dt: float = 0.002,
        duration: float = 3.0,
        elbow_up: bool = True,
        enforce_limits: bool = True,
        enforce_floor: bool = True,
    ) -> None:
        self.arm = arm
        self.dt = float(dt)
        self.duration = float(duration)
        self.elbow_up = elbow_up
        self.enforce_limits = enforce_limits
        self.enforce_floor = enforce_floor

    def build_single_target(
        self,
        target_coords: Sequence[float],
        initial_angles: Sequence[float],
        profile: str = "Step",
    ) -> TrajectoryPlan:
        n = max(2, int(round(self.duration / self.dt)))
        t = np.arange(n, dtype=float) * self.dt
        dim = len(target_coords)
        waypoints = np.array([list(target_coords)], dtype=float)

        sol = self.arm.inverse_kinematics(
            *target_coords, elbow_up=self.elbow_up, current_angles=initial_angles
        )
        check = self.arm.validate_pose(
            target_coords,
            sol,
            enforce_limits=self.enforce_limits,
            enforce_floor=self.enforce_floor,
        )

        errors: List[str] = []
        if not check.reachable or sol is None:
            r_min, r_max = self.arm.workspace_limits()
            errors.append(
                f"Target {tuple(round(v, 3) for v in target_coords)} is outside the workspace "
                f"({r_min:.2f} m to {r_max:.2f} m)."
            )
            return TrajectoryPlan(
                t=t,
                target_theta=np.zeros((self.arm.dof, n)),
                target_cartesian=np.zeros((dim, n)),
                waypoints=waypoints,
                errors=tuple(errors),
            )

        if not check.within_limits:
            errors.extend(check.limit_violations)
        if not check.floor_clear:
            errors.append("Target causes the elbow or end-effector to collide with the floor (z < 0).")

        goal_arr = np.array(sol, dtype=float)
        init_arr = np.array(initial_angles, dtype=float)

        if profile == "Step":
            target_theta = np.repeat(goal_arr[:, np.newaxis], n, axis=1)
        else:
            s = _profile_curve(t / max(t[-1], 1e-9), profile)
            target_theta = init_arr[:, np.newaxis] + (goal_arr - init_arr)[:, np.newaxis] * s[np.newaxis, :]

        _, end_traj = self.arm.forward_kinematics(*[target_theta[j] for j in range(self.arm.dof)])
        target_cartesian = np.vstack([np.asarray(c, dtype=float) for c in end_traj])
        if profile == "Step":
            target_cartesian = np.repeat(np.array(target_coords, dtype=float)[:, np.newaxis], n, axis=1)

        return TrajectoryPlan(
            t=t,
            target_theta=target_theta,
            target_cartesian=target_cartesian,
            waypoints=waypoints,
            errors=tuple(errors),
            warnings=check.singularity_warnings,
        )

    def build_waypoint_path(
        self,
        waypoints: np.ndarray,
        initial_angles: Sequence[float],
        profile: str = "Minimum-Jerk",
        continuous_curve: bool = False,
    ) -> TrajectoryPlan:
        """Build a multi-waypoint Cartesian path with continuous shortest-angle IK."""
        n = max(2, int(round(self.duration / self.dt)))
        t = np.arange(n, dtype=float) * self.dt
        wps = np.asarray(waypoints, dtype=float)
        dim = wps.shape[1]

        errors: List[str] = []
        warnings_set = set()
        prev = tuple(float(a) for a in initial_angles)

        # Validate discrete waypoints first
        wp_angles: List[np.ndarray] = []
        for idx, pt in enumerate(wps):
            sol = self.arm.inverse_kinematics(*pt, elbow_up=self.elbow_up, current_angles=prev)
            chk = self.arm.validate_pose(
                pt, sol, enforce_limits=self.enforce_limits, enforce_floor=self.enforce_floor
            )
            if not chk.reachable or sol is None:
                errors.append(f"Waypoint {idx + 1} {tuple(np.round(pt, 3))} is unreachable.")
                break
            if not chk.within_limits:
                errors.append(f"Waypoint {idx + 1}: " + "; ".join(chk.limit_violations))
                break
            if not chk.floor_clear:
                errors.append(f"Waypoint {idx + 1} collides with the floor (z < 0).")
                break
            for w in chk.singularity_warnings:
                warnings_set.add(w)
            wp_angles.append(np.array(sol, dtype=float))
            prev = sol

        if errors:
            return TrajectoryPlan(
                t=t,
                target_theta=np.zeros((self.arm.dof, n)),
                target_cartesian=np.zeros((dim, n)),
                waypoints=wps,
                errors=tuple(errors),
            )

        if continuous_curve and len(wps) >= 2:
            # Interpolate smoothly along the user polyline in Cartesian space from initial pose
            _, start_end = self.arm.forward_kinematics(*initial_angles)
            start_pt = np.array([float(c) for c in start_end], dtype=float)
            full_pts = np.vstack([start_pt, wps])

            tau = t / max(t[-1], 1e-9)
            s = tau if profile == "Step" else _profile_curve(tau, profile)
            u_wp = np.linspace(0.0, 1.0, len(full_pts))
            cart_traj = np.vstack([np.interp(s, u_wp, full_pts[:, d]) for d in range(dim)])
            target_theta = np.zeros((self.arm.dof, n), dtype=float)
            curr = tuple(float(a) for a in initial_angles)
            for k in range(n):
                pt = cart_traj[:, k]
                sol = self.arm.inverse_kinematics(*pt, elbow_up=self.elbow_up, current_angles=curr)
                if sol is None:
                    errors.append(f"Path sample at t={t[k]:.2f}s became unreachable.")
                    break
                chk = self.arm.validate_pose(
                    pt, sol, enforce_limits=self.enforce_limits, enforce_floor=self.enforce_floor
                )
                if not chk.within_limits:
                    errors.append(f"Path sample at t={t[k]:.2f}s: " + "; ".join(chk.limit_violations))
                    break
                if not chk.floor_clear:
                    errors.append(f"Path sample at t={t[k]:.2f}s collides with the floor (z < 0).")
                    break
                target_theta[:, k] = sol
                curr = sol
        else:
            # Piecewise path from initial_angles through each waypoint
            all_angles = [np.array(initial_angles, dtype=float)] + wp_angles
            num_segs = len(all_angles) - 1
            target_theta = np.zeros((self.arm.dof, n), dtype=float)
            cart_traj = np.zeros((dim, n), dtype=float)

            for k in range(n):
                frac = (k / max(n - 1, 1)) * num_segs
                seg_idx = min(int(frac), num_segs - 1)
                local_tau = frac - seg_idx
                if profile == "Step":
                    q = all_angles[seg_idx + 1]
                else:
                    s_val = float(_profile_curve(np.array([local_tau]), profile)[0])
                    q = all_angles[seg_idx] + (all_angles[seg_idx + 1] - all_angles[seg_idx]) * s_val
                target_theta[:, k] = q

            _, end_traj = self.arm.forward_kinematics(*[target_theta[j] for j in range(self.arm.dof)])
            cart_traj = np.vstack([np.asarray(c, dtype=float) for c in end_traj])

        return TrajectoryPlan(
            t=t,
            target_theta=target_theta,
            target_cartesian=cart_traj,
            waypoints=wps,
            errors=tuple(errors),
            warnings=tuple(sorted(warnings_set)),
        )
