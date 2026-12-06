"""Object-oriented 2-DOF planar and 3-DOF articulated robotic arm kinematics.

Angle conventions
-----------------
2-DOF planar arm:
    theta1 : link 1 angle from +X axis (rad)
    theta2 : link 2 angle relative to link 1 (rad)

3-DOF articulated arm:
    theta0 : base yaw angle around +Z axis from +X (rad)
    theta1 : shoulder elevation angle from horizontal XY plane (rad)
    theta2 : elbow pitch angle relative to link 1 (rad)
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

Point = Tuple[float, float]
Point3D = Tuple[float, float, float]


def wrap_angle(angle: float) -> float:
    """Wrap an angle in radians to (-pi, pi]."""
    wrapped = (angle + math.pi) % (2.0 * math.pi) - math.pi
    if wrapped <= -math.pi:
        wrapped += 2.0 * math.pi
    return wrapped


def shortest_angular_target(current: float, target: float) -> float:
    """Return an equivalent target angle closest to ``current`` (radians)."""
    return current + wrap_angle(target - current)


@dataclass(frozen=True)
class JointLimit:
    """Mechanical angle bounds for a single revolute joint (radians)."""

    name: str
    min_rad: float
    max_rad: float

    def contains(self, angle: float, tol: float = 1e-9) -> bool:
        return self.min_rad - tol <= angle <= self.max_rad + tol

    def clamp(self, angle: float) -> float:
        return max(self.min_rad, min(self.max_rad, angle))


@dataclass(frozen=True)
class KinematicsCheck:
    """Validation result for a target pose or joint configuration."""

    reachable: bool
    within_limits: bool
    floor_clear: bool
    limit_violations: Tuple[str, ...] = ()
    singularity_warnings: Tuple[str, ...] = ()

    @property
    def is_valid(self) -> bool:
        return self.reachable and self.within_limits and self.floor_clear


class RobotArm(ABC):
    """Abstract base class for serial 2-link robotic manipulators."""

    def __init__(
        self,
        l1: float,
        l2: float,
        joint_limits: Sequence[JointLimit],
        floor_z: Optional[float] = None,
    ) -> None:
        if l1 <= 0 or l2 <= 0:
            raise ValueError("Link lengths l1 and l2 must be positive.")
        self.l1 = float(l1)
        self.l2 = float(l2)
        self.joint_limits = tuple(joint_limits)
        self.floor_z = floor_z

    @property
    @abstractmethod
    def dof(self) -> int:
        """Number of degrees of freedom."""

    @property
    @abstractmethod
    def joint_names(self) -> Tuple[str, ...]:
        """Human-readable names of each joint."""

    def workspace_limits(self) -> Tuple[float, float]:
        """Return (min_reach, max_reach) from the shoulder pivot."""
        return abs(self.l1 - self.l2), self.l1 + self.l2

    @abstractmethod
    def is_reachable(self, *coords: float) -> bool:
        """Return True if Cartesian coordinates lie inside the arm workspace."""

    @abstractmethod
    def forward_kinematics(self, *angles):
        """Return (elbow_coords, end_effector_coords) for scalars or arrays."""

    @abstractmethod
    def inverse_kinematics(
        self,
        *coords: float,
        elbow_up: bool = True,
        current_angles: Optional[Sequence[float]] = None,
    ) -> Optional[Tuple[float, ...]]:
        """Return joint angles (rad) placing the end-effector at coords, or None."""

    @abstractmethod
    def singularity_warnings(self, angles: Sequence[float]) -> Tuple[str, ...]:
        """Return descriptions of any near-singular configurations."""

    def within_joint_limits(self, angles: Sequence[float]) -> Tuple[bool, Tuple[str, ...]]:
        violations: List[str] = []
        for limit, theta in zip(self.joint_limits, angles):
            if not limit.contains(float(theta)):
                violations.append(
                    f"{limit.name} ({math.degrees(theta):.1f} deg) outside "
                    f"[{math.degrees(limit.min_rad):.0f}, {math.degrees(limit.max_rad):.0f}] deg"
                )
        return len(violations) == 0, tuple(violations)

    def check_floor_clearance(self, angles: Sequence[float]) -> bool:
        """Return True when the arm stays above floor_z (if configured)."""
        if self.floor_z is None:
            return True
        elbow, end = self.forward_kinematics(*angles)
        if len(elbow) < 3:
            return True
        return float(elbow[2]) >= self.floor_z - 1e-6 and float(end[2]) >= self.floor_z - 1e-6

    def validate_pose(
        self,
        coords: Sequence[float],
        angles: Optional[Sequence[float]],
        enforce_limits: bool = True,
        enforce_floor: bool = True,
    ) -> KinematicsCheck:
        reachable = self.is_reachable(*coords) and angles is not None
        if angles is None:
            return KinematicsCheck(
                reachable=False,
                within_limits=False,
                floor_clear=False,
            )
        ok_limits, violations = self.within_joint_limits(angles)
        floor_ok = self.check_floor_clearance(angles)
        warnings = self.singularity_warnings(angles)
        return KinematicsCheck(
            reachable=reachable,
            within_limits=ok_limits if enforce_limits else True,
            floor_clear=floor_ok if enforce_floor else True,
            limit_violations=violations if enforce_limits else (),
            singularity_warnings=warnings,
        )


class Planar2DOFArm(RobotArm):
    """2-DOF planar revolute arm operating in the XY plane."""

    def __init__(
        self,
        l1: float = 0.5,
        l2: float = 0.4,
        joint_limits: Optional[Sequence[JointLimit]] = None,
    ) -> None:
        if joint_limits is None:
            joint_limits = (
                JointLimit("Shoulder (theta1)", -2.0 * math.pi, 2.0 * math.pi),
                JointLimit("Elbow (theta2)", -math.radians(165.0), math.radians(165.0)),
            )
        super().__init__(l1=l1, l2=l2, joint_limits=joint_limits, floor_z=None)

    @property
    def dof(self) -> int:
        return 2

    @property
    def joint_names(self) -> Tuple[str, ...]:
        return ("Shoulder (theta1)", "Elbow (theta2)")

    def is_reachable(self, x: float, y: float) -> bool:
        r = math.hypot(x, y)
        r_min, r_max = self.workspace_limits()
        return r_min - 1e-9 <= r <= r_max + 1e-9

    def forward_kinematics(self, theta1, theta2):
        x1 = self.l1 * np.cos(theta1)
        y1 = self.l1 * np.sin(theta1)
        x2 = x1 + self.l2 * np.cos(theta1 + theta2)
        y2 = y1 + self.l2 * np.sin(theta1 + theta2)
        return (x1, y1), (x2, y2)

    def inverse_kinematics(
        self,
        x: float,
        y: float,
        elbow_up: bool = True,
        current_angles: Optional[Sequence[float]] = None,
    ) -> Optional[Tuple[float, float]]:
        if not self.is_reachable(x, y):
            return None
        cos_t2 = (x * x + y * y - self.l1 * self.l1 - self.l2 * self.l2) / (2.0 * self.l1 * self.l2)
        cos_t2 = max(-1.0, min(1.0, cos_t2))
        sin_t2 = math.sqrt(1.0 - cos_t2 * cos_t2)
        if not elbow_up:
            sin_t2 = -sin_t2

        theta2 = math.atan2(sin_t2, cos_t2)
        theta1 = math.atan2(y, x) - math.atan2(self.l2 * sin_t2, self.l1 + self.l2 * cos_t2)
        if current_angles is not None:
            cand1 = shortest_angular_target(float(current_angles[0]), theta1)
            theta1 = cand1 if self.joint_limits[0].contains(cand1) or not self.joint_limits[0].contains(theta1) else theta1
            cand2 = shortest_angular_target(float(current_angles[1]), theta2)
            theta2 = cand2 if self.joint_limits[1].contains(cand2) or not self.joint_limits[1].contains(theta2) else theta2
        return theta1, theta2

    def singularity_warnings(self, angles: Sequence[float]) -> Tuple[str, ...]:
        theta2 = float(angles[1])
        if abs(math.sin(theta2)) < 0.06:
            return ("Near elbow singularity (arm nearly fully extended or folded).",)
        return ()


class Articulated3DOFArm(RobotArm):
    """3-DOF articulated arm (base yaw + shoulder pitch + elbow pitch)."""

    def __init__(
        self,
        l1: float = 0.5,
        l2: float = 0.4,
        base_height: float = 0.0,
        shoulder_offset: float = 0.0,
        floor_z: Optional[float] = 0.0,
        joint_limits: Optional[Sequence[JointLimit]] = None,
    ) -> None:
        if joint_limits is None:
            joint_limits = (
                JointLimit("Base Yaw (theta0)", -2.0 * math.pi, 2.0 * math.pi),
                JointLimit("Shoulder Pitch (theta1)", math.radians(-60.0), math.radians(150.0)),
                JointLimit("Elbow Pitch (theta2)", math.radians(-155.0), math.radians(155.0)),
            )
        super().__init__(l1=l1, l2=l2, joint_limits=joint_limits, floor_z=floor_z)
        self.base_height = float(base_height)
        self.shoulder_offset = float(shoulder_offset)

    @property
    def dof(self) -> int:
        return 3

    @property
    def joint_names(self) -> Tuple[str, ...]:
        return ("Base Yaw (theta0)", "Shoulder Pitch (theta1)", "Elbow Pitch (theta2)")

    def shoulder_position(self, theta0):
        """Return (x_sh, y_sh, z_sh) of the right shoulder for base yaw theta0."""
        x_sh = self.shoulder_offset * np.sin(theta0)
        y_sh = -self.shoulder_offset * np.cos(theta0)
        z_sh = np.full_like(x_sh, self.base_height, dtype=float) if isinstance(theta0, np.ndarray) else self.base_height
        return x_sh, y_sh, z_sh

    def is_reachable(self, x: float, y: float, z: float) -> bool:
        r_xy2 = x * x + y * y
        if r_xy2 < self.shoulder_offset * self.shoulder_offset - 1e-9:
            return False
        r_arm2 = max(0.0, r_xy2 - self.shoulder_offset * self.shoulder_offset)
        dz = z - self.base_height
        d = math.sqrt(r_arm2 + dz * dz)
        r_min, r_max = self.workspace_limits()
        return r_min - 1e-9 <= d <= r_max + 1e-9

    def forward_kinematics(self, theta0, theta1, theta2):
        x_sh, y_sh, _ = self.shoulder_position(theta0)
        r1 = self.l1 * np.cos(theta1)
        z1 = self.base_height + self.l1 * np.sin(theta1)
        x1 = x_sh + r1 * np.cos(theta0)
        y1 = y_sh + r1 * np.sin(theta0)

        r2 = r1 + self.l2 * np.cos(theta1 + theta2)
        z2 = z1 + self.l2 * np.sin(theta1 + theta2)
        x2 = x_sh + r2 * np.cos(theta0)
        y2 = y_sh + r2 * np.sin(theta0)
        return (x1, y1, z1), (x2, y2, z2)

    def inverse_kinematics(
        self,
        x: float,
        y: float,
        z: float,
        elbow_up: bool = True,
        current_angles: Optional[Sequence[float]] = None,
    ) -> Optional[Tuple[float, float, float]]:
        if not self.is_reachable(x, y, z):
            return None

        r_xy = math.hypot(x, y)
        r_arm = math.sqrt(max(0.0, r_xy * r_xy - self.shoulder_offset * self.shoulder_offset))
        dz = z - self.base_height
        if r_xy < 1e-9 and current_angles is not None:
            theta0 = float(current_angles[0])
        else:
            theta0 = math.atan2(y, x) + math.atan2(self.shoulder_offset, r_arm)

        cos_t2 = (r_arm * r_arm + dz * dz - self.l1 * self.l1 - self.l2 * self.l2) / (2.0 * self.l1 * self.l2)
        cos_t2 = max(-1.0, min(1.0, cos_t2))
        sin_t2 = math.sqrt(1.0 - cos_t2 * cos_t2)
        if not elbow_up:
            sin_t2 = -sin_t2

        theta2 = math.atan2(sin_t2, cos_t2)
        theta1 = math.atan2(dz, r_arm) - math.atan2(self.l2 * sin_t2, self.l1 + self.l2 * cos_t2)

        if current_angles is not None:
            for idx, (raw, lim) in enumerate(zip((theta0, theta1, theta2), self.joint_limits)):
                cand = shortest_angular_target(float(current_angles[idx]), raw)
                if idx == 0:
                    theta0 = cand if lim.contains(cand) or not lim.contains(raw) else raw
                elif idx == 1:
                    theta1 = cand if lim.contains(cand) or not lim.contains(raw) else raw
                else:
                    theta2 = cand if lim.contains(cand) or not lim.contains(raw) else raw
        return theta0, theta1, theta2

    def singularity_warnings(self, angles: Sequence[float]) -> Tuple[str, ...]:
        warnings: List[str] = []
        _, (ex, ey, _) = self.forward_kinematics(*angles)
        if math.hypot(float(ex), float(ey)) < 0.04:
            warnings.append("Near overhead singularity (end-effector directly above base axis).")
        if abs(math.sin(float(angles[2]))) < 0.06:
            warnings.append("Near elbow singularity (arm nearly fully extended or folded).")
        return tuple(warnings)


# ----------------------------------------------------------------------
# Backward-compatible functional wrappers
# ----------------------------------------------------------------------
def forward_kinematics(theta1, theta2, l1: float, l2: float):
    """Return ((x1, y1), (x2, y2)) for a 2-link planar arm."""
    return Planar2DOFArm(l1, l2).forward_kinematics(theta1, theta2)


def workspace_limits(l1: float, l2: float) -> Tuple[float, float]:
    """Return (min_reach, max_reach) of a 2-link arm."""
    return abs(l1 - l2), l1 + l2


def is_reachable(x: float, y: float, l1: float, l2: float) -> bool:
    """True if (x, y) lies inside the 2-DOF planar workspace."""
    return Planar2DOFArm(l1, l2).is_reachable(x, y)


def inverse_kinematics(
    x: float, y: float, l1: float, l2: float, elbow_up: bool = True
) -> Optional[Tuple[float, float]]:
    """Return (theta1, theta2) in radians for a 2-DOF planar arm."""
    return Planar2DOFArm(l1, l2).inverse_kinematics(x, y, elbow_up=elbow_up)


def forward_kinematics_3d(theta0, theta1, theta2, l1: float, l2: float, base_height: float = 0.0):
    """Return ((x1, y1, z1), (x2, y2, z2)) for a 3-DOF articulated arm."""
    return Articulated3DOFArm(l1, l2, base_height=base_height).forward_kinematics(theta0, theta1, theta2)


def is_reachable_3d(x: float, y: float, z: float, l1: float, l2: float, base_height: float = 0.0) -> bool:
    """True if (x, y, z) lies inside the 3-DOF spherical workspace."""
    return Articulated3DOFArm(l1, l2, base_height=base_height).is_reachable(x, y, z)


def inverse_kinematics_3d(
    x: float,
    y: float,
    z: float,
    l1: float,
    l2: float,
    elbow_up: bool = True,
    base_height: float = 0.0,
) -> Optional[Tuple[float, float, float]]:
    """Return (theta0, theta1, theta2) in radians for a 3-DOF articulated arm."""
    return Articulated3DOFArm(l1, l2, base_height=base_height).inverse_kinematics(
        x, y, z, elbow_up=elbow_up
    )


if __name__ == "__main__":
    arm2 = Planar2DOFArm(0.5, 0.4)
    for target in [(0.6, 0.3), (-0.3, 0.5), (0.2, -0.6)]:
        for up in (True, False):
            sol = arm2.inverse_kinematics(*target, elbow_up=up)
            assert sol is not None
            _, (fx, fy) = arm2.forward_kinematics(*sol)
            assert abs(fx - target[0]) < 1e-9 and abs(fy - target[1]) < 1e-9

    arm3 = Articulated3DOFArm(0.5, 0.4, base_height=0.25)
    for target in [(0.45, 0.35, 0.30), (-0.3, 0.2, 0.15)]:
        for up in (True, False):
            sol = arm3.inverse_kinematics(*target, elbow_up=up)
            assert sol is not None
            _, (fx, fy, fz) = arm3.forward_kinematics(*sol)
            assert max(abs(fx - target[0]), abs(fy - target[1]), abs(fz - target[2])) < 1e-9
    print("kinematics self-check passed")
