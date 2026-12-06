"""Unit and integration tests for Robo PID Studio."""
from __future__ import annotations

import math
import unittest

import numpy as np

from kinematics import (
    Articulated3DOFArm,
    Planar2DOFArm,
    shortest_angular_target,
    wrap_angle,
)
from pid_controller import (
    ArmPhysicsConfig,
    ArmSimulator,
    JointParams,
    PIDController,
    auto_tune_pid,
    simulate_joint,
    step_metrics,
)
from trajectory import TrajectoryGenerator, parse_custom_waypoints, validate_waypoints
from threejs_viewer import _COMPONENT_HTML, _build_v2_js, build_threejs_payload
from visuals import (
    build_arm_2d,
    build_arm_3d,
    build_arm_3d_articulated,
    build_joint_responses_figure,
    build_pid_breakdown_figure,
    sample_indices,
)


class TestKinematics(unittest.TestCase):
    def test_2d_ik_fk_roundtrip_and_unreachable(self) -> None:
        arm = Planar2DOFArm(0.5, 0.4)
        for target in [(0.6, 0.3), (-0.3, 0.5), (0.2, -0.6)]:
            for elbow_up in (True, False):
                sol = arm.inverse_kinematics(*target, elbow_up=elbow_up)
                self.assertIsNotNone(sol)
                _, (fx, fy) = arm.forward_kinematics(*sol)
                self.assertAlmostEqual(fx, target[0], places=7)
                self.assertAlmostEqual(fy, target[1], places=7)

        self.assertIsNone(arm.inverse_kinematics(2.0, 0.0))
        self.assertIsNone(arm.inverse_kinematics(0.01, 0.0))

    def test_3d_ik_fk_roundtrip_and_constraints(self) -> None:
        arm = Articulated3DOFArm(0.5, 0.4, base_height=0.25, floor_z=0.0)
        sol = arm.inverse_kinematics(0.45, 0.35, 0.30, elbow_up=False)
        self.assertIsNotNone(sol)
        _, (fx, fy, fz) = arm.forward_kinematics(*sol)
        self.assertAlmostEqual(fx, 0.45, places=7)
        self.assertAlmostEqual(fy, 0.35, places=7)
        self.assertAlmostEqual(fz, 0.30, places=7)

        # Spine-centered waist rotation with lateral shoulder offset
        arm_off = Articulated3DOFArm(0.5, 0.4, base_height=0.40, shoulder_offset=0.20)
        for tgt in [(0.45, 0.25, 0.50), (-0.35, 0.40, 0.55), (0.30, -0.40, 0.45)]:
            sol_off = arm_off.inverse_kinematics(*tgt, elbow_up=False)
            self.assertIsNotNone(sol_off)
            _, (fx, fy, fz) = arm_off.forward_kinematics(*sol_off)
            self.assertAlmostEqual(fx, tgt[0], places=7)
            self.assertAlmostEqual(fy, tgt[1], places=7)
            self.assertAlmostEqual(fz, tgt[2], places=7)

        # Floor collision check when target is below z=0
        sol_low = arm.inverse_kinematics(0.45, 0.0, -0.15, elbow_up=True)
        chk = arm.validate_pose((0.45, 0.0, -0.15), sol_low, enforce_limits=True, enforce_floor=True)
        self.assertFalse(chk.floor_clear)
        self.assertFalse(chk.is_valid)

    def test_shortest_angle_wrap_across_pi_seam(self) -> None:
        current = math.radians(175.0)
        wrapped = wrap_angle(math.radians(-175.0))
        closest = shortest_angular_target(current, wrapped)
        self.assertAlmostEqual(math.degrees(closest), 185.0, places=6)

    def test_singularity_warnings(self) -> None:
        arm3 = Articulated3DOFArm(0.5, 0.4, base_height=0.25)
        # Fully extended elbow (theta2 = 0) and overhead (x=0, y=0)
        warns = arm3.singularity_warnings((0.0, math.pi / 2.0, 0.0))
        self.assertTrue(any("overhead" in w.lower() for w in warns))
        self.assertTrue(any("elbow" in w.lower() for w in warns))


class TestPIDAndPhysics(unittest.TestCase):
    def test_no_derivative_kick_on_step(self) -> None:
        pid = PIDController(kp=0.0, ki=0.0, kd=5.0, dt=0.01)
        out1 = pid.compute(0.0, 0.0)
        out2 = pid.compute(10.0, 0.0)  # setpoint jumps, measurement stays 0
        self.assertEqual(out1.d_term, 0.0)
        self.assertEqual(out2.d_term, 0.0)

    def test_anti_windup_stops_integral_growth_during_saturation(self) -> None:
        pid = PIDController(kp=10.0, ki=50.0, kd=0.0, dt=0.01, output_limit=1.0)
        for _ in range(50):
            out = pid.compute(setpoint=10.0, measurement=0.0)
            self.assertTrue(out.saturated)
            self.assertEqual(out.total, 1.0)
        # Integral should not have grown every step while saturated in positive direction
        self.assertLess(pid._integral, 0.1)

    def test_derivative_low_pass_filter_reduces_noise_spike(self) -> None:
        unfiltered = PIDController(kp=0.0, ki=0.0, kd=2.0, dt=0.002, derivative_filter_tau=0.0)
        filtered = PIDController(kp=0.0, ki=0.0, kd=2.0, dt=0.002, derivative_filter_tau=0.02)
        unfiltered.compute(0.0, 0.0)
        filtered.compute(0.0, 0.0)
        u_out = unfiltered.compute(0.0, 0.05)
        f_out = filtered.compute(0.0, 0.05)
        self.assertLess(abs(f_out.d_term), abs(u_out.d_term))

    def test_gravity_causes_sag_and_feedforward_cancels_it(self) -> None:
        arm = Articulated3DOFArm(0.5, 0.4, base_height=0.25)
        params = [JointParams(kp=20.0, ki=0.0, kd=3.0, torque_limit=25.0) for _ in range(3)]
        target = np.zeros((3, 1000))  # hold horizontal (theta1=0, theta2=0)

        sim_no_comp = ArmSimulator(
            arm, params, ArmPhysicsConfig(gravity=9.81, gravity_compensation=False), dt=0.002
        ).run(target)
        sim_comp = ArmSimulator(
            arm, params, ArmPhysicsConfig(gravity=9.81, gravity_compensation=True), dt=0.002
        ).run(target)

        # Without Ki or gravity compensation, shoulder sags negative
        self.assertLess(sim_no_comp.theta[1, -1], -0.05)
        # With gravity compensation, shoulder stays very close to 0
        self.assertAlmostEqual(float(sim_comp.theta[1, -1]), 0.0, places=3)

    def test_auto_tune_achieves_good_step_response(self) -> None:
        kp, ki, kd = auto_tune_pid(inertia=0.05, damping=0.1, settling_time=0.6)
        res = simulate_joint(target=1.0, kp=kp, ki=ki, kd=kd, inertia=0.05, damping=0.1, torque_limit=10.0)
        metrics = step_metrics(res)
        self.assertIsNotNone(metrics["settling_time"])
        self.assertLess(metrics["steady_error"], 0.01)


class TestTrajectoriesAndVisuals(unittest.TestCase):
    def test_user_paths_and_custom_parser(self) -> None:
        arm3 = Articulated3DOFArm(0.5, 0.4, base_height=0.40)
        arm2 = Planar2DOFArm(0.5, 0.4)
        wps_3d = np.array([[0.45, 0.25, 0.50], [0.40, -0.25, 0.55], [0.25, 0.40, 0.50]])
        wps_2d = np.array([[0.55, 0.20], [0.30, 0.50], [-0.35, 0.35]])

        for arm, wps in ((arm3, wps_3d), (arm2, wps_2d)):
            for continuous in (False, True):
                planner = TrajectoryGenerator(arm, dt=0.01, duration=2.0, elbow_up=False)
                plan = planner.build_waypoint_path(
                    wps,
                    (0.0,) * arm.dof,
                    profile="Minimum-Jerk",
                    continuous_curve=continuous,
                )
                self.assertTrue(plan.is_valid, msg=f"DOF={arm.dof} continuous={continuous} failed: {plan.errors}")
                self.assertEqual(plan.target_theta.shape[0], arm.dof)

        pts, err = parse_custom_waypoints("x, y, z\n0.4, 0.2, 0.3\n0.2, 0.4, 0.5", 3)
        self.assertIsNone(err)
        self.assertEqual(pts.shape, (2, 3))

        statuses = validate_waypoints(
            arm3, [[0.45, 0.25, 0.35], [2.5, 0.0, 0.3], [0.45, 0.0, -0.2]], elbow_up=False
        )
        self.assertEqual(statuses[0], "Valid")
        self.assertEqual(statuses[1], "Out of workspace")
        self.assertNotEqual(statuses[2], "Valid")

        _, bad_err = parse_custom_waypoints("0.4, 0.2", 3)
        self.assertIsNotNone(bad_err)

    def test_visual_builders_and_no_emojis(self) -> None:
        arm3 = Articulated3DOFArm(0.5, 0.4, base_height=0.25)
        planner = TrajectoryGenerator(arm3, dt=0.01, duration=1.0)
        plan = planner.build_single_target((0.45, 0.30, 0.35), (0.0, 0.0, 0.0), profile="Trapezoidal")
        params = [JointParams() for _ in range(3)]
        sim = ArmSimulator(arm3, params, ArmPhysicsConfig()).run(plan.target_theta, target_cartesian=plan.target_cartesian)

        idx = sample_indices(len(sim.t), 20)
        fig3 = build_arm_3d_articulated(
            tuple(np.asarray(c)[idx] for c in sim.elbow_pos),
            tuple(np.asarray(c)[idx] for c in sim.end_pos),
            sim.t[idx],
            0.5,
            0.4,
            0.25,
            plan.waypoints,
            planned_path=plan.target_cartesian[:, idx],
            ghost_elbow=tuple(np.asarray(c)[idx] for c in sim.elbow_pos),
            ghost_end=tuple(np.asarray(c)[idx] for c in sim.end_pos),
        )
        self.assertEqual(len(fig3.frames), len(idx))

        fig_resp = build_joint_responses_figure(sim, arm3.joint_names, [8.0, 8.0, 8.0], baseline=sim)
        fig_pid = build_pid_breakdown_figure(sim, arm3.joint_names)
        self.assertGreater(len(fig_resp.data), 0)
        self.assertGreater(len(fig_pid.data), 0)

        arm2 = Planar2DOFArm(0.5, 0.4)
        p2 = TrajectoryGenerator(arm2, dt=0.01, duration=1.0).build_single_target((0.5, 0.3), (0.0, 0.0))
        s2 = ArmSimulator(arm2, [JointParams(), JointParams()], ArmPhysicsConfig(gravity=0.0)).run(p2.target_theta)
        fig2 = build_arm_2d(
            np.asarray(s2.elbow_pos[0])[idx],
            np.asarray(s2.elbow_pos[1])[idx],
            np.asarray(s2.end_pos[0])[idx],
            np.asarray(s2.end_pos[1])[idx],
            s2.t[idx],
            0.5,
            0.4,
            p2.waypoints,
        )
        fig2_3d = build_arm_3d(
            np.asarray(s2.elbow_pos[0])[idx],
            np.asarray(s2.elbow_pos[1])[idx],
            np.asarray(s2.end_pos[0])[idx],
            np.asarray(s2.end_pos[1])[idx],
            s2.t[idx],
            0.5,
            0.4,
            (0.5, 0.3),
        )
        self.assertEqual(len(fig2.frames), len(idx))
        self.assertEqual(len(fig2_3d.frames), len(idx))

    def test_threejs_payload_and_v2_keyframe_authoring(self) -> None:
        arm3 = Articulated3DOFArm(0.5, 0.4, base_height=0.40)
        plan = TrajectoryGenerator(arm3, dt=0.01, duration=1.0, elbow_up=False).build_single_target(
            (0.45, 0.30, 0.55), (0.0, 0.0, 0.0)
        )
        sim = ArmSimulator(arm3, [JointParams() for _ in range(3)], ArmPhysicsConfig()).run(
            plan.target_theta, target_cartesian=plan.target_cartesian
        )
        idx = sample_indices(len(sim.t), 30)
        for style in ("Reachy 2 Humanoid (CAD)", "Humanoid Robot (GLB)", "Anatomical Arm", "CAD Cylinders"):
            payload = build_threejs_payload(
                elbow_xyz=tuple(np.asarray(c)[idx] for c in sim.elbow_pos),
                end_xyz=tuple(np.asarray(c)[idx] for c in sim.end_pos),
                theta0=sim.theta[0][idx],
                times=sim.t[idx],
                l1=0.5,
                l2=0.4,
                base_height=0.40,
                waypoints=plan.waypoints,
                model_style=style,
                planned_path=plan.target_cartesian[:, idx],
                initial_keyframes=[[0.45, 0.30, 0.55]],
            )
            self.assertEqual(payload["modelStyle"], style)
            self.assertEqual(len(payload["initialKeyframes"]), 1)

        js_src = _build_v2_js()
        self.assertIn("OrbitControls", js_src)
        self.assertIn("GLTFLoader", js_src)
        self.assertIn("setTriggerValue", js_src)
        self.assertIn('data-cam="follow"', _COMPONENT_HTML)
        self.assertIn("btnPlaceMode", _COMPONENT_HTML)
        self.assertIn("btnApplyKf", _COMPONENT_HTML)


class TestStreamlitAppSmoke(unittest.TestCase):
    def test_app3dof_runs_and_has_no_ai_icons(self) -> None:
        from streamlit.testing.v1 import AppTest

        at = AppTest.from_file("app3dof.py", default_timeout=20)
        at.run()
        self.assertEqual(len(at.exception), 0, msg=f"Streamlit exceptions: {at.exception}")
        self.assertEqual(len(at.error), 0, msg=f"Streamlit errors: {at.error}")

        # Exercise Save Baseline, Add Point, Straight-Line Cartesian, and 2-DOF mode
        save_btn = [b for b in at.sidebar.button if b.label == "Save Baseline"][0]
        save_btn.click()
        at.run()
        self.assertEqual(len(at.exception), 0)

        add_btn = [b for b in at.button if b.label == "Add Point"][0]
        add_btn.click()
        at.run()
        self.assertEqual(len(at.exception), 0)
        self.assertEqual(len(at.error), 0)

        interp_box = [s for s in at.selectbox if s.label == "Path Interpolation"][0]
        interp_box.set_value("Straight-Line Cartesian")
        at.run()
        self.assertEqual(len(at.exception), 0)
        self.assertEqual(len(at.error), 0)

        arm_box = [s for s in at.selectbox if s.label == "Arm Mode"][0]
        arm_box.set_value("2-DOF Planar (2D)")
        at.run()
        self.assertEqual(len(at.exception), 0)
        self.assertEqual(len(at.error), 0)

        # Ensure no preplanned preset labels remain in app3dof.py
        with open("app3dof.py", "r", encoding="utf-8") as f:
            app_src = f.read()
        for removed in ("Pick & Place", "Figure-8", "preset_waypoints"):
            self.assertNotIn(removed, app_src)

        # Verify no emojis / AI icons in rendered markdown/titles/tabs/buttons
        with open("app3dof.py", "r", encoding="utf-8") as f:
            src = f.read()
        for forbidden in ("🦾", "📈", "🗂", "▶", "⏸"):
            self.assertNotIn(forbidden, src)

        with open("visuals.py", "r", encoding="utf-8") as f:
            vsrc = f.read()
        for forbidden in ("🦾", "📈", "🗂", "▶", "⏸"):
            self.assertNotIn(forbidden, vsrc)


if __name__ == "__main__":
    unittest.main(verbosity=2)
