"""Robo PID Studio: user-defined path planning and PID control for 2-DOF and 3-DOF arms."""
from __future__ import annotations

import math
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import streamlit as st

from kinematics import Articulated3DOFArm, Planar2DOFArm, RobotArm
from pid_controller import (
    ArmPhysicsConfig,
    ArmSimResult,
    ArmSimulator,
    JointParams,
    auto_tune_pid,
    step_metrics,
)
from threejs_viewer import render_threejs_arm
from trajectory import (
    TrajectoryGenerator,
    parse_custom_waypoints,
    validate_waypoints,
)
from visuals import (
    build_arm_2d,
    build_joint_responses_figure,
    build_pid_breakdown_figure,
    sample_indices,
)

DT = 0.002

st.set_page_config(page_title="Robo PID Studio", layout="wide")

STUDIO_CSS = """
<style>
.block-container {
    padding-top: 1.4rem;
    padding-bottom: 2rem;
}
.studio-header {
    display: flex;
    flex-wrap: wrap;
    align-items: baseline;
    justify-content: space-between;
    gap: 12px;
    padding-bottom: 0.65rem;
    border-bottom: 1px solid rgba(148, 163, 184, 0.22);
    margin-bottom: 0.85rem;
}
.studio-title {
    font-size: 1.75rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    margin: 0;
}
.studio-sub {
    font-size: 0.88rem;
    color: #94a3b8;
}
div[data-testid="stMetric"] {
    background: rgba(30, 41, 59, 0.42);
    border: 1px solid rgba(148, 163, 184, 0.20);
    border-radius: 10px;
    padding: 10px 14px;
}
div[data-testid="stMetricLabel"] {
    font-size: 0.78rem;
    color: #94a3b8;
}
div[data-testid="stMetricValue"] {
    font-size: 1.18rem;
}
.stTabs [data-baseweb="tab-list"] {
    gap: 6px;
}
.stTabs [data-baseweb="tab"] {
    border-radius: 8px 8px 0 0;
    padding: 8px 16px;
    font-weight: 600;
}
</style>
"""

PRESETS: Dict[str, Tuple[float, float, float]] = {
    "Balanced": (35.0, 4.0, 3.5),
    "Underdamped (oscillates)": (45.0, 0.0, 0.4),
    "Sluggish": (4.0, 0.0, 1.5),
    "Heavy integral (Ki high)": (20.0, 45.0, 1.0),
    "P-only (steady-state error)": (20.0, 0.0, 0.0),
}

DEFAULT_JOINT_INERTIA = 0.05
DEFAULT_JOINT_DAMPING = 0.1
DEFAULT_TORQUE_LIMIT = 15.0


def _init_session_state() -> None:
    defaults = {
        "preset": "Balanced",
        "arm_mode": "3-DOF Articulated (3D)",
        "motion_profile": "Minimum-Jerk",
        "interp_mode": "Joint-Space Waypoints",
        "shared_kp": 35.0,
        "shared_ki": 4.0,
        "shared_kd": 3.5,
        "shared_inertia": DEFAULT_JOINT_INERTIA,
        "shared_damping": DEFAULT_JOINT_DAMPING,
        "shared_tlim": DEFAULT_TORQUE_LIMIT,
        "init_angles": [0.0, 0.0, 0.0],
        "baseline": None,
        "last_final_angles": None,
        "last_kf_nonce": None,
        "custom_path_3d": [[0.45, 0.25, 0.50]],
        "custom_path_2d": [[0.55, 0.20]],
        "wp_editor_ver": 0,
        "custom_close_loop": False,
    }
    for j in range(3):
        defaults[f"kp_{j}"] = 35.0
        defaults[f"ki_{j}"] = 4.0
        defaults[f"kd_{j}"] = 3.5
        defaults[f"inertia_{j}"] = DEFAULT_JOINT_INERTIA
        defaults[f"damping_{j}"] = DEFAULT_JOINT_DAMPING
        defaults[f"tlim_{j}"] = DEFAULT_TORQUE_LIMIT

    for k, v in defaults.items():
        st.session_state.setdefault(k, v)


def _set_gains_all(kp: float, ki: float, kd: float) -> None:
    st.session_state["shared_kp"] = kp
    st.session_state["shared_ki"] = ki
    st.session_state["shared_kd"] = kd
    for j in range(3):
        st.session_state[f"kp_{j}"] = kp
        st.session_state[f"ki_{j}"] = ki
        st.session_state[f"kd_{j}"] = kd


def apply_preset() -> None:
    kp, ki, kd = PRESETS[st.session_state["preset"]]
    _set_gains_all(kp, ki, kd)


def format_metric(value, unit: str, digits: int = 2) -> str:
    return "n/a" if value is None else f"{value:.{digits}f} {unit}"


_init_session_state()
st.markdown(STUDIO_CSS, unsafe_allow_html=True)

# ----------------------------------------------------------------------
# Header & Top Studio Control Strip
# ----------------------------------------------------------------------
arm_mode_cur = st.session_state["arm_mode"]
is_3d_cur = arm_mode_cur.startswith("3-DOF")
cur_pts = st.session_state["custom_path_3d" if is_3d_cur else "custom_path_2d"]

st.markdown(
    f"""
    <div class="studio-header">
      <div class="studio-title">Robo PID Studio</div>
      <div class="studio-sub">{arm_mode_cur} | User-Defined Path ({len(cur_pts)} waypoints) | {st.session_state['motion_profile']}</div>
    </div>
    """,
    unsafe_allow_html=True,
)

top_c1, top_c2, top_c3, top_c4 = st.columns([1.2, 1.1, 1.3, 0.8])
with top_c1:
    arm_mode = st.selectbox(
        "Arm Mode",
        ["3-DOF Articulated (3D)", "2-DOF Planar (2D)"],
        key="arm_mode",
    )
with top_c2:
    motion_profile = st.selectbox(
        "Motion Profile",
        ["Minimum-Jerk", "Trapezoidal", "Step"],
        key="motion_profile",
    )
with top_c3:
    interp_mode = st.selectbox(
        "Path Interpolation",
        ["Joint-Space Waypoints", "Straight-Line Cartesian"],
        key="interp_mode",
    )
with top_c4:
    st.write("")
    close_loop = st.checkbox("Close Loop", key="custom_close_loop")

is_3d = arm_mode.startswith("3-DOF")
path_key = "custom_path_3d" if is_3d else "custom_path_2d"
continuous_curve = interp_mode == "Straight-Line Cartesian"

# ----------------------------------------------------------------------
# Sidebar: Grouped Studio Controls
# ----------------------------------------------------------------------
sb = st.sidebar
sb.title("Control Panel")

with sb.expander("Arm Geometry & Model", expanded=True):
    view_2d_style = "3D Pedestal"
    if not is_3d:
        view_2d_style = st.radio("2-DOF Viewport", ["3D Pedestal", "Top-Down 2D"], horizontal=True)

    model_style = "Reachy 2 Humanoid (CAD)"
    if is_3d or view_2d_style == "3D Pedestal":
        model_style = st.selectbox(
            "3D Model",
            ["Reachy 2 Humanoid (CAD)", "Humanoid Robot (GLB)", "Anatomical Arm", "CAD Cylinders"],
        )

    l1 = st.slider("Link 1 length (m)", 0.2, 1.0, 0.5, 0.05)
    l2 = st.slider("Link 2 length (m)", 0.2, 1.0, 0.4, 0.05)
    base_height = st.slider("Shoulder base height (m)", 0.0, 0.7, 0.40, 0.05) if is_3d else 0.0
    elbow_choice = st.radio("Elbow configuration", ["Up (theta2 < 0)", "Down (theta2 > 0)"], horizontal=True)
    elbow_up = elbow_choice.startswith("Down")
    enforce_limits = st.checkbox("Enforce mechanical joint limits", value=True)
    enforce_floor = st.checkbox("Enforce floor clearance (z >= 0)", value=True) if is_3d else False

def _model_shoulder_offset(style: str, l1_val: float, l2_val: float) -> float:
    reach_val = l1_val + l2_val
    if style == "Reachy 2 Humanoid (CAD)":
        return 0.20 * max(0.8, reach_val / 0.90)
    if style == "Anatomical Arm":
        return 0.17 * reach_val
    if style == "Humanoid Robot (GLB)":
        return 0.6817 * (reach_val / 2.2)
    return 0.0


shoulder_offset = _model_shoulder_offset(model_style, l1, l2) if is_3d else 0.0

arm: RobotArm = (
    Articulated3DOFArm(
        l1=l1,
        l2=l2,
        base_height=base_height,
        shoulder_offset=shoulder_offset,
        floor_z=0.0 if enforce_floor else None,
    )
    if is_3d
    else Planar2DOFArm(l1=l1, l2=l2)
)
r_min, r_max = arm.workspace_limits()

with sb.expander("Timing & Initial Pose", expanded=False):
    duration = st.slider("Path duration (s)", 1.0, 10.0, 3.5, 0.5)
    col_b1, col_b2 = st.columns(2)
    if col_b1.button("Start from Final", width="stretch"):
        last_angles = st.session_state.get("last_final_angles")
        if last_angles is not None and len(last_angles) == arm.dof:
            st.session_state["init_angles"] = list(last_angles) + [0.0] * (3 - len(last_angles))
    if col_b2.button("Reset Pose to 0", width="stretch"):
        st.session_state["init_angles"] = [0.0, 0.0, 0.0]

    init_deg = []
    current_init = st.session_state["init_angles"]
    for j, name in enumerate(arm.joint_names):
        lim = arm.joint_limits[j]
        lo_d = max(-180.0, math.degrees(lim.min_rad))
        hi_d = min(180.0, math.degrees(lim.max_rad))
        default_d = float(np.clip(math.degrees(current_init[j]), lo_d, hi_d))
        deg_val = st.slider(f"Start {name.split('(')[0].strip()} (deg)", lo_d, hi_d, default_d, 1.0)
        init_deg.append(math.radians(deg_val))
    initial_angles = tuple(init_deg)

with sb.expander("PID Controller & Auto-Tune", expanded=False):
    st.selectbox("Preset", list(PRESETS), key="preset", on_change=apply_preset)
    link_joints = st.checkbox("Share gains across joints", value=True)
    deriv_tau = st.slider("Derivative filter tau (s)", 0.0, 0.05, 0.008, 0.002, format="%.3f")
    gravity_comp = st.checkbox("Gravity compensation (feedforward)", value=False) if is_3d else False

    joint_params_list: List[JointParams] = []
    if link_joints:
        kp = st.slider("Kp (proportional)", 0.0, 150.0, key="shared_kp")
        ki = st.slider("Ki (integral)", 0.0, 80.0, key="shared_ki")
        kd = st.slider("Kd (derivative)", 0.0, 30.0, key="shared_kd")
        inertia = st.slider("Joint inertia (kg m^2)", 0.01, 0.5, key="shared_inertia", step=0.01)
        damping = st.slider("Joint damping (N m s/rad)", 0.0, 2.0, key="shared_damping", step=0.05)
        tlim = st.slider("Torque limit (N m)", 0.5, 40.0, key="shared_tlim", step=0.5)
        for _ in range(arm.dof):
            joint_params_list.append(
                JointParams(
                    kp=kp, ki=ki, kd=kd, inertia=inertia, damping=damping,
                    torque_limit=tlim, derivative_filter_tau=deriv_tau,
                )
            )
    else:
        for j, name in enumerate(arm.joint_names):
            st.markdown(f"**{name}**")
            kp_j = st.slider("Kp", 0.0, 150.0, key=f"kp_{j}")
            ki_j = st.slider("Ki", 0.0, 80.0, key=f"ki_{j}")
            kd_j = st.slider("Kd", 0.0, 30.0, key=f"kd_{j}")
            inertia_j = st.slider("Inertia", 0.01, 0.5, key=f"inertia_{j}", step=0.01)
            damping_j = st.slider("Damping", 0.0, 2.0, key=f"damping_{j}", step=0.05)
            tlim_j = st.slider("Torque limit", 0.5, 40.0, key=f"tlim_{j}", step=0.5)
            joint_params_list.append(
                JointParams(
                    kp=kp_j, ki=ki_j, kd=kd_j, inertia=inertia_j, damping=damping_j,
                    torque_limit=tlim_j, derivative_filter_tau=deriv_tau,
                )
            )

    st.divider()
    tune_ts = st.slider("Auto-tune settling time (s)", 0.25, 2.5, 0.8, 0.05)
    tune_zeta = st.slider("Auto-tune damping ratio", 0.6, 1.3, 1.0, 0.05)
    tune_int = st.checkbox("Include integral in auto-tune", value=True)
    if st.button("Apply Auto-Tune", width="stretch"):
        if link_joints:
            kp_a, ki_a, kd_a = auto_tune_pid(
                st.session_state["shared_inertia"],
                st.session_state["shared_damping"],
                settling_time=tune_ts,
                damping_ratio=tune_zeta,
                include_integral=tune_int,
            )
            _set_gains_all(kp_a, ki_a, kd_a)
        else:
            for j in range(arm.dof):
                kp_a, ki_a, kd_a = auto_tune_pid(
                    st.session_state[f"inertia_{j}"],
                    st.session_state[f"damping_{j}"],
                    settling_time=tune_ts,
                    damping_ratio=tune_zeta,
                    include_integral=tune_int,
                )
                st.session_state[f"kp_{j}"] = kp_a
                st.session_state[f"ki_{j}"] = ki_a
                st.session_state[f"kd_{j}"] = kd_a
        st.rerun()

with sb.expander("Physics, Noise & Baseline", expanded=False):
    gravity = st.slider("Gravity (m/s^2)", 0.0, 15.0, 9.81, 0.1) if is_3d else 0.0
    m1 = st.slider("Link 1 mass (kg)", 0.0, 5.0, 0.5, 0.1)
    m2 = st.slider("Link 2 mass (kg)", 0.0, 5.0, 0.3, 0.1)
    coupled_inertia = st.checkbox("Configuration-dependent inertia", value=True)
    disturbance = st.slider("Disturbance torque (N m)", -3.0, 3.0, 0.0, 0.1)
    noise_deg = st.slider("Encoder noise std (deg)", 0.0, 2.0, 0.0, 0.1)

    st.divider()
    col_c1, col_c2 = st.columns(2)
    save_baseline_clicked = col_c1.button("Save Baseline", width="stretch")
    if col_c2.button("Clear Baseline", width="stretch"):
        st.session_state["baseline"] = None

physics = ArmPhysicsConfig(
    gravity=gravity,
    link1_mass=m1,
    link2_mass=m2,
    gravity_compensation=gravity_comp,
    coupled_inertia=coupled_inertia,
    disturbance_torque=disturbance,
    encoder_noise_std=math.radians(noise_deg),
    enforce_joint_limits=enforce_limits,
)

# ----------------------------------------------------------------------
# Build User-Defined Trajectory Plan
# ----------------------------------------------------------------------
planner = TrajectoryGenerator(
    arm=arm,
    dt=DT,
    duration=duration,
    elbow_up=elbow_up,
    enforce_limits=enforce_limits,
    enforce_floor=enforce_floor,
)

pts_user = st.session_state[path_key]
if not pts_user:
    pts_user = (
        [[round(0.45 * r_max, 3), round(0.25 * r_max, 3), round(base_height + 0.12, 3)]]
        if is_3d
        else [[round(0.55 * r_max, 3), round(0.20 * r_max, 3)]]
    )
    st.session_state[path_key] = pts_user

user_wps_arr = np.array(pts_user, dtype=float)
if close_loop and len(user_wps_arr) >= 2 and not np.allclose(user_wps_arr[0], user_wps_arr[-1]):
    user_wps_arr = np.vstack([user_wps_arr, user_wps_arr[0:1]])

plan = planner.build_waypoint_path(
    user_wps_arr,
    initial_angles,
    profile=motion_profile,
    continuous_curve=continuous_curve,
)

# ----------------------------------------------------------------------
# Simulate Active User Path
# ----------------------------------------------------------------------
sim_res: ArmSimResult | None = None
baseline_sim: ArmSimResult | None = None
pos_errors = None
joint_metrics = None

if plan.is_valid:
    for warn in plan.warnings:
        st.warning(warn)

    simulator = ArmSimulator(arm=arm, joint_params=joint_params_list, physics=physics, dt=DT)
    sim_res = simulator.run(
        target_trajectory=plan.target_theta,
        initial_angles=initial_angles,
        target_cartesian=plan.target_cartesian,
    )
    st.session_state["last_final_angles"] = [float(sim_res.theta[j, -1]) for j in range(arm.dof)]

    if is_3d and enforce_floor:
        min_sim_z = min(float(np.min(sim_res.elbow_pos[2])), float(np.min(sim_res.end_pos[2])))
        if min_sim_z < -1e-3:
            st.warning(
                f"Arm dipped below z = 0 (min z = {min_sim_z:.3f} m) due to gravity sag or overshoot. "
                "Enable 'Gravity compensation (feedforward)' or increase Kp / Torque limit."
            )

    if save_baseline_clicked:
        st.session_state["baseline"] = {"dof": arm.dof, "sim": sim_res}

    saved_base = st.session_state.get("baseline")
    if saved_base is not None and saved_base["dof"] == arm.dof and len(saved_base["sim"].t) == len(sim_res.t):
        baseline_sim = saved_base["sim"]

    end_arr = np.vstack([np.asarray(c, dtype=float) for c in sim_res.end_pos])
    pos_errors = np.linalg.norm(end_arr - plan.target_cartesian, axis=0)
    final_err_mm = float(pos_errors[-1] * 1000.0)
    rms_err_mm = float(np.sqrt(np.mean(pos_errors**2)) * 1000.0)
    final_target_deg = ", ".join(f"{np.degrees(plan.target_theta[j, -1]):.0f} deg" for j in range(arm.dof))
    joint_metrics = [step_metrics(sim_res.joint_result(j)) for j in range(arm.dof)]

    metric_cols = st.columns(4 + arm.dof)
    metric_cols[0].metric("Final Joint Target", final_target_deg)
    metric_cols[1].metric("Final Error", f"{final_err_mm:.1f} mm")
    metric_cols[2].metric("RMS Error", f"{rms_err_mm:.1f} mm")
    if baseline_sim is not None:
        base_end = np.vstack([np.asarray(c, dtype=float) for c in baseline_sim.end_pos])
        base_rms = float(np.sqrt(np.mean(np.sum((base_end - plan.target_cartesian) ** 2, axis=0))) * 1000.0)
        metric_cols[3].metric(
            "Baseline RMS",
            f"{base_rms:.1f} mm",
            delta=f"{rms_err_mm - base_rms:+.1f} mm",
            delta_color="inverse",
        )
    else:
        metric_cols[3].metric("Baseline", "None saved")
    for j in range(arm.dof):
        short_name = arm.joint_names[j].split("(")[0].strip()
        metric_cols[4 + j].metric(f"{short_name} Settle", format_metric(joint_metrics[j]["settling_time"], "s"))
else:
    for err in plan.errors:
        st.error(err)

# ----------------------------------------------------------------------
# Workspace Tabs
# ----------------------------------------------------------------------
dim = 3 if is_3d else 2
coord_cols = ["X (m)", "Y (m)", "Z (m)"] if is_3d else ["X (m)", "Y (m)"]

tab_view, tab_import, tab_resp, tab_data = st.tabs(
    [
        "3D Keyframe Studio" if (is_3d or view_2d_style == "3D Pedestal") else "2D Keyframe Studio",
        "Bulk Import & Export",
        "Responses & PID",
        "Telemetry Data",
    ]
)

with tab_view:
    col_vp, col_side = st.columns([2.25, 1.0])

    with col_vp:
        if sim_res is None:
            st.info("Adjust or remove invalid waypoints in the User Waypoints panel on the right to run the simulation.")
        else:
            idx = sample_indices(len(sim_res.t), n_frames=140)
            times_s = sim_res.t[idx]
            init_kfs = st.session_state[path_key]
            init_kfs_3d = init_kfs if is_3d else [[pt[0], pt[1], 0.25 * (l1 + l2)] for pt in init_kfs]

            kf_event = None
            if is_3d:
                elbow_s = tuple(np.asarray(c, dtype=float)[idx] for c in sim_res.elbow_pos)
                end_s = tuple(np.asarray(c, dtype=float)[idx] for c in sim_res.end_pos)
                g_elbow = tuple(np.asarray(c, dtype=float)[idx] for c in baseline_sim.elbow_pos) if baseline_sim else None
                g_end = tuple(np.asarray(c, dtype=float)[idx] for c in baseline_sim.end_pos) if baseline_sim else None
                kf_event = render_threejs_arm(
                    elbow_xyz=elbow_s,
                    end_xyz=end_s,
                    theta0=sim_res.theta[0][idx],
                    times=times_s,
                    l1=l1,
                    l2=l2,
                    base_height=base_height,
                    waypoints=plan.waypoints,
                    model_style=model_style,
                    shoulder_offset=shoulder_offset,
                    planned_path=plan.target_cartesian[:, idx] if len(plan.waypoints) >= 2 or motion_profile != "Step" else None,
                    ghost_elbow=g_elbow,
                    ghost_end=g_end,
                    ghost_theta0=baseline_sim.theta[0][idx] if baseline_sim else None,
                    initial_keyframes=init_kfs_3d,
                    enforce_floor=enforce_floor,
                    is_2d=False,
                    height=650,
                )
            else:
                ex1, ey1 = np.asarray(sim_res.elbow_pos[0])[idx], np.asarray(sim_res.elbow_pos[1])[idx]
                ex2, ey2 = np.asarray(sim_res.end_pos[0])[idx], np.asarray(sim_res.end_pos[1])[idx]
                if view_2d_style == "Top-Down 2D":
                    g_elbow = (np.asarray(baseline_sim.elbow_pos[0])[idx], np.asarray(baseline_sim.elbow_pos[1])[idx]) if baseline_sim else None
                    g_end = (np.asarray(baseline_sim.end_pos[0])[idx], np.asarray(baseline_sim.end_pos[1])[idx]) if baseline_sim else None
                    fig_arm = build_arm_2d(
                        ex1=ex1,
                        ey1=ey1,
                        ex2=ex2,
                        ey2=ey2,
                        times=times_s,
                        l1=l1,
                        l2=l2,
                        waypoints=plan.waypoints,
                        planned_path=plan.target_cartesian[:, idx] if len(plan.waypoints) >= 2 or motion_profile != "Step" else None,
                        ghost_elbow=g_elbow,
                        ghost_end=g_end,
                    )
                    st.plotly_chart(fig_arm, width="stretch")
                else:
                    z_plane = 0.25 * (l1 + l2)
                    z_arr = np.full_like(ex1, z_plane)
                    wp_3d = np.column_stack([plan.waypoints, np.full(len(plan.waypoints), z_plane)])
                    planned_3d = (
                        np.vstack([plan.target_cartesian[:, idx], np.full(len(idx), z_plane)])
                        if len(plan.waypoints) >= 2 or motion_profile != "Step"
                        else None
                    )
                    g_elbow = (
                        (np.asarray(baseline_sim.elbow_pos[0])[idx], np.asarray(baseline_sim.elbow_pos[1])[idx], z_arr)
                        if baseline_sim
                        else None
                    )
                    g_end = (
                        (np.asarray(baseline_sim.end_pos[0])[idx], np.asarray(baseline_sim.end_pos[1])[idx], z_arr)
                        if baseline_sim
                        else None
                    )
                    kf_event = render_threejs_arm(
                        elbow_xyz=(ex1, ey1, z_arr),
                        end_xyz=(ex2, ey2, z_arr),
                        theta0=np.zeros_like(ex1),
                        times=times_s,
                        l1=l1,
                        l2=l2,
                        base_height=z_plane,
                        waypoints=wp_3d,
                        model_style=model_style,
                        planned_path=planned_3d,
                        ghost_elbow=g_elbow,
                        ghost_end=g_end,
                        initial_keyframes=init_kfs_3d,
                        enforce_floor=False,
                        is_2d=True,
                        height=650,
                    )

            if isinstance(kf_event, dict) and kf_event.get("points") and kf_event.get("nonce") != st.session_state.get("last_kf_nonce"):
                st.session_state["last_kf_nonce"] = kf_event["nonce"]
                raw_pts = kf_event["points"]
                if is_3d:
                    st.session_state[path_key] = [[round(float(p[0]), 3), round(float(p[1]), 3), round(float(p[2]), 3)] for p in raw_pts]
                else:
                    st.session_state[path_key] = [[round(float(p[0]), 3), round(float(p[1]), 3)] for p in raw_pts]
                st.session_state["wp_editor_ver"] += 1
                st.rerun()

            st.caption(
                "Click anywhere on the cyan 3D plane to add keyframes (K1, K2...). With Auto-Run On, the robot immediately executes your path once and holds at the final point."
            )

    with col_side:
        st.subheader("User Waypoints")
        pts_list: List[List[float]] = st.session_state[path_key]
        statuses = validate_waypoints(
            arm, pts_list, elbow_up=elbow_up, enforce_limits=enforce_limits,
            enforce_floor=enforce_floor, initial_angles=initial_angles,
        )
        wp_df = pd.DataFrame(pts_list, columns=coord_cols)
        wp_df.insert(0, "KF", [f"K{i + 1}" for i in range(len(pts_list))])
        wp_df["Status"] = statuses

        bound_lim = (base_height + r_max) * 1.2
        col_cfg = {
            c: st.column_config.NumberColumn(c, min_value=-bound_lim, max_value=bound_lim, step=0.02, format="%.3f")
            for c in coord_cols
        }
        col_cfg["KF"] = st.column_config.TextColumn("KF", disabled=True, width="small")
        col_cfg["Status"] = st.column_config.TextColumn("Status", disabled=True)

        edited_df = st.data_editor(
            wp_df,
            width="stretch",
            num_rows="dynamic",
            disabled=["KF", "Status"],
            column_config=col_cfg,
            hide_index=True,
            key=f"wp_editor_{dim}_{st.session_state['wp_editor_ver']}",
        )

        cleaned_rows: List[List[float]] = []
        for _, row in edited_df.iterrows():
            vals = [row[c] for c in coord_cols]
            if pd.isna(vals[0]) or pd.isna(vals[1]):
                continue
            if is_3d and pd.isna(vals[2]):
                vals[2] = round(base_height + 0.12, 3)
            cleaned_rows.append([float(v) for v in vals])

        if cleaned_rows and cleaned_rows != pts_list:
            st.session_state[path_key] = cleaned_rows
            st.rerun()

        st.markdown("**Add Waypoint Manually**")
        add_x = st.slider("X (m)", -r_max, r_max, round(0.40 * r_max, 2), 0.02, key="builder_x")
        add_y = st.slider("Y (m)", -r_max, r_max, round(-0.25 * r_max, 2), 0.02, key="builder_y")
        if is_3d:
            z_lo_b = 0.0 if enforce_floor else base_height - r_max
            z_hi_b = base_height + r_max
            default_zb = min(z_hi_b, max(z_lo_b, round(base_height + 0.15, 2)))
            add_z = st.slider("Z (m)", z_lo_b, z_hi_b, default_zb, 0.02, key="builder_z")
            cand_pt = [round(float(add_x), 3), round(float(add_y), 3), round(float(add_z), 3)]
        else:
            cand_pt = [round(float(add_x), 3), round(float(add_y), 3)]

        cand_status = validate_waypoints(
            arm, [cand_pt], elbow_up=elbow_up, enforce_limits=enforce_limits,
            enforce_floor=enforce_floor, initial_angles=initial_angles,
        )[0]
        if cand_status.startswith("Valid"):
            st.caption(f"New point: {cand_status}")
        else:
            st.warning(f"New point: {cand_status}")

        b1, b2 = st.columns(2)
        if b1.button("Add Point", type="primary", width="stretch"):
            pts_list.append(cand_pt)
            st.session_state[path_key] = pts_list
            st.session_state["wp_editor_ver"] += 1
            st.rerun()
        if b2.button("Remove Last", width="stretch", disabled=(len(pts_list) <= 1)):
            pts_list.pop()
            st.session_state[path_key] = pts_list
            st.session_state["wp_editor_ver"] += 1
            st.rerun()

        if st.button("Replace All with This Point", width="stretch"):
            st.session_state[path_key] = [cand_pt]
            st.session_state["wp_editor_ver"] += 1
            st.rerun()

with tab_import:
    col_imp1, col_imp2 = st.columns(2)
    with col_imp1:
        st.subheader("Paste Waypoints")
        pasted = st.text_area(
            "One waypoint per line (x, y, z)" if is_3d else "One waypoint per line (x, y)",
            value="\n".join(", ".join(f"{v:.3f}" for v in row) for row in st.session_state[path_key]),
            height=180,
            key=f"paste_area_{dim}_{st.session_state['wp_editor_ver']}",
        )
        if st.button("Apply Pasted Waypoints", type="primary"):
            parsed, parse_err = parse_custom_waypoints(pasted, dim)
            if parse_err:
                st.error(parse_err)
            elif parsed is not None:
                st.session_state[path_key] = [[round(float(v), 3) for v in r] for r in parsed]
                st.session_state["wp_editor_ver"] += 1
                st.rerun()

    with col_imp2:
        st.subheader("CSV Import & Export")
        uploaded = st.file_uploader("Upload CSV or TXT waypoints", type=["csv", "txt"], key=f"up_{dim}")
        if uploaded is not None and st.button("Import Uploaded File"):
            content = uploaded.getvalue().decode("utf-8", errors="replace")
            parsed, parse_err = parse_custom_waypoints(content, dim)
            if parse_err:
                st.error(parse_err)
            elif parsed is not None:
                st.session_state[path_key] = [[round(float(v), 3) for v in r] for r in parsed]
                st.session_state["wp_editor_ver"] += 1
                st.rerun()

        export_df = pd.DataFrame(st.session_state[path_key], columns=coord_cols)
        st.download_button(
            "Download Current Waypoints CSV",
            export_df.to_csv(index=False),
            file_name=f"user_path_{dim}d.csv",
            mime="text/csv",
        )

with tab_resp:
    if sim_res is None or joint_metrics is None:
        st.info("Simulation responses will appear once all waypoints are valid.")
    else:
        st.subheader("Joint Angle & Torque Tracking")
        t_limits = [jp.torque_limit for jp in joint_params_list]
        fig_resp = build_joint_responses_figure(
            sim=sim_res,
            joint_names=arm.joint_names,
            torque_limits=t_limits,
            baseline=baseline_sim,
            show_noise=(noise_deg > 0.0),
        )
        st.plotly_chart(fig_resp, width="stretch")

        st.subheader("PID Term Decomposition")
        fig_pid = build_pid_breakdown_figure(sim_res, arm.joint_names)
        st.plotly_chart(fig_pid, width="stretch")

        summary_rows = []
        for j, name in enumerate(arm.joint_names):
            m = joint_metrics[j]
            summary_rows.append(
                {
                    "Joint": name,
                    "Overshoot (%)": format_metric(m["overshoot_pct"], "%", 1),
                    "Rise Time (s)": format_metric(m["rise_time"], "s", 3),
                    "Settling Time (s)": format_metric(m["settling_time"], "s", 3),
                    "Steady Error (deg)": f"{math.degrees(m['steady_error'] or 0.0):.2f}",
                    "Peak Torque (N m)": f"{float(np.max(np.abs(sim_res.torque[j]))):.2f}",
                }
            )
        st.dataframe(pd.DataFrame(summary_rows), width="stretch", hide_index=True)

with tab_data:
    if sim_res is None or pos_errors is None:
        st.info("Telemetry data will appear once all waypoints are valid.")
    else:
        data_dict = {"t": sim_res.t}
        for j in range(arm.dof):
            data_dict[f"theta{j}_deg"] = np.degrees(sim_res.theta[j])
            data_dict[f"target{j}_deg"] = np.degrees(sim_res.target_theta[j])
            data_dict[f"torque{j}_nm"] = sim_res.torque[j]
        axis_names = ("end_x", "end_y", "end_z") if is_3d else ("end_x", "end_y")
        for d, col_name in enumerate(axis_names):
            data_dict[col_name] = np.asarray(sim_res.end_pos[d], dtype=float)
        data_dict["pos_error_mm"] = pos_errors * 1000.0

        df = pd.DataFrame(data_dict)
        st.dataframe(df.iloc[::25].reset_index(drop=True), width="stretch")
        st.download_button(
            "Download Full Simulation CSV",
            df.to_csv(index=False),
            file_name="robo_pid_simulation.csv",
            mime="text/csv",
        )
