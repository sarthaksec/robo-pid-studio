"""Plotly figure builders for 2-DOF and 3-DOF robotic arm visualization and PID analysis."""
from __future__ import annotations

from typing import Optional, Sequence, Tuple

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from pid_controller import ArmSimResult

N_FRAMES = 80

ARM_BLUE = "#4C78FF"
ARM_ORANGE = "#FF8A3D"
TRAIL_COLOR = "#00CC96"
TARGET_COLOR = "#FF4B4B"
PLAN_COLOR = "#9CA3AF"
GHOST_COLOR = "#A855F7"


def sample_indices(n: int, n_frames: int = N_FRAMES) -> np.ndarray:
    """Evenly spaced indices into a simulation, always including the last sample."""
    if n <= 1:
        return np.array([0], dtype=int)
    idx = np.linspace(0, n - 1, min(n_frames, n)).astype(int)
    if idx[-1] != n - 1:
        idx = np.append(idx, n - 1)
    return np.unique(idx)


def animation_controls(times: np.ndarray, frame_ms: int, redraw: bool):
    """Return (updatemenus, sliders) with plain-text controls and no icons."""
    anim = dict(
        frame=dict(duration=frame_ms, redraw=redraw),
        transition=dict(duration=0),
        fromcurrent=False,
        mode="immediate",
    )
    stop = dict(
        frame=dict(duration=0, redraw=False),
        transition=dict(duration=0),
        mode="immediate",
    )
    menus = [
        dict(
            type="buttons",
            direction="left",
            showactive=False,
            x=0.0,
            y=-0.08,
            xanchor="left",
            yanchor="top",
            pad=dict(t=0, r=8),
            buttons=[
                dict(label="Play", method="animate", args=[None, anim]),
                dict(label="Pause", method="animate", args=[[None], stop]),
            ],
        )
    ]
    stride = max(1, len(times) // 8)
    steps = [
        dict(
            method="animate",
            label=(f"{t:.1f}s" if k % stride == 0 or k == len(times) - 1 else ""),
            args=[
                [str(k)],
                dict(
                    mode="immediate",
                    transition=dict(duration=0),
                    frame=dict(duration=0, redraw=redraw),
                ),
            ],
        )
        for k, t in enumerate(times)
    ]
    sliders = [
        dict(
            active=len(times) - 1,
            steps=steps,
            x=0.22,
            len=0.78,
            y=-0.08,
            yanchor="top",
            pad=dict(t=0, b=0),
            currentvalue=dict(visible=True, prefix="Time: "),
            ticklen=0,
        )
    ]
    return menus, sliders


# ----------------------------------------------------------------------
# 2D animated arm
# ----------------------------------------------------------------------
def build_arm_2d(
    ex1: np.ndarray,
    ey1: np.ndarray,
    ex2: np.ndarray,
    ey2: np.ndarray,
    times: np.ndarray,
    l1: float,
    l2: float,
    waypoints: np.ndarray,
    planned_path: Optional[np.ndarray] = None,
    ghost_elbow: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    ghost_end: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    frame_ms: int = 35,
) -> go.Figure:
    """Animated top-down 2-DOF planar arm with optional reference path and ghost comparison."""
    r_min, r_max = abs(l1 - l2), l1 + l2
    n = len(ex2)
    circle = np.linspace(0, 2 * np.pi, 160)
    bound = r_max * 1.15

    traces = [
        go.Scatter(
            x=r_max * np.cos(circle),
            y=r_max * np.sin(circle),
            mode="lines",
            line=dict(dash="dot", color="gray", width=1.5),
            name="Max reach",
        ),
        go.Scatter(
            x=r_min * np.cos(circle),
            y=r_min * np.sin(circle),
            mode="lines",
            line=dict(dash="dot", color="lightgray", width=1),
            name="Min reach",
            visible=r_min > 1e-4,
        ),
        go.Scatter(
            x=waypoints[:, 0],
            y=waypoints[:, 1],
            mode="markers",
            marker=dict(size=10, symbol="diamond", color=TARGET_COLOR),
            name="Target / Waypoints",
        ),
    ]

    if planned_path is not None and planned_path.shape[1] > 1:
        traces.append(
            go.Scatter(
                x=planned_path[0],
                y=planned_path[1],
                mode="lines",
                line=dict(color=PLAN_COLOR, width=2, dash="dash"),
                name="Planned path",
            )
        )

    dyn_indices: list[int] = []

    has_ghost = ghost_elbow is not None and ghost_end is not None
    if has_ghost:
        gx1, gy1 = ghost_elbow
        gx2, gy2 = ghost_end
        dyn_indices.append(len(traces))
        traces.append(
            go.Scatter(
                x=gx2,
                y=gy2,
                mode="lines",
                line=dict(color=GHOST_COLOR, width=2, dash="dot"),
                name="Baseline trail",
            )
        )
        dyn_indices.append(len(traces))
        traces.append(
            go.Scatter(
                x=[0.0, gx1[-1], gx2[-1]],
                y=[0.0, gy1[-1], gy2[-1]],
                mode="lines+markers",
                line=dict(color=GHOST_COLOR, width=4, dash="dash"),
                marker=dict(size=7, color=GHOST_COLOR),
                opacity=0.55,
                name="Baseline arm",
            )
        )

    dyn_indices.append(len(traces))
    traces.append(
        go.Scatter(
            x=ex2,
            y=ey2,
            mode="lines",
            line=dict(color=TRAIL_COLOR, width=2.5),
            name="End-effector trail",
        )
    )
    dyn_indices.append(len(traces))
    traces.append(
        go.Scatter(
            x=[0.0, ex1[-1], ex2[-1]],
            y=[0.0, ey1[-1], ey2[-1]],
            mode="lines+markers",
            line=dict(color=ARM_BLUE, width=8),
            marker=dict(size=11, color=ARM_ORANGE),
            name="Arm",
        )
    )

    frames = []
    for k in range(n):
        frame_data = []
        if has_ghost:
            gx1, gy1 = ghost_elbow
            gx2, gy2 = ghost_end
            frame_data.append(go.Scatter(x=gx2[: k + 1], y=gy2[: k + 1]))
            frame_data.append(go.Scatter(x=[0.0, gx1[k], gx2[k]], y=[0.0, gy1[k], gy2[k]]))
        frame_data.append(go.Scatter(x=ex2[: k + 1], y=ey2[: k + 1]))
        frame_data.append(go.Scatter(x=[0.0, ex1[k], ex2[k]], y=[0.0, ey1[k], ey2[k]]))
        frames.append(go.Frame(name=str(k), traces=dyn_indices, data=frame_data))

    fig = go.Figure(data=traces, frames=frames)
    menus, sliders = animation_controls(times, frame_ms, redraw=False)
    fig.update_layout(
        height=620,
        updatemenus=menus,
        sliders=sliders,
        uirevision="arm2d",
        margin=dict(l=20, r=20, t=30, b=95),
        xaxis=dict(range=[-bound, bound], title="X (m)", scaleanchor="y", scaleratio=1),
        yaxis=dict(range=[-bound, bound], title="Y (m)"),
        legend=dict(orientation="h", y=1.05),
    )
    return fig


# ----------------------------------------------------------------------
# 3D mesh helpers
# ----------------------------------------------------------------------
def _cylinder(p0, p1, radius: float, n: int = 14):
    """Vertices (x, y, z) of an open cylinder between two 3D points."""
    p0_arr = np.asarray(p0, dtype=float)
    p1_arr = np.asarray(p1, dtype=float)
    vec = p1_arr - p0_arr
    norm = float(np.linalg.norm(vec))
    if norm < 1e-9:
        d = np.array([0.0, 0.0, 1.0])
    else:
        d = vec / norm

    up = np.array([0.0, 0.0, 1.0]) if abs(d[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    u = np.cross(d, up)
    u_norm = float(np.linalg.norm(u))
    u = u / max(u_norm, 1e-9)
    v = np.cross(d, u)
    ang = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    ring = np.outer(np.cos(ang), u) + np.outer(np.sin(ang), v)
    pts = np.vstack([p0_arr + radius * ring, p1_arr + radius * ring])
    return pts[:, 0], pts[:, 1], pts[:, 2]


def _cylinder_faces(n: int = 14):
    i, j, k = [], [], []
    for a in range(n):
        b = (a + 1) % n
        i += [a, b]
        j += [b, n + b]
        k += [n + a, n + a]
    return i, j, k


def _mesh(p0, p1, radius: float, color: str, faces, name: str = "", showlegend: bool = False):
    x, y, z = _cylinder(p0, p1, radius)
    return go.Mesh3d(
        x=x,
        y=y,
        z=z,
        i=faces[0],
        j=faces[1],
        k=faces[2],
        color=color,
        name=name,
        flatshading=True,
        opacity=1.0,
        showlegend=showlegend,
        lighting=dict(ambient=0.55, diffuse=0.85, specular=0.35, roughness=0.5),
    )


# ----------------------------------------------------------------------
# 3D planar pedestal arm (2-DOF in 3D view)
# ----------------------------------------------------------------------
def build_arm_3d(
    ex1: np.ndarray,
    ey1: np.ndarray,
    ex2: np.ndarray,
    ey2: np.ndarray,
    times: np.ndarray,
    l1: float,
    l2: float,
    target: Tuple[float, float],
    frame_ms: int = 35,
) -> go.Figure:
    """Rotatable 3D cylindrical-mesh visualization of a 2-DOF planar arm on a pedestal."""
    reach = l1 + l2
    n = len(ex2)
    r = 0.035 * reach
    height = 0.22 * reach
    z2 = height + 2.3 * r
    bound = reach * 1.15
    faces = _cylinder_faces()
    circle = np.linspace(0, 2 * np.pi, 140)

    static = [
        go.Mesh3d(
            x=[-bound, bound, bound, -bound],
            y=[-bound, -bound, bound, bound],
            z=[0, 0, 0, 0],
            i=[0, 0],
            j=[1, 2],
            k=[2, 3],
            color="gray",
            opacity=0.16,
            showlegend=False,
            hoverinfo="skip",
        ),
        go.Scatter3d(
            x=reach * np.cos(circle),
            y=reach * np.sin(circle),
            z=np.zeros_like(circle),
            mode="lines",
            line=dict(color="gray", width=3, dash="dot"),
            name="Max reach",
            hoverinfo="skip",
        ),
        _mesh((0, 0, 0), (0, 0, height + r), 1.7 * r, "#7A7F8C", faces, name="Pedestal"),
        go.Scatter3d(
            x=[target[0], target[0]],
            y=[target[1], target[1]],
            z=[0, z2 + r],
            mode="lines+markers",
            line=dict(color=TARGET_COLOR, width=3, dash="dash"),
            marker=dict(size=[1, 7], color=TARGET_COLOR, symbol="diamond"),
            name="Target",
        ),
    ]

    def pose(k: int):
        p_base = (0, 0, height)
        p_el1 = (ex1[k], ey1[k], height)
        p_el2 = (ex1[k], ey1[k], z2)
        p_end = (ex2[k], ey2[k], z2)
        link1 = _mesh(p_base, p_el1, r, ARM_BLUE, faces)
        link2 = _mesh(p_el2, p_end, r, ARM_ORANGE, faces)
        post = _mesh((ex1[k], ey1[k], height - r), (ex1[k], ey1[k], z2 + r), 1.3 * r, "#B0B6C3", faces)
        joints = go.Scatter3d(
            x=[0, ex1[k], ex2[k]],
            y=[0, ey1[k], ey2[k]],
            z=[height + r, z2 + r, z2 + r],
            mode="markers",
            marker=dict(size=5, color="white"),
            showlegend=False,
        )
        trail = go.Scatter3d(
            x=ex2[: k + 1],
            y=ey2[: k + 1],
            z=np.full(k + 1, z2 + r),
            mode="lines",
            line=dict(color=TRAIL_COLOR, width=5),
            name="End-effector path",
        )
        return [link1, link2, post, joints, trail]

    dynamic = pose(n - 1)
    dyn_idx = list(range(len(static), len(static) + len(dynamic)))
    frames = []
    for k in range(n):
        p = pose(k)
        frames.append(
            go.Frame(
                name=str(k),
                traces=dyn_idx,
                data=[
                    go.Mesh3d(x=p[0].x, y=p[0].y, z=p[0].z),
                    go.Mesh3d(x=p[1].x, y=p[1].y, z=p[1].z),
                    go.Mesh3d(x=p[2].x, y=p[2].y, z=p[2].z),
                    go.Scatter3d(x=p[3].x, y=p[3].y, z=p[3].z),
                    go.Scatter3d(x=p[4].x, y=p[4].y, z=p[4].z),
                ],
            )
        )

    fig = go.Figure(data=static + dynamic, frames=frames)
    menus, sliders = animation_controls(times, frame_ms, redraw=True)
    fig.update_layout(
        height=620,
        updatemenus=menus,
        sliders=sliders,
        margin=dict(l=0, r=0, t=10, b=95),
        showlegend=False,
        uirevision="arm3d_planar",
        scene=dict(
            xaxis=dict(range=[-bound, bound], title="X (m)"),
            yaxis=dict(range=[-bound, bound], title="Y (m)"),
            zaxis=dict(range=[0, z2 + 4 * r], title="Z (m)"),
            aspectmode="data",
            camera=dict(eye=dict(x=1.5, y=-1.7, z=1.1)),
        ),
    )
    return fig


# ----------------------------------------------------------------------
# 3D articulated arm (3-DOF with cylindrical meshes + ghost comparison)
# ----------------------------------------------------------------------
def build_arm_3d_articulated(
    elbow_xyz: Tuple[np.ndarray, np.ndarray, np.ndarray],
    end_xyz: Tuple[np.ndarray, np.ndarray, np.ndarray],
    times: np.ndarray,
    l1: float,
    l2: float,
    base_height: float,
    waypoints: np.ndarray,
    planned_path: Optional[np.ndarray] = None,
    ghost_elbow: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
    ghost_end: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
    frame_ms: int = 35,
) -> go.Figure:
    """Animated 3D articulated arm using shaded cylindrical links and persistent camera."""
    ex1, ey1, ez1 = elbow_xyz
    ex2, ey2, ez2 = end_xyz
    reach = l1 + l2
    n = len(ex2)
    r = 0.032 * reach
    bound = reach * 1.15
    z_top = max(base_height + reach * 1.1, float(np.max(ez2)) + 0.15)
    faces = _cylinder_faces()
    circle = np.linspace(0, 2 * np.pi, 140)

    static = [
        # Ground plane at z = 0
        go.Mesh3d(
            x=[-bound, bound, bound, -bound],
            y=[-bound, -bound, bound, bound],
            z=[0, 0, 0, 0],
            i=[0, 0],
            j=[1, 2],
            k=[2, 3],
            color="#6B7280",
            opacity=0.14,
            showlegend=False,
            hoverinfo="skip",
        ),
        # Ground workspace ring
        go.Scatter3d(
            x=reach * np.cos(circle),
            y=reach * np.sin(circle),
            z=np.zeros_like(circle),
            mode="lines",
            line=dict(color="gray", width=2, dash="dot"),
            name="Max XY reach",
            hoverinfo="skip",
        ),
        # Base pedestal cylinder up to shoulder pivot
        _mesh((0.0, 0.0, 0.0), (0.0, 0.0, max(base_height, 0.05)), 1.65 * r, "#6B7280", faces, name="Pedestal"),
        # Waypoints / targets
        go.Scatter3d(
            x=waypoints[:, 0],
            y=waypoints[:, 1],
            z=waypoints[:, 2],
            mode="markers",
            marker=dict(size=6, symbol="diamond", color=TARGET_COLOR),
            name="Target / Waypoints",
        ),
    ]

    if planned_path is not None and planned_path.shape[1] > 1:
        static.append(
            go.Scatter3d(
                x=planned_path[0],
                y=planned_path[1],
                z=planned_path[2],
                mode="lines",
                line=dict(color=PLAN_COLOR, width=3, dash="dash"),
                name="Planned path",
            )
        )

    has_ghost = ghost_elbow is not None and ghost_end is not None

    def pose(k: int):
        p_sh = (0.0, 0.0, base_height)
        p_el = (float(ex1[k]), float(ey1[k]), float(ez1[k]))
        p_ee = (float(ex2[k]), float(ey2[k]), float(ez2[k]))

        link1 = _mesh(p_sh, p_el, r, ARM_BLUE, faces, name="Link 1")
        link2 = _mesh(p_el, p_ee, 0.85 * r, ARM_ORANGE, faces, name="Link 2")
        joints = go.Scatter3d(
            x=[0.0, p_el[0], p_ee[0]],
            y=[0.0, p_el[1], p_ee[1]],
            z=[base_height, p_el[2], p_ee[2]],
            mode="markers",
            marker=dict(size=[7, 7, 6], color=["#E5E7EB", "#E5E7EB", TRAIL_COLOR]),
            name="Joints",
            showlegend=False,
        )
        trail = go.Scatter3d(
            x=ex2[: k + 1],
            y=ey2[: k + 1],
            z=ez2[: k + 1],
            mode="lines",
            line=dict(color=TRAIL_COLOR, width=5),
            name="End-effector trail",
        )
        items = [link1, link2, joints, trail]
        if has_ghost:
            gx1, gy1, gz1 = ghost_elbow
            gx2, gy2, gz2 = ghost_end
            ghost_trail = go.Scatter3d(
                x=gx2[: k + 1],
                y=gy2[: k + 1],
                z=gz2[: k + 1],
                mode="lines",
                line=dict(color=GHOST_COLOR, width=3, dash="dot"),
                name="Baseline trail",
            )
            ghost_arm = go.Scatter3d(
                x=[0.0, float(gx1[k]), float(gx2[k])],
                y=[0.0, float(gy1[k]), float(gy2[k])],
                z=[base_height, float(gz1[k]), float(gz2[k])],
                mode="lines+markers",
                line=dict(color=GHOST_COLOR, width=5, dash="dash"),
                marker=dict(size=4, color=GHOST_COLOR),
                opacity=0.6,
                name="Baseline arm",
            )
            items.extend([ghost_trail, ghost_arm])
        return items

    dynamic = pose(n - 1)
    dyn_idx = list(range(len(static), len(static) + len(dynamic)))

    frames = []
    for k in range(n):
        p = pose(k)
        frame_data = [
            go.Mesh3d(x=p[0].x, y=p[0].y, z=p[0].z),
            go.Mesh3d(x=p[1].x, y=p[1].y, z=p[1].z),
            go.Scatter3d(x=p[2].x, y=p[2].y, z=p[2].z),
            go.Scatter3d(x=p[3].x, y=p[3].y, z=p[3].z),
        ]
        if has_ghost:
            frame_data.append(go.Scatter3d(x=p[4].x, y=p[4].y, z=p[4].z))
            frame_data.append(go.Scatter3d(x=p[5].x, y=p[5].y, z=p[5].z))
        frames.append(go.Frame(name=str(k), traces=dyn_idx, data=frame_data))

    fig = go.Figure(data=static + dynamic, frames=frames)
    menus, sliders = animation_controls(times, frame_ms, redraw=True)
    fig.update_layout(
        height=640,
        updatemenus=menus,
        sliders=sliders,
        margin=dict(l=0, r=0, t=10, b=95),
        uirevision="arm3d",
        legend=dict(orientation="h", y=1.02),
        scene=dict(
            xaxis=dict(range=[-bound, bound], title="X (m)"),
            yaxis=dict(range=[-bound, bound], title="Y (m)"),
            zaxis=dict(range=[0.0, z_top], title="Z (m)"),
            aspectmode="data",
            camera=dict(eye=dict(x=1.45, y=-1.55, z=1.05)),
        ),
    )
    return fig


# ----------------------------------------------------------------------
# Joint response & PID breakdown plots
# ----------------------------------------------------------------------
def build_joint_responses_figure(
    sim: ArmSimResult,
    joint_names: Sequence[str],
    torque_limits: Sequence[float],
    baseline: Optional[ArmSimResult] = None,
    show_noise: bool = False,
) -> go.Figure:
    """Plot angle tracking and motor/gravity torque for every joint."""
    dof = len(joint_names)
    titles = list(joint_names) + [f"{name.split('(')[0].strip()} Torque" for name in joint_names]
    fig = make_subplots(
        rows=2,
        cols=dof,
        shared_xaxes=True,
        vertical_spacing=0.14,
        subplot_titles=titles,
    )

    for j in range(dof):
        col = j + 1
        show_leg = j == 0
        if show_noise:
            fig.add_trace(
                go.Scatter(
                    x=sim.t,
                    y=np.degrees(sim.measured_theta[j]),
                    mode="lines",
                    line=dict(color="#93C5FD", width=1),
                    name="Measured (noisy)",
                    legendgroup="meas",
                    showlegend=show_leg,
                ),
                row=1,
                col=col,
            )
        if baseline is not None:
            fig.add_trace(
                go.Scatter(
                    x=baseline.t,
                    y=np.degrees(baseline.theta[j]),
                    mode="lines",
                    line=dict(color=GHOST_COLOR, width=2, dash="dot"),
                    name="Baseline",
                    legendgroup="base",
                    showlegend=show_leg,
                ),
                row=1,
                col=col,
            )
        fig.add_trace(
            go.Scatter(
                x=sim.t,
                y=np.degrees(sim.target_theta[j]),
                mode="lines",
                line=dict(color=TARGET_COLOR, width=2, dash="dash"),
                name="Target",
                legendgroup="target",
                showlegend=show_leg,
            ),
            row=1,
            col=col,
        )
        fig.add_trace(
            go.Scatter(
                x=sim.t,
                y=np.degrees(sim.theta[j]),
                mode="lines",
                line=dict(color=ARM_BLUE, width=2.5),
                name="Actual",
                legendgroup="actual",
                showlegend=show_leg,
            ),
            row=1,
            col=col,
        )

        # Row 2: Torques
        fig.add_trace(
            go.Scatter(
                x=sim.t,
                y=sim.torque[j],
                mode="lines",
                line=dict(color=TRAIL_COLOR, width=2),
                name="Motor torque",
                legendgroup="tau",
                showlegend=show_leg,
            ),
            row=2,
            col=col,
        )
        if np.any(np.abs(sim.gravity_torque[j]) > 1e-6):
            fig.add_trace(
                go.Scatter(
                    x=sim.t,
                    y=sim.gravity_torque[j],
                    mode="lines",
                    line=dict(color=ARM_ORANGE, width=1.5, dash="dash"),
                    name="Gravity load",
                    legendgroup="grav",
                    showlegend=show_leg,
                ),
                row=2,
                col=col,
            )
        t_lim = float(torque_limits[j])
        fig.add_hline(y=t_lim, line=dict(dash="dot", color="gray"), row=2, col=col)
        fig.add_hline(y=-t_lim, line=dict(dash="dot", color="gray"), row=2, col=col)
        fig.update_yaxes(title_text="deg", row=1, col=col)
        fig.update_yaxes(title_text="N m", row=2, col=col)
        fig.update_xaxes(title_text="Time (s)", row=2, col=col)

    fig.update_layout(
        height=580,
        uirevision="responses",
        margin=dict(l=15, r=15, t=45, b=20),
        legend=dict(orientation="h", y=1.08),
    )
    return fig


def build_pid_breakdown_figure(sim: ArmSimResult, joint_names: Sequence[str]) -> go.Figure:
    """Plot P, I, D, Feedforward, and Total torque terms per joint."""
    dof = len(joint_names)
    fig = make_subplots(
        rows=1,
        cols=dof,
        shared_yaxes=False,
        subplot_titles=[f"{name} Control Terms" for name in joint_names],
    )
    series = [
        ("P", sim.p_term, "#3B82F6", "solid"),
        ("I", sim.i_term, "#10B981", "solid"),
        ("D", sim.d_term, "#F59E0B", "solid"),
        ("Feedforward", sim.ff_term, "#A855F7", "dash"),
        ("Total (saturated)", sim.torque, "#EF4444", "dot"),
    ]
    for j in range(dof):
        col = j + 1
        show_leg = j == 0
        for label, arr, color, dash in series:
            if label == "Feedforward" and not np.any(np.abs(arr[j]) > 1e-6):
                continue
            fig.add_trace(
                go.Scatter(
                    x=sim.t,
                    y=arr[j],
                    mode="lines",
                    line=dict(color=color, width=2, dash=dash),
                    name=label,
                    legendgroup=label,
                    showlegend=show_leg,
                ),
                row=1,
                col=col,
            )
        fig.update_xaxes(title_text="Time (s)", row=1, col=col)
        fig.update_yaxes(title_text="Torque (N m)", row=1, col=col)

    fig.update_layout(
        height=400,
        uirevision="pid_breakdown",
        margin=dict(l=15, r=15, t=45, b=20),
        legend=dict(orientation="h", y=1.12),
    )
    return fig
