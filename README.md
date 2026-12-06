# Robo PID Studio

Interactive 2-DOF planar and spine-centered 3-DOF humanoid robotic arm simulator featuring object-oriented kinematics, coupled rigid-body physics, discrete PID control with gravity feedforward, strictly user-defined trajectory authoring, and a 60 FPS Three.js WebGL studio.

**Authors:** Sarthak Agnihotri, Akshat Shukla, Pritee Gupta

## Highlights

- **Spine-Centered 3-DOF & 2-DOF Kinematics (`kinematics.py`)**
  - `RobotArm` abstract base class with concrete `Planar2DOFArm` and `Articulated3DOFArm` implementations.
  - Analytical inverse and forward kinematics supporting lateral shoulder offset $d_{\text{sh}}$, shortest-angle unwrapping (`shortest_angular_target`), joint limits, floor clearance ($z \ge 0$), and wrist/elbow singularity checks.
- **Coupled Rigid-Body Dynamics & Discrete PID Control (`pid_controller.py`)**
  - `Controller` abstract base class implemented by `PIDController` and `FeedforwardPID`.
  - Configuration-dependent waist and shoulder effective inertia $J_{\text{eff}}(q)$, coupled Lagrangian gravity torques, conditional anti-windup, first-order derivative low-pass filtering, encoder noise injection, and pole-placement auto-tuning (`auto_tune_pid`).
- **Strictly User-Defined Trajectory Authoring (`trajectory.py`)**
  - `TrajectoryGenerator` supports **Minimum-Jerk** ($10u^3 - 15u^4 + 6u^5$), **Trapezoidal**, and **Step** profiles across **Joint-Space** or **Cartesian Straight-Line** paths.
  - Single-pass execution by default ($K_1 \rightarrow \dots \rightarrow K_M$ then hold) with live keyframe validation via `validate_waypoints` and bulk text/CSV parsing via `parse_custom_waypoints`.
- **60 FPS Three.js WebGL Studio (`threejs_viewer.py` & `app3dof.py`)**
  - Click-to-place 3D keyframes directly onto an adjustable translucent Plane $Z$ raycast plane, live reachability hover feedback, `Capture Hand`, editable `st.data_editor` table, and ghost baseline comparisons.
  - Multiple 3D robot models loaded from local vendored assets (`Reachy2Arm.glb`, `RobotExpressive.glb`, Anatomical Arm, CAD Cylinders) with uninterrupted live camera modes (`Iso`, `Front`, `Side`, `Top`, `Follow`, `Free Orbit`).
- **Diagnostics & Automated Tests (`visuals.py` & `test_robo_pid.py`)**
  - Interactive Plotly 2D arm animations, multi-joint step/tracking response plots, and P/I/D/Feedforward torque effort decompositions.
  - Automated `unittest` + headless Streamlit `AppTest` suite (`13` test cases).

## Repository Structure

```text
.
├── app3dof.py                 # Streamlit Control Studio application
├── kinematics.py              # RobotArm ABC, Planar2DOFArm, Articulated3DOFArm
├── pid_controller.py          # Controller ABC, PIDController, FeedforwardPID, ArmSimulator
├── trajectory.py              # TrajectoryGenerator, time profiles, waypoint validation
├── threejs_viewer.py          # Interactive 60 FPS Three.js WebGL viewer & v2 keyframe trigger
├── visuals.py                 # Plotly 2D, joint-response, and PID breakdown figure builders
├── run.py                     # One-command dependency check, test runner, and launcher
├── run.ps1                    # PowerShell wrapper for run.py
├── test_robo_pid.py           # 13 unit and Streamlit AppTest integration tests
├── requirements.txt           # Python dependencies
├── assets/
│   ├── Reachy2Arm.glb         # Pollen Reachy 2 humanoid arm GLB model
│   ├── RobotExpressive.glb    # Articulated humanoid GLB model
│   └── vendor/                # Offline Three.js, OrbitControls, and GLTFLoader scripts
└── paper/
    ├── robo_pid_studio_paper.tex   # Overleaf IEEE two-column research paper source
    ├── robo_pid_studio_paper.pdf   # Compiled 4-page IEEE paper
    ├── robo_pid_studio_slides.tex  # Overleaf portrait Beamer slides source
    ├── robo_pid_studio_slides.pdf  # Compiled 6-page portrait presentation
    └── figures/                    # Vector PDF simulation figures used in paper & slides
```

## Quick Start

### Option 1: One-Command Launcher

```bash
python run.py
```

Or on Windows PowerShell:

```powershell
.\run.ps1
```

Available launcher options:

```bash
python run.py --port 8501 --skip-tests --headless
python run.py --test-only
```

### Option 2: Manual Setup

```bash
pip install -r requirements.txt
streamlit run app3dof.py
```

## Running Tests

```bash
python -m unittest test_robo_pid.py -v
```

## Research Paper & Presentation

- IEEE Paper: [paper/robo_pid_studio_paper.pdf](paper/robo_pid_studio_paper.pdf) (source: [paper/robo_pid_studio_paper.tex](paper/robo_pid_studio_paper.tex))
- Portrait Beamer Slides (6 pages): [paper/robo_pid_studio_slides.pdf](paper/robo_pid_studio_slides.pdf) (source: [paper/robo_pid_studio_slides.tex](paper/robo_pid_studio_slides.tex))
