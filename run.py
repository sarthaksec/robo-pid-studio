"""One-command launcher for Robo PID Studio.

Checks dependencies, optionally runs the unit test suite, and launches the
Streamlit application.
"""
from __future__ import annotations

import argparse
import importlib
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent
REQUIRED_MODULES = ("streamlit", "plotly", "numpy", "pandas")


def ensure_dependencies() -> None:
    """Install packages from requirements.txt if any core dependency is missing."""
    missing = []
    for mod in REQUIRED_MODULES:
        try:
            importlib.import_module(mod)
        except ImportError:
            missing.append(mod)

    if missing:
        print(f"Missing packages ({', '.join(missing)}). Installing from requirements.txt...")
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "-r", str(ROOT / "requirements.txt")],
            cwd=str(ROOT),
        )


def run_tests() -> None:
    """Execute the unit and integration test suite."""
    print("Running test suite...")
    subprocess.check_call([sys.executable, "-m", "unittest", "discover", "-v"], cwd=str(ROOT))


def launch_app(port: int, headless: bool) -> int:
    """Start the Streamlit app on the specified port."""
    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(ROOT / "app3dof.py"),
        "--server.port",
        str(port),
    ]
    if headless:
        cmd.extend(["--server.headless", "true"])

    print(f"Starting Robo PID Studio at http://localhost:{port} ...")
    return subprocess.call(cmd, cwd=str(ROOT))


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Robo PID Studio.")
    parser.add_argument("--port", type=int, default=8501, help="Streamlit server port (default: 8501)")
    parser.add_argument("--skip-tests", action="store_true", help="Skip running tests before launch")
    parser.add_argument("--test-only", action="store_true", help="Run tests only without starting Streamlit")
    parser.add_argument("--headless", action="store_true", help="Do not automatically open a browser tab")
    args = parser.parse_args()

    ensure_dependencies()
    if not args.skip_tests or args.test_only:
        run_tests()
    if args.test_only:
        return 0
    return launch_app(port=args.port, headless=args.headless)


if __name__ == "__main__":
    raise SystemExit(main())
