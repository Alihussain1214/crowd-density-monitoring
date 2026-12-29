"""Stage 2 environment verification script.

Checks that the required Python libraries for this stage are installed inside
the virtual environment and prints their versions.
"""

import importlib
import sys

REQUIRED_PACKAGES = [
    ("cv2", "opencv-python-headless"),
    ("numpy", "numpy"),
    ("pandas", "pandas"),
    ("streamlit", "streamlit"),
    ("plotly", "plotly"),
]


def main() -> int:
    print("=== Python Environment Verification ===")
    print(f"Python executable : {sys.executable}")
    print(f"Python version    : {sys.version.split()[0]}")
    print()

    errors = []

    for module_name, package_name in REQUIRED_PACKAGES:
        try:
            module = importlib.import_module(module_name)
            version = getattr(module, "__version__", "unknown")
            print(f"[OK]   {module_name:<12} ({package_name}) -> version {version}")
        except Exception as exc:
            print(f"[FAIL] {module_name:<12} ({package_name}) -> {type(exc).__name__}: {exc}")
            errors.append((module_name, package_name, exc))

    print()
    if errors:
        print(f"ERROR: {len(errors)} required package(s) failed to import.")
        print("Try activating .venv and installing missing packages:")
        print("  source .venv/bin/activate")
        missing = " ".join(pkg for _, pkg, _ in errors)
        print(f"  pip install {missing}")
        return 1

    print("SUCCESS: All required Stage 2 Python libraries imported successfully!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
