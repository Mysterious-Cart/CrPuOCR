"""Zero-dependency test runner.

pytest is not installed in the shared torch environment, and we do not want to
mutate another project's venv or download torch again. The tests use plain asserts
and need no fixtures, so this runner discovers and executes them directly.

Usage:
    python tests/run_tests.py
"""

from __future__ import annotations

import importlib.util
import inspect
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

SKIP = {"run_tests.py", "__init__.py"}


def load_module(path: Path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # type: ignore[union-attr]
    return module


def main() -> int:
    tests_dir = Path(__file__).resolve().parent
    files = sorted(p for p in tests_dir.glob("test_*.py") if p.name not in SKIP)

    passed = failed = 0
    failures: list[tuple[str, str]] = []

    for path in files:
        module = load_module(path)
        for name, fn in inspect.getmembers(module, inspect.isfunction):
            if not name.startswith("test_"):
                continue
            label = f"{path.stem}::{name}"
            try:
                fn()
                passed += 1
                print(f"  PASS  {label}")
            except Exception:
                failed += 1
                failures.append((label, traceback.format_exc()))
                print(f"  FAIL  {label}")

    print(f"\n{passed} passed, {failed} failed")
    for label, tb in failures:
        print(f"\n=== {label} ===\n{tb}")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
