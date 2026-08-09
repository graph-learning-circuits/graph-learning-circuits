"""``.data.copy_()`` severs the autograd graph.

Used to write mask parameters from graph-model outputs, it leaves the graph model
receiving no gradient at all from the patched model, while training proceeds and reports
a loss the whole time.
``object.__setattr__(wrapper, "patch_mask", tensor)`` is the assignment that keeps the
path connected.
"""

from pathlib import Path

ALLOWLIST = []

TRAINING_DIR = Path(__file__).parent.parent.parent.parent.parent / "src" / "mi" / "importance" / "training"


def test_no_data_copy_in_training_code():
    assert TRAINING_DIR.is_dir(), f"TRAINING_DIR does not exist: {TRAINING_DIR}"
    assert list(TRAINING_DIR.glob("*.py")), f"No Python files found in {TRAINING_DIR}"

    violations = []

    for py_file in sorted(TRAINING_DIR.glob("*.py")):
        with open(py_file) as f:
            for line_no, line in enumerate(f, 1):
                if ".data.copy_(" not in line:
                    continue

                # Check allowlist
                allowed = any(
                    py_file.name == fname and substr in line
                    for fname, substr in ALLOWLIST
                )
                if not allowed:
                    violations.append(f"{py_file.name}:{line_no}: {line.strip()}")

    assert not violations, (
        ".data.copy_() severs autograd! Use object.__setattr__() instead.\n"
        "Violations:\n" + "\n".join(f"  {v}" for v in violations) + "\n"
        "If this is intentional (e.g., initialization), add to ALLOWLIST in this test."
    )
