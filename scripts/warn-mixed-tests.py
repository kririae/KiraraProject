#!/usr/bin/env python3
"""Warns when a commit adds or modifies unit tests, especially alongside other files.

Always exits 0 (warning only) so mechanical updates remain possible when justified to the user.

Usage: warn-mixed-tests.py [staged-files...]
"""

import pathlib
import subprocess
import sys


INTEGRATION_TEST_PATHS = frozenset({"flux/Hydra/Tests/RenderTests.cpp"})


def is_unit_test(path):
    """Returns True if path belongs to a unit-test tree (excluding integration tests)."""
    posix = pathlib.PurePosixPath(path)
    if posix.as_posix() in INTEGRATION_TEST_PATHS:
        return False
    parts = posix.parts
    if ".agents" in parts or "Integration" in parts:
        return False
    return "Tests" in parts or "tests" in parts


def staged_files():
    """Returns staged paths from git index."""
    result = subprocess.run(
        ["git", "diff", "--cached", "--name-only", "--diff-filter=ACMR"],
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        return []
    return [line.strip() for line in result.stdout.splitlines() if line.strip()]


def main(argv):
    files = argv[1:] if len(argv) > 1 else staged_files()
    unit_tests = [path for path in files if is_unit_test(path)]
    if not unit_tests:
        return 0

    if len(unit_tests) < len(files):
        print(
            "WARNING: commit mixes other files with unit tests "
            f"({len(unit_tests)} unit-test file(s)): {', '.join(unit_tests)}",
            file=sys.stderr,
        )
        print(
            "  Separate new or expanded tests from production code. Justify required "
            "mechanical test changes to the user.",
            file=sys.stderr,
        )
    else:
        print(
            "WARNING: commit modifies unit tests "
            f"({len(unit_tests)} file(s)): {', '.join(unit_tests)}",
            file=sys.stderr,
        )
        print(
            "  Adding unit tests requires explicit authorization from the user. "
            "Prefer integration tests.",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
