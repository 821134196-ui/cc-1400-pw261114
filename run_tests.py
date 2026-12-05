#!/usr/bin/env python3
"""Zero-dependency test runner for the vecbatch suite.

Usage:
    python3 run_tests.py              # run all tests verbosely
    python3 run_tests.py -q           # quiet
    python3 run_tests.py tests/test_operator_contract.py
"""

import os
import sys
import unittest

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

TESTS_DIR = os.path.join(ROOT, "tests")


def main(argv: list[str]) -> int:
    if len(argv) > 1 and os.path.exists(argv[1]):
        # Allow pointing at a specific test file.
        path = os.path.abspath(argv[1])
        if os.path.dirname(path) != TESTS_DIR:
            sys.path.insert(0, os.path.dirname(path))
        loader = unittest.TestLoader()
        suite = loader.discover(os.path.dirname(path), top_level_dir=ROOT,
                                pattern=os.path.basename(path))
        args = argv[2:]
    else:
        loader = unittest.TestLoader()
        suite = loader.discover(TESTS_DIR, top_level_dir=ROOT, pattern="test_*.py")
        args = argv[1:]

    verbosity = 2 if not args or "-q" not in args else 1
    if "-q" in args:
        verbosity = 1
    runner = unittest.TextTestRunner(verbosity=verbosity)
    result = runner.run(suite)
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
