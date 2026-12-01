#!/usr/bin/env python3
"""Behavioral tests for demo_logreg.py.

Run: python3 demo_logreg_test.py
"""

import importlib.util
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def _load_demo():
    spec = importlib.util.spec_from_file_location(
        "demo_logreg", os.path.join(HERE, "demo_logreg.py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


demo = _load_demo()


def test_repr_does_not_require_missing_bias_attribute():
    """Regression: __repr__ used to read self.bias, which is never set."""
    model = demo.initialize_model(3)
    assert not hasattr(model, "bias")
    text = repr(model)
    assert "intercept=" in text


def test_predict_respects_threshold_monotonicity():
    """Raising the threshold can only turn positives into negatives."""
    model = demo.initialize_model(2)
    X = np.array([[0.0, 0.0], [1.0, -1.0], [-2.0, 0.5]])
    low = demo.predict(model, X, threshold=0.1)
    high = demo.predict(model, X, threshold=0.9)
    assert set(np.unique(low)) <= {0, 1}
    assert np.all(high <= low)


def test_build_metrics_all_zero_predictions():
    """Issue #434 shape: no predicted positives must not raise."""
    y_true = np.array([1, 1, 0, 1, 0])
    y_pred = np.zeros(5, dtype=int)
    m = demo.build_metrics(y_true, y_pred)
    assert m["true_positives"] == 0
    assert m["false_negatives"] == 3
    assert m["accuracy"] == 0.4
    assert m["precision"] == 0.0
    assert m["recall"] == 0.0
    assert m["f1_score"] == 0.0


def test_threshold_tuning_returns_one_row_per_threshold():
    model = demo.initialize_model(2)
    X = np.random.default_rng(0).normal(size=(12, 2))
    y = np.array([0, 1] * 6)
    results = demo.demo_threshold_tuning(model, X, y)
    assert len(results) == 9
    assert [r["threshold"] for r in results] == [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


def test_main_returns_true():
    assert demo.main() is True


def main():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failures = 0
    for test in tests:
        try:
            test()
        except Exception as exc:  # noqa: BLE001 - report every failure, keep going
            failures += 1
            print(f"FAIL {test.__name__}: {type(exc).__name__}: {exc}")
        else:
            print(f"ok   {test.__name__}")
    print(f"\n{len(tests) - failures}/{len(tests)} passed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
