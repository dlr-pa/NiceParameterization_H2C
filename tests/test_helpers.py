"""Unit tests for file readers, helper functions, classifier and extrapolation check."""
import numpy as np
import pytest

import NiceParameterization as nice

WEIGHTS_DIR = nice.path_ref  # absolute path to WeightsAndScales/, next to NiceParameterization.py


# ---------------------------------------------------------------------------
# read_weights
# ---------------------------------------------------------------------------

def test_read_weights_parses_shape_matrix_and_bias(tmp_path):
    f = tmp_path / "weights_test.dat"
    f.write_text("2 3\n1 2 3\n4 5 6\n0.1 0.2 0.3\n")

    weights, bias = nice.read_weights(str(f))

    assert weights.shape == (2, 3)
    assert bias.shape == (1, 3)
    np.testing.assert_array_equal(weights, [[1, 2, 3], [4, 5, 6]])
    np.testing.assert_allclose(bias, [[0.1, 0.2, 0.3]])


def test_read_weights_handles_scientific_notation(tmp_path):
    f = tmp_path / "weights_sci.dat"
    f.write_text("1 2\n1.5e-3 -2.0e+2\n7e0 -1.0\n")

    weights, bias = nice.read_weights(str(f))

    np.testing.assert_allclose(weights, [[1.5e-3, -2.0e2]])
    np.testing.assert_allclose(bias, [[7.0, -1.0]])


# ---------------------------------------------------------------------------
# read_scales
# ---------------------------------------------------------------------------

def test_read_scales_parses_means_and_stds(tmp_path):
    f = tmp_path / "scales_test.dat"
    f.write_text("3\n1.0 2.0 3.0\n0.5 0.25 0.125\n")

    mean, std = nice.read_scales(str(f))

    assert mean.shape == (1, 3)
    assert std.shape == (1, 3)
    np.testing.assert_allclose(mean, [[1.0, 2.0, 3.0]])
    np.testing.assert_allclose(std, [[0.5, 0.25, 0.125]])


# ---------------------------------------------------------------------------
# read_scaleParams
# ---------------------------------------------------------------------------

def test_read_scaleParams_returns_ycrit_and_alpha(tmp_path):
    f = tmp_path / "scaleParams_test.dat"
    f.write_text("1.0e11\n5.0\n")

    Y_crit, alpha = nice.read_scaleParams(str(f))

    assert Y_crit == pytest.approx(1e11)
    assert alpha == pytest.approx(5.0)


# ---------------------------------------------------------------------------
# All shipped parameter files load with consistent shapes
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("folder, suffix, n_inputs", [
    ("ReducedNet", "redParams", 3),
    ("FullNet", "allParams", 6),
])
def test_shipped_regression_networks_have_consistent_shapes(folder, suffix, n_inputs):
    weights_HL, bias_HL = nice.read_weights(WEIGHTS_DIR + f"{folder}/weights_HiddenLayer_{suffix}.dat")
    weights_OL, bias_OL = nice.read_weights(WEIGHTS_DIR + f"{folder}/weights_OutputLayer_{suffix}.dat")
    mean, std = nice.read_scales(WEIGHTS_DIR + f"{folder}/scales_Input_{suffix}.dat")

    n_hidden = weights_HL.shape[1]
    assert weights_HL.shape[0] == n_inputs
    assert bias_HL.shape == (1, n_hidden)
    assert weights_OL.shape == (n_hidden, 1)
    assert bias_OL.shape == (1, 1)
    assert mean.shape == (1, n_inputs)
    assert std.shape == (1, n_inputs)
    assert np.all(std > 0)
    assert all(np.all(np.isfinite(a)) for a in (weights_HL, bias_HL, weights_OL, bias_OL, mean, std))


def test_shipped_classification_network_has_six_inputs():
    weights_HL, _ = nice.read_weights(WEIGHTS_DIR + "ClassificationNet/weights_HiddenLayer_classification.dat")
    mean, std = nice.read_scales(WEIGHTS_DIR + "ClassificationNet/scales_Input_classification.dat")
    assert weights_HL.shape[0] == 6
    assert mean.shape == (1, 6)
    assert std.shape == (1, 6)
    assert np.all(std > 0)


# ---------------------------------------------------------------------------
# logistic_function
# ---------------------------------------------------------------------------

def test_logistic_is_half_at_centre():
    assert nice.logistic_function(0.0) == pytest.approx(0.5)
    assert nice.logistic_function(3.0, x0=3.0, alpha=7.0) == pytest.approx(0.5)


def test_logistic_is_symmetric_about_centre():
    d = np.linspace(0.01, 2.0, 25)
    up = nice.logistic_function(1.0 + d, x0=1.0, alpha=4.0)
    down = nice.logistic_function(1.0 - d, x0=1.0, alpha=4.0)
    np.testing.assert_allclose(up + down, 1.0, rtol=1e-12)


def test_logistic_limits_and_monotonicity():
    x = np.linspace(-10, 10, 201)
    y = nice.logistic_function(x, x0=0, alpha=2)
    assert np.all(np.diff(y) > 0)
    assert y[0] < 1e-6
    assert y[-1] > 1 - 1e-6


def test_larger_alpha_gives_steeper_transition():
    x = 0.1
    assert nice.logistic_function(x, alpha=10) > nice.logistic_function(x, alpha=1) > 0.5


def test_logistic_accepts_arrays_and_returns_array():
    out = nice.logistic_function(np.array([0.0, 1.0]), x0=0.0, alpha=1.0)
    assert isinstance(out, np.ndarray)
    assert out.shape == (2,)


# ---------------------------------------------------------------------------
# HybridCoordinates_ref
# ---------------------------------------------------------------------------

def test_hybrid_reference_grid_starts_at_zero_and_has_expected_length():
    Y_ref, Y_trans_ref = nice.HybridCoordinates_ref(Y_crit=1e10, alpha=5)
    assert Y_ref.shape == (10001,)
    assert Y_trans_ref.shape == Y_ref.shape
    assert Y_ref[0] == 0.0
    assert Y_ref[1] == pytest.approx(1.0)
    assert Y_ref[-1] == pytest.approx(1e13)


def test_hybrid_transform_is_strictly_increasing():
    # Monotonicity is required so that np.interp can invert the transform.
    _, Y_trans_ref = nice.HybridCoordinates_ref(Y_crit=1e10, alpha=5)
    assert np.all(np.diff(Y_trans_ref) > 0)


def test_hybrid_transform_is_linear_far_above_ycrit():
    Y_crit = 1e10
    alpha = 5
    Y_ref, Y_trans_ref = nice.HybridCoordinates_ref(Y_crit=Y_crit, alpha=alpha)

    far = Y_ref > 100 * Y_crit  # sigmoid is saturated at 1 here
    expected = (Y_ref[far] + 1) / Y_crit / np.log(10) - 1 / np.log(10)
    np.testing.assert_allclose(Y_trans_ref[far], expected, rtol=1e-9)


def test_hybrid_reference_scales_with_ycrit():
    # The inverse interpolation needs a monotone transform for any Y_crit, not just the default.
    for Y_crit in (1e9, 1e10, 1e11):
        _, Y_trans_ref = nice.HybridCoordinates_ref(Y_crit=Y_crit, alpha=5)
        assert np.all(np.diff(Y_trans_ref) > 0)


# ---------------------------------------------------------------------------
# Classification
# ---------------------------------------------------------------------------

def test_classification_returns_binary_column_vector():
    X = np.array([
        [232.0, 30000.0, 120.0, 600e6, 0.5, 15e-9],
        [231.0, 25000.0, 110.0, 200e6, 0.1, 50e-9],
        [233.0, 35000.0, 130.0, 900e6, 1.0, 5e-9],
    ])
    Y = nice.Classification(X.copy())
    assert Y.shape == (3, 1)
    assert set(np.unique(Y)).issubset({0, 1})


def test_classification_rejects_wrong_number_of_inputs():
    with pytest.raises(ValueError, match="Wrong shape"):
        nice.Classification(np.ones((2, 4)))


# ---------------------------------------------------------------------------
# check_extrapolation
# ---------------------------------------------------------------------------

def _in_range_inputs(n=2):
    return dict(
        Temp_amb=np.full((n, 1), 225.0),
        pr_amb=np.full((n, 1), 30000.0),
        RHice_amb=np.full((n, 1), 120.0),
        numberptc=np.full((n, 1), 1e8),
        hygrosc=np.full((n, 1), 0.5),
        rad_dry=np.full((n, 1), 50e-9),
    )


def test_check_extrapolation_silent_for_in_range_inputs(capsys):
    nice.check_extrapolation(**_in_range_inputs())
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("name, bad_value", [
    ("Temp_amb", 200.0),
    ("pr_amb", 10000.0),
    ("RHice_amb", 150.0),
    ("numberptc", 1e12),
    ("hygrosc", 2.0),
    ("rad_dry", 1e-6),
])
def test_check_extrapolation_warns_for_each_variable(capsys, name, bad_value):
    inputs = _in_range_inputs()
    inputs[name] = inputs[name].copy()
    inputs[name][1, 0] = bad_value  # sample index 1 is out of range

    nice.check_extrapolation(**inputs)

    out = capsys.readouterr().out
    assert f"Extrapolation in '{name}' at sample indices: [1]" in out


def test_check_extrapolation_limits_are_inclusive(capsys):
    # Values exactly on the validity limits are not extrapolation.
    inputs = dict(
        Temp_amb=np.array([[210.0]]),
        pr_amb=np.array([[150e2]]),
        RHice_amb=np.array([[100.0]]),
        numberptc=np.array([[1e6]]),
        hygrosc=np.array([[0.01]]),
        rad_dry=np.array([[1e-9]]),
    )
    nice.check_extrapolation(**inputs)
    assert capsys.readouterr().out == ""


# ---------------------------------------------------------------------------
# Module loads its parameter files independently of the working directory
# ---------------------------------------------------------------------------

def test_module_imports_from_unrelated_working_directory(tmp_path):
    import subprocess
    import sys
    from pathlib import Path

    repo_root = Path(nice.__file__).resolve().parent
    code = (
        "import sys; sys.path.insert(0, sys.argv[1]); "
        "import NiceParameterization as N; print(N.path_ref)"
    )
    result = subprocess.run(
        [sys.executable, "-c", code, str(repo_root)],
        cwd=tmp_path, capture_output=True, text=True, check=True,
    )
    assert Path(result.stdout.strip()) == repo_root / "WeightsAndScales"
