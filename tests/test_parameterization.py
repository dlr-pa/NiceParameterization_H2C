"""
Tests for the parameterization entry points:
NumberIceParticles_SingleAerosolPopulation and NumberIceParticles_MultipleAerosolPopulations.

Note: the regression values in TestSnapshotValues were recorded from the current
implementation. They guard against unintended changes; they are not independent
reference results. Verify them against the published paper if they ever need to change.
"""
import numpy as np
import pytest

import NiceParameterization as nice

GEOM = dict(radius_exit=0.5, speed_jet_exit=230.0, speed_aircraft=250.0)


def single(inputs, **kwargs):
    return nice.NumberIceParticles_SingleAerosolPopulation(**inputs, **kwargs)


# ---------------------------------------------------------------------------
# Input validation (single population)
# ---------------------------------------------------------------------------

class TestInputValidation:
    def test_rejects_both_fuel_and_geometry_modes(self, ambient_column):
        with pytest.raises(ValueError, match="not both"):
            single(ambient_column, fuel_consumption_tot=0.5, **GEOM)

    def test_rejects_missing_propulsion_input(self, ambient_column):
        with pytest.raises(ValueError, match="Missing propulsion input"):
            single(ambient_column)

    @pytest.mark.parametrize("provided", [
        {"radius_exit": 0.5},
        {"speed_jet_exit": 230.0},
        {"speed_aircraft": 250.0},
        {"radius_exit": 0.5, "speed_jet_exit": 230.0},
    ])
    def test_rejects_incomplete_geometry_inputs(self, ambient_column, provided):
        with pytest.raises(ValueError, match="Incomplete geometry"):
            single(ambient_column, **provided)


# ---------------------------------------------------------------------------
# Output behaviour (single population)
# ---------------------------------------------------------------------------

class TestSingleAerosolPopulation:
    def test_output_shape_and_values_are_physical(self, ambient_column):
        Y = single(ambient_column, **GEOM)
        assert Y.shape == (3, 1)
        assert np.all(np.isfinite(Y))
        assert np.all(Y >= 0)

    def test_no_ice_above_homogeneous_freezing_limit(self, ambient_column):
        # The third sample is at 240 K, above the 235 K limit.
        Y = single(ambient_column, **GEOM)
        assert Y[2, 0] == 0.0

    def test_fuel_mode_runs_and_is_physical(self, ambient_column):
        Y = single(ambient_column, fuel_consumption_tot=0.5)
        assert Y.shape == (3, 1)
        assert np.all(np.isfinite(Y))
        assert np.all(Y >= 0)

    def test_number_of_engines_scales_result_linearly(self, ambient_column):
        Y4 = single(ambient_column, nr_engines=4, **GEOM)
        Y8 = single(ambient_column, nr_engines=8, **GEOM)
        np.testing.assert_allclose(Y8, 2 * Y4, rtol=1e-12)

    def test_reduced_network_ignores_dry_radius_inside_its_range(self, ambient_column):
        # Inside 10-100 nm and below 225 K the reduced network is used, and it does
        # not take the dry radius as an input, so the result must not change.
        cold = {k: v.copy() for k, v in ambient_column.items()}
        cold["Temp_amb"][:] = 220.0
        other_radius = dict(cold, rad_dry=np.full_like(cold["rad_dry"], 60e-9))

        Y_a = single(cold, **GEOM)
        Y_b = single(other_radius, **GEOM)
        np.testing.assert_allclose(Y_a, Y_b, rtol=1e-12)

    @pytest.mark.parametrize("temp", [220.0, 228.0])
    def test_redNetwork_flag_has_no_effect_outside_reduced_regime(self, ambient_column, temp):
        # Reduced network is only used for 10-100 nm dry radius and T <= 225 K.
        # Outside that regime the flag must not change the result.
        inputs = {k: v.copy() for k, v in ambient_column.items()}
        inputs["Temp_amb"][:] = temp
        inputs["rad_dry"][:] = 2e-9  # below 10 nm: full network in both cases

        Y_red = single(inputs, use_redNetwork=True, **GEOM)
        Y_full = single(inputs, use_redNetwork=False, **GEOM)
        np.testing.assert_allclose(Y_red, Y_full, rtol=1e-12)

    def test_full_and_reduced_network_agree_in_order_of_magnitude(self, ambient_column):
        # The reduced network is an approximation of the full one, so only check that
        # they are the same order of magnitude for a case inside the reduced regime.
        cold = {k: v.copy() for k, v in ambient_column.items()}
        cold["Temp_amb"][:] = 220.0
        Y_red = single(cold, use_redNetwork=True, **GEOM)
        Y_full = single(cold, use_redNetwork=False, **GEOM)
        ratio = Y_red / Y_full
        assert np.all((ratio > 0.1) & (ratio < 10))


class TestSnapshotValues:
    """Regression snapshots of the current implementation (see module docstring)."""

    def test_geometry_mode_reduced_network(self, ambient_column):
        Y = single(ambient_column, use_redNetwork=True, **GEOM)
        np.testing.assert_allclose(Y[:2, 0], [3.74462302e11, 7.85721247e11], rtol=1e-6)
        assert Y[2, 0] == 0.0

    def test_geometry_mode_full_network(self, ambient_column):
        Y = single(ambient_column, use_redNetwork=False, **GEOM)
        np.testing.assert_allclose(Y[:2, 0], [3.74462302e11, 7.25219102e11], rtol=1e-6)

    def test_fuel_mode_reduced_network(self, ambient_column):
        Y = single(ambient_column, fuel_consumption_tot=0.5)
        np.testing.assert_allclose(Y[:2, 0], [3.45386456e13, 7.08607688e13], rtol=1e-6)


# ---------------------------------------------------------------------------
# Multiple aerosol populations
# ---------------------------------------------------------------------------

def _tile(column, values):
    """Build (nr_samples, n_populations) arrays from a (nr_samples, 1) column and per-population values."""
    return np.tile(np.asarray(values, dtype=float), (column.shape[0], 1))


class TestMultipleAerosolPopulations:
    def multi(self, inputs, **kwargs):
        return nice.NumberIceParticles_MultipleAerosolPopulations(**inputs, **kwargs)

    def test_single_population_matches_single_function(self, ambient_column):
        inputs = {k: v for k, v in ambient_column.items()}
        multi_inputs = dict(
            Temp_amb=inputs["Temp_amb"], pr_amb=inputs["pr_amb"], RHice_amb=inputs["RHice_amb"],
            numberptc=inputs["numberptc"], hygrosc=inputs["hygrosc"], rad_dry=inputs["rad_dry"],
        )
        Y_multi = self.multi(multi_inputs, **GEOM)
        Y_single = single(ambient_column, **GEOM)
        np.testing.assert_allclose(Y_multi, Y_single, rtol=1e-12)

    def test_output_shape(self, ambient_column):
        n = ambient_column["Temp_amb"].shape[0]
        inputs = dict(
            Temp_amb=ambient_column["Temp_amb"], pr_amb=ambient_column["pr_amb"],
            RHice_amb=ambient_column["RHice_amb"],
            numberptc=_tile(ambient_column["Temp_amb"], [3e8, 2e8]),
            hygrosc=_tile(ambient_column["Temp_amb"], [0.2, 0.8]),
            rad_dry=_tile(ambient_column["Temp_amb"], [20e-9, 40e-9]),
        )
        Y = self.multi(inputs, **GEOM)
        assert Y.shape == (n, 1)
        assert np.all(np.isfinite(Y))

    def test_identical_populations_equal_one_population_with_total_concentration(self, ambient_column):
        cold = {k: v.copy() for k, v in ambient_column.items()}
        cold["Temp_amb"][:] = 220.0
        split = dict(
            Temp_amb=cold["Temp_amb"], pr_amb=cold["pr_amb"], RHice_amb=cold["RHice_amb"],
            numberptc=_tile(cold["Temp_amb"], [300e6, 300e6]),
            hygrosc=_tile(cold["Temp_amb"], [0.5, 0.5]),
            rad_dry=_tile(cold["Temp_amb"], [15e-9, 15e-9]),
        )
        Y_split = self.multi(split, **GEOM)
        Y_total = single(cold, **GEOM)
        np.testing.assert_allclose(Y_split, Y_total, rtol=1e-12)

    def test_result_is_concentration_weighted_mean_of_populations(self, ambient_column):
        # Eq. (16): the total is the weighted mean of single-population results,
        # each evaluated with the total number concentration.
        cold = {k: v.copy() for k, v in ambient_column.items()}
        cold["Temp_amb"] = np.array([[220.0], [228.0], [222.0]])
        n_total = 6e8
        w1, w2 = 0.3, 0.7

        pop1 = dict(cold, numberptc=np.full((3, 1), n_total), hygrosc=np.full((3, 1), 0.2),
                    rad_dry=np.full((3, 1), 20e-9))
        pop2 = dict(cold, numberptc=np.full((3, 1), n_total), hygrosc=np.full((3, 1), 0.8),
                    rad_dry=np.full((3, 1), 40e-9))
        Y1 = single(pop1, **GEOM)
        Y2 = single(pop2, **GEOM)

        multi_inputs = dict(
            Temp_amb=cold["Temp_amb"], pr_amb=cold["pr_amb"], RHice_amb=cold["RHice_amb"],
            numberptc=_tile(cold["Temp_amb"], [w1 * n_total, w2 * n_total]),
            hygrosc=_tile(cold["Temp_amb"], [0.2, 0.8]),
            rad_dry=_tile(cold["Temp_amb"], [20e-9, 40e-9]),
        )
        Y_multi = self.multi(multi_inputs, **GEOM)
        np.testing.assert_allclose(Y_multi, w1 * Y1 + w2 * Y2, rtol=1e-10)

    def test_population_without_particles_has_no_effect(self, ambient_column):
        cold = {k: v.copy() for k, v in ambient_column.items()}
        cold["Temp_amb"][:] = 220.0
        base = dict(
            Temp_amb=cold["Temp_amb"], pr_amb=cold["pr_amb"], RHice_amb=cold["RHice_amb"],
            numberptc=_tile(cold["Temp_amb"], [6e8]),
            hygrosc=_tile(cold["Temp_amb"], [0.5]),
            rad_dry=_tile(cold["Temp_amb"], [15e-9]),
        )
        with_empty = dict(
            Temp_amb=cold["Temp_amb"], pr_amb=cold["pr_amb"], RHice_amb=cold["RHice_amb"],
            numberptc=_tile(cold["Temp_amb"], [6e8, 0.0]),
            hygrosc=_tile(cold["Temp_amb"], [0.5, 1.0]),
            rad_dry=_tile(cold["Temp_amb"], [15e-9, 200e-9]),
        )
        np.testing.assert_allclose(
            self.multi(with_empty, **GEOM), self.multi(base, **GEOM), rtol=1e-12
        )


# ---------------------------------------------------------------------------
# Shape validation of optional inputs
# ---------------------------------------------------------------------------

class TestOptionalInputShapes:
    @pytest.mark.parametrize("name, bad_value", [
        ("effi", np.ones((2, 1))),
        ("nr_engines", np.full((5, 1), 4)),
        ("radius_exit", np.ones((3,))),
        ("speed_jet_exit", np.ones((3, 2))),
        ("speed_aircraft", np.ones((1, 3))),
    ])
    def test_wrong_shape_raises_naming_the_parameter(self, ambient_column, name, bad_value):
        kwargs = dict(GEOM)
        kwargs[name] = bad_value
        if name not in GEOM:
            kwargs.update(radius_exit=0.5, speed_jet_exit=230.0, speed_aircraft=250.0)
        with pytest.raises(ValueError, match=f"'{name}' must be a scalar"):
            single(ambient_column, **kwargs)

    def test_wrong_shape_fuel_consumption_raises(self, ambient_column):
        with pytest.raises(ValueError, match="'fuel_consumption_tot' must be a scalar"):
            single(ambient_column, fuel_consumption_tot=np.ones((2, 1)))

    @pytest.mark.parametrize("kwargs", [
        dict(effi=0.4, nr_engines=4),
        dict(effi=np.full((3, 1), 0.4), nr_engines=np.full((3, 1), 4)),
    ])
    def test_scalar_and_per_sample_arrays_are_accepted(self, ambient_column, kwargs):
        Y = single(ambient_column, **GEOM, **kwargs)
        assert Y.shape == (3, 1)


# ---------------------------------------------------------------------------
# Input arrays are not modified by the network evaluation
# ---------------------------------------------------------------------------

class TestInputNotModified:
    def test_base_does_not_modify_reduced_network_input(self):
        X = np.array([[220.0, 30000.0, 6e8]])
        X_before = X.copy()
        nice.NumberIceParticles_BASE(X)
        np.testing.assert_array_equal(X, X_before)

    def test_base_does_not_modify_full_network_input(self):
        X = np.array([[228.0, 30000.0, 120.0, 6e8, 0.5, 15e-9]])
        X_before = X.copy()
        nice.NumberIceParticles_BASE(X)
        np.testing.assert_array_equal(X, X_before)

    def test_classification_does_not_modify_input(self):
        X = np.array([[232.0, 30000.0, 120.0, 600e6, 0.5, 15e-9]])
        X_before = X.copy()
        nice.Classification(X)
        np.testing.assert_array_equal(X, X_before)

    def test_evaluation_does_not_modify_caller_arrays(self, ambient_column):
        before = {k: v.copy() for k, v in ambient_column.items()}
        single(ambient_column, **GEOM)
        for k in before:
            np.testing.assert_array_equal(ambient_column[k], before[k])
