from itertools import product

import numpy as np
import pytest

from tempo_bp import dem_to_matrices

stim = pytest.importorskip("stim")


@pytest.mark.parametrize("reverse", [False, True])
def test_distinct_logical_effects_preserve_the_joint_distribution(reverse):
    lines = ["error(0.1) D0", "error(0.2) D0 L0"]
    m = dem_to_matrices(stim.DetectorErrorModel("\n".join(lines[::-1] if reverse else lines)))
    assert m.check_matrix.shape == (1, 2)
    effects = np.vstack((m.check_matrix.toarray(), m.observables_matrix.toarray()))
    joint = {}
    for fault in product((0, 1), repeat=len(m.priors)):
        bits = np.array(fault, dtype=np.uint8)
        outcome = tuple(effects @ bits % 2)
        probability = np.prod(np.where(bits, m.priors, 1 - m.priors))
        joint[outcome] = joint.get(outcome, 0.0) + probability
    assert joint == pytest.approx({(0, 0): 0.72, (1, 0): 0.08, (1, 1): 0.18, (0, 1): 0.02})


@pytest.mark.parametrize("targets", [
    "D0 D0 L0 L0 D1 L1",
    "D0 L0 ^ D0 D1 L0 L1",
    "D0 D0 ^ L0 L0 ^ D1 L1",
])
def test_repeated_detector_and_logical_targets_cancel(targets):
    m = dem_to_matrices(stim.DetectorErrorModel(f"error(0.25) {targets}"))
    np.testing.assert_array_equal(m.check_matrix.toarray(), [[0], [1]])
    np.testing.assert_array_equal(m.observables_matrix.toarray(), [[0], [1]])
    np.testing.assert_array_equal(m.priors, [0.25])


def test_pure_logical_mechanisms_remain_distinct():
    m = dem_to_matrices(stim.DetectorErrorModel("error(0.1) L0\nerror(0.2) L1"))
    assert m.check_matrix.shape == (0, 2)
    np.testing.assert_array_equal(m.observables_matrix.toarray(), np.eye(2, dtype=np.uint8))
    np.testing.assert_array_equal(m.priors, [0.1, 0.2])


def test_equal_full_effects_merge_with_xor_probability():
    m = dem_to_matrices(stim.DetectorErrorModel("error(0.1) D0 L0\nerror(0.2) D0 L0"))
    np.testing.assert_array_equal(m.check_matrix.toarray(), [[1]])
    np.testing.assert_array_equal(m.observables_matrix.toarray(), [[1]])
    np.testing.assert_array_equal(m.priors, [0.1 * (1 - 0.2) + 0.2 * (1 - 0.1)])


def test_repeat_and_shift_preserve_absolute_targets():
    m = dem_to_matrices(stim.DetectorErrorModel("repeat 2 {\n error(0.1) D0 L0\n shift_detectors 1\n}"))
    np.testing.assert_array_equal(m.check_matrix.toarray(), np.eye(2, dtype=np.uint8))
    np.testing.assert_array_equal(m.observables_matrix.toarray(), [[1, 1]])
    np.testing.assert_array_equal(m.priors, [0.1, 0.1])


@pytest.mark.parametrize("text", ["", "error(0) D2 L1"])
def test_empty_or_zero_probability_models_keep_declared_dimensions(text):
    m = dem_to_matrices(stim.DetectorErrorModel(text + "\ndetector D2\nlogical_observable L1"))
    assert m.check_matrix.shape == (3, 0)
    assert m.observables_matrix.shape == (2, 0)
    assert m.priors.shape == (0,)


def test_probability_one_keeps_the_existing_rejection():
    with pytest.raises(ValueError, match="probability >= 1"):
        dem_to_matrices(stim.DetectorErrorModel("error(1) D0 L0"))
