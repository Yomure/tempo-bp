import numpy as np
import pytest

from tempo_bp import TempoBP, TempoEnsemble, TempoParams, dem_to_matrices, load_ensemble, load_profile

stim = pytest.importorskip("stim")


@pytest.fixture(scope="module")
def surface():
    circuit = stim.Circuit.generated(
        "surface_code:rotated_memory_x",
        distance=5,
        rounds=5,
        after_clifford_depolarization=0.006,
        before_measure_flip_probability=0.006,
        after_reset_flip_probability=0.006,
    )
    m = dem_to_matrices(circuit.detector_error_model(decompose_errors=False))
    det, obs = circuit.compile_detector_sampler(seed=7).sample(400, separate_observables=True)
    return m, det.astype(np.uint8), obs.astype(np.uint8)


def syndrome(h, x):
    return (h @ x.T % 2).T.astype(np.uint8)


def test_valid_outputs_satisfy_the_syndrome(surface):
    m, det, _ = surface
    out = TempoBP(m.check_matrix, m.priors, load_profile("bb144"), total_iter=300).decode_batch(det)
    assert out["valid"].mean() > 0.95
    v = out["valid"]
    assert np.array_equal(syndrome(m.check_matrix, out["decoding"][v]), det[v])
    assert np.all(np.isinf(out["prior_cost"][~v]))
    assert np.all(out["iterations"] <= 300)


def test_logical_error_rate_is_reasonable(surface):
    m, det, obs = surface
    out = TempoBP(m.check_matrix, m.priors, total_iter=300).decode_batch(det)
    pred = (m.observables_matrix @ out["decoding"].T % 2).T
    fail = (~out["valid"]) | np.any(pred != obs, axis=1)
    assert fail.mean() < 0.1


def test_batch_matches_single_shot_and_ignores_order(surface):
    m, det, _ = surface
    dec = TempoBP(m.check_matrix, m.priors, update_interval=2, total_iter=200)
    shots = np.arange(1000, 1000 + 40, dtype=np.uint64)
    batch = dec.decode_batch(det[:40], shots)
    rev = dec.decode_batch(det[:40][::-1], shots[::-1])
    for k in range(40):
        one = dec.decode(det[k], int(shots[k]))
        assert one["iterations"] == batch["iterations"][k] == rev["iterations"][39 - k]
        assert np.array_equal(one["decoding"], batch["decoding"][k])


def test_disabled_controller_equals_no_update_boundary(surface):
    m, det, _ = surface
    off = TempoBP(m.check_matrix, m.priors, adapt=False, total_iter=150).decode_batch(det[:80])
    never = TempoBP(m.check_matrix, m.priors, update_interval=10**6, total_iter=150).decode_batch(det[:80])
    assert np.array_equal(off["iterations"], never["iterations"])
    assert np.array_equal(off["decoding"], never["decoding"])
    assert never["gamma_updates"].sum() == 0


def test_ensemble_selects_minimum_prior_cost(surface):
    m, det, _ = surface
    members, _ = load_ensemble("bb144-m15")
    ens = TempoEnsemble(m.check_matrix, m.priors, members[:4], member_iter=60, seed=3)
    out = ens.decode_batch(det[:100])
    singles = [TempoBP(m.check_matrix, m.priors, p, total_iter=60, seed=3).decode_batch(det[:100]) for p in members[:4]]
    cost = np.stack([np.where(s["valid"], s["prior_cost"], np.inf) for s in singles])
    best = np.where(np.isfinite(cost).any(axis=0), np.argmin(cost, axis=0), 0)
    assert np.array_equal(out["winner"], best)
    assert np.array_equal(out["depth"], np.stack([s["iterations"] for s in singles]).max(axis=0))


def test_profiles_are_valid_parameter_sets():
    assert load_profile("bb72").update_interval == 8
    assert load_profile("bb144").update_interval == 4
    for name, size, cap in [("bb72-m10", 10, 1808), ("bb144-m15", 15, 1205)]:
        members, member_iter = load_ensemble(name)
        assert len(members) == size and member_iter == cap
    with pytest.raises(TypeError):
        TempoParams().replace(not_a_parameter=1)


def test_rejects_bad_inputs(surface):
    m, det, _ = surface
    with pytest.raises(ValueError):
        TempoBP(m.check_matrix, m.priors, warmup_iter=10, total_iter=10)
    dec = TempoBP(m.check_matrix, m.priors, total_iter=10)
    with pytest.raises(ValueError):
        dec.decode(det[0][:-1])


def test_rejects_non_binary_check_matrix():
    from scipy import sparse
    with pytest.raises(ValueError):
        TempoBP(sparse.csr_matrix([[1, 2], [0, 1]]), [0.1, 0.1])


def test_dem_targets_and_components_combine_by_xor():
    dem = stim.DetectorErrorModel("""
        error(0.1) D0 D0 ^ D1
        error(0.2) D1 D2 ^ D2 L0
        detector D3
    """)
    m = dem_to_matrices(dem)
    cols = [frozenset(m.check_matrix[:, j].nonzero()[0]) for j in range(m.check_matrix.shape[1])]
    assert cols == [frozenset({1}), frozenset({1})]
    np.testing.assert_array_equal(m.observables_matrix.toarray(), [[0, 1]])
    np.testing.assert_array_equal(m.priors, [0.1, 0.2])


def test_initial_memory_is_reproducible_and_inside_the_interval(surface):
    m, _, _ = surface
    dec = TempoBP(m.check_matrix, m.priors, load_profile("bb144"))
    g = dec.initial_memory(5)
    p = dec.params
    assert g.shape == (m.check_matrix.shape[1],)
    assert np.all((g >= p.init_gamma_min) & (g < p.init_gamma_max))
    assert np.array_equal(g, dec.initial_memory(5)) and not np.array_equal(g, dec.initial_memory(6))
