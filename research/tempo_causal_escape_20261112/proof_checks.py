"""Exact finite-horizon interval certificates for frozen TEMPO control windows.

Saved binary64 data are interpreted as rational numbers. A branch-independent
Lipschitz envelope certifies a continuum of affine gain choices; no fixed sign
or min-sum selector assumption is made. This is not native floating-point
trajectory verification and does not draw new syndromes.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import sys
from fractions import Fraction as F
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OLD = ROOT / "research/tempo_mechanism_followup_20261112"
sys.path.insert(0, str(OLD))
from diagnostic_sim import problem_from_circuit  # noqa: E402


def rational(x):
    return F.from_float(float(x))


def encoded(x):
    return dict(numerator=str(x.numerator), denominator=str(x.denominator),
                approximate=float(x))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def packet_path(window):
    archived = HERE / "evidence" / Path(window["packet"]).name
    return archived if archived.exists() else ROOT / window["packet"]


def local_check(values, syndrome):
    """Exact degree >= 2 min-sum, with the same value at all tie choices."""
    assert len(values) >= 2
    order = sorted(range(len(values)), key=lambda j: abs(values[j]))
    first, second = abs(values[order[0]]), abs(values[order[1]])
    signs = [-1 if x < 0 else 1 for x in values]
    total = (-1 if syndrome else 1)
    for sign in signs:
        total *= sign
    return [total * signs[j] * (second if j == order[0] else first)
            for j in range(len(values))]


def max_excluding(values):
    """Each output is max of the other nonnegative input bounds."""
    assert len(values) >= 2
    order = sorted(range(len(values)), key=lambda j: values[j], reverse=True)
    first, second = values[order[0]], values[order[1]]
    return [second if j == order[0] else first for j in range(len(values))]


class ExactWindow:
    def __init__(self, pb, packet, low_gain=None, high_gain=None):
        assert pb.free.all(), "This implementation expects no peeled variables."
        self.pb = pb
        self.edge_var = list(map(int, pb.edge_var))
        self.by_check = [list(map(int, np.flatnonzero(pb.edge_chk == a)))
                         for a in range(pb.M)]
        assert all(len(edges) != 1 for edges in self.by_check)
        self.L = list(map(rational, pb.L))
        self.R = list(map(rational, packet["R"]))
        self.mu = list(map(rational, packet["mu"]))
        self.cached = list(map(rational, packet["cached_m"]))
        self.syndrome = list(map(int, packet["syndrome"]))
        self.observable = np.asarray(packet["observable"], dtype=np.uint8)
        if low_gain is None:
            low_gain = np.where(packet["upper"], packet["gamma_lower"], packet["gamma"])
        if high_gain is None:
            high_gain = packet["gamma"]
        self.g0 = list(map(rational, low_gain))
        self.g1 = list(map(rational, high_gain))
        self.d = [b-a for a, b in zip(self.g0, self.g1)]
        self.G = [max(abs(a), abs(b)) for a, b in zip(self.g0, self.g1)]
        assert self.check_pass(self.mu) == self.cached

    def check_pass(self, mu):
        messages = [F(0)] * self.pb.E
        for a, edges in enumerate(self.by_check):
            if not edges:
                continue
            outputs = local_check([mu[e] for e in edges], self.syndrome[a])
            for edge, value in zip(edges, outputs):
                messages[edge] = value
        return messages

    def field_sum(self, messages):
        result = [F(0)] * self.pb.N
        for i, message in zip(self.edge_var, messages):
            result[i] += message
        return result

    def iterate_anchor_and_sensitivity(self, anchor, horizon):
        """Return exact states and global relative-to-anchor Lipschitz bounds.

        |R_k(h)-R_k(anchor)| <= |h-anchor| A_k, h in [0,1].
        The gain bound G is valid on all of [0,1].
        """
        gain = self.g0 if anchor == 0 else self.g1
        assert anchor in (0, 1)
        belief, mu = self.R[:], self.mu[:]
        A, B = [F(0)] * self.pb.N, [F(0)] * self.pb.E
        rows = []
        for k in range(1, horizon+1):
            messages = self.cached if k == 1 else self.check_pass(mu)
            field = self.field_sum(messages)
            C = [F(0)] * self.pb.E
            for edges in self.by_check:
                if edges:
                    for edge, bound in zip(edges, max_excluding([B[e] for e in edges])):
                        C[edge] = bound
            field_bound = self.field_sum(C)
            An = [field_bound[i] + self.G[i]*A[i] + abs(self.d[i])*abs(belief[i]-self.L[i])
                  for i in range(self.pb.N)]
            Rn = [self.L[i] + field[i] + gain[i]*(belief[i]-self.L[i])
                  for i in range(self.pb.N)]
            mu = [Rn[i]-messages[e] for e, i in enumerate(self.edge_var)]
            B = [An[i]+C[e] for e, i in enumerate(self.edge_var)]
            belief, A = Rn, An
            decision = np.array([x <= 0 for x in belief], dtype=np.uint8)
            residual = np.asarray(self.pb.H @ decision).ravel() % 2 ^ self.syndrome
            obs = np.asarray(self.pb.O @ decision).ravel() % 2
            rows.append(dict(offset=k, belief=belief, A=A, decision=decision,
                bad_checks=list(map(int, np.flatnonzero(residual))),
                logical_correct=bool(np.array_equal(obs, self.observable))))
            if not np.any(residual):
                break
        return rows

    @staticmethod
    def sign_radius(row, indices):
        """Strict sign-preservation radius; None denotes infinity."""
        values = [abs(row["belief"][i])/row["A"][i] for i in indices if row["A"][i] > 0]
        return min(values) if values else None

    def certify(self, anchor, horizon):
        rows = self.iterate_anchor_and_sensitivity(anchor, horizon)
        valid = not rows[-1]["bad_checks"]
        obligations, finite_radii = [], []
        for row in rows:
            if row["bad_checks"]:
                # One robust wrong-parity check is enough to exclude absorption.
                choices = []
                for a in row["bad_checks"]:
                    indices = list(map(int, self.pb.rows[a]))
                    radius = self.sign_radius(row, indices)
                    choices.append((radius, a, indices))
                infinite = [item for item in choices if item[0] is None]
                radius, a, indices = infinite[0] if infinite else max(choices, key=lambda item: item[0])
                kind = "syndrome_invalid"
            else:
                indices = list(range(self.pb.N))
                radius, a = self.sign_radius(row, indices), None
                kind = "syndrome_valid_logical_correct" if row["logical_correct"] else "syndrome_valid_logical_wrong"
            if radius is not None:
                finite_radii.append(radius)
            obligations.append((row, kind, a, indices, radius))
        max_radius = min(finite_radii) if finite_radii else None
        if max_radius is not None and max_radius <= 0:
            return dict(certified=False, anchor=anchor, reason="A necessary chosen sign has zero margin.")
        # Dyadic closed interval, strictly within every finite sign radius.
        width = F(1)
        if max_radius is not None:
            while width >= max_radius:
                width /= 2
        lower, upper = (F(0), width) if anchor == 0 else (F(1)-width, F(1))
        output_rows = []
        for row, kind, a, indices, radius in obligations:
            margins = [abs(row["belief"][i])-width*row["A"][i] for i in indices]
            stable_ties = [i for i in indices if row["belief"][i] == 0 and row["A"][i] == 0]
            assert all(m > 0 or i in stable_ties for i, m in zip(indices, margins))
            strict = [m for m in margins if m > 0]
            output_rows.append(dict(offset=row["offset"], status=kind,
                anchor_unsatisfied=len(row["bad_checks"]),
                anchor_logical_correct=row["logical_correct"],
                witness_check=a, fixed_sign_count=len(indices), stable_ties=len(stable_ties),
                minimum_strict_margin=encoded(min(strict)) if strict else None,
                sign_radius=encoded(radius) if radius is not None else "infinite",
                anchor_minimum_belief_margin=encoded(min(map(abs, row["belief"])))))
        return dict(certified=True, anchor=anchor, interval=[encoded(lower), encoded(upper)],
            width=encoded(width), first_hit=len(rows) if valid else None,
            status=("success_logical_correct" if rows[-1]["logical_correct"] else "success_logical_wrong")
                   if valid else "no_syndrome_success_within_horizon",
            horizon=horizon, rows=output_rows,
            branch_assumption="None: the global min-sum Lipschitz inequality covers signs, selectors, and ties.")


def local_inequality_checks():
    alphabet = [F(-2), F(-1), F(0), F(1), F(2)]
    states = list(itertools.product(alphabet, repeat=3))
    checked = 0
    for x in states:
        fx = local_check(x, 1)
        for y in states:
            fy = local_check(y, 1)
            for j in range(3):
                bound = max(abs(x[k]-y[k]) for k in range(3) if k != j)
                assert abs(fx[j]-fy[j]) <= bound
                checked += 1
    # A closed interval with a zero crossing and changing min selector.
    assert local_check([F(-1), F(0), F(1)], 0) == [F(0), F(-1), F(0)]
    return dict(exhaustive_degree3_output_pairs=checked, includes_sign_changes=True,
                includes_ties_and_zeros=True, violations=0)


def single_variable_certificate(pb, manifest):
    window = next(row for row in manifest["windows"] if row["sample_index"] == 7)
    path = packet_path(window)
    assert sha(path) == window["packet_sha256"]
    with np.load(path) as source:
        packet = {key:source[key].copy() for key in source.files}
    variable = 6901
    assert packet["upper"][variable]
    low = np.where(packet["upper"], packet["gamma_lower"], packet["gamma"])
    high = low.copy()
    high[variable] = packet["gamma"][variable]
    system = ExactWindow(pb, packet, low_gain=low, high_gain=high)
    certificates = [system.certify(anchor, window["horizon"]) for anchor in (0, 1)]
    assert all(c["certified"] for c in certificates)
    assert certificates[0]["status"] == "no_syndrome_success_within_horizon"
    assert certificates[1]["status"] == "success_logical_correct"
    assert certificates[1]["first_hit"] == 4
    record = dict(sample_index=7, t=window["t"], variable=variable,
        other_upper_actions="All other six upper targets replaced by same-gate lower targets.",
        gamma_endpoints=[encoded(system.g0[variable]), encoded(system.g1[variable])],
        packet=str(path.relative_to(ROOT)), original_packet=window["packet"],
        packet_sha256=sha(path), certificates=certificates)
    for certificate in certificates:
        print(dict(single_variable=variable, anchor=certificate["anchor"],
            interval=[x["approximate"] for x in certificate["interval"]],
            status=certificate["status"]), flush=True)
    return record


def main():
    circuit = ROOT / "examples/circuits/bb144_memory_x_p0.004.stim"
    _, pb = problem_from_circuit(circuit)
    manifest_path = HERE / "terminal_windows_results.json"
    manifest = json.loads(manifest_path.read_text())
    records = []
    exact_steps = 0
    for window in manifest["windows"]:
        if window["sample_index"] not in (7, 25, 34):
            continue
        path = packet_path(window)
        assert sha(path) == window["packet_sha256"]
        with np.load(path) as source:
            packet = {key:source[key].copy() for key in source.files}
        system = ExactWindow(pb, packet)
        certificates = []
        for anchor in (0, 1):
            certificate = system.certify(anchor, window["horizon"])
            assert certificate["certified"]
            expected = window["variants"]["remove_upper" if anchor == 0 else "tempo"]
            assert [row["anchor_unsatisfied"] for row in certificate["rows"]] == [row["unsatisfied"] for row in expected["steps"]]
            assert certificate["first_hit"] == expected["first_hit"]
            assert [row["anchor_logical_correct"] for row in certificate["rows"]] == [not row["observable_mismatch"] for row in expected["steps"]]
            exact_steps += len(certificate["rows"])
            certificates.append(certificate)
            print(dict(sample_index=window["sample_index"], anchor=anchor,
                interval=[x["approximate"] for x in certificate["interval"]],
                status=certificate["status"]), flush=True)
        records.append(dict(sample_index=window["sample_index"], t=window["t"],
            upper_count=window["upper_count"], packet=str(path.relative_to(ROOT)),
            original_packet=window["packet"],
            packet_sha256=sha(path), certificates=certificates))
    single = single_variable_certificate(pb, manifest)
    exact_steps += sum(len(c["rows"]) for c in single["certificates"])
    result = dict(arithmetic="Exact rational interpretation of saved binary64 states, gains, cached messages and log-priors.",
        selection="The three of six predeclared final windows whose all-upper-to-lower replacement lost success within that window; mechanism cases, not a population estimate.",
        gain_path="g(h)=g_remove_upper+h*(g_TEMPO-g_remove_upper), h in [0,1]",
        local_inequality_checks=local_inequality_checks(), windows=records,
        single_variable=single,
        rational_anchor_windows=len(records)*2+2, rational_anchor_steps=exact_steps,
        new_syndrome_samples=0, native_decoder_calls=0,
        limitations=["The certificates apply before the next control event, with gains held fixed.",
            "No native floating-point or exact-transcendental-log enclosure is claimed.",
            "Certified endpoint intervals need not be maximal; the interior h region is unclassified.",
            "Removing upper actions in other frozen successful windows can preserve or accelerate success."],
        provenance={str(path.relative_to(ROOT)):sha(path) for path in
                    (Path(__file__), circuit, manifest_path, OLD/"diagnostic_sim.py")})
    (HERE/"proof_checks.json").write_text(json.dumps(result, indent=2)+"\n")


if __name__ == "__main__":
    main()
