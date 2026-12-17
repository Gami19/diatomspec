import math
import pathlib
import tomllib
import unittest

import numpy as np

from diatomspec.model import ElectronicState, molecule_from_dict
from diatomspec.hamiltonian import solve_J, solve_level, hamiltonian, sigma_v_matrix
from diatomspec.transitions import determine_eta, rotational_lines
from diatomspec.vibration import band_factors
from diatomspec.spectrum import vac_to_air, air_to_vac
from diatomspec import cli

EXAMPLE = pathlib.Path(__file__).resolve().parents[1] / "examples" / "n2_sps.toml"
ALL_KEYS = ["T", "B", "D", "H", "A", "A_D", "lambda", "lambda_D", "gamma",
            "gamma_D", "o", "p", "q", "p_D", "q_D"]


def state(name, L, S, refl="+", **c):
    c.setdefault("T", 0.0)
    return ElectronicState(name, L, S, reflection=refl, levels={0: c})


class TestEnergies(unittest.TestCase):
    def test_2pi_hill_van_vleck(self):
        for A in (-7.5, 30.0):
            s = state("X", 1, 0.5, B=1.3, A=A)
            Y = A / 1.3
            for J in (1.5, 2.5, 10.5):
                _, lv = solve_J(s, 0, s.constants(0), J)
                for p in (1, -1):
                    E = sorted(l.energy for l in lv if l.parity == p)
                    x = J + 0.5
                    r = 0.5 * math.sqrt(4 * x * x + Y * (Y - 4))
                    ref = [1.3 * (x * x - 1 - r), 1.3 * (x * x - 1 + r)]
                    np.testing.assert_allclose(E, ref, atol=1e-9)

    def test_2sigma_spin_rotation(self):
        B, g = 1.9, 0.03
        s = state("X", 0, 0.5, B=B, gamma=g)
        for N in (1, 5, 20):
            J = N + 0.5
            _, lv = solve_J(s, 0, s.constants(0), J)
            E = sorted(l.energy for l in lv)
            F1 = B * N * (N + 1) + g * N / 2
            F2 = B * (N + 1) * (N + 2) - g * (N + 2) / 2   # J = N+1 - 1/2
            self.assertTrue(any(abs(e - F1) < 1e-9 for e in E))
            self.assertTrue(any(abs(e - F2) < 1e-9 for e in E))

    def test_1pi_lambda_doubling_sign(self):
        s = state("P", 1, 0, B=1.0, q=0.01)
        for J in (1, 3, 7):
            _, lv = solve_J(s, 0, s.constants(0), J)
            d = {l.ef: l.energy for l in lv}
            self.assertAlmostEqual(d["e"] - d["f"], 0.01 * J * (J + 1), places=10)

    def test_hamiltonian_commutes_with_sigma_v(self):
        rng = np.random.default_rng(1)
        for L, S, refl in [(1, 1, "+"), (1, 0.5, "+"), (0, 1, "-"), (0, 1.5, "+"),
                           (2, 1, "+"), (1, 2, "+")]:
            s = state("Z", L, S, refl, **{k: rng.normal() for k in ALL_KEYS})
            for J in (L + S, L + S + 4):
                bas, H, _ = hamiltonian(s, s.constants(0), J)
                P = sigma_v_matrix(s, J, bas)
                self.assertLess(np.abs(H @ P - P @ H).max(), 1e-8)

    def test_level_count(self):
        s = state("C", 1, 1, B=1.8, A=39.0, o=0.6, p=0.007, q=0.0002)
        lv = solve_level(s, 0, 5)
        counts = {J: len(v[1]) for J, v in lv.items()}
        self.assertEqual(counts, {0.0: 2, 1.0: 4, 2.0: 6, 3.0: 6, 4.0: 6, 5.0: 6})


class TestLineStrengths(unittest.TestCase):
    def _lines(self, up, lo, Jmax=12):
        eta = determine_eta(up, lo)
        return rotational_lines(up, lo, solve_level(up, 0, Jmax),
                                solve_level(lo, 0, Jmax + 1), eta)

    def test_sigma_sigma(self):
        up = state("A", 0, 0, B=1.0, T=1e4)
        lo = state("X", 0, 0, B=1.1)
        for ln in self._lines(up, lo):
            Jl = ln.lower.J
            ref = {"R": Jl + 1, "P": Jl}[ln.branch]
            self.assertAlmostEqual(ln.S_rot, ref, places=10)

    def test_pi_sigma_perpendicular(self):
        up = state("A", 1, 0, B=1.0, T=1e4, q=0.001)
        lo = state("X", 0, 0, B=1.1)
        S = {}
        for ln in self._lines(up, lo):
            k = (ln.branch, ln.lower.J)
            S[k] = S.get(k, 0.0) + ln.S_rot
        for J in range(2, 10):          # 2 x standard HL normalisation
            self.assertAlmostEqual(S[("R", J)], J + 2, places=9)
            self.assertAlmostEqual(S[("Q", J)], 2 * J + 1, places=9)
            self.assertAlmostEqual(S[("P", J)], J - 1, places=9)

    def test_sum_rule_triplet_pi(self):
        up = state("C", 1, 1, B=1.8, T=3e4, A=39.0, o=0.6, p=0.007, q=2e-4)
        lo = state("B", 1, 1, B=1.6, A=42.0, o=0.7, p=0.004, q=-1e-4)
        lines = self._lines(up, lo, Jmax=10)
        tot = {}
        for ln in lines:
            key = (ln.upper.J, ln.upper.parity, ln.upper.idx)
            tot[key] = tot.get(key, 0.0) + ln.S_rot
        for (J, p, i), s in tot.items():
            if J <= 9:    # all lower J'' = J-1..J+1 available
                self.assertAlmostEqual(s, 2 * J + 1, places=8)
        for ln in lines:
            self.assertNotEqual(ln.upper.parity, ln.lower.parity)


class TestVibration(unittest.TestCase):
    def setUp(self):
        with open(EXAMPLE, "rb") as fh:
            self.mol = molecule_from_dict(tomllib.load(fh))

    def test_self_overlap_identity(self):
        B = self.mol.states["B"]
        bf = band_factors(B, B, self.mol.reduced_mass, 5, 5)
        np.testing.assert_allclose(bf.fcf, np.eye(6), atol=1e-8)
        G = [B.G_pot(v) for v in range(6)]   # potential built from per-level T, B
        np.testing.assert_allclose(bf.E_upper, G, atol=1.0)

    def test_n2_sps_fcf(self):
        C, B = self.mol.states["C"], self.mol.states["B"]
        bf = band_factors(C, B, self.mol.reduced_mass, 2, 4)
        # Literature FCFs of N2 SPS are ~0.45, 0.33, 0.15 for 0-0, 0-1, 0-2
        np.testing.assert_allclose(bf.fcf[0, :3], [0.45, 0.33, 0.146], atol=0.02)


class TestAirAndExample(unittest.TestCase):
    def test_air_vacuum(self):
        self.assertAlmostEqual(float(air_to_vac(337.13)), 337.2266, places=3)
        self.assertAlmostEqual(float(vac_to_air(air_to_vac(500.0))), 500.0, places=9)

    def _peak(self, name, band, lo, hi, fwhm=None):
        with open(EXAMPLE.parent / name, "rb") as fh:
            cfg = tomllib.load(fh)
        t = cfg["simulation"]["transitions"][0]
        t["v_upper"], t["v_lower"], t["Jmax"] = [band[0]], [band[1]], 40
        cfg["simulation"]["spectrum"]["range"] = [lo, hi]
        if fwhm:
            cfg["simulation"]["spectrum"]["fwhm"] = fwhm
        _, rows, (x, y, _) = cli.run(cfg)
        return x[np.argmax(y)]

    def test_literature_band_heads(self):
        # (file, band, literature head in air / nm): Lofthus & Krupenie (1977),
        # J. Phys. Chem. Ref. Data 6, 113, Tables 29, 42, 28
        cases = [("n2_sps.toml", (0, 0), 337.13),
                 ("n2p_fns.toml", (0, 0), 391.44),
                 ("n2_fps.toml", (2, 0), 775.367)]
        for name, band, head in cases:
            with self.subTest(name=name):
                self.assertAlmostEqual(self._peak(name, band, head - 6, head + 2),
                                       head, delta=0.1)

    def _branch_extreme(self, name, band, label, longest):
        import tomllib
        from diatomspec import cli
        with open(EXAMPLE.parent / name, "rb") as fh:
            cfg = tomllib.load(fh)
        _, rows, _ = cli.run(cfg, "B")
        lam = [r["lambda_air_nm"] for r in rows
               if (r["v_u"], r["v_l"]) == band and r["label"] == label]
        return max(lam) if longest else min(lam)

    def test_oh_heads(self):
        # Dieke & Crosswhite heads of OH A-X (0,0), as quoted by de Izarra (2000);
        # R1 is the strongest-line cluster 306.357 nm (the 306.537 in the text is a
        # transposition of the abstract's value).
        for label, head in (("R11", 306.357), ("R22", 306.776),
                            ("Q11", 307.844), ("Q22", 308.986)):
            with self.subTest(label=label):
                self.assertAlmostEqual(self._branch_extreme("oh_ax.toml", (0, 0), label, False),
                                       head, delta=0.03)

    def test_cn_violet_heads(self):
        # P-branch heads (degraded to the violet), Pearse & Gaydon
        for band, head in (((0, 0), 388.34), ((1, 1), 387.14), ((2, 2), 386.19),
                           ((0, 1), 421.60), ((1, 0), 359.04)):
            with self.subTest(band=band):
                self.assertAlmostEqual(self._branch_extreme("cn_violet.toml", band, "P11", True),
                                       head, delta=0.06)


if __name__ == "__main__":
    unittest.main()
