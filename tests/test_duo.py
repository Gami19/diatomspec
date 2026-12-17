"""Method A (Duo) tests. Running Duo requires DUO_EXE (or 'duo' on PATH);
those tests are skipped otherwise."""

import math
import pathlib
import tomllib
import unittest

import numpy as np

from diatomspec import cli, duo
from diatomspec.model import molecule_from_dict
from diatomspec.spectrum import BandSpec, compute_lines

EX = pathlib.Path(__file__).resolve().parents[1] / "examples"


def _cfg(name):
    with open(EX / name, "rb") as fh:
        return tomllib.load(fh)


def _have_duo():
    try:
        duo.find_duo()
        return True
    except FileNotFoundError:
        return False


class TestDuoInput(unittest.TestCase):
    def test_correction_curve_is_local(self):
        r = np.linspace(0.5, 3.0, 200)
        c = duo.correction_curve([1.0, 10.0, -5.0], r, 1.2, 0.2)
        self.assertAlmostEqual(float(duo.correction_curve([1.0, 10.0, -5.0], [1.2], 1.2, 0.2)[0]), 1.0)
        self.assertLess(abs(c[-1]), 1e-6)
        self.assertLess(abs(c[0]), 1e-6)

    def test_input_conventions(self):
        mol = molecule_from_dict(_cfg("n2_fps.toml"))
        spec = BandSpec("B", "A", [0, 1], [0, 1], Jmax=10)
        text, info = duo.build_input(mol, spec, atoms=["N-14", "N-14"], linelist="x")
        self.assertIn("symmetry C2v(M)", text)
        self.assertIn("symmetry u +", text)
        self.assertIn("lambda-opq 1 1", text)
        # A state: f_SS = 2/3 lambda; the fitted curve reproduces <v|f|v> exactly
        cp = info["couplings"]["A"]["lambda"]
        self.assertEqual(len(cp), 2)          # two levels -> linear in r
        # spin-orbit of B: A * Lambda * Sigma with Sigma = S = 1
        self.assertIn("spin-orbit 1 1", text)

    def test_coupling_fit_reproduces_levels(self):
        mol = molecule_from_dict(_cfg("n2_sps.toml"))
        st = mol.states["B"]
        grid = np.linspace(0.7, 2.1, 501)
        cv = duo._StateCurves(st, mol.reduced_mass, [0, 1, 2], grid, "rkr")
        coef = cv.coupling_poly("A", 2)
        y = grid - cv.re
        for v in (0, 1, 2):
            val = sum(c * float(cv.V[:, v] ** 2 @ y ** k) for k, c in enumerate(coef))
            self.assertAlmostEqual(val, st.constants(v)["A"], places=8)


@unittest.skipUnless(_have_duo(), "Duo executable not available (set DUO_EXE)")
class TestDuoAgainstMethodB(unittest.TestCase):
    def _both(self, name, vu, vl, lo, hi, fwhm):
        cfg = _cfg(name)
        t = cfg["simulation"]["transitions"][0]
        t["v_upper"], t["v_lower"], t["Jmax"] = vu, vl, 40
        cfg["simulation"]["spectrum"].update(range=[lo, hi], fwhm=fwhm)
        cfg["duo"] = {"atoms": ["N-14", "N-14"]}
        out = {}
        for m in ("B", "A"):
            _, rows, (x, y, _) = cli.run(cfg, m)
            bands = {}
            for r in rows:
                k = (r["v_u"], r["v_l"])
                bands[k] = bands.get(k, 0.0) + r["intensity"]
            out[m] = (x, y, bands, len(rows))
        return out

    def test_fns(self):
        o = self._both("n2p_fns.toml", [0], [0, 1], 380, 430, 0.1)
        (xb, yb, bb, nb), (xa, ya, ba, na) = o["B"], o["A"]
        self.assertEqual(na, nb)
        self.assertAlmostEqual(xa[np.argmax(ya)], xb[np.argmax(yb)], delta=0.01)
        rb, ra = bb[(0, 1)] / bb[(0, 0)], ba[(0, 1)] / ba[(0, 0)]
        self.assertAlmostEqual(ra / rb, 1.0, delta=0.01)

    def test_high_J_high_v_complete(self):
        """No line lost and v labels consistent with method B up to J = 120."""
        mol = molecule_from_dict(_cfg("n2_sps.toml"))
        spec = BandSpec("C", "B", [0], [9], Jmax=120)
        rb = compute_lines(mol, spec)
        ra = duo.compute_lines_duo(mol, spec, atoms=["N-14", "N-14"])
        key = lambda r: (r["J_u"], r["p_u"], r["idx_u"], r["J_l"], r["idx_l"])
        kb = {key(r): r["wavenumber"] for r in rb}
        ka = {key(r): r["wavenumber"] for r in ra}
        self.assertEqual(set(kb), set(ka))
        # identical assignment: low-J positions agree, and no jumps of a
        # vibrational quantum anywhere (differences stay far below DeltaG)
        low = [ka[k] - kb[k] for k in kb if k[0] <= 20]
        self.assertLess(max(map(abs, low)), 1.5)
        self.assertLess(max(abs(ka[k] - kb[k]) for k in kb), 300.0)

    def test_refinement_reduces_residuals(self):
        mol = molecule_from_dict(_cfg("n2_fps.toml"))
        spec = BandSpec("B", "A", [0, 1, 2], [0, 1], Jmax=20)
        r = duo.refine(mol, spec, atoms=["N-14", "N-14"], iterations=3)
        self.assertLess(r["rms_final"], 0.25 * r["rms_initial"])
        self.assertLess(r["rms_final"], 0.15)

    def test_fps_peak(self):
        o = self._both("n2_fps.toml", [2], [0], 765, 780, 0.2)
        self.assertAlmostEqual(o["A"][0][np.argmax(o["A"][1])],
                               o["B"][0][np.argmax(o["B"][1])], delta=0.02)


if __name__ == "__main__":
    unittest.main()
