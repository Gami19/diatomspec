"""Atomic line lists (NIST ASD) as systems of diatomspec."""
import math
import unittest

import numpy as np

from diatomspec import atoms, fit, systems
from diatomspec.cli import compute_rows
from diatomspec.spectrum import convolve_lines

C2 = 1.4387768775      # cm K


class TestAtoms(unittest.TestCase):
    def test_library(self):
        lst = systems.list_systems()
        kinds = [s["kind"] for s in lst]
        self.assertEqual(kinds, sorted(kinds, key=lambda k: k != "molecule"))   # molecules first
        keys = {s["key"] for s in lst if s["kind"] == "atom"}
        for k in ("H_I", "He_I", "Ar_I", "Ar_II", "N_I", "O_I", "Hg_I", "Na_I", "Cu_I", "W_I"):
            self.assertIn(k, keys)
        for k in keys:                         # every list gives lines with A coefficients
            mol, rows = compute_rows(systems.load_system(k))
            self.assertTrue(rows, k)
            self.assertTrue(all(r["kind"] == "atom" and r["A"] > 0 for r in rows), k)
            self.assertEqual(mol.name, systems.load_system(k)["atom"]["species"])

    def test_known_lines(self):
        """A few well-known lines are where they should be (air wavelengths, nm)."""
        for key, lam in (("H_I", 656.28), ("H_I", 486.13), ("Ar_I", 811.531), ("Ar_I", 750.387),
                         ("Na_I", 588.995), ("Hg_I", 546.074), ("O_I", 777.194), ("He_I", 587.562)):
            _, rows = compute_rows(systems.load_system(key))
            d = min(abs(r["lambda_air_nm"] - lam) for r in rows)
            self.assertLess(d, 0.01, (key, lam))

    def test_boltzmann_intensity(self):
        """I ~ g_k A nu exp(-E_k/kT) (energy units) for two Ar I lines."""
        c = fit.system_component("Ar_I", T_rot=9000.0)
        L = c.lines
        for T in (3000.0, 9000.0, 30000.0):
            y = L.intensity("emission", T, T, units="energy")
            i, j = (int(np.argmin(abs(L.pos["wavelength_air"] - w))) for w in (811.531, 750.387))
            ri, rj = L.rows[i], L.rows[j]
            expect = (ri["g_ns_u"] * ri["A"] * ri["wavenumber"] * math.exp(-C2 * ri["E_u"] / T)) / \
                     (rj["g_ns_u"] * rj["A"] * rj["wavenumber"] * math.exp(-C2 * rj["E_u"] / T))
            self.assertAlmostEqual(y[i] / y[j] / expect, 1, places=6)
            yp = L.intensity("emission", T, T, units="photon")
            self.assertAlmostEqual((yp[i] / yp[j]) / (y[i] / y[j]),
                                   rj["wavenumber"] / ri["wavenumber"], places=6)

    def test_nist_intensity(self):
        cfg = systems.load_system("Ar_I")
        cfg["atom"]["intensity"] = "nist"
        _, rows = compute_rows(cfg)
        L = fit.LineArrays(rows)
        y = L.intensity("emission", 300.0)
        self.assertTrue(np.allclose(y, L.intensity("emission", 30000.0)))   # no temperature
        k = int(np.argmax(y))
        self.assertEqual(rows[k]["nist_intensity"], max(r["nist_intensity"] for r in rows))
        cfg["atom"]["intensity"] = "other"
        with self.assertRaises(ValueError):
            compute_rows(cfg)

    def test_fit_excitation_temperature(self):
        """Ar I at 9000 K with N2 SPS: both temperatures come back."""
        rng = np.random.default_rng(3)
        ca = fit.system_component("Ar_I", T_rot=9000.0)
        cn = fit.system_component("N2_SPS", T_rot=400.0, T_vib=3000.0)
        x, ya = convolve_lines(ca.lines.pos["wavelength_air"], ca.lines.intensity("emission", 9000.0),
                               330, 860, 0.01, "gaussian", 0.3)
        _, yn = convolve_lines(cn.lines.pos["wavelength_air"],
                               cn.lines.intensity("emission", 400.0, 3000.0), 330, 860, 0.01, "gaussian", 0.3)
        y = ya / ya.max() + 2 * yn / yn.max() + 0.005 * rng.standard_normal(len(x))
        ca.T_rot, cn.T_rot = 5000.0, 300.0
        r = fit.fit_spectrum(x, y, [ca, cn], fwhm=0.25, share_T_rot=True)
        d = {n: v for n, v, _ in r.rows()}
        self.assertAlmostEqual(d["Ar_I T_exc (K)"] / 9000, 1, delta=0.05)
        self.assertAlmostEqual(d["N2_SPS T_rot (K)"] / 400, 1, delta=0.03)   # not shared with Ar
        self.assertNotIn("Ar_I T_vib (K)", d)
        self.assertFalse(any("J の上限" in n for n in r.notes))

    def test_calibration_needs_molecules(self):
        from diatomspec import calibrate
        x = np.linspace(700, 850, 500)
        with self.assertRaises(ValueError):
            calibrate.wavelength_from_bands(x, np.ones_like(x), ["Ar_I"], fwhm=0.3)


if __name__ == "__main__":
    unittest.main()
