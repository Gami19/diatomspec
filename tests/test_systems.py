"""Built-in band-system library (diatomspec.systems)."""
import unittest
import warnings

from diatomspec import systems
from diatomspec.model import molecule_from_dict


class TestSystems(unittest.TestCase):
    def test_list(self):
        keys = {s["key"] for s in systems.list_systems()}
        for k in ("N2_SPS", "OH_AX", "C2_Swan", "CN_violet", "NO_gamma", "CH_AX"):
            self.assertIn(k, keys)

    def test_placement_reproduces_table_nu00(self):
        for s in systems.list_systems():
            cfg = systems.load_system(s["key"])
            sy = cfg["system"]
            if "nu00_table" not in sy or sy.get("placement", "nu00") != "nu00":
                continue
            with self.subTest(system=s["key"]):
                mol = molecule_from_dict(cfg)
                t = cfg["simulation"]["transitions"][0]
                up, lo = mol.states[t["upper"]], mol.states[t["lower"]]
                nu00 = up.constants(0)["T"] - lo.constants(0)["T"]
                self.assertAlmostEqual(nu00 - sy["origin_shift"], sy["nu00_table"], delta=0.01)
                if sy["origin_definition"] == "zero-line":   # H&H p. x: nu00 contains -B Lambda^2
                    shift = (up.constants(0)["B"] * up.Lambda ** 2
                             - lo.constants(0)["B"] * lo.Lambda ** 2)
                    self.assertAlmostEqual(sy["origin_shift"], shift, delta=1e-3)

    def test_NO_ground_state_effective_constants(self):
        """X2Pi3/2 of NO, v = 0: the levels give the effective B and D that the table lists
        from microwave and infrared spectra ([1.72016], [10.23e-6], note 86).  They are not
        in the file: the spin uncoupling makes them out of B, D and A."""
        import numpy as np
        from diatomspec.hamiltonian import solve_level
        for key in ("NO_gamma", "NO_beta"):
            st = molecule_from_dict(systems.load_system(key)).states["X"]
            J, E = [], []
            for j, (_, lv) in solve_level(st, 0, 15.5).items():
                if j >= 1.5:
                    J.append(j)
                    E.append(np.mean(sorted(q.energy for q in lv)[2:]))
            c = np.polyfit((np.array(J) + 0.5) ** 2, E, 3)
            self.assertAlmostEqual(c[2], 1.72016, delta=0.001)
            self.assertAlmostEqual(-c[1] / 10.23e-6, 1.0, delta=0.03)

    def test_published_heads(self):
        """Band heads, origins and lines of tools/check_heads.py."""
        import pathlib
        import sys
        tools = str(pathlib.Path(__file__).resolve().parents[1] / "tools")
        sys.path.insert(0, tools)
        try:
            import check_heads
        finally:
            sys.path.remove(tools)
        for key, limit in (("CO_Angstrom", 0.05), ("CO_3rdPositive", 0.03),
                           ("COp_CometTail", 0.1), ("COp_1stNegative", 0.04),
                           ("CO_4thPositive", 5.0), ("H2_Fulcher", 0.04)):
            with self.subTest(system=key):
                self.assertLess(check_heads.summary(key)[2], limit)

    def test_lambda_doubling(self):
        from diatomspec.hamiltonian import solve_J
        # SiH X2Pi1/2, J=1/2: f above e by 0.0978 cm-1; BH A1Pi: e above f by 0.03755 J(J+1)
        for key, state, J, ref in (("SiH_AX", "X", 0.5, -0.0978), ("BH_AX", "A", 5, 1.1265)):
            st = molecule_from_dict(systems.load_system(key)).states[state]
            e = {l.ef: l.energy for l in solve_J(st, 0, st.constants(0), J)[1]}
            self.assertAlmostEqual(e["e"] - e["f"], ref, delta=0.002)

    def test_delta_N(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = systems.simulate("H2_Fulcher", v_upper=[0], v_lower=[0])
        self.assertTrue(r["lines"])
        self.assertEqual({round(l["N_u"] - l["N_l"]) for l in r["lines"]}, {0})

    def test_every_system_runs(self):
        for s in systems.list_systems():
            with self.subTest(system=s["key"]):
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    r = systems.simulate(s["key"], Jmax=12, fwhm=0.2, step=0.02)
                self.assertGreater(len(r["lines"]), 10)
                self.assertGreater(float(r["y"].max()), 0.0)

    def test_overrides(self):
        r = systems.simulate("OH_AX", T_rot=500.0, v_upper=[0], v_lower=[0],
                             range=(305.0, 312.0), fwhm=0.02)
        self.assertEqual({(l["v_u"], l["v_l"]) for l in r["lines"]}, {(0, 0)})
        self.assertEqual(r["config"]["simulation"]["T_rot"], 500.0)

    def test_unknown(self):
        with self.assertRaises(KeyError):
            systems.load_system("XY_ZZ")


if __name__ == "__main__":
    unittest.main()
