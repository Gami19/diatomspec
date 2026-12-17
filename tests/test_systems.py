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
                self.assertAlmostEqual(nu00, sy["nu00_table"], delta=0.01)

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
