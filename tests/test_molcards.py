"""Molecular cards: form and configuration, checks of the constants, band heads."""
import copy
import pathlib
import sys
import tomllib
import unittest
import warnings

import numpy as np

from diatomspec import cards, molcards, systems
from diatomspec.cli import compute_rows
from diatomspec.fit import LineArrays
from diatomspec.model import molecule_from_dict
from tests.test_cards import CardFolder

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "tools"))
import check_heads  # noqa: E402

# CO B1Sigma+ - A1Pi, Huber & Herzberg, as somebody would type it from the table
CO = dict(molcards.empty(), name="CO test", molecule="12C16O", masses=[12.0, 15.99491461957],
          upper=dict(name="B", Lambda=0, reflection="+", S=0.0, gu=None, levels={},
                     equilibrium=dict(Te=86945.2, we=2112.7, wexe=15.22, Be=1.9612, alphae=0.0261,
                                      De=7.1e-6)),
          lower=dict(name="A", Lambda=1, reflection="+", S=0.0, gu=None, levels={},
                     equilibrium=dict(Te=65075.77, we=1518.24, wexe=19.4, weye=0.4691,
                                      weze=-0.03005, Be=1.6115, alphae=0.02325, De=7.33e-6)),
          v_upper=[0, 1], v_lower=[0, 1, 2], Jmax=40)


def changed(**kw):
    """CO with changes: upper=dict(...) / lower=dict(...) go into the constants."""
    f = copy.deepcopy(CO)
    for k, v in kw.items():
        f[k]["equilibrium"].update(v) if k in ("upper", "lower") else f.update({k: v})
    return f


class TestForm(CardFolder):
    def test_all_built_in_systems(self):
        """Every built-in molecule fits the form and comes back unchanged; the only
        warnings are true ones; nu00 of the tables gives the T_e of the file."""
        n = 0
        for s in systems.list_systems():
            if s["kind"] == "atom":
                continue
            n += 1
            key, cfg = s["key"], systems.load_system(s["key"])
            f = molcards.form_of(cfg)
            new = tomllib.loads(cards.dumps(molcards.build(f, cfg)))
            a, b = molecule_from_dict(cfg), molecule_from_dict(new)
            for name in a.states:
                for v in range(4):
                    self.assertEqual(a.states[name].constants(v), b.states[name].constants(v), key)
                for k in ("Lambda", "S", "gu", "reflection"):
                    self.assertEqual(getattr(a.states[name], k), getattr(b.states[name], k), key)
            self.assertEqual((a.reduced_mass, a.nuclear_spin, a.homonuclear),
                             (b.reduced_mass, b.nuclear_spin, b.homonuclear))
            t = dict(cfg["simulation"]["transitions"][0])
            t.setdefault("Jmax", cfg["simulation"].get("Jmax"))
            self.assertEqual(t, new["simulation"]["transitions"][0], key)
            err, warn = molcards.check(new)
            self.assertEqual(err, [], key)
            if key not in ("AlCl_AX", "CO_3rdPositive", "H2_Fulcher", "NO_beta", "NO_gamma"):
                self.assertEqual(warn, [], key)
            q = cfg["system"]
            if q.get("placement") == "nu00" and key not in ("CO_3rdPositive", "CO_4thPositive"):
                f.update(place=q["origin_definition"], nu00=q["nu00_table"])
                up = f["upper"]["name"]
                self.assertAlmostEqual(molcards.build(f)["states"][up]["equilibrium"]["Te"],
                                       cfg["states"][up]["equilibrium"]["Te"], places=3, msg=key)
        self.assertEqual(n, 33)
        with self.assertRaises(ValueError):
            molcards.form_of(systems.load_system("Ar_I"))

    def test_zero_line(self):
        """nu_00 of the zero-line kind: where the lines of low J point to."""
        cfg = molcards.build(changed(place="zero-line", nu00=22171.35))
        rows = [r for r in compute_rows(cfg)[1] if r["v_u"] == r["v_l"] == 0]
        # Sigma - Pi: Q(J) = nu00 + (B' - B'') J(J+1) + small terms
        up, lo = (molecule_from_dict(cfg).states[k].constants(0) for k in "BA")
        q1 = next(r["wavenumber"] for r in rows if r["J_u"] == r["J_l"] == 1)
        self.assertAlmostEqual(q1 - 2 * (up["B"] - lo["B"]), 22171.35, places=2)
        with self.assertRaises(ValueError):
            molcards.build(changed(place="zero-line"))                       # no value
        f = changed(place="zero-line", nu00=22171.35)
        f["upper"]["levels"] = {0: dict(T=88000.0)}
        with self.assertRaises(ValueError):
            molcards.build(f)

    def test_checks(self):
        def check(**kw):
            return molcards.check(molcards.build(changed(**kw)))
        self.assertEqual(check(), ([], []))
        for kw, word in ((dict(upper=dict(De=7.1e-5)), "桁"), (dict(upper=dict(De=-7.1e-6)), "符号"),
                         (dict(lower=dict(alphae=-0.02325)), "α_e"), (dict(lower=dict(De=None)), "D_e"),
                         (dict(masses=[1.0, 1.0]), "r_e"), (dict(upper=dict(wexe=-15.22)), "ω_e x_e"),
                         (dict(upper=dict(A=5.0)), "効かない")):
            f = changed(**kw)
            for s in ("upper", "lower"):
                f[s]["equilibrium"] = {k: v for k, v in f[s]["equilibrium"].items() if v is not None}
            err, warn = molcards.check(molcards.build(f))
            self.assertEqual(err, [], kw)
            self.assertTrue(any(word in w for w in warn), (kw, warn))
        for kw in (dict(upper=dict(Te=60000.0)), dict(upper=dict(Be=0.0)), dict(lower=dict(wexe=500.0)),
                   dict(lower=dict(alphae=0.9))):
            self.assertTrue(check(**kw)[0], kw)
        f = changed()
        f["upper"]["S"] = 1.0                                               # intercombination
        self.assertTrue(molcards.check(molcards.build(f))[0])
        f = changed()
        f["lower"].update(Lambda=0, reflection="-")
        self.assertIn("Σ⁻", molcards.check(molcards.build(f))[0][0])
        f = changed(homonuclear=True)
        f["upper"]["gu"] = f["lower"]["gu"] = "g"
        self.assertIn("g / u", molcards.check(molcards.build(f))[0][0])
        for kw in (dict(masses=[12.0, None]), dict(v_upper=[])):
            with self.assertRaises(ValueError):
                molcards.build(changed(**kw))

    def test_heads(self):
        """Heads found automatically agree with the published ones as in tools/check_heads.py."""
        limit = dict(CO_Angstrom=0.021, CO_3rdPositive=0.015, COp_CometTail=0.031,
                     COp_1stNegative=0.013)
        for key, (_, table) in check_heads.HEADS.items():
            cfg = systems.load_system(key)
            f = molcards.form_of(cfg)
            f["heads"] = [dict(v_upper=a, v_lower=b, wavelength=x / 10) for (a, b), x in table.items()]
            f["range"] = None
            cfg = molcards.build(f, cfg)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                L = LineArrays(compute_rows(cfg)[1])
            s = molcards.head_summary(molcards.compare_heads(cfg, L))
            self.assertEqual(s["n"], len(table))
            self.assertLess(s["rms"], limit[key], key)
            done = molcards.finish(cfg, L)
            self.assertIn(f"帯頭 {len(table)} 本", done["system"]["validation"])
            lo, hi = done["simulation"]["spectrum"]["range"]
            self.assertTrue(lo < min(table.values()) / 10 and hi > 0.9 * max(table.values()) / 10)

    def test_card(self):
        """Saved, listed, calculated; a wrong T_e shows as one common shift."""
        cfg = molcards.build(changed(place="zero-line", nu00=22171.35))
        L = LineArrays(compute_rows(cfg)[1])
        key = cards.save(molcards.finish(cfg, L))
        info = systems.list_systems()[-1]
        self.assertEqual((info["key"], info["kind"], info["validation"]),
                         (key, "molecule", "自作カード（未検証）"))
        r = systems.simulate(key, T_rot=1000)
        self.assertGreater(len(r["lines"]), 100)
        again = molcards.form_of(systems.load_system(key))
        self.assertEqual((again["place"], again["nu00"], again["range"]), ("zero-line", 22171.35, None))
        heads = [dict(v_upper=0, v_lower=v, wavelength=x) for v, x in enumerate((451.086, 483.524, 519.822))]
        mean = []                       # (the constants alone miss v'' > 0 by a few cm-1)
        for nu in (22171.35, 22181.35):
            c = molcards.build(changed(place="zero-line", nu00=nu, heads=heads))
            s = molcards.head_summary(molcards.compare_heads(c, LineArrays(compute_rows(c)[1])))
            mean.append(s["mean_cm"])
        self.assertAlmostEqual(mean[1] - mean[0], 10.0, delta=0.1)
        self.assertGreater(mean[1], 3 * s["scatter_cm"])
        # a band that ends before it turns is marked
        short = molcards.build(changed(Jmax=5, heads=heads[:1]))
        self.assertFalse(molcards.compare_heads(short, LineArrays(compute_rows(short)[1]))[0]["turned"])

    def test_isotopes(self):
        for key, i in (("N2_SPS", "14N"), ("C2_Swan", "12C"), ("H2_Fulcher", "1H"),
                       ("O2_SchumannRunge", "16O")):
            m = systems.load_system(key)["molecule"]
            self.assertAlmostEqual(m["masses_amu"][0], molcards.ISOTOPES[i][0], places=6)
            self.assertEqual(m["nuclear_spin"], molcards.ISOTOPES[i][1])
        for k, (mass, spin) in molcards.ISOTOPES.items():       # mass number and spin agree
            A = int("".join(c for c in k if c.isdigit()))
            self.assertLess(abs(mass - A), 0.1, k)
            self.assertEqual(round(2 * spin) % 2, A % 2, k)


if __name__ == "__main__":
    unittest.main()
