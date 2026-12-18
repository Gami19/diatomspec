"""Electron transport with the bundled BOLOS, on made-up cross sections."""
import csv
import math
import pathlib
import tempfile
import unittest

import numpy as np

from diatomspec import transport


def block(kind, target, third, table, comment="made up for the tests"):
    rows = "\n".join(f"{e:g}\t{s:g}" for e, s in table)
    head = f"{kind}\n{target}\n" + (f"{third:g}\n" if third is not None else "")
    return f"{head}COMMENT: {comment}\n-----\n{rows}\n-----\n\n"


def toy_file(d, elastic_only=False):
    """Gas X: constant elastic, one excitation, one ionization; gas Y: attachment."""
    e = [0, 1, 10, 100, 1000]
    text = block("ELASTIC", "X", 1e-4, [(x, 1e-19) for x in e])
    if not elastic_only:
        text += block("EXCITATION", "X -> X*", 8.0,
                      [(8, 0), (10, 2e-21), (30, 5e-21), (100, 3e-21), (1000, 1e-21)])
        text += block("IONIZATION", "X -> X^+", 15.0,
                      [(15, 0), (20, 5e-21), (60, 2e-20), (200, 2e-20), (1000, 1e-20)])
        text += block("ELASTIC", "Y", 2e-5, [(x, 5e-20) for x in e])
        text += block("ATTACHMENT", "Y -> Y^-", None,
                      [(0, 0), (4, 0), (6, 1e-21), (8, 0), (1000, 0)])
    p = pathlib.Path(d) / ("elastic.txt" if elastic_only else "toy.txt")
    p.write_text("A file of made-up cross sections\n\n" + text, encoding="utf-8")
    return p


class TestTransport(unittest.TestCase):
    def test_druyvesteyn(self):
        """Constant elastic cross section, cold gas: the Druyvesteyn distribution,
        mean energy = Gamma(5/4)/Gamma(3/4) * (E/N)/sigma * sqrt(M/(3m))."""
        with tempfile.TemporaryDirectory() as d:
            cs = transport.read_cross_sections(toy_file(d, elastic_only=True))
            res = transport.solve(cs, {"X": 1}, [10.0, 30.0], temperature=1.0, cells=600)
        for en, me in zip(res.en, res.mean_energy):
            eps_d = en * 1e-21 / 1e-19 * math.sqrt(1e4 / 3)
            expect = math.gamma(1.25) / math.gamma(0.75) * eps_d
            self.assertAlmostEqual(me / expect, 1.0, delta=0.01)
        for e, f in res.eedf:                    # normalised: int F sqrt(e) de = 1
            self.assertAlmostEqual(np.trapezoid(f * np.sqrt(e), e), 1.0, delta=0.02)

    def test_mixture_and_coefficients(self):
        with tempfile.TemporaryDirectory() as d:
            cs = transport.read_cross_sections(toy_file(d))
            self.assertEqual(cs.species, ["X", "Y"])
            self.assertIn("付着 1", cs.describe())
            with self.assertRaises(ValueError):
                transport.solve(cs, {"Z": 1}, [10])
            en = transport.en_range(20, 2000, 6)
            res = transport.solve(cs, {"X": 4, "Y": 1}, en)
            self.assertEqual(res.mixture, {"X": 0.8, "Y": 0.2})
            self.assertTrue(np.all(np.diff(res.mean_energy) > 0))
            self.assertTrue(np.all(np.isfinite(res.mobility_n)) and np.all(res.mobility_n > 0))
            labels = [c.short for c in res.collisions]
            ion = [i for i, c in enumerate(res.collisions) if c.kind == "IONIZATION"][0]
            self.assertTrue(np.all(np.diff(res.rates[:, ion]) > 0))
            # alpha/N is the weighted ionization rate over the drift velocity
            np.testing.assert_allclose(res.alpha_n, 0.8 * res.rates[:, ion] / res.drift_velocity)
            c = res.critical_en()
            self.assertTrue(c is None or 20 < c < 2000)
            out = transport.save_csv(res, pathlib.Path(d) / "t.csv")
            with open(out, encoding="utf-8-sig") as fp:
                rows = list(csv.reader(fp))
            self.assertEqual(len(rows), 2 + len(en))
            self.assertEqual(len(rows[1]), 1 + 8 + len(labels))
            self.check_item_files(res, pathlib.Path(d))
            # stopping after the first point
            calls = []
            part = transport.solve(cs, {"X": 1}, en, cancelled=lambda: len(calls) > 0,
                                   progress=lambda i, n: calls.append(i))
            self.assertEqual(len(part.en), 1)
            self.assertIn("中止しました", part.notes)

    def check_item_files(self, res, d):
        def read(p):
            with open(p, encoding="utf-8-sig") as fp:
                return list(csv.reader(fp))
        n = len(res.en)
        rows = read(transport.save_quantities_csv(res, d / "mu.csv", ["mobility_n"]))
        self.assertEqual(rows[1], ["E/N (Td)", "移動度 μN (1/(m V s))"])
        self.assertEqual(len(rows), 2 + n)
        self.assertAlmostEqual(float(rows[2][1]) / res.mobility_n[0], 1, places=5)
        rows = read(transport.save_rates_csv(res, d / "k.csv", [2, 4]))
        self.assertEqual(rows[1][1:], [res.collisions[2].short, res.collisions[4].short])
        self.assertEqual(rows[2][0], "threshold (eV)")
        self.assertEqual(len(rows), 3 + n)
        rows = read(transport.save_ratio_csv(res, d / "r.csv", 2, 1))
        self.assertAlmostEqual(float(rows[2][3]), res.rates[0, 2] / res.rates[0, 1], delta=1e-6 * float(rows[2][3]))
        rows = read(transport.save_eedf_csv(res, d / "f1.csv", [1]))
        self.assertEqual(rows[2], ["energy (eV)", "EEDF f (eV^-1)", "EEPF F (eV^-3/2)"])
        self.assertEqual(len(rows) - 3, len(res.eedf[1][0]))
        e, F = res.eedf[1]
        f = transport.distribution(e, F, "eedf")
        self.assertAlmostEqual(np.trapezoid(f, e), 1.0, delta=0.02)     # EEDF: integral 1
        k = len(e) // 2
        self.assertAlmostEqual(float(rows[3 + k][1]) / float(rows[3 + k][2]), math.sqrt(e[k]),
                               delta=1e-4 * math.sqrt(e[k]))
        rows = read(transport.save_eedf_csv(res, d / "f.csv"))
        self.assertEqual(len(rows[1]), 2 * n)
        self.assertTrue(rows[1][1].startswith("EEDF f (eV^-1)"))
        rows = read(transport.save_eedf_csv(res, d / "p.csv", kind="eepf"))
        self.assertTrue(rows[1][1].startswith("EEPF F (eV^-3/2)"))
        self.assertAlmostEqual(float(rows[2 + k][1]), res.eedf[0][1][k], delta=1e-5 * res.eedf[0][1][k])
        with self.assertRaises(ValueError):
            transport.distribution(e, F, "x")
        files = transport.save_split(res, d / "split")
        self.assertEqual(len(files), len(transport.SPLIT_FILES) + 4)
        self.assertIn("eepf.csv", [f.name for f in files])
        self.assertTrue(all(f.exists() for f in files))
        with self.assertRaises(ValueError):
            transport.save_rates_csv(res, d / "none.csv", [])

    def test_command_line(self):
        with tempfile.TemporaryDirectory() as d:
            p = toy_file(d)
            out = pathlib.Path(d) / "cli.csv"
            transport.main([str(p), "--mix", "X=1", "Y=0", "--en", "50", "500", "--points", "3",
                            "--out", str(out), "--split", str(pathlib.Path(d) / "items")])
            self.assertTrue(out.exists())
            self.assertTrue((pathlib.Path(d) / "items" / "rate_coefficients.csv").exists())
            # two files, one process left out, a sweep of the fraction of Y
            fx, fy = split_files(d)
            transport.main([str(fx), str(fy), "--mix", "X=1", "Y=0.1", "--en", "50", "500",
                            "--points", "3", "--exclude", "X*", "--sweep-fraction", "Y", "0",
                            "0.2", "3", "--out", str(pathlib.Path(d) / "sw.csv")])
            for k in (1, 2, 3):
                self.assertTrue((pathlib.Path(d) / f"sw_{k:02d}.csv").exists())
            with open(pathlib.Path(d) / "sw_summary.csv", encoding="utf-8-sig") as fp:
                rows = list(csv.reader(fp))
            self.assertEqual([r[4] for r in rows[2:]], ["0", "10", "20"])


def split_files(d):
    """The toy cross sections as one file per gas."""
    text = toy_file(d).read_text(encoding="utf-8")
    cut = text.index("ELASTIC\nY")
    fx, fy = pathlib.Path(d) / "X.txt", pathlib.Path(d) / "Y.txt"
    fx.write_text(text[:cut], encoding="utf-8")
    fy.write_text(text[cut:], encoding="utf-8")
    return fx, fy


class TestCrossSections(unittest.TestCase):
    def issues(self, text):
        from diatomspec.crosssections import scan_text
        blocks, found = scan_text(text, "f.txt")
        return blocks, [(x.level, x.line, x.message) for x in found]

    def test_format_errors_with_line_numbers(self):
        ok = block("ELASTIC", "X", 1e-4, [(0, 1e-19), (10, 1e-19)])
        blocks, found = self.issues(ok)
        self.assertEqual((len(blocks), found), (1, []))
        # line 4 is the comment, 5 the dashes, 6 and 7 the table
        _, found = self.issues(block("ELASTIC", "X", 1e-4, [(0, 1e-19), (10, 1e-19)])
                               .replace("10\t1e-19", "10 x"))
        self.assertEqual(found[0][:2], ("error", 7))
        _, found = self.issues(block("ELASTIC", "X", 1e-4, [(10, 1e-19), (5, 1e-19)]))
        self.assertEqual(found[0][:2], ("error", 7))
        self.assertIn("小さい順", found[0][2])
        _, found = self.issues("EXCITATION\nX -> X*\nCOMMENT\n-----\n1 0\n-----\n")
        self.assertEqual(found[0][:2], ("error", 3))           # threshold missing
        _, found = self.issues("EXCITATION\nX <-> X*\n5\n-----\n5 0\n6 1e-21\n-----\n")
        self.assertIn("統計重み", found[0][2])
        _, found = self.issues("ELASTIC\nX\n1e-4\n-----\n0 1e-19\n")
        self.assertIn("終わり", found[0][2])
        _, found = self.issues(block("ELASTIC", "X", 1e-4, [(0, 1e-15), (10, 1e-15)]))
        self.assertEqual(found[0][0], "warning")
        self.assertIn("cm²", found[0][2])
        _, found = self.issues(block("ELASTIC", "X", 28, [(0, 1e-19), (10, 1e-19)]))
        self.assertIn("質量比", found[0][2])
        _, found = self.issues(block("EXCITATION", "X -> X*", 8, [(5, 1e-21), (10, 1e-21)]))
        self.assertIn("しきい値", found[0][2])
        _, found = self.issues("elastic\nX\n1e-4\n-----\n0 1e-19\n-----\n")
        self.assertIn("大文字", found[0][2])
        _, found = self.issues("nothing here\n")
        self.assertEqual(found[0][0], "error")

    def test_combination(self):
        from diatomspec.crosssections import CrossSectionSet
        with tempfile.TemporaryDirectory() as d:
            fx, fy = split_files(d)
            cs = transport.read_cross_sections(fx, fy)
            self.assertEqual(cs.species, ["X", "Y"])
            self.assertEqual([x.level for x in cs.check({"X": 1, "Y": 1})], [])
            with self.assertRaises(ValueError):                 # the same file twice
                cs.add_file(fx)
            # Y from a second file as well: two momentum-transfer tables for Y
            f2 = pathlib.Path(d) / "Y2.txt"
            f2.write_text(fy.read_text(encoding="utf-8"), encoding="utf-8")
            cs.add_file(f2)
            found = cs.check({"X": 1, "Y": 1})
            self.assertTrue(any(x.level == "error" and "2 つ" in x.message for x in found))
            self.assertTrue(any(x.level == "warning" and "同じ過程" in x.message for x in found))
            with self.assertRaises(ValueError):
                transport.solve(cs, {"X": 1, "Y": 1}, [100])
            # ... but only the gases in the mixture are checked
            self.assertFalse([x for x in cs.check({"X": 1}) if x.level == "error"])
            cs.remove_file("Y2.txt")
            # ELASTIC and EFFECTIVE for the same gas
            cs2 = CrossSectionSet()
            cs2.add_text(block("ELASTIC", "X", 1e-4, [(0, 1e-19), (10, 1e-19)])
                         + block("EFFECTIVE", "X", 1e-4, [(0, 1e-19), (10, 1e-19)]), "m.txt")
            self.assertIn("ELASTIC と EFFECTIVE", cs2.check()[0].message)
            # leaving out a process changes the result
            full = transport.solve(cs, {"X": 1}, [200])
            i = next(k for k, b in enumerate(cs.blocks) if b.kind == "IONIZATION")
            cs.set_enabled(i, False)
            self.assertIn("1 過程を外して", cs.describe())
            self.assertTrue(any("電離の過程がない" in x.message for x in cs.check({"X": 1})))
            part = transport.solve(cs, {"X": 1}, [200])
            self.assertEqual(len(part.collisions), len(full.collisions) - 1)
            self.assertEqual(part.alpha_n[0], 0)
            self.assertGreater(full.alpha_n[0], 0)
            m = next(k for k, b in enumerate(cs.blocks) if b.kind == "ELASTIC" and b.target == "X")
            cs.set_enabled(m, False)
            self.assertTrue(any("ありません（外しています）" in x.message
                                for x in cs.check({"X": 1})))

    def test_japanese_notes(self):
        from diatomspec.crosssections import japanese_note
        lv, text = japanese_note("Target N2: EFFECTIVE minus INELASTIC is negative at 3 table "
                                 "nodes (900..1000 eV); clipped to zero")
        self.assertEqual(lv, "info")
        self.assertIn("N2", text)
        self.assertIn("900～1000 eV", text)
        lv, text = japanese_note("EEDF tail slopes undefined in 4 occupied cells (energy 50..60 eV; "
                                 "discrete population fraction 1e-9). Legacy ...")
        self.assertEqual(lv, "info")
        lv, _ = japanese_note("EEDF tail slopes undefined in 4 occupied cells (energy 50..60 eV; "
                              "discrete population fraction 0.01). Legacy ...")
        self.assertEqual(lv, "warning")
        self.assertTrue(japanese_note("something new")[1].startswith("BOLOS の注意"))


class TestSweepAndHistory(unittest.TestCase):
    def test_sweep_conditions(self):
        c = transport.sweep_conditions({"N2": 0.8, "O2": 0.2, "H2O": 0}, 300, "fraction",
                                       [0, 0.1], "O2")
        self.assertEqual(c[0][0], {"N2": 1.0})
        self.assertAlmostEqual(c[1][0]["O2"], 0.1)
        self.assertAlmostEqual(c[1][0]["N2"], 0.9)
        c = transport.sweep_conditions({"N2": 0.79, "O2": 0.21, "H2O": 0}, 300, "fraction",
                                       [0.02], "H2O")
        self.assertAlmostEqual(sum(c[0][0].values()), 1)
        self.assertAlmostEqual(c[0][0]["N2"] / c[0][0]["O2"], 0.79 / 0.21)
        with self.assertRaises(ValueError):
            transport.sweep_conditions({"O2": 1}, 300, "fraction", [0.1], "O2")
        c = transport.sweep_conditions({"N2": 1}, 300, "temperature", [300, 600])
        self.assertEqual([x[1] for x in c], [300, 600])
        self.assertEqual(c[1][2], "600 K")
        self.assertEqual(transport.param_label(c[0][3]), "ガス温度 (K)")

    def test_solve_many_and_history(self):
        with tempfile.TemporaryDirectory() as d:
            cs = transport.read_cross_sections(toy_file(d))
            conds = transport.sweep_conditions({"X": 1, "Y": 0}, 300, "fraction",
                                               [0, 0.1, 0.3], "Y")
            calls = []
            runs = transport.solve_many(cs, conds, [50, 100, 300],
                                        progress=lambda i, n: calls.append((i, n)))
            self.assertEqual(len(runs), 3)
            self.assertEqual(calls[-1], (9, 9))
            self.assertEqual([r.label for r in runs], ["Y 0%", "Y 10%", "Y 30%"])
            eta = [transport.value_at(r, "eta_n", 100) for r in runs]
            self.assertEqual(eta[0], 0)
            self.assertLess(eta[1], eta[2])
            self.assertTrue(np.isnan(transport.value_at(runs[0], "eta_n", 1000)))
            p = transport.save_history(runs, pathlib.Path(d) / "h.json")
            back = transport.load_history(p)
            self.assertEqual([r.label for r in back], [r.label for r in runs])
            self.assertEqual(back[1].param, ("fraction:Y", 0.1))
            np.testing.assert_allclose(back[2].rates, runs[2].rates)
            np.testing.assert_allclose(back[2].eedf[1][1], runs[2].eedf[1][1])
            self.assertEqual(back[2].critical_en(), runs[2].critical_en())
            bad = pathlib.Path(d) / "bad.json"
            bad.write_text("{}", encoding="utf-8")
            with self.assertRaises(ValueError):
                transport.load_history(bad)
            out = transport.save_compare_csv(runs, pathlib.Path(d) / "cmp.csv", "mean_energy")
            with open(out, encoding="utf-8-sig") as fp:
                rows = list(csv.reader(fp))
            self.assertEqual(rows[1], ["E/N (Td)", "Y 0%", "Y 10%", "Y 30%"])
            self.assertEqual(len(rows), 2 + 3)
            other = transport.solve(cs, {"X": 1}, [60, 120])
            out = transport.save_compare_csv([runs[0], other], pathlib.Path(d) / "c2.csv",
                                             "alpha_n")
            with open(out, encoding="utf-8-sig") as fp:
                rows = list(csv.reader(fp))
            self.assertEqual(len(rows[1]), 4)
            self.assertEqual(rows[4][2:], ["", ""])
            out = transport.save_summary_csv(runs, pathlib.Path(d) / "s.csv", en0=100)
            with open(out, encoding="utf-8-sig") as fp:
                rows = list(csv.reader(fp))
            self.assertEqual(len(rows), 2 + 3)
            self.assertEqual(rows[3][3], "Y の混合比 (%)")


if __name__ == "__main__":
    unittest.main()
