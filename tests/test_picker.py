"""Choosing systems: search, elements, measured range, favourites and history."""
import json
import os
import unittest

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
try:
    from PySide6 import QtCore, QtTest, QtWidgets
    from diatomspec import gui, picker
except (ImportError, SystemExit):
    gui = None

from diatomspec import cards, systems
from tests.test_cards import LINES, CardFolder


class TestData(CardFolder):
    def test_coverage_is_up_to_date(self):
        """coverage.json belongs to the present files (else: tools/build_coverage.py)."""
        d = json.loads(systems.COVERAGE.read_text(encoding="utf-8"))
        keys = [s["key"] for s in systems.list_systems()]
        self.assertEqual(sorted(d), sorted(keys))
        for k in keys:
            self.assertEqual(d[k]["hash"], systems.data_hash(k), k)
        for k in ("OH_AX", "N_II"):
            self.assertEqual(d[k]["nm"], systems.intervals(systems.load_system(k)))

    def test_well_known_lines_are_covered(self):
        """The range filter must not hide a system whose usual lines are in the range."""
        info = {s["key"]: s for s in systems.list_systems()}
        for k, lines in dict(
                N_II=(463.05, 500.5, 567.96), N_I=(742.36, 746.83, 821.6, 868.0), O_I=(777.2, 844.6),
                H_I=(434.05, 486.13, 656.28), Ar_I=(420.1, 696.5, 763.5, 811.5), Ar_II=(434.8, 480.6),
                He_I=(388.9, 447.1, 587.6, 706.5), Hg_I=(253.65, 435.8, 546.1), O_II=(441.5, 464.9),
                C_II=(426.7, 657.8), Cu_I=(324.75, 510.55), N2_SPS=(315.9, 337.1, 357.7, 380.5, 405.9),
                N2p_FNS=(391.4, 427.8), N2_FPS=(662.4, 773.2), OH_AX=(283.0, 308.9),
                NO_gamma=(226.9, 247.9), CN_violet=(388.3, 421.6), C2_Swan=(473.7, 516.5, 563.5)).items():
            for w in lines:
                self.assertTrue(any(a <= w <= b for a, b in info[k]["nm"]), (k, w))

    def test_elements(self):
        e = {s["key"]: set(s["elements"]) for s in systems.list_systems()}
        self.assertTrue(all(e.values()))
        self.assertEqual((e["N2p_FNS"], e["NO_gamma"], e["Ar_II"], e["AlCl_AX"], e["H2_Fulcher"]),
                         ({"N"}, {"N", "O"}, {"Ar"}, {"Al", "Cl"}, {"H"}))
        k = cards.save(cards.new_atom("lamp", "Ar I", LINES))
        d = systems.list_systems()[-1]
        self.assertEqual((d["key"], d["elements"]), (k, ("Ar",)))
        self.assertEqual(d["nm"], [[750, 751], [763, 764], [811, 812]])

    def test_favorites_and_history(self):
        cards.set_enabled("W_I", False)
        cards.set_favorite("OH_AX", True)
        cards.set_favorite("N2_SPS", True)
        cards.set_favorite("OH_AX", False)
        cards.used("Ar_I")
        cards.used(["N2_SPS", "Ar_I"])
        self.assertEqual((cards.favorites(), cards.recent(), cards.switched_off()),
                         (["N2_SPS"], ["N2_SPS", "Ar_I"], {"W_I"}))
        cards.used([f"x{i}" for i in range(20)])
        self.assertEqual(len(cards.recent()), cards.MAX_RECENT)
        k = cards.save(cards.new_atom("lamp", "Ar I", LINES))
        cards.set_favorite(k, True)
        cards.used(k)
        cfg = cards.load(k)
        cfg["system"]["name"] = "other"
        k2 = cards.save(cfg, k)                              # renamed: stays a favourite
        self.assertEqual((cards.favorites(), cards.recent()[0]), (["N2_SPS", k2], k2))
        cards.delete(k2)
        self.assertEqual(cards.favorites(), ["N2_SPS"])
        self.assertNotIn(k2, cards.recent())


@unittest.skipIf(gui is None, "PySide6 / pyqtgraph not installed")
class TestPicker(CardFolder):
    def setUp(self):
        super().setUp()
        self.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        self.win = gui.MainWindow("Hg_I")
        self.win.error = lambda title, text: self.fail(text)
        self.addCleanup(self.win.close)

    def settle(self):
        for _ in range(3000):
            self.app.processEvents()
            if self.win.worker is None and self.win.lines is not None:
                return
            QtCore.QThread.msleep(10)
        self.fail("no lines")

    @staticmethod
    def keys(p):
        return [it.data(picker.KEY) for it in p.rows()]

    def press(self, p, key, **kw):
        QtTest.QTest.keyClick(p.search, key, **kw)

    def test_search(self):
        p = picker.SystemPicker(self.win, "", current="Hg_I")
        self.assertEqual(len(self.keys(p)), 51)
        self.assertEqual(p.list.currentItem().data(picker.KEY), "Hg_I")
        for text, first, inside in (("n2", "N2_FPS", "N2p_FNS"), ("N2+", "N2p_FNS", "N2p_Meinel"),
                                    ("oh", "OH_AX", None), ("ar", "Ar_I", "Ar_II"), ("swan", "C2_Swan", None),
                                    ("窒素", None, "N2_SPS"), ("N II", "N_II", None), ("no", "NO_beta", "NO_gamma"),
                                    ("co", "CO_3rdPositive", "COp_CometTail")):
            p.search.setText(text)
            got = self.keys(p)
            if first:
                self.assertEqual(got[0], first, text)
            if inside:
                self.assertIn(inside, got, text)
        p.search.setText("zzz")
        self.assertEqual(self.keys(p), [])
        self.assertIn("ありません", p.info.text())

    def test_elements_and_range(self):
        x = np.linspace(300, 400, 501)
        path = self.dir / "m.csv"
        np.savetxt(path, np.c_[x, np.exp(-((x - 337) / 2) ** 2)], delimiter=",")
        p = picker.SystemPicker(self.win, "")
        self.assertFalse(p.range_box.isEnabled())
        for e in "NO":
            p.chips[e].setChecked(True)
        self.assertEqual(set(self.keys(p)), {"N2_FPS", "N2_SPS", "N2p_FNS", "N2p_Meinel", "NO_beta",
                                             "NO_gamma", "O2_SchumannRunge", "O2p_FNS", "N_I", "N_II",
                                             "O_I", "O_II"})
        self.win.load_measured(str(path), fit_range=False)
        p = picker.SystemPicker(self.win, "")                 # the elements are remembered
        self.assertEqual(p.elements(), {"N", "O"})
        self.assertAlmostEqual(p.measured[0], 300, places=3)
        p.range_box.setChecked(True)
        got = set(self.keys(p))
        self.assertTrue({"N2_SPS", "N2p_FNS", "NO_beta"} <= got)
        self.assertFalse({"N2p_Meinel", "O2p_FNS"} & got)
        p.clear_btn.click()
        self.assertEqual(len(self.keys(p)), 51)
        self.assertEqual(self.win.pick_filter, dict(elements=set(), range=False))

    def test_choose_for_the_calculation(self):
        self.settle()
        self.win.system.showPopup()
        p = self.win.system.picker
        p.search.setText("oh")
        self.press(p, QtCore.Qt.Key.Key_Return)
        self.settle()
        self.assertEqual(self.win.system.currentData(), "OH_AX")
        self.assertFalse(self.win.lines.atom)
        self.assertEqual(cards.recent(), ["OH_AX"])
        self.win.system.showPopup()
        p = self.win.system.picker
        self.assertEqual(p.groups()[0][0], "最近使ったもの")
        p.search.setText("ar")                                 # Ar I, Ar II
        self.press(p, QtCore.Qt.Key.Key_Down)
        self.press(p, QtCore.Qt.Key.Key_Return)
        self.settle()
        self.assertEqual(self.win.system.currentData(), "Ar_II")

    def test_choose_several(self):
        """The fit and the identification: the choice replaces the list, what stays keeps
        its settings."""
        win = self.win
        win.add_part("OH_AX")
        win.add_part("N2_SPS")
        win.parts[1]["T_rot"] = 321.0
        win.pick_parts()
        p = win.picker
        self.assertEqual(p.checked, ["OH_AX", "N2_SPS"])
        p.resize(640, 640)
        self.app.processEvents()

        def click(key, x):
            it = next(i for i in p.rows() if i.data(picker.KEY) == key)
            p.list.scrollToItem(it)
            r = p.list.visualItemRect(it)
            QtTest.QTest.mouseClick(p.list.viewport(), QtCore.Qt.MouseButton.LeftButton,
                                    pos=QtCore.QPoint(x if x > 0 else r.right() + x, r.center().y()))
        click("OH_AX", 60)                                      # anywhere in the row
        click("NO_gamma", 8)                                    # on the check box
        self.assertEqual(p.checked, ["N2_SPS", "NO_gamma"])
        click("CN_violet", -10)                                 # the star: nothing is chosen
        self.assertEqual((p.checked, cards.favorites()), (["N2_SPS", "NO_gamma"], ["CN_violet"]))
        self.assertEqual(p.groups()[0][1][0]["key"], "CN_violet")
        p.search.setText("Ar I")
        self.assertIn("今の一覧の外", p.info.text())
        p.search.clear()
        p.ok_btn.click()
        self.assertEqual([q["name"] for q in win.parts], ["N2_SPS", "NO_gamma"])
        self.assertEqual(win.part_list.count(), 2)
        self.assertEqual(win.parts[0]["T_rot"], 321.0)
        # identification
        win.ident.check_fit_parts()
        self.assertEqual(sorted(win.ident.checked()), ["N2_SPS", "NO_gamma"])
        win.ident.pick_candidates()
        p = win.ident.picker
        p.chips["Ar"].setChecked(True)
        p.all_btn.click()
        p.ok_btn.click()
        self.assertEqual(sorted(win.ident.checked()), ["Ar_I", "Ar_II", "N2_SPS", "NO_gamma"])
        self.assertEqual(win.ident.cands.count(), 4)
        win.ident.uncheck.click()
        self.assertEqual(win.ident.checked(), [])
        self.assertIn("候補がありません", win.ident.cands.item(0).text())

    def test_opened_file(self):
        path = self.dir / "in.toml"
        cards.export_card("OH_AX", path)
        self.assertTrue(self.win.load_toml(path))
        self.win.system.showPopup()
        p = self.win.system.picker
        self.assertEqual(self.keys(p)[0], picker.FILE)
        p.list.setCurrentRow(0)
        self.press(p, QtCore.Qt.Key.Key_Return)
        self.settle()
        self.assertEqual(self.win.system.currentData(), "")
        self.assertIsNotNone(self.win.cfg)


if __name__ == "__main__":
    unittest.main()
