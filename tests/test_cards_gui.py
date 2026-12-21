"""Card window, editor of atomic cards, and the lists that follow them."""
import json
import os
import pathlib
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
try:
    from PySide6 import QtCore, QtWidgets
    from diatomspec import gui
except (ImportError, SystemExit):
    gui = None

from diatomspec import cards, systems
from tests.test_cards import LINES, CardFolder


@unittest.skipIf(gui is None, "PySide6 / pyqtgraph not installed")
class TestCardWindow(CardFolder):
    def setUp(self):
        super().setUp()
        self.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        self.errors = []

    def window(self, system=None):
        win = gui.MainWindow(system)
        win.error = lambda title, text: self.errors.append(text)
        self.addCleanup(win.close)
        self.settle(win)
        return win

    def settle(self, win):
        for _ in range(3000):
            self.app.processEvents()
            if win.worker is None and win.lines is not None:
                return
            QtCore.QThread.msleep(10)
        self.fail("no lines")

    @staticmethod
    def keys(box):
        return [box.itemData(i) for i in range(box.count()) if box.itemData(i)]

    def test_take_out_and_put_back(self):
        win = self.window("OH_AX")
        win.show_cards()
        w = win.card_window
        self.assertEqual(len(w.cards), len(systems.list_systems()))
        self.app.processEvents()
        self.assertEqual(w.columns, 4)                     # the width of the window is used
        win.ident.set_checked(["Ar_I", "N2_SPS"])
        card = next(q for q in w.cards if q.info["key"] == "N2_SPS")
        card.use.setChecked(False)
        self.app.processEvents()
        from diatomspec.picker import SystemPicker
        for keys in (self.keys(win.system), SystemPicker(win, "", checked=[]).infos):
            self.assertNotIn("N2_SPS", keys)
            self.assertIn("OH_AX", keys)
        self.assertEqual(win.ident.checked(), ["Ar_I"])
        # the system of the calculation stays until another one is chosen
        w.set_enabled(["OH_AX"], False)
        self.assertEqual(win.system.currentData(), "OH_AX")
        self.assertNotIn("OH_AX", SystemPicker(win, "", checked=[]).infos)
        w.show_box.setCurrentIndex(w.show_box.findData("off"))
        self.assertEqual(sorted(w.shown()), ["N2_SPS", "OH_AX"])
        w.open_card("N2_SPS")                              # opening it needs no switch
        self.settle(win)
        self.assertEqual(win.system.currentData(), "N2_SPS")
        self.assertNotIn("OH_AX", self.keys(win.system))
        w.on_btn.click()
        self.assertEqual(cards.switched_off(), set())
        # everything out: the window still works, and starts with N2 SPS
        w.show_box.setCurrentIndex(0)
        w.search.setText("")
        w.off_btn.click()
        self.assertEqual(self.keys(win.system), ["N2_SPS"])
        self.assertEqual(list(SystemPicker(win, "", checked=[]).infos), [])
        self.assertEqual(self.window().system.currentData(), "N2_SPS")
        cards.set_enabled(["CO_Angstrom"], True)
        self.assertEqual(self.window().system.currentData(), "CO_Angstrom")
        self.assertEqual(self.errors, [])

    def test_editor(self):
        win = self.window("Hg_I")
        win.show_cards()
        w = win.card_window
        e = w.new_card()
        self.assertFalse(e.save_btn.isEnabled())            # no name, no lines
        p = self.dir / "lines.csv"
        p.write_text("wavelength,intensity,Aki,Ek,gk,label\n" + "\n".join(
            f"{q['wavelength']},{q['intens']},{q['Aki']},{q['Ek']},{q['g_k']},{q['label']}"
            for q in LINES), encoding="utf-8")
        e.load_csv(str(p))
        e.name.setText("Ar lamp")
        e.species.setText("Ar I")
        e.review()
        self.assertEqual(e.table.rowCount(), 3)
        self.assertEqual(e.mode.currentData(), "boltzmann")
        self.assertEqual(e.status.text(), "3 本の線をすべて使えます")
        self.assertEqual(len(e.sticks.getData()[0]), 6)
        e.table.item(0, 0).setText("abc")
        e.review()
        self.assertFalse(e.save_btn.isEnabled())
        self.assertIn("abc", e.status.text())
        e.table.item(0, 0).setText("763.511")
        e.review()
        e.save_btn.click()
        self.assertEqual(self.errors, [])
        key = "user-Ar_lamp"
        self.assertEqual([q["key"] for q in systems.list_systems() if q["user"]], [key])
        self.assertIn(key, self.keys(win.system))
        self.assertIn("（自作）", win.system.itemText(win.system.findData(key)))
        # in the calculation: a change of the card is followed, also a new name
        w.open_card(key)
        self.settle(win)
        self.assertEqual(len(win.lines), 3)
        self.assertEqual(win.atom_int.itemText(1), "登録した相対強度")
        win.ident.set_checked([key])
        e = w.edit_card(key)
        self.assertEqual(e.name.text(), "Ar lamp")
        e.table.setCurrentCell(3, 0) if e.table.rowCount() > 3 else e.add_row()
        e.table.setCurrentCell(3, 0)
        e.table.paste("912.297\t1000\t1.89e7\t104102.1\t3")   # cells copied from a spreadsheet
        e.name.setText("Ar lamp 2")
        e.save()
        self.settle(win)
        self.assertEqual(win.system.currentData(), "user-Ar_lamp_2")
        self.assertEqual(len(win.lines), 4)
        self.assertEqual(win.ident.checked(), ["user-Ar_lamp_2"])
        win.add_part("user-Ar_lamp_2")
        # a deleted card goes on as data of the window
        cards.delete("user-Ar_lamp_2")
        w.changed()
        self.assertEqual(win.system.currentData(), "")
        self.assertEqual(len(win.build_config()["atom"]["lines"]), 4)
        self.assertEqual(win.ident.checked(), [])
        self.assertEqual(self.errors, [])

    def test_copy_and_paste_table(self):
        win = self.window("Hg_I")
        win.show_cards()
        e = win.card_window.copy_card("H_I")
        n = len(cards.embed_lines(systems.load_system("H_I"))["atom"]["lines"])
        self.assertEqual(e.table.rowCount(), n)
        self.assertIn("NIST", e.source.text())
        e.table.paste("wavelength (nm)\tintensity\tEk (eV)\n500\t1\t13\n")     # other unit
        self.assertEqual(e.table.rowCount(), n)
        self.assertEqual(len(self.errors), 1)
        e.table.paste("wavelength (nm)\tintensity\n500\t1\n")
        self.assertEqual(e.table.rowCount(), n + 1)
        e.table.selectRow(n)
        e.delete_rows()
        e.save()
        self.assertEqual(sum(q["user"] for q in systems.list_systems()), 1)
        done = win.card_window.import_files([self.dir / "nothing.toml"])
        self.assertEqual((done, len(self.errors)), ([], 2))

    def test_work_state(self):
        """A work state carries the card: it opens where the card is missing or changed."""
        key = cards.save(cards.new_atom("Lamp", "Ar I", LINES))
        win = self.window(key)
        win.atom_int.setCurrentIndex(win.atom_int.findData("nist"))
        self.settle(win)
        p = self.dir / "state.json"
        self.assertTrue(win.write_session(p))
        self.assertEqual(json.loads(p.read_text(encoding="utf-8"))["calc"]["cfg"], cards.load(key))
        for change in (lambda: None,
                       lambda: cards.save(cards.new_atom("Lamp", "Ar I", LINES[:2]), key),
                       lambda: cards.delete(key)):
            change()
            same = bool(cards.files()) and len(cards.load(key)["atom"]["lines"]) == 3
            w2 = self.window("Hg_I")
            self.assertTrue(w2.read_session(p))
            self.settle(w2)
            self.assertEqual(w2.system.currentData(), key if same else "")
            self.assertEqual(len(w2.lines), 3)
            self.assertEqual(w2.atom_int.currentData(), "nist")
        self.assertEqual(self.errors, [])

    def wait(self, e):
        """Until the editor has calculated what is in it."""
        self.app.processEvents()
        for _ in range(3000):
            if not e.timer.isActive() and e.worker is None:
                return
            self.app.processEvents()
            QtCore.QThread.msleep(10)
        self.fail("the editor does not finish")

    def test_molecule_editor(self):
        from tests.test_molcards import CO
        win = self.window("Hg_I")
        win.show_cards()
        w = win.card_window
        e = w.new_molecule()
        self.assertFalse(e.save_btn.isEnabled())
        for b, t in zip(e.mass, ("12C", "16O")):
            b.setEditText(t)
        for side, name, kind in (("upper", "B", "Σ⁺"), ("lower", "A", "Π")):
            e.states[side][0].setText(name)
            e.states[side][1].setCurrentIndex(e.states[side][1].findText(kind))
        # two columns of constants, copied from a spreadsheet
        eq = [CO[s]["equilibrium"] for s in ("upper", "lower")]
        keys = ["Te", "we", "wexe", "weye", "weze", "Be", "alphae", "gammae"]
        e.const.setCurrentCell(0, 0)
        e.const.paste("\n".join("\t".join(str(q.get(k, "")) for q in eq) for k in keys))
        e.vu.setText("0, 1")
        e.vl.setText("0-2")
        e.jmax.setValue(40)
        self.wait(e)
        self.assertIn("名前", e.status.text())                 # drawn, but not to be saved yet
        self.assertIsNotNone(e.result)
        self.assertFalse(e.save_btn.isEnabled())
        self.assertIn("D_e がありません", e.status.text())
        e.guess_D()
        e.name.setText("CO mine")
        self.wait(e)
        self.assertTrue(e.save_btn.isEnabled(), e.status.text())
        self.assertNotIn("D_e", e.status.text().split("定数")[0])
        # position from nu00, then the heads of the tables
        e.place.setCurrentIndex(e.place.findData("zero-line"))
        self.wait(e)
        self.assertFalse(e.save_btn.isEnabled())
        e.nu00.setText("22171.35")
        e.heads.setCurrentCell(0, 0)
        e.heads.paste("0\t0\t451.086\n0\t1\t483.524")
        self.wait(e)
        self.assertLess(abs(float(e.heads.item(1, 4).text())), 0.2)
        self.assertIn("2 本", e.head_info.text())
        e.const.item(1, 0).setText("x12")
        self.wait(e)
        self.assertIn("ω_e", e.status.text())
        e.const.item(1, 0).setText("2112.7")
        self.wait(e)
        e.save()
        self.assertEqual(self.errors, [])
        key = "user-CO_mine"
        info = systems.list_systems()[-1]
        self.assertEqual((info["key"], info["kind"]), (key, "molecule"))
        self.assertIn("帯頭 2 本", info["validation"])
        self.assertIn(key, self.keys(win.system))
        w.open_card(key)
        self.settle(win)
        self.assertFalse(win.lines.atom)
        # opened again: the same form; closing without a change asks nothing
        e = w.edit_card(key)
        self.wait(e)
        self.assertEqual((e.place.currentData(), e.nu00.text()), ("zero-line", "22171.35"))
        self.assertFalse(e.dirty())
        e.jmax.setValue(30)
        self.assertTrue(e.dirty())
        self.wait(e)
        e.save()
        self.settle(win)
        self.assertEqual(win.jmax.value(), 30)                  # the calculation follows
        self.assertEqual(self.errors, [])

    def test_copy_molecule(self):
        """A copy of a built-in system keeps what the editor does not show."""
        win = self.window("Hg_I")
        win.show_cards()
        e = win.card_window.copy_card("H2_Fulcher")
        self.assertTrue(e.homo.isChecked())
        self.wait(e)
        e.save()
        self.assertEqual(self.errors, [])
        a, b = systems.load_system("H2_Fulcher"), systems.load_system(systems.list_systems()[-1]["key"])
        self.assertEqual(a["simulation"]["transitions"][0]["delta_N"],
                         b["simulation"]["transitions"][0]["delta_N"])
        self.assertEqual(a["simulation"]["spectrum"]["range"], b["simulation"]["spectrum"]["range"])
        self.assertIn("複製", b["system"]["source"])
        e = win.card_window.new_molecule()                      # equal isotopes: homonuclear
        for q in e.mass:
            q.setCurrentIndex(q.findText("14N"))
        e.on_isotope()
        self.assertTrue(e.homo.isChecked())
        self.assertEqual(e.spin.value(), 1.0)
        e.start = e.state()
        e.reject()


if __name__ == "__main__":
    unittest.main()
