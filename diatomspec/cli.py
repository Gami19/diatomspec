"""Command line: python -m diatomspec input.toml [--method A|B] [--lines L.csv] [--spectrum S.csv] [--plot P.png]"""

from __future__ import annotations

import argparse
import tomllib

from .model import molecule_from_dict
from .spectrum import (BandSpec, compute_lines, add_intensities, synthesize,
                       write_lines, write_spectrum)


def compute_rows(cfg: dict, method: str | None = None):
    """Line list without intensities: (molecule, rows)."""
    from .atoms import atom_rows, is_atom, molecule_stub
    if is_atom(cfg):                          # atomic lines (NIST ASD)
        return molecule_stub(cfg), atom_rows(cfg)
    mol = molecule_from_dict(cfg)
    sim = cfg.get("simulation", {})
    rows = []
    method = str(sim.get("method", "B")) if method is None else method
    for t in sim.get("transitions", []):
        first = len(rows)
        spec = BandSpec(
            upper=t["upper"], lower=t["lower"],
            v_upper=list(t["v_upper"]), v_lower=list(t["v_lower"]),
            Jmax=t.get("Jmax", sim.get("Jmax", 60)),
            potential=t.get("potential", "rkr"),
            tdm_poly=t.get("tdm_poly"),
            band_strength=t.get("band_strength", {}),
        )
        if method == "B":
            rows += compute_lines(mol, spec)
        elif method in ("A", "duo"):
            from .duo import compute_lines_duo
            duo_report = {}
            dcfg = cfg.get("duo", {})
            atoms = dcfg.get("atoms") or cfg["molecule"].get("atoms")
            if not atoms:
                raise ValueError("method A needs [duo] atoms = [\"N-14\", \"N-14\"]")
            rows += compute_lines_duo(mol, spec, atoms=atoms,
                                      executable=dcfg.get("executable"),
                                      workdir=dcfg.get("workdir"),
                                      npoints=dcfg.get("npoints", 501),
                                      coupling_degree=dcfg.get("coupling_degree", 2),
                                      refine_curves=bool(dcfg.get("refine", False)),
                                      refine_options={k: dcfg[k] for k in
                                                      ("pec_degree", "bob_degree", "j_step",
                                                       "iterations") if k in dcfg},
                                      report=duo_report)
            if dcfg.get("refine", False):
                print(f"Duo refinement {spec.upper}-{spec.lower}: rms "
                      f"{duo_report['rms_initial']:.3f} -> {duo_report['rms_final']:.3f} cm-1 "
                      f"({duo_report['n_data']} levels)")
        else:
            raise ValueError(f"unknown method {method!r} (use 'B' or 'A')")
        if t.get("delta_N") is not None:   # keep only these N' - N'' (nominal N)
            keep = {int(n) for n in t["delta_N"]}
            rows[first:] = [r for r in rows[first:] if round(r["N_u"] - r["N_l"]) in keep]
    return mol, rows


def run(cfg: dict, method: str | None = None):
    mol, rows = compute_rows(cfg, method)
    sim = cfg.get("simulation", {})
    add_intensities(rows, mode=sim.get("mode", "emission"),
                    T_rot=sim.get("T_rot", 300.0), T_vib=sim.get("T_vib"),
                    units=sim.get("units", "energy"),
                    vib_population=sim.get("vib_population"))
    sp = sim.get("spectrum", {})
    rng = sp.get("range", [None, None])
    axis = sp.get("axis", "wavelength_air")
    x, y = synthesize(rows, axis=axis, lo=rng[0], hi=rng[1], step=sp.get("step", 0.002),
                      profile=sp.get("profile", "gaussian"), fwhm=sp.get("fwhm", 0.05),
                      fwhm_lorentz=sp.get("fwhm_lorentz", 0.0))
    return mol, rows, (x, y, axis)


def plot(x, y, axis, path, title=""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(x, y, lw=0.8)
    ax.set_xlabel({"wavelength_air": "Wavelength in air (nm)",
                   "wavelength_vac": "Vacuum wavelength (nm)",
                   "wavenumber": "Wavenumber (cm$^{-1}$)"}[axis])
    ax.set_ylabel("Relative intensity")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Diatomic spectrum from spectroscopic constants")
    ap.add_argument("input", nargs="?", help="TOML input file (or use --system)")
    ap.add_argument("--system", help="built-in band system, e.g. OH_AX (see --list-systems)")
    ap.add_argument("--list-systems", action="store_true", help="list the built-in systems and the user's cards")
    ap.add_argument("--T-rot", type=float, help="rotational temperature (K)")
    ap.add_argument("--T-vib", type=float, help="vibrational temperature (K)")
    ap.add_argument("--fwhm", type=float, help="instrument FWHM in axis units")
    ap.add_argument("--range", type=float, nargs=2, metavar=("LO", "HI"), help="spectral range")
    ap.add_argument("--lines", help="write line list CSV")
    ap.add_argument("--spectrum", help="write synthetic spectrum CSV")
    ap.add_argument("--plot", help="write PNG plot")
    ap.add_argument("--method", choices=["A", "B"], help="override [simulation] method "
                    "(B: effective Hamiltonian, A: Duo)")
    a = ap.parse_args(argv)
    if a.list_systems:
        from .systems import list_systems
        for s in list_systems():
            lo, hi = s["range"] or (0, 0)
            unit = "cm-1" if s["axis"] == "wavenumber" else "nm"
            print(f"{s['key']:<24} {lo:g}-{hi:g} {unit:<5} {s['name']}")
        return
    if a.system:
        from .systems import configure
        cfg = configure(a.system, T_rot=a.T_rot, T_vib=a.T_vib, fwhm=a.fwhm, range=a.range)
    elif a.input:
        with open(a.input, "rb") as fh:
            cfg = tomllib.load(fh)
        sim = cfg["simulation"]
        for k, v in (("T_rot", a.T_rot), ("T_vib", a.T_vib)):
            if v is not None:
                sim[k] = v
        if a.fwhm is not None:
            sim["spectrum"]["fwhm"] = a.fwhm
        if a.range is not None:
            sim["spectrum"]["range"] = list(a.range)
    else:
        ap.error("give an input file, --system KEY or --list-systems")
    mol, rows, (x, y, axis) = run(cfg, a.method)
    print(f"{len(rows)} lines computed for {mol.name}")
    if a.lines:
        write_lines(rows, a.lines)
    if a.spectrum:
        write_spectrum(x, y, a.spectrum, axis)
    if a.plot:
        plot(x, y, axis, a.plot, title=mol.name)


if __name__ == "__main__":
    main()
