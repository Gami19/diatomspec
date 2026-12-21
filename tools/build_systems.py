"""Generate diatomspec/data/systems/*.toml from the NIST WebBook (Huber & Herzberg)
tables parsed by tools/nist_diatomic.py.

    python tools/build_systems.py [references/files/nist_json]

Equilibrium constants (Te, we, wexe, weye, Be, alphae, gammae, De, betae) are
copied from the parsed table. Fine-structure constants (A, lambda, gamma, q) are
taken from the table's footnotes and written here by hand, each with its note
number. The upper state is placed with the nu00 listed in the table (the measured band
origin); the difference to the value implied by Te is reported as a transcription check
and stored in [system].

Definition of nu00 (H&H, Introduction, p. x): origins of singlet systems refer to the
zero lines, i.e. they include the term -B Lambda^2. The Hamiltonian of diatomspec has
the rotational energy B[J(J+1) - Lambda^2], so for these systems ("zero-line")

    T(v'=0) - T(v''=0) = nu00 + B0' Lambda'^2 - B0'' Lambda''^2.

Multiplet origins refer to the zero point of the Hill-Van Vleck expression, which
already contains -B Lambda^2 ("hill-van-vleck"): T(v'=0) - T(v''=0) = nu00.

The footnotes of H&H carry higher-order vibrational and rotational terms which are not
in the columns of the parsed table (and sometimes are missing in the WebBook). They are
entered here with "override" (equilibrium constants) and "Bv" (extra terms of B_v).

The N2 SPS/FPS, N2+ FNS, OH A-X and CN violet systems are copied from examples/
(they use more detailed per-level constants) and only get a [system] header.
"""
from __future__ import annotations

import json
import pathlib
import sys
import tomllib

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "diatomspec" / "data" / "systems"

MASS = {"H": 1.00782503223, "C": 12.0, "N": 14.00307400443, "O": 15.99491461957,
        "Al": 26.98153853, "B": 11.00930536, "Mg": 23.985041697, "Si": 27.97692653465,
        "P": 30.97376199842, "Cl": 34.968852682}
DUO = {"H": "H-1", "C": "C-12", "N": "N-14", "O": "O-16", "Al": "Al-27", "B": "B-11",
       "Mg": "Mg-24", "Si": "Si-28", "P": "P-31", "Cl": "Cl-35"}
SPIN = {"H": 0.5, "C": 0.0, "N": 1.0, "O": 0.0}
HH = "Huber & Herzberg (1979), Constants of Diatomic Molecules, via NIST Chemistry WebBook"
HH_BOOK = "Huber & Herzberg (1979), Constants of Diatomic Molecules"
KRUPENIE = "Krupenie, The Band Spectrum of Carbon Monoxide, NSRDS-NBS 5 (1966)"

# CO+ has no table in the WebBook: transcribed from the book, p. 170-171.
TABLES = {"COp": {"url": None, "states": [
    {"state": "B ^2Σ^+", "values": {"Te": 45876.7, "we": 1734.18, "wexe": 27.927, "weye": 0.3283,
                                    "Be": 1.79992, "alphae": 0.03025, "De": 7.75e-6, "betae": 2.2e-7},
     "transitions": [{"label": "B ↔ X", "nu00": 45633.52}]},
    {"state": "A ^2Πi", "values": {"Te": 20733.3, "we": 1562.06, "wexe": 13.532, "weye": 0.0131,
                                   "Be": 1.58940, "alphae": 0.01942, "De": 6.6e-6},
     "transitions": [{"label": "A → X", "nu00": 20407.6}]},
    {"state": "X ^2Σ^+", "values": {"Te": 0.0, "we": 2214.24, "wexe": 15.164, "weye": -0.0007,
                                    "Be": 1.97720, "alphae": 0.01896, "De": 6.35e-6},
     "transitions": []}]}}

# CO A1Pi: the WebBook lost note f of the book (p. 164), "+0.766(v+1/2)^3 - + ...", whose
# higher terms are not given. Level spacings are therefore taken from observed origins, and
# weye, weze (used only for the potential) were fitted to the v = 0-8 spacings of Table 4
# with we and wexe of H&H kept fixed.
CO_A = {"weye": 0.4691, "weze": -0.03005}
CO_A_SRC = ("G(v): we, wexe of H&H; weye, weze fitted to the origins of Table 4 of " + KRUPENIE
            + " because the higher terms of H&H note f are not listed")
CO_X = {"weye": 0.010511, "weze": 5.74e-5}

# NO X2Pi: expressions of Engleman et al. 1970, valid for v <= 16 (notes 85 and 86).
# D: D_0 = 5.34e-6 of Johns, Reid et al. 1977 (note 86; D_1 = 5.37e-6), used for all v.
# The D of the table row, [10.23e-6], is an effective value of X2Pi3/2 alone: it contains
# the spin uncoupling, which the Hamiltonian adds by itself.
NO_X = {"Te": 61.581, "we": 1904.405, "wexe": 14.1870, "weye": 0.02400, "weze": -0.00093,
        "Be": 1.70427, "alphae": 0.01728, "gammae": -0.000037, "De": 5.34e-6}
NO_X_SRC = "G(v), B_v of Engleman et al. 1970 (v <= 16, notes 85 and 86); De = D_0 of note 86; "

# fmt: off
SYSTEMS = [
    dict(key="N2p_Meinel", name="N2+ Meinel system A2Pi_u - X2Sigma_g+", mol="N2p",
         atoms=("N", "N"), ion_mass=True,
         up=dict(n="A", nist="A ^2Πui", L=1, S=0.5, gu="u", fine={"A": -74.62},
                 src="A(v=2,3) = -74.62, note 21 (Colbourn & Douglas 1977)"),
         lo=dict(n="X", nist="X ^2Σg^+", L=0, S=0.5, gu="g", refl="+", fine={"gamma": 0.0083},
                 src="gamma(v=0,1) = 0.0083, note 27"),
         trans="A → X", vu=[0, 1, 2, 3, 4, 5], vl=[0, 1, 2, 3], Jmax=50,
         range=(600.0, 1500.0), fwhm=0.5, notes=["A is perturbed by B2Sigma_u+ (not modelled)."]),
    dict(key="CN_red", name="CN red system A2Pi - X2Sigma+", mol="CN", atoms=("C", "N"),
         up=dict(n="A", nist="A ^2ΠI", L=1, S=0.5,
                 fine={"A": [-52.6561, 0.0279, 0.0086]},
                 src="A_v = -52.64 + 0.0365 v + 0.0086 v^2 (note 15, Poletto & Rigutti 1965), "
                     "rewritten in powers of (v+1/2)"),
         lo=dict(n="X", nist="X ^2Σ^+", L=0, S=0.5, refl="+", fine={"gamma": 0.00725},
                 src="gamma_0 = +0.00725, note 14"),
         trans="A ↔ X", vu=[0, 1, 2, 3, 4, 5, 6], vl=[0, 1, 2, 3], Jmax=60,
         range=(500.0, 1500.0), fwhm=0.3),
    dict(key="CH_AX", name="CH A2Delta - X2Pi (431 nm)", mol="CH", atoms=("C", "H"),
         up=dict(n="A", nist="A ^2Δ", L=2, S=0.5, fine={"A": -1.02}, src="A = -1.02, note 19"),
         lo=dict(n="X", nist="X ^2Πr", L=1, S=0.5, fine={"A": 27.95}, src="A = +27.95, note 23"),
         trans="A ↔ X", vu=[0, 1], vl=[0, 1], Jmax=25, range=(415.0, 445.0), fwhm=0.05,
         notes=["Lambda doubling of X2Pi (about 0.038 N(N+1)) is not included.",
                "nu00 refers to the zero points of the Hill-Van Vleck formulae (note 4)."]),
    dict(key="CH_BX", name="CH B2Sigma- - X2Pi (389 nm)", mol="CH", atoms=("C", "H"),
         up=dict(n="B", nist="B ^2Σ^-", L=0, S=0.5, refl="-", fine={"gamma": -0.0285},
                 levels={1: {"B": 11.160}},
                 src="gamma_0 = -0.0285 (note 15); B1 = 11.160 (note 16); B-state constants "
                     "are bracketed (uncertain) in H&H"),
         lo=dict(n="X", nist="X ^2Πr", L=1, S=0.5, fine={"A": 27.95}, src="A = +27.95, note 23"),
         trans="B ↔ X", vu=[0], vl=[0, 1], Jmax=15, range=(385.0, 410.0), fwhm=0.05,
         notes=["B v=0 breaks off above N'=15 (predissociation, note 15): Jmax is kept at 15.",
                "Only v'=0 is included: the B potential is very shallow."]),
    dict(key="CH_CX", name="CH C2Sigma+ - X2Pi (314 nm)", mol="CH", atoms=("C", "H"),
         up=dict(n="C", nist="C ^2Σ^+", L=0, S=0.5, refl="+", fine={"gamma": 0.05},
                 override={"weze": -3.957}, Bv={2: 0.0258, 3: -0.023},
                 src="gamma ~ +0.05, note 8; weze = -3.957, note 7; B_v terms "
                     "+0.0258(v+1/2)^2 - 0.023(v+1/2)^3, note 10"),
         lo=dict(n="X", nist="X ^2Πr", L=1, S=0.5, fine={"A": 27.95}, src="A = +27.95, note 23"),
         trans="C ↔ X", vu=[0, 1], vl=[0, 1], Jmax=25, range=(305.0, 325.0), fwhm=0.05,
         notes=["C is strongly anharmonic: the RKR/DVR levels differ from G(v) by ~20 cm-1, so the "
                "Franck-Condon factors are approximate (level energies use G(v)).",
                "C is predissociated (note 12)."]),
    dict(key="C2_Swan", name="C2 Swan system d3Pi_g - a3Pi_u", mol="C2", atoms=("C", "C"),
         up=dict(n="d", nist="d ^3Πg", L=1, S=1.0, gu="g", fine={"A": -16.9}, src="A = -16.9, note 13"),
         lo=dict(n="a", nist="a ^3Πu", L=1, S=1.0, gu="u", fine={"A": -15.25}, src="A = -15.25, note 26"),
         trans="d ↔ a", vu=[0, 1, 2, 3, 4], vl=[0, 1, 2, 3, 4, 5], Jmax=60,
         range=(430.0, 620.0), fwhm=0.1,
         notes=["Lambda doubling of both states is not included."]),
    dict(key="C2_DeslandresDAzambuja", name="C2 Deslandres-d'Azambuja system C1Pi_g - A1Pi_u",
         mol="C2", atoms=("C", "C"),
         up=dict(n="C", nist="C ^1Πg", L=1, S=0.0, gu="g"),
         lo=dict(n="A", nist="A ^1Πu", L=1, S=0.0, gu="u", fine={"q": -0.00023},
                 src="Delta nu_ef = -0.00023 J(J+1), note 20"),
         trans="C → A", vu=[0, 1, 2], vl=[0, 1, 2, 3], Jmax=60, range=(330.0, 420.0), fwhm=0.1,
         notes=["The C-state Delta G and B_v curves are irregular (note 11)."]),
    dict(key="C2_Mulliken", name="C2 Mulliken system D1Sigma_u+ - X1Sigma_g+", mol="C2",
         atoms=("C", "C"),
         up=dict(n="D", nist="d ^1Σu^+", L=0, S=0.0, gu="u", refl="+"),
         lo=dict(n="X", nist="X ^1Σg^+", L=0, S=0.0, gu="g", refl="+"),
         trans="D ↔ X", vu=[0, 1, 2], vl=[0, 1, 2], Jmax=60, range=(225.0, 245.0), fwhm=0.05),
    dict(key="C2_Phillips", name="C2 Phillips system A1Pi_u - X1Sigma_g+", mol="C2", atoms=("C", "C"),
         up=dict(n="A", nist="A ^1Πu", L=1, S=0.0, gu="u", fine={"q": -0.00023},
                 src="Delta nu_ef = -0.00023 J(J+1), note 20"),
         lo=dict(n="X", nist="X ^1Σg^+", L=0, S=0.0, gu="g", refl="+"),
         trans="A ↔ X", vu=[0, 1, 2, 3, 4], vl=[0, 1, 2, 3], Jmax=60,
         range=(700.0, 1600.0), fwhm=0.5),
    dict(key="CO_Angstrom", name="CO Angstrom system B1Sigma+ - A1Pi", mol="CO", atoms=("C", "O"),
         up=dict(n="B", nist="B ^1Σ^+", L=0, S=0.0, refl="+"),
         lo=dict(n="A", nist="A ^1Π", L=1, S=0.0, override=CO_A,
                 dT={1: 1489.0, 2: 2931.0, 3: 4344.0, 4: 5721.2, 5: 7064.0, 6: 8372.0},
                 src=CO_A_SRC + "; level spacings v=1-5 from the observed B-A origins of Table 6 "
                     "(v=6 from Table 4)"),
         check=KRUPENIE + ", Table 6 (band heads): {CO_Angstrom}", trans="B → A", vu=[0, 1], vl=[0, 1, 2, 3, 4, 5, 6], Jmax=37, range=(410.0, 670.0), fwhm=0.2,
         notes=["A1Pi is strongly perturbed (note 47); the listed nu00(B-A) is not deperturbed (note 20).",
                "B v=0 breaks off above J=37 (note 33)."]),
    dict(key="CO_3rdPositive", name="CO third positive system b3Sigma+ - a3Pi", mol="CO",
         atoms=("C", "O"),
         up=dict(n="b", nist="b ^3Σ^+", L=0, S=1.0, refl="+", src="Te bracketed in H&H; "
                 "only v=0,1 observed (note 38); deperturbed constants of Stepanov (note 37), except the "
                 "effective B_0 = 1.89 of Dieke & Mauchly (note 37) and the v=1 term value, raised by "
                 "12.5 cm-1 to fit the 1-2...1-5 heads of Krupenie's Table 13. Only we is "
                 "known, so the RKR potential and the Franck-Condon factors are approximate",
                 levels={0: {"B": 1.89}}, dT={1: 2211.8}),
         check=KRUPENIE + ", Table 13 (lowest-frequency heads; T(v'=1) fitted to this table): {CO_3rdPositive}",
         lo=dict(n="a", nist="a ^3Πr", L=1, S=1.0, fine={"A": [41.53, -0.14, -0.009]},
                 override={"weye": -0.045, "weze": 0.0025, "gammae": -0.000041},
                 src="A_v = 41.53 - 0.14(v+1/2) - 0.009(v+1/2)^2, note 69; weye = -0.045, "
                     "weze = 0.0025, note 70; gammae = -0.000041, note 72"),
         trans="b → a", vu=[0, 1], vl=[0, 1, 2, 3, 4, 5], Jmax=50, range=(265.0, 385.0), fwhm=0.1),
    dict(key="CO_4thPositive", name="CO fourth positive system A1Pi - X1Sigma+", mol="CO",
         atoms=("C", "O"),
         up=dict(n="A", nist="A ^1Π", L=1, S=0.0, override=CO_A,
                 dT={1: 1482.5, 2: 2926.0, 3: 4339.0, 4: 5720.7},
                 src=CO_A_SRC + "; level spacings from the origins of Table 4"),
         lo=dict(n="X", nist="X ^1Σ^+", L=0, S=0.0, refl="+", override=CO_X,
                 src="weye = 0.010511, weze = 5.74e-5, note 76"),
         check=KRUPENIE + ", Table 4 (band origins): {CO_4thPositive}",
         trans="A ↔ X", vu=[0, 1, 2, 3, 4], vl=list(range(0, 12)), Jmax=50,
         range=(140.0, 280.0), fwhm=0.1, axis="wavelength_vac",
         notes=["Vacuum ultraviolet: the default axis is the vacuum wavelength.",
                "A1Pi is strongly perturbed (note 47)."]),
    dict(key="NO_gamma", name="NO gamma system A2Sigma+ - X2Pi", mol="NO", atoms=("N", "O"),
         up=dict(n="A", nist="A ^2Σ^+", L=0, S=0.5, refl="+"),
         lo=dict(n="X", nist="X ^2Πr", L=1, S=0.5, override=NO_X,
                 fine={"A": [123.26, -0.1906, -0.0108]},
                 src=NO_X_SRC + "A_v = 123.26 - 0.1906(v+1/2) - 0.0108(v+1/2)^2, note 84. Te = A_0/2 = 61.581: "
                     "H&H Te values refer to X2Pi1/2 (the table row lists 2Pi3/2 at 119.82), "
                     "while the Hamiltonian zero is the Hill-Van Vleck centre A/2 above it"),
         trans="A ↔ X", vu=[0, 1, 2, 3], vl=list(range(0, 9)), Jmax=60,
         range=(200.0, 320.0), fwhm=0.1,
         place="Te",
         notes=["Placed with the table Te values (nu00 of the table refers to X2Pi3/2: "
                "nu00 + A/2 = 44142.1 agrees with the Te placement, 44140.2, to 2 cm-1). "
                "Not validated against band heads."]),
    dict(key="NO_beta", name="NO beta system B2Pi - X2Pi", mol="NO", atoms=("N", "O"),
         up=dict(n="B", nist="B ^2Πr", L=1, S=0.5,
                 override={"we": 1037.45, "wexe": 7.472, "weye": 0.07253,
                           "Be": 1.1250, "alphae": 0.01348, "gammae": 0.000125},
                 fine={"A": [31.32, 1.152, 0.0448]},
                 src="G(v), B_v of Engleman et al. 1970 (note 70); "
                     "A_v = 31.32 + 1.152(v+1/2) + 0.0448(v+1/2)^2, note 69"),
         lo=dict(n="X", nist="X ^2Πr", L=1, S=0.5, override=NO_X,
                 fine={"A": [123.26, -0.1906, -0.0108]},
                 src=NO_X_SRC + "A_v of note 84; Te = A_0/2 = 61.581 (see NO_gamma)"),
         trans="B ↔ X", vu=[0, 1, 2, 3, 4, 5], vl=list(range(0, 14)), Jmax=60,
         range=(200.0, 400.0), fwhm=0.1,
         place="Te",
         notes=["Placed with the table Te values; nu00 (hypothetical J=0 levels, note 73) "
                "differs by ~12 cm-1 after the same A/2 correction. Not validated against band heads."]),
    dict(key="O2_SchumannRunge", name="O2 Schumann-Runge system B3Sigma_u- - X3Sigma_g-", mol="O2",
         atoms=("O", "O"),
         up=dict(n="B", nist="B ^3Σu^-", L=0, S=1.0, gu="u", refl="-",
                 fine={"lambda": 1.5, "gamma": -0.04}, src="lambda = 1.5, -gamma ~ 0.04 at low v, note 43"),
         lo=dict(n="X", nist="X ^3Σg^-", L=0, S=1.0, gu="g", refl="-",
                 fine={"lambda": 1.9847511, "gamma": -0.00842536},
                 override={"weze": -0.001273}, Bv={2: 0.0000641, 3: -2.85e-6},
                 src="weze = -0.001273, note 69; B_v terms +0.0000641(v+1/2)^2 "
                     "- 2.85e-6(v+1/2)^3, note 71; lambda_0, gamma_0 of Johns & Lepard 1975, note 70"),
         trans="B ↔ X", vu=[0, 1, 2], vl=list(range(5, 22)), Jmax=40,
         range=(240.0, 480.0), fwhm=0.1,
         notes=["Emission from low v' to high v''; B is predissociated above v=2 (note 44)."]),
    dict(key="O2p_FNS", name="O2+ first negative system b4Sigma_g- - a4Pi_u", mol="O2p",
         atoms=("O", "O"), ion_mass=True,
         up=dict(n="b", nist="b ^4Σg^-", L=0, S=1.5, gu="g", refl="-"),
         lo=dict(n="a", nist="a ^4Πui", L=1, S=1.5, gu="u", fine={"A": -47.8},
                 src="A_0...A_6 = -47.79 ... -48.01, note 24"),
         trans="b → a", vu=[0, 1, 2, 3], vl=[0, 1, 2, 3, 4, 5], Jmax=40,
         range=(480.0, 720.0), fwhm=0.2,
         notes=["Spin splitting of b4Sigma_g- (epsilon = 0.1487, note 15) is not included."]),
    dict(key="NH_AX", name="NH A3Pi - X3Sigma- (336 nm)", mol="NH", atoms=("N", "H"),
         up=dict(n="A", nist="A ^3Πi", L=1, S=1.0, fine={"A": -34.79}, src="A(v=0,1) = -34.79, note 12"),
         lo=dict(n="X", nist="X ^3Σ^-", L=0, S=1.0, refl="-", fine={"lambda": 0.82, "gamma": -0.0117},
                 src="'true' spin constants of Veseth 1972, note 25"),
         trans="A ↔ X", vu=[0, 1], vl=[0, 1], Jmax=25, range=(320.0, 350.0), fwhm=0.05),
    dict(key="AlO_BX", name="AlO B2Sigma+ - X2Sigma+ (blue-green)", mol="AlO", atoms=("Al", "O"),
         up=dict(n="B", nist="B ^2Σ^+", L=0, S=0.5, refl="+", fine={"gamma": -0.0074},
                 src="gamma = -0.0074, note 7"),
         lo=dict(n="X", nist="X ^2Σ^+", L=0, S=0.5, refl="+", fine={"gamma": 0.0050},
                 src="gamma_0 = +0.0050, note 14"),
         trans="B ↔ X", vu=[0, 1, 2, 3], vl=[0, 1, 2, 3, 4], Jmax=100,
         range=(440.0, 560.0), fwhm=0.1),
    dict(key="COp_CometTail", name="CO+ comet-tail system A2Pi - X2Sigma+", mol="COp",
         atoms=("C", "O"), ion_mass=True,
         up=dict(n="A", nist="A ^2Πi", L=1, S=0.5, fine={"A": -122.0},
                 src="A = -122.0 fitted to the four heads (Q1, R1, R2, R21) of the bands of Table 32 of "
                     + KRUPENIE + "; H&H list -117.5 (book note o), which misses the observed "
                     "head separations by 4.5 cm-1"),
         lo=dict(n="X", nist="X ^2Σ^+", L=0, S=0.5, refl="+", fine={"gamma": 0.009105},
                 src="gamma_0 = +0.009105, book note u"),
         trans="A → X", vu=[0, 1, 2, 3, 4, 5], vl=[0, 1, 2, 3], Jmax=50, range=(340.0, 700.0),
         fwhm=0.1, check=KRUPENIE + ", Table 32 (R21 heads; A fitted to this table): {COp_CometTail}"),
    dict(key="COp_1stNegative", name="CO+ first negative system B2Sigma+ - X2Sigma+", mol="COp",
         atoms=("C", "O"), ion_mass=True,
         up=dict(n="B", nist="B ^2Σ^+", L=0, S=0.5, refl="+", fine={"gamma": 0.018},
                 src="gamma ~ +0.018, book note h"),
         lo=dict(n="X", nist="X ^2Σ^+", L=0, S=0.5, refl="+", fine={"gamma": 0.009105},
                 src="gamma_0 = +0.009105, book note u"),
         trans="B ↔ X", vu=[0, 1, 2, 3], vl=[0, 1, 2, 3, 4, 5], Jmax=50, range=(205.0, 275.0),
         fwhm=0.05, check=KRUPENIE + ", Table 30 (band heads): {COp_1stNegative}"),
    dict(key="H2_Fulcher", name="H2 Fulcher-alpha system d3Pi_u- - a3Sigma_g+ (Q branches)",
         mol="H2", atoms=("H", "H"),
         up=dict(n="d", nist="d ^3Πu", L=1, S=1.0, gu="u", override={"De": 0.0191},
                 src="constants of 3Pi- (note 33); De = 1.91e-2 (book p. 242; the WebBook lists 1.91)"),
         lo=dict(n="a", nist="a ^3Σg^+", L=0, S=1.0, gu="g", refl="+"),
         trans="d → a", origin="zero-line", vu=[0, 1, 2, 3], vl=[0, 1, 2, 3, 4, 5], Jmax=12,
         range=(590.0, 650.0), fwhm=0.03, delta_N=[0], T_rot=300.0,
         check="Q1-Q5 of the 2-2 band (Crosswhite 1972, quoted by Angus, WDS'12, Table 1): "
               "{H2_Fulcher}",
         notes=["Only the Q branches (from d3Pi_u-) are computed. The R and P lines come from "
                "d3Pi_u+, which is strongly perturbed by e3Sigma_u+ (note 33) and is not modelled; "
                "they are present in measured spectra.",
                "T_rot is the rotational temperature of the d state, not the gas temperature.",
                "Fine structure (A = 0.028 cm-1) is neglected.",
                "nu00 refers to the non-existent N=0 level of d (book p. 241, note f)."]),
    dict(key="BH_AX", name="BH A1Pi - X1Sigma+ (433 nm)", mol="BH", atoms=("B", "H"),
         up=dict(n="A", nist="A ^1Π", L=1, S=0.0, fine={"q": [0.0389, -0.0027]},
                 Bv={2: 0.1322, 3: -0.05188},
                 src="Delta nu_ef = +[0.0389 - 0.0027(v+1/2)]J(J+1), note 15 (0.0027 from the book, "
                     "p. 89; the WebBook lists 0.027); B_v terms +0.1322(v+1/2)^2 "
                     "- 0.05188(v+1/2)^3, note 18"),
         lo=dict(n="X", nist="X ^1Σ^+", L=0, S=0.0, refl="+"),
         trans="A ↔ X", vu=[0, 1], vl=[0, 1], Jmax=25, range=(425.0, 445.0), fwhm=0.05,
         notes=["The A potential has a hump (note 14) and is strongly anharmonic: Franck-Condon "
                "factors of v'=1 are approximate."]),
    dict(key="SiH_AX", name="SiH A2Delta - X2Pi (414 nm)", mol="SiH", atoms=("Si", "H"),
         up=dict(n="A", nist="A ^2Δ", L=2, S=0.5, fine={"A": [3.815, -0.47]},
                 src="A_0, A_1 = 3.58, 3.11, note 6 (linear in v+1/2)"),
         lo=dict(n="X", nist="X ^2Πr", L=1, S=0.5, fine={"A": [142.53, 0.6], "p": 0.0819, "q": 0.00831},
                 src="A_0, A_1 = 142.83, 143.43, note 11 (linear in v+1/2); p_0, q_0, note 12"),
         trans="A ↔ X", vu=[0, 1], vl=[0, 1], Jmax=25, range=(405.0, 430.0), fwhm=0.05),
    dict(key="SiO_AX", name="SiO A1Pi - X1Sigma+", mol="SiO", atoms=("Si", "O"),
         up=dict(n="A", nist="A ^1Π", L=1, S=0.0),
         lo=dict(n="X", nist="X ^1Σ^+", L=0, S=0.0, refl="+"),
         trans="A ↔ X", vu=[0, 1, 2, 3, 4], vl=list(range(0, 9)), Jmax=80,
         range=(215.0, 310.0), fwhm=0.1,
         notes=["A1Pi is extensively perturbed (note 20); the perturbations are not modelled."]),
    dict(key="PN_AX", name="PN A1Pi - X1Sigma+", mol="PN", atoms=("P", "N"),
         up=dict(n="A", nist="A ^1Π", L=1, S=0.0),
         lo=dict(n="X", nist="X ^1Σ^+", L=0, S=0.0, refl="+"),
         trans="A ↔ X", vu=[0, 1, 2, 3], vl=[0, 1, 2, 3, 4, 5], Jmax=80,
         range=(230.0, 300.0), fwhm=0.05),
    dict(key="MgO_BX", name="MgO B1Sigma+ - X1Sigma+ (green)", mol="MgO", atoms=("Mg", "O"),
         up=dict(n="B", nist="B ^1Σ^+", L=0, S=0.0, refl="+", override={"Te": 19984.0},
                 src="Te = 19984.0 (book p. 402; the WebBook lists 199984)"),
         lo=dict(n="X", nist="X ^1Σ^+", L=0, S=0.0, refl="+"),
         trans="B ↔ X", vu=[0, 1, 2, 3], vl=[0, 1, 2, 3, 4], Jmax=100,
         range=(470.0, 530.0), fwhm=0.05),
    dict(key="AlCl_AX", name="AlCl A1Pi - X1Sigma+ (261 nm)", mol="AlCl", atoms=("Al", "Cl"),
         up=dict(n="A", nist="A ^1Π", L=1, S=0.0),
         lo=dict(n="X", nist="X ^1Σ^+", L=0, S=0.0, refl="+"),
         trans="A ↔ X", vu=[0, 1, 2, 3], vl=[0, 1, 2, 3, 4], Jmax=100,
         range=(255.0, 275.0), fwhm=0.05,
         notes=["nu00 is a Q-branch head, not a band origin. 27Al35Cl only (37Cl is not included)."]),
    dict(key="BCl_AX", name="BCl A1Pi - X1Sigma+ (272 nm)", mol="BCl", atoms=("B", "Cl"),
         up=dict(n="A", nist="A ^1Π", L=1, S=0.0, override={"weze": -0.0271}, src="weze = -0.0271, note 1"),
         lo=dict(n="X", nist="X ^1Σ^+", L=0, S=0.0, refl="+"),
         trans="A ↔ X", vu=[0, 1, 2, 3], vl=[0, 1, 2, 3, 4], Jmax=100,
         range=(262.0, 285.0), fwhm=0.05,
         notes=["nu00 is a Q-branch head, not a band origin. 11B35Cl only (10B and 37Cl are not "
                "included)."]),
]

FROM_EXAMPLES = [
    ("N2_SPS", "n2_sps.toml", "N2 second positive system C3Pi_u - B3Pi_g",
     "Lofthus & Krupenie (1977) Table 29 band heads, within 0.07 nm"),
    ("N2_FPS", "n2_fps.toml", "N2 first positive system B3Pi_g - A3Sigma_u+",
     "Lofthus & Krupenie (1977) Table 28 band heads, within 0.05 nm"),
    ("N2p_FNS", "n2p_fns.toml", "N2+ first negative system B2Sigma_u+ - X2Sigma_g+",
     "Lofthus & Krupenie (1977) Table 42 band heads, within 0.04 nm"),
    ("OH_AX", "oh_ax.toml", "OH A2Sigma+ - X2Pi (306 nm)",
     "Dieke & Crosswhite heads and 99 lines (de Izarra 2000), 0.02 nm rms"),
    ("CN_violet", "cn_violet.toml", "CN violet system B2Sigma+ - X2Sigma+",
     "P-branch heads within 0.04 nm of Pearse & Gaydon (decimals not checked in the original)"),
]
# fmt: on

EQ = ("Te", "we", "wexe", "weye", "weze", "Be", "alphae", "gammae", "De", "betae")


def toml_value(v):
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, str):
        return json.dumps(v, ensure_ascii=False)
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(toml_value(x) for x in v) + "]"
    if isinstance(v, float):
        return repr(v)
    return str(v)


def ascii_label(s):
    lab = f"{s['n']}{int(round(2 * s['S'] + 1))}{['Sigma', 'Pi', 'Delta', 'Phi'][s['L']]}"
    if s.get("gu"):
        lab += "_" + s["gu"]
    if s["L"] == 0:
        lab += s.get("refl", "+")
    return lab


def G(eq, v):
    x = v + 0.5
    return (eq.get("we", 0) * x - eq.get("wexe", 0) * x ** 2 + eq.get("weye", 0) * x ** 3
            + eq.get("weze", 0) * x ** 4)


def B(eq, v, s=None):
    """B_v including the extra footnote terms s["Bv"] = {power of (v+1/2): coefficient}."""
    x = v + 0.5
    b = eq["Be"] - eq.get("alphae", 0) * x + eq.get("gammae", 0) * x ** 2
    return b + sum(c * x ** p for p, c in (s or {}).get("Bv", {}).items())


def row(data, label):
    for s in data["states"]:
        if s["state"].startswith(label) and s["values"].get("Te") is not None:
            return s
    raise KeyError(label)


# Results of tools/check_heads.py, inserted in the "validation" strings
CHECKED: dict[str, str] = {
    "CO_Angstrom": "rms 0.020 nm, max 0.040 nm (8 values)",
    "CO_3rdPositive": "rms 0.014 nm, max 0.019 nm (10 values)",
    "COp_CometTail": "rms 0.030 nm, max 0.081 nm (17 values)",
    "COp_1stNegative": "rms 0.012 nm, max 0.035 nm (18 values)",
    "CO_4thPositive": "rms 2.1 cm-1, max 4.8 cm-1 (42 origins)",
    "H2_Fulcher": "rms 0.021 nm, max 0.034 nm (4 values)",
}


def validation(spec):
    if spec["key"] in CHECKED:
        return spec["check"].replace("{" + spec["key"] + "}", CHECKED[spec["key"]])
    return "band origin nu00 from the table; no band-head check"


def build(spec, jdir):
    book = spec["mol"] in TABLES
    data = TABLES[spec["mol"]] if book else json.load(
        open(jdir / f"{spec['mol']}.json", encoding="utf-8"))
    source = HH_BOOK if book else HH
    st = {}
    for side in ("up", "lo"):
        s = spec[side]
        r = row(data, s["nist"])
        eq = {k: r["values"][k] for k in EQ if r["values"].get(k) is not None}
        eq.update(s.get("override", {}))
        st[side] = (s, r, eq)
    # nu00 from the transition listed in the upper-state row
    su, ru, equ = st["up"]
    sl, rl, eql = st["lo"]
    tr = [t for t in ru["transitions"] if t["label"].startswith(spec["trans"]) and t["nu00"]]
    if not tr:
        raise KeyError(f"{spec['key']}: transition {spec['trans']} not found")
    nu00 = tr[0]["nu00"]
    T0l = eql.get("Te", 0.0) + G(eql, 0)
    implied = equ["Te"] + G(equ, 0) - T0l
    equ = dict(equ)
    te_table = equ["Te"]
    origin = spec.get("origin", "zero-line" if su["S"] == sl["S"] == 0 else "hill-van-vleck")
    shift = 0.0
    if origin == "zero-line":
        shift = B(equ, 0, su) * su["L"] ** 2 - B(eql, 0, sl) * sl["L"] ** 2
    if spec.get("place", "nu00") == "nu00":
        equ["Te"] = round(T0l + nu00 + shift - G(equ, 0), 4)

    a1, a2 = spec["atoms"]
    masses = [MASS[a1], MASS[a2]]
    if spec.get("ion_mass"):
        masses[1] -= 0.00054857990907     # one electron removed
    homo = a1 == a2
    L = []
    L.append(f"# {spec['name']}")
    L.append(f"# Generated by tools/build_systems.py from {source}.")
    L.append(f"# Table: {data.get('url') or 'book, see tools/build_systems.py'}")
    L.append("")
    L.append("[system]")
    L += [f"key = {toml_value(spec['key'])}", f"name = {toml_value(spec['name'])}",
          f"source = {toml_value(source)}", f"nist_url = {toml_value(data.get('url') or '')}",
          f"nu00_table = {nu00!r}", f"nu00_from_Te = {round(implied, 3)!r}",
          f"Te_upper_table = {te_table!r}",
          f"placement = {toml_value(spec.get('place', 'nu00'))}",
          f"origin_definition = {toml_value(origin)}", f"origin_shift = {round(shift, 4)!r}",
          f"validation = {toml_value(validation(spec))}"]
    notes = list(spec.get("notes", []))
    for side in ("up", "lo"):
        if st[side][0].get("src"):
            notes.append(f"{st[side][0]['n']}: {st[side][0]['src']}")
    L.append(f"notes = {toml_value(notes)}")
    L.append("")
    L.append("[molecule]")
    L.append(f"name = {toml_value(spec['name'])}")
    L.append(f"masses_amu = {toml_value(masses)}")
    if homo:
        L += ["homonuclear = true", f"nuclear_spin = {SPIN[a1]!r}"]
    for side in ("lo", "up"):
        s, r, eq = st[side]
        if side == "up":
            eq = equ
        n = s["n"]
        L += ["", f"[states.{n}]", f"label = {toml_value(ascii_label(s))}",
              f"Lambda = {s['L']}", f"S = {s['S']}"]
        if s.get("gu"):
            L.append(f"gu = {toml_value(s['gu'])}")
        if s["L"] == 0:
            L.append(f"reflection = {toml_value(s.get('refl', '+'))}")
        L.append(f"[states.{n}.equilibrium]")
        for k in EQ:
            if k in eq:
                L.append(f"{k:<7}= {eq[k]!r}")
        for k, v in s.get("fine", {}).items():
            L.append(f"{k:<7}= {toml_value(v)}")
        levels = {v: dict(c) for v, c in s.get("levels", {}).items()}
        if s.get("Bv"):
            for v in spec["vu" if side == "up" else "vl"]:
                levels.setdefault(v, {}).setdefault("B", round(B(eq, v, s), 7))
        for v, dT in s.get("dT", {}).items():
            levels.setdefault(v, {})["T"] = round(eq["Te"] + G(eq, 0) + dT, 4)
        for v, c in sorted(levels.items()):
            L.append(f"[states.{n}.levels.{v}]")
            L += [f"{k} = {x!r}" for k, x in c.items()]
    L += ["", "[simulation]", 'method = "B"', 'mode  = "emission"', 'units = "energy"',
          f"T_rot = {spec.get('T_rot', 2000.0)!r}", "T_vib = 4000.0", f"Jmax  = {spec['Jmax']}", "",
          "[[simulation.transitions]]", f"upper = {toml_value(su['n'])}",
          f"lower = {toml_value(sl['n'])}", f"v_upper = {spec['vu']}", f"v_lower = {spec['vl']}",
          'potential = "rkr"']
    if spec.get("delta_N") is not None:
        L.append(f"delta_N = {spec['delta_N']}")
    L += ["", "[simulation.spectrum]",
          f"axis    = {toml_value(spec.get('axis', 'wavelength_air'))}",
          f"range   = {toml_value(list(spec['range']))}", "step    = 0.005",
          'profile = "gaussian"', f"fwhm    = {spec['fwhm']!r}", "", "[duo]",
          f"atoms = {toml_value([DUO[a1], DUO[a2]])}", "refine = false", ""]
    text = "\n".join(L)
    tomllib.loads(text)            # must parse
    (OUT / f"{spec['key']}.toml").write_text(text, encoding="utf-8")
    return nu00, implied


def copy_example(key, fname, name, validation):
    src = (ROOT / "examples" / fname).read_text(encoding="utf-8")
    head = ["[system]", f"key = {toml_value(key)}", f"name = {toml_value(name)}",
            f"example = {toml_value('examples/' + fname)}",
            f"validation = {toml_value(validation)}", ""]
    lines = src.splitlines()
    i = next(k for k, l in enumerate(lines) if l.startswith("["))
    text = "\n".join(lines[:i] + head + lines[i:]) + "\n"
    tomllib.loads(text)
    (OUT / f"{key}.toml").write_text(text, encoding="utf-8")


def main(argv):
    jdir = pathlib.Path(argv[1]) if len(argv) > 1 else ROOT / "references" / "files" / "nist_json"
    OUT.mkdir(parents=True, exist_ok=True)
    for args in FROM_EXAMPLES:
        copy_example(*args)
    print(f"{'system':<24}{'nu00(table)':>12}{'from Te':>12}{'diff':>9}")
    for spec in SYSTEMS:
        nu00, implied = build(spec, jdir)
        print(f"{spec['key']:<24}{nu00:>12.2f}{implied:>12.2f}{implied - nu00:>9.2f}")


if __name__ == "__main__":
    main(sys.argv)
