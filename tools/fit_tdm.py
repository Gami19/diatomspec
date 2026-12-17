"""Transition moment mu(r) of N2 C-B and N2+ B-X from Einstein coefficients (A in 1/s).

A and lifetimes: Gilmore, Laher & Espy, JPCRD 21, 1005 (1992), as quoted in Tables 1 and 2 of
Keilhauer et al., arXiv:astro-ph/0511153. Run from the repository root. The second-degree
polynomials are tdm_poly of the N2_SPS and N2p_FNS systems.
"""
import sys,warnings; sys.path.insert(0, "."); warnings.simplefilter("ignore")
import numpy as np
from scipy.optimize import least_squares
from diatomspec import systems; from diatomspec.model import molecule_from_dict
from diatomspec.vibration import band_factors
D={"N2_SPS":("C","B","0-0 1.31E7;0-1 8.84E6;0-2 3.56E6;1-0 1.19E7;1-1 5.87E5;1-2 5.54E6;1-3 4.93E6;1-4 2.43E6;2-1 1.01E7;2-2 7.99E5;2-3 1.71E6;2-4 4.04E6;2-5 3.14E6;3-2 5.94E6;3-3 2.85E6;3-4 1.15E5;3-5 2.35E6;3-6 3.00E6",[3.71e-8,3.75e-8,3.81e-8,3.90e-8]),
"N2p_FNS":("B","X","0-0 1.14E7;1-0 5.76E6;1-1 4.03E6;2-0 9.02E5;2-1 7.88E6;2-2 9.27E5;3-1 2.08E6;3-2 8.09E6",[6.23e-8,6.20e-8,6.19e-8,6.23e-8])}
for k,(u,l,t,tau) in D.items():
    m=molecule_from_dict(systems.load_system(k)); U,L=m.states[u],m.states[l]
    A={tuple(map(int,q.split()[0].split("-"))):float(q.split()[1]) for q in t.split(";")}
    nvl=9
    f=lambda c:band_factors(U,L,m.reduced_mass,3,nvl,"rkr",list(c)).R2
    nu=np.array([[U.constants(a)["T"]-L.constants(b)["T"] for b in range(nvl+1)] for a in range(4)])
    for deg in (0,1,2,3):
        def res(c):
            R=f(c)*nu**3*1e-6
            # absolute deviations relative to strongest band; tau as well
            return np.r_[[ (R[b]-a)/ (0.02*a+2e5) for b,a in A.items()],[(R[v].sum()-1/tau[v])/(0.01/tau[v]) for v in range(4)]]
        k0=np.sqrt(A[0,0]/(f([1.])[0,0]*nu[0,0]**3*1e-6)); s=least_squares(res,[k0]+[0]*deg,x_scale=k0)
        R=f(s.x)*nu**3*1e-6
        print(k,"deg",deg,"rel poly",[round(float(x),4) for x in s.x/s.x[0]],"chi",round(float(np.sqrt(np.mean(s.fun**2))),2))
        if deg in(1,2,): print("  ", " ".join(f"{a}-{b}:{R[a,b]/A[a,b]:.2f}" for a,b in A)," tau",[round(float(R[v].sum()*tau[v]),3) for v in range(4)]); print("   unlisted", {f"0-{b}":f"{R[0,b]:.3g}" for b in range(1,6)})
