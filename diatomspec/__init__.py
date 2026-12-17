"""diatomspec: diatomic spectra from spectroscopic constants (effective Hamiltonian)."""

from .model import ElectronicState, Molecule, molecule_from_dict
from .hamiltonian import solve_level, solve_J
from .spectrum import BandSpec, compute_lines, add_intensities, synthesize

__all__ = ["ElectronicState", "Molecule", "molecule_from_dict", "solve_level",
           "solve_J", "BandSpec", "compute_lines", "add_intensities", "synthesize"]
__version__ = "1.1.0"
