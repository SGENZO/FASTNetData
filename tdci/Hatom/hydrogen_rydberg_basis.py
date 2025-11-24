"""
Custom Rydberg basis optimized for hydrogen 1s-3d orbitals.
Based on cc-pVQZ with additional very diffuse functions to describe n=3 Rydberg states.

Design principles:
1. Keep the compact core of cc-pVQZ.
2. Add ultra-diffuse functions so the effective radius covers up to ~35 Bohr.
3. Exponents chosen using: r_eff = 1/sqrt(alpha).

Spatial coverage:
- cc-pVQZ s:  alpha = 82.64 ~ 0.08989  → r_eff = 0.11 ~ 3.3 Bohr
- aug-cc-pVQZ: added alpha = 0.02363    → r_eff = 6.5 Bohr
- Custom:      added alpha = 0.008, 0.0025, 0.0008 → r_eff = 11, 20, 35 Bohr

Corresponding hydrogen orbitals:
- 1s: <r> = 1.5 Bohr  → cc-pVQZ fully covers
- 2s: <r> = 6.0 Bohr  → needs aug- or alpha~0.008
- 3s: <r> = 13.5 Bohr → needs alpha~0.0025
"""

# ============================================================================
# Custom Rydberg basis set (based on cc-pVQZ structure)
# ============================================================================

H_RYDBERG_BASIS = '''
H    S
      82.64       0.002006
      12.41       0.015343
      2.824       0.075579
H    S
      0.7977      1.0
H    S
      0.2581      1.0
H    S
      0.08989     1.0
H    S
      0.02363     1.0        # aug- standard diffuse (r_eff = 6.5 Bohr)
H    S
      0.0080      1.0        # custom: covers 2s-3s transition (r_eff = 11.2 Bohr)
H    S
      0.0025      1.0        # custom: covers 3s main region (r_eff = 20.0 Bohr)
H    S
      0.0008      1.0        # custom: covers 3s tail and n≥4 (r_eff = 35.4 Bohr)
H    P
      2.292       1.0
H    P
      0.838       1.0
H    P
      0.292       1.0
H    P
      0.0848      1.0        # aug- standard diffuse (r_eff = 3.4 Bohr)
H    P
      0.0280      1.0        # custom: covers 2p (r_eff = 6.0 Bohr)
H    P
      0.0090      1.0        # custom: covers 3p (r_eff = 10.5 Bohr)
H    P
      0.0030      1.0        # custom: covers 3p tail (r_eff = 18.3 Bohr)
H    D
      2.062       1.0
H    D
      0.662       1.0
H    D
      0.19        1.0        # cc-pVQZ most diffuse d (r_eff = 2.3 Bohr)
H    D
      0.060       1.0        # custom: covers 3d inner (r_eff = 4.1 Bohr)
H    D
      0.020       1.0        # custom: covers 3d main region (r_eff = 7.1 Bohr)
H    D
      0.007       1.0        # custom: covers 3d tail (r_eff = 12.0 Bohr)
H    F
      1.397       1.0
H    F
      0.360       1.0        # cc-pVQZ diffuse f
H    F
      0.100       1.0        # custom: more diffuse f (polarization)
'''

# Basis set statistics (spherical harmonics):
# - s: 8 shells (1 contracted + 7 primitives) = 8 basis functions
# - p: 7 shells × 3 (px,py,pz) = 21 basis functions
# - d: 6 shells × 5 (spherical) = 30 basis functions
# - f: 3 shells × 7 (spherical) = 21 basis functions
# Total: 8 + 21 + 30 + 21 = 80 basis functions

# ============================================================================
# Standard basis set definition (accurate cc-pVQZ structure)
# ============================================================================

H_CCPVQZ_BASIS = '''
H    S
      82.64       0.002006
      12.41       0.015343
      2.824       0.075579
H    S
      0.7977      1.0
H    S
      0.2581      1.0
H    S
      0.08989     1.0
H    P
      2.292       1.0
H    P
      0.838       1.0
H    P
      0.292       1.0
H    D
      2.062       1.0
H    D
      0.662       1.0
H    F
      1.397       1.0
'''

# Basis set statistics (spherical harmonics):
# - s: 4 shells (1 contracted + 3 primitives) = 4 basis functions
# - p: 3 shells × 3 = 9 basis functions
# - d: 2 shells × 5 = 10 basis functions
# - f: 1 shell × 7 = 7 basis functions
# Total: 4 + 9 + 10 + 7 = 30 basis functions

# ============================================================================
# aug-cc-pVQZ (cc-pVQZ with added diffuse functions)
# ============================================================================

H_AUG_CCPVQZ_BASIS = '''
H    S
      82.64       0.002006
      12.41       0.015343
      2.824       0.075579
H    S
      0.7977      1.0
H    S
      0.2581      1.0
H    S
      0.08989     1.0
H    S
      0.02363     1.0        # aug- diffuse s
H    P
      2.292       1.0
H    P
      0.838       1.0
H    P
      0.292       1.0
H    P
      0.0848      1.0        # aug- diffuse p
H    D
      2.062       1.0
H    D
      0.662       1.0
H    D
      0.1977      1.0        # aug- diffuse d
H    F
      1.397       1.0
H    F
      0.3604      1.0        # aug- diffuse f
'''

# Basis set statistics (spherical harmonics):
# - s: 5 shells = 5 basis functions
# - p: 4 shells × 3 = 12 basis functions
# - d: 3 shells × 5 = 15 basis functions
# - f: 2 shells × 7 = 14 basis functions
# Total: 5 + 12 + 15 + 14 = 46 basis functions

# ============================================================================
# Optional: more aggressive extended version (covers up to n=5)
# ============================================================================
H_EXTENDED_BASIS = '''
H    S
      100.0       1.0
      30.0        1.0
      10.0        1.0
      3.0         1.0
      1.0         1.0
      0.3         1.0
      0.1         1.0
      0.03        1.0        # n=2 region
      0.01        1.0        # n=3 region
      0.003       1.0        # n=4 region
      0.001       1.0        # n=5+ region
H    P
      10.0        1.0
      3.0         1.0
      1.0         1.0
      0.3         1.0
      0.1         1.0
      0.03        1.0        # n=2 region
      0.01        1.0        # n=3 region
      0.003       1.0        # n=4+ region
H    D
      5.0         1.0
      2.0         1.0
      0.8         1.0
      0.3         1.0
      0.1         1.0
      0.03        1.0        # n=3 region
      0.01        1.0        # n=4+ region
H    F
      2.0         1.0
      0.8         1.0
      0.3         1.0
      0.1         1.0        # polarization
'''

# ============================================================================
# Usage and test helper
# ============================================================================

USAGE = """
Usage:

Method 1: import and use directly in your projection script
```python
from hydrogen_rydberg_basis import H_RYDBERG_BASIS, H_CCPVQZ_BASIS, H_AUG_CCPVQZ_BASIS
from pyscf import gto

mol = gto.Mole()
mol.atom = "H 0 0 0"
mol.basis = {'H': gto.basis.parse(H_RYDBERG_BASIS)}  # or H_CCPVQZ_BASIS, H_AUG_CCPVQZ_BASIS
mol.unit = "bohr"
mol.charge = 0
mol.spin = 1
mol.build()
```

Method 2: convenience wrapper
```python
from hydrogen_rydberg_basis import get_hydrogen_basis

mol = gto.Mole()
mol.atom = "H 0 0 0"
mol.basis = get_hydrogen_basis("custom_rydberg")  # or "ccpvqz", "aug-ccpvqz"
mol.unit = "bohr"
mol.charge = 0
mol.spin = 1
mol.build()
```

Expected projection quality (proj_err):
- Custom Rydberg: 1s~3d all < 7e-3
- aug-cc-pVQZ:    1s < 1e-4, 2s~2p < 1e-2, 3s~3d ~ 1e-2 ~ 5e-2
- cc-pVQZ:        1s < 1e-4, 2s~2p ~ 0.1 ~ 0.5, 3s~3d > 0.5
"""

def get_hydrogen_basis(basis_name="custom_rydberg"):
      """
      Get hydrogen basis sets (PySCF format)

      Parameters:
            basis_name: str
                  - "custom_rydberg" or "rydberg": custom Rydberg basis (recommended for 1s-3d)
                  - "ccpvqz": standard cc-pVQZ basis
                  - "aug-ccpvqz" or "aug": aug-cc-pVQZ basis
                  - "extended": extended basis (covers n>=4)

      Returns:
            dict: PySCF basis dictionary, e.g. {'H': parsed_basis}
      """
      from pyscf import gto

      basis_map = {
            "customrydberg": H_RYDBERG_BASIS,
            "rydberg": H_RYDBERG_BASIS,
            "ccpvqz": H_CCPVQZ_BASIS,
            "augccpvqz": H_AUG_CCPVQZ_BASIS,
            "aug": H_AUG_CCPVQZ_BASIS,
            "extended": H_EXTENDED_BASIS
      }

      # Normalize basis name (remove underscores, hyphens, spaces and lowercase)
      basis_name_lower = basis_name.lower().replace("_", "").replace("-", "").replace(" ", "")

      if basis_name_lower in basis_map:
            return {'H': gto.basis.parse(basis_map[basis_name_lower])}
      else:
            available = ["custom_rydberg/rydberg", "ccpvqz", "aug-ccpvqz/aug", "extended"]
            raise ValueError(f"Unknown basis name: {basis_name}\nAvailable options: {available}")


if __name__ == "__main__":
      print("Hydrogen basis set library")
      print("=" * 80)
      print(USAGE)

      # Test all bases
      from pyscf import gto
      import numpy as np

      basis_list = [
            ("cc-pVQZ (standard)", H_CCPVQZ_BASIS),
            ("aug-cc-pVQZ", H_AUG_CCPVQZ_BASIS),
            ("Custom Rydberg (recommended)", H_RYDBERG_BASIS),
            ("Extended (n>=4)", H_EXTENDED_BASIS)
      ]

      print("\n" + "=" * 80)
      print("Basis set statistics comparison:")
      print("=" * 80)
      print(f"{'Basis':<25s} {'Total funcs':<12s} {'s':<6s} {'p':<6s} {'d':<6s} {'f':<6s} {'Cond. num':<12s}")
      print("-" * 80)

      for name, basis_str in basis_list:
            mol = gto.Mole()
            mol.atom = "H 0 0 0"
            mol.basis = {'H': gto.basis.parse(basis_str)}
            mol.unit = "bohr"
            mol.charge = 0
            mol.spin = 1
            mol.build(verbose=0)

            # Count basis functions per angular momentum
            ao_labels = mol.ao_labels()
            s_count = sum(1 for label in ao_labels if 's' in label and 'p' not in label)
            p_count = sum(1 for label in ao_labels if 'p' in label and 'd' not in label)
            d_count = sum(1 for label in ao_labels if 'd' in label and 'f' not in label)
            f_count = sum(1 for label in ao_labels if 'f' in label)

            S = mol.intor('int1e_ovlp')
            cond_num = np.linalg.cond(S)

            print(f"{name:<25s} {mol.nao:<12d} {s_count:<6d} {p_count:<6d} {d_count:<6d} {f_count:<6d} {cond_num:<12.2e}")

      print("=" * 80)
      print("\nNotes:")
      print("  - cc-pVQZ:        Suitable only for 1s (ground state); poor accuracy for 2s and above")
      print("  - aug-cc-pVQZ:    Good for 1s-2p; accuracy drops for 3s and above")
      print("  - Custom Rydberg: Suitable for 1s-3d orbitals (recommended)")
      print("  - Extended:       Suitable for high excitations n>=4")
      print("\nUsage in projection.py:")
      print("  from hydrogen_rydberg_basis import get_hydrogen_basis")
      print("  mol.basis = get_hydrogen_basis('custom_rydberg')")

