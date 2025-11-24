"""
Project hydrogen atomic orbitals (1s-3d) onto cc-pVDZ basis (PySCF).
Dependencies: PySCF, NumPy, SciPy, Matplotlib.
"""
from matplotlib import use
import numpy as np
from numpy.linalg import solve
from math import sqrt, pi, exp
from pyscf import gto, dft
from pyscf.dft import gen_grid
from basis_set_exchange import api as bse
import matplotlib.pyplot as plt

# Switch between PySCF's DFT grid integration or custom radial×Lebedev integration
USE_CUSTOM_GRID = True

# Set integration grid parameters
# For PySCF grid:
GRID_LEVEL = 4  # PySCF Grids.level (higher -> more points)
# For custom radial×Lebedev grid:
RADIAL_POINTS = 80         # number of radial points (Gauss-Legendre)
LEBEDEV_ORDER = 23         # Lebedev order (gives 194 angular points for order=23)
RADIAL_CUTOFF = 30.0       # radial integration upper bound (Bohr)

# ============================================================================
# Basis set selection (choose one of three methods)
# ============================================================================

# Method 1: Use custom basis set library (recommended)
USE_BASIS_LIBRARY = False          # True: use basis sets from hydrogen_rydberg_basis.py
BASIS_FROM_LIBRARY = "custom_rydberg"  # Options: "custom_rydberg", "ccpvqz", "aug-ccpvqz", "extended"

# Method 2: Use basis_set_exchange API (online database)
USE_BSE_API = True                 # True: download standard basis sets from basis_set_exchange
BASIS_FROM_BSE = "aug-cc-pVQZ"   # BSE basis name (e.g., "cc-pVQZ", "aug-cc-pVQZ", "d-aug-cc-pVQZ")

# Method 3: Use PySCF built-in basis set names
USE_PYSCF_BUILTIN = False          # True: use PySCF built-in basis sets
BASIS_PYSCF_NAME = "aug-cc-pVQZ"    # PySCF basis name (e.g., "sto-3g", "6-31g", "cc-pvdz")

# ============================================================================
# Build basis set (based on above selection)
# ============================================================================

mol = gto.Mole()
mol.atom = "H 0 0 0"
mol.unit = "bohr"
mol.symmetry = False
mol.verbose = 1
mol.charge = 0
mol.spin = 1

if USE_BASIS_LIBRARY:
    # Import from custom basis set library
    try:
        from hydrogen_rydberg_basis import get_hydrogen_basis
        mol.basis = get_hydrogen_basis(BASIS_FROM_LIBRARY)
        BASIS = f"{BASIS_FROM_LIBRARY}"
        print(f"Using basis library: {BASIS_FROM_LIBRARY}")
    except ImportError:
        print("Warning: Cannot import hydrogen_rydberg_basis.py, falling back to BSE API")
        USE_BSE_API = True
        USE_BASIS_LIBRARY = False

if USE_BSE_API and not USE_BASIS_LIBRARY:
    # Use basis_set_exchange API
    # Note: remove_free_primitives=True causes parse_nwchem errors, must be False
    h_basis_str = bse.get_basis(BASIS_FROM_BSE, elements='H', fmt='nwchem',
                                remove_free_primitives=False)
    # Parse NWChem format basis set string using parse_nwchem
    from pyscf.gto.basis import parse_nwchem
    mol.basis = {'H': parse_nwchem.parse(h_basis_str)}
    BASIS = f"{BASIS_FROM_BSE}"
    print(f"Using BSE API: {BASIS_FROM_BSE}")

elif USE_PYSCF_BUILTIN and not USE_BASIS_LIBRARY and not USE_BSE_API:
    # Use PySCF built-in basis set
    mol.basis = BASIS_PYSCF_NAME
    BASIS = f"{BASIS_PYSCF_NAME}"
    print(f"Using PySCF built-in: {BASIS_PYSCF_NAME}")

mol.build()

# List of target orbitals to project
orbitals = ["1s", "2s", "2p_x", "2p_y", "2p_z", 
            "3s", "3p_x", "3p_y", "3p_z", 
            "3d_x^2-y^2", "3d_xy", "3d_xz", "3d_yz", "3d_z^2"]

def eval_hydrogen_orbital(name, coords):
    """
    Evaluate analytic hydrogen orbital (real form) at given coordinates.
    coords: array of shape (N,3).
    Returns: array of shape (N,) with wavefunction values.
    """
    coords = np.array(coords, dtype=float)
    x = coords[:,0]; y = coords[:,1]; z = coords[:,2]
    r = np.sqrt(x**2 + y**2 + z**2)
    # Initialize psi values
    psi = np.zeros_like(r)
    # Avoid division by zero for r in angular parts (set 0 where r=0 since function ~ 0 at origin for l>0)
    # We'll handle r=0 case separately if needed.
    # Compute wavefunction by case:
    if name == "1s":
        psi = (1/np.sqrt(pi)) * np.exp(-r)
    elif name == "2s":
        psi = (1/(4*np.sqrt(2*pi))) * (2 - r) * np.exp(-r/2)
    elif name == "2p_x":
        psi = (1/(4*np.sqrt(2*pi))) * x * np.exp(-r/2)
    elif name == "2p_y":
        psi = (1/(4*np.sqrt(2*pi))) * y * np.exp(-r/2)
    elif name == "2p_z":
        psi = (1/(4*np.sqrt(2*pi))) * z * np.exp(-r/2)
    elif name == "3s":
        psi = (1/(81*np.sqrt(3*pi))) * (27 - 18*r + 2*r**2) * np.exp(-r/3)
    elif name == "3p_x":
        psi = (np.sqrt(2)/(81*np.sqrt(pi))) * (6 - r) * x * np.exp(-r/3)
    elif name == "3p_y":
        psi = (np.sqrt(2)/(81*np.sqrt(pi))) * (6 - r) * y * np.exp(-r/3)
    elif name == "3p_z":
        psi = (np.sqrt(2)/(81*np.sqrt(pi))) * (6 - r) * z * np.exp(-r/3)
    elif name == "3d_x^2-y^2":
        psi = (np.sqrt(2)/(162*np.sqrt(pi))) * ((x**2 - y**2)) * np.exp(-r/3)
    elif name == "3d_xy":
        psi = (np.sqrt(2)/(81*np.sqrt(pi))) * (x * y) * np.exp(-r/3)
    elif name == "3d_xz":
        psi = (np.sqrt(2)/(81*np.sqrt(pi))) * (x * z) * np.exp(-r/3)
    elif name == "3d_yz":
        psi = (np.sqrt(2)/(81*np.sqrt(pi))) * (y * z) * np.exp(-r/3)
    elif name == "3d_z^2":
        psi = (1/(81*np.sqrt(6*pi))) * ((3*z**2) - (r**2)) * np.exp(-r/3)
    else:
        raise ValueError(f"Unknown orbital name: {name}")
    # For points at the origin, l>0 orbitals should be zero (already 0 in our formulas due to x,y,z factors).
    return psi

def compute_rhs_function(use_custom_grid=False):
    """
    Setup grid and return function to compute RHS vector b for any target orbital.
    Note: S matrix is obtained directly from PySCF (analytic, exact).
    Only need numerical integration for b = <φ_i | ψ_target> where ψ_target is the analytic orbital.
    """
    if not use_custom_grid:
        # Use PySCF's DFT atom grid integration
        grids = dft.Grids(mol)
        grids.level = GRID_LEVEL  # integration grid level
        grids.build()  # build grid coordinates and weights
        coords = grids.coords
        weights = grids.weights
        # Evaluate all AO basis (spherical) on grid points
        ao_values = mol.eval_gto("GTOval_sph", coords)  # shape (Ngrid, nao)
        def compute_b_vector(orb_name):
            # evaluate target orbital on grid
            psi_vals = eval_hydrogen_orbital(orb_name, coords)
            # compute b = AO^T (w * psi)
            b_vec = ao_values.T.dot(weights * psi_vals)
            return b_vec
        return compute_b_vector
    else:
        # Custom radial + Lebedev integration
        # Generate radial grid (Gauss-Legendre on [0,RADIAL_CUTOFF])
        Nr = RADIAL_POINTS
        nodes, w_leg = np.polynomial.legendre.leggauss(Nr)
        # Map nodes from [-1,1] to [0,RADIAL_CUTOFF]
        r_nodes = 0.5 * (nodes + 1) * RADIAL_CUTOFF
        w_rad = 0.5 * RADIAL_CUTOFF * w_leg    # weight adjustment
        
        # Generate Lebedev angular grid using PySCF
        # LEBEDEV_ORDER in our code is the actual order (e.g., 23)
        # PySCF's LEBEDEV_ORDER dict maps order -> npoints
        if LEBEDEV_ORDER in gen_grid.LEBEDEV_ORDER:
            npoints = gen_grid.LEBEDEV_ORDER[LEBEDEV_ORDER]
        else:
            # Find closest order
            available_orders = sorted(gen_grid.LEBEDEV_ORDER.keys())
            closest_order = min(available_orders, key=lambda x: abs(x - LEBEDEV_ORDER))
            npoints = gen_grid.LEBEDEV_ORDER[closest_order]
            print(f"Warning: Lebedev order {LEBEDEV_ORDER} not available, using order {closest_order} ({npoints} points)")
        
        # Generate Lebedev grid using PySCF
        # MakeAngularGrid returns (npoints, 4) array: [x, y, z, weight]
        ang_grid = gen_grid.MakeAngularGrid(npoints)
        points_sph = ang_grid[:, :3]  # Cartesian coordinates on unit sphere
        w_ang = ang_grid[:, 3]  # weights (normalized to sum=1, need to multiply by 4π)
        w_ang = w_ang * (4 * np.pi)  # convert to standard Lebedev weights
        
        Nang = points_sph.shape[0]
        # Construct full grid of N_r * N_ang points
        N_total = Nr * Nang
        # Repeat points for each radial and scale by radius
        coords_all = np.tile(points_sph, (Nr, 1))  # (N_total, 3)
        r_rep = np.repeat(r_nodes, Nang)
        coords_all *= r_rep[:, None]
        # Combined weights for each point: w_rad * r^2 * w_ang
        w_rad_r2 = w_rad * (r_nodes**2)
        weights_all = np.repeat(w_rad_r2, Nang) * np.tile(w_ang, Nr)
        # Evaluate AO basis on all grid points
        ao_all = mol.eval_gto("GTOval_sph", coords_all)  # shape (N_total, nao)
        def compute_b_vector(orb_name):
            psi_vals_all = eval_hydrogen_orbital(orb_name, coords_all)
            # b = AO_all^T (weights * psi)
            b_vec = ao_all.T.dot(weights_all * psi_vals_all)
            return b_vec
        return compute_b_vector

# Use PySCF's built-in analytic overlap matrix (exact, fast)
S = mol.intor('int1e_ovlp')
print(f"Using PySCF built-in analytic overlap matrix")
print(f"Basis set {BASIS} contains {S.shape[0]} basis functions")
print(f"S matrix condition number: {np.linalg.cond(S):.2e}")
if USE_CUSTOM_GRID:
    print(f"Using custom radial×Lebedev integration grid (PySCF)")
    print(f"  Radial points: {RADIAL_POINTS}, Lebedev order: {LEBEDEV_ORDER}")
else:
    print(f"Using PySCF DFT atomic grid (level={GRID_LEVEL})")
print()

# Setup function to compute RHS vector b (requires numerical integration)
compute_b = compute_rhs_function(use_custom_grid=USE_CUSTOM_GRID)

# Solve projection for each orbital and collect results
proj_coeffs = {}  # store coefficients vector for each orbital
proj_errors = {}

# Solve linear equations S * a = b for each orbital
for orb in orbitals:
    b_vec = compute_b(orb)
    a = solve(S, b_vec)  # solve for coefficients
    proj_coeffs[orb] = a
    
    # Compute projection error: ||ψ_orig - ψ_proj||^2
    # proj_err = 1 - 2⟨ψ_orig|ψ_proj⟩ + ⟨ψ_proj|ψ_proj⟩
    inner_prod = float(a.T.dot(b_vec))
    proj_norm_sq = float(a.T.dot(S).dot(a))
    proj_error = 1 - 2*inner_prod + proj_norm_sq
    
    proj_errors[orb] = proj_error
    
    # Print simplified results (only proj_err needed)
    print(f"{orb:12s}: proj_err = {proj_error:.6e}")

# Print summary statistics
print("="*80)
print(f"Average proj_error: {np.mean(list(proj_errors.values())):.6e}")
print(f"Maximum proj_error: {max(proj_errors.values()):.6e} ({max(proj_errors, key=proj_errors.get)})")
print("="*80)

# Save coefficients to file in NumPy-compatible format
basis_name = BASIS.replace(" ", "_").replace("-", "")
coeff_filename = f"proj_{basis_name}.npz"
txt_filename = f"proj_{basis_name}.txt"

# Save as NumPy compressed format (easy to load for time evolution)
np.savez_compressed(
    coeff_filename,
    orbitals=orbitals,
    basis_name=BASIS,
    n_basis=S.shape[0],
    **{orb: proj_coeffs[orb] for orb in orbitals}
)
print(f"\nCoefficients saved in NumPy format: {coeff_filename}")
print(f"  Loading example: data = np.load('{coeff_filename}'); coeffs_1s = data['1s']")

# Also save human-readable text format with metadata
with open(txt_filename, 'w') as f:
    # Write header with basis set explanation
    f.write(f"# Hydrogen Atom Orbital Projection Coefficients\n")
    f.write(f"# Basis Set: {BASIS}\n")
    if USE_BASIS_LIBRARY and "rydberg" in BASIS_FROM_LIBRARY.lower():
        f.write(f"# Custom Rydberg basis optimized for H atom excited states (n=1-3)\n")
        f.write(f"# Includes ultra-diffuse functions for proper representation of Rydberg states\n")
    else:
        f.write(f"# Standard basis set\n")
    f.write(f"# Total basis functions: {S.shape[0]}\n")
    f.write(f"# S matrix condition number: {np.linalg.cond(S):.2e}\n")
    f.write(f"# Grid: {'Custom Radial×Lebedev' if USE_CUSTOM_GRID else 'PySCF DFT'}\n")
    f.write(f"#\n")
    f.write(f"# Orbitals: {', '.join(orbitals)}\n")
    f.write(f"#\n")
    f.write(f"# Format: Each block contains orbital name, proj_error, and coefficients\n")
    f.write(f"# Coefficients can be read line-by-line (one value per line for easy parsing)\n")
    f.write(f"#\n")
    f.write("="*100 + "\n")
    
    for orb in orbitals:
        a = proj_coeffs[orb]
        proj_err = proj_errors[orb]
        
        # Write orbital block
        f.write(f"\n[{orb}]\n")
        f.write(f"proj_error = {proj_err:.12e}\n")
        f.write(f"n_coeffs = {len(a)}\n")
        f.write(f"coefficients =\n")
        
        # Write coefficients one per line for easy parsing
        for i, coeff in enumerate(a):
            f.write(f"{coeff:20.15e}\n")

print(f"Human-readable text format saved to: {txt_filename}")

# Define line directions for radial cross-section (unit vectors)
line_dirs = {
    "1s": (0, 0, 1),
    "2s": (0, 0, 1),
    "2p_x": (1, 0, 0),
    "2p_y": (0, 1, 0),
    "2p_z": (0, 0, 1),
    "3s": (0, 0, 1),
    "3p_x": (1, 0, 0),
    "3p_y": (0, 1, 0),
    "3p_z": (0, 0, 1),
    "3d_x^2-y^2": (1, 0, 0),   # x-axis (y=0 plane)
    "3d_xy": (1/np.sqrt(2), 1/np.sqrt(2), 0),  # 45° in xy-plane
    "3d_xz": (1/np.sqrt(2), 0, 1/np.sqrt(2)),  # 45° in xz-plane
    "3d_yz": (0, 1/np.sqrt(2), 1/np.sqrt(2)),  # 45° in yz-plane
    "3d_z^2": (0, 0, 1)
}

# Define density plot planes (plane specified by setting one coordinate = 0)
plane_settings = {
    "1s":  ("xz", 0),
    "2s":  ("xz", 0),
    "2p_x":("xz", 1),   # y=0 plane
    "2p_y":("yz", 0),   # x=0 plane
    "2p_z":("xz", 0),   # y=0 plane
    "3s":  ("xz", 0),
    "3p_x":("xz", 1),   # y=0
    "3p_y":("yz", 0),   # x=0
    "3p_z":("xz", 0),   # y=0
    "3d_x^2-y^2":("xy", 2),  # z=0 plane
    "3d_xy":    ("xy", 2),  # z=0
    "3d_xz":    ("xz", 1),  # y=0
    "3d_yz":    ("yz", 0),  # x=0
    "3d_z^2":   ("xz", 1)   # y=0
}

# Integrated visualization: all orbitals in one figure
# Create a 4×4 grid for 14 orbitals (last 2 positions empty)
n_orbitals = len(orbitals)
n_cols = 4  # 4 columns
n_rows = 4  # 4 rows
fig = plt.figure(figsize=(16, 16))  # Square figure
fig.suptitle(f"Hydrogen Atom Orbital Projections - Basis: {BASIS}", 
             fontsize=20, fontweight='bold', y=0.995)

# Set range for plots (Bohr)
R_plot = 8.0

# Use a more professional color scheme
plt.style.use('seaborn-v0_8-darkgrid' if 'seaborn-v0_8-darkgrid' in plt.style.available else 'default')

for idx, orb in enumerate(orbitals):
    # Calculate subplot position in 4×4 grid (reading order: left to right, top to bottom)
    subplot_idx = idx + 1  # 1 to 14
    
    ax = plt.subplot(n_rows, n_cols, subplot_idx)
    
    # === Radial cross-section plot (square) ===
    dir_vec = np.array(line_dirs[orb], dtype=float)
    if np.linalg.norm(dir_vec) == 0:
        dir_vec = np.array([0,0,1], dtype=float)
    dir_vec = dir_vec / np.linalg.norm(dir_vec)
    
    # Sample points from -R_plot to R_plot along the line
    t = np.linspace(-R_plot, R_plot, 400)
    coords_line = np.outer(t, dir_vec)  # shape (N,3)
    psi_orig_line = eval_hydrogen_orbital(orb, coords_line)
    
    # Projected wavefunction along line
    ao_line = mol.eval_gto("GTOval_sph", coords_line)
    psi_proj_line = ao_line.dot(proj_coeffs[orb])
    
    # Plot with improved styling
    ax.plot(t, psi_orig_line, 'b-', label='Analytic', linewidth=2.5, alpha=0.8)
    ax.plot(t, psi_proj_line, 'r--', label='Projected', linewidth=2.5, alpha=0.8)
    
    # Color-coded title based on error
    err = proj_errors[orb]
    if err < 1e-3:
        title_color = 'green'
    elif err < 1e-2:
        title_color = 'orange'
    else:
        title_color = 'red'
    
    ax.set_title(f"{orb}\n(err={err:.2e})", 
                fontsize=13, fontweight='bold', color=title_color, pad=10)
    ax.legend(loc='best', fontsize=10, framealpha=0.95, edgecolor='gray')
    ax.grid(True, alpha=0.4, linestyle='--', linewidth=0.6)
    
    # Set square aspect ratio
    ax.set_aspect('auto')
    ax.set_xlim(-R_plot, R_plot)
    
    # Calculate row and column
    row = idx // n_cols
    col = idx % n_cols
    
    # Only show y-label on leftmost column
    if col == 0:
        ax.set_ylabel("$\psi$ (a.u.)", fontsize=11, fontweight='bold')
    else:
        ax.set_yticklabels([])
    
    # Only show x-label on bottom row
    if row == n_rows - 1 or idx >= 12:  # Bottom row (last 4 positions)
        ax.set_xlabel("Distance (Bohr)", fontsize=11, fontweight='bold')
    else:
        ax.set_xticklabels([])
    
    # Add zero reference line
    ax.axhline(y=0, color='k', linestyle='-', linewidth=0.6, alpha=0.4)
    
    # Tick parameters
    ax.tick_params(labelsize=10)

plt.tight_layout(rect=[0, 0.01, 1, 0.99])  # Leave space for suptitle

# Save figure with basis set name
fig_filename = f"proj_{basis_name}.png"
plt.savefig(fig_filename, dpi=200, bbox_inches='tight', facecolor='white')
print(f"Visualization saved to: {fig_filename}")

# plt.show()
