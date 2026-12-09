import subprocess, re, math
import numpy as np

# Converged 26 floating shells from the water dimer run
DIMER_SHELLS = [
    # Monomer 1 (Donor, shells 0..12)
    "s   0.0000   0.0000   0.0000   393.3369 3.2603   53.5243 5.3207   11.5165 3.0683",
    "s   0.0000   0.0000   0.0000     9.0420 -1.2693   1.5762 1.1697",
    "s   0.0000   0.0000   0.0600     0.4564 0.3958",
    "px  0.0000   0.0000   0.0000     9.0420 4.4554    1.7420 2.5435",
    "py  0.0000   0.0000   0.0000     8.1815 4.5094    1.5762 2.1978",
    "pz  0.0000   0.0000   0.0000     8.1815 4.2013    1.5762 2.2230",
    "px  0.0000   0.0000   0.1200     0.3381 0.3675",
    "py  0.0000   0.0000  -0.1200     0.3737 0.4165",
    "pz  0.0000   0.0000   0.1800     0.3059 0.3243",
    "s   0.0000   1.3700   1.0500     4.9288 0.3180    0.7461 0.5257",
    "s  -0.2400   1.6700   1.2300     0.1228 0.1478",
    "s   0.0000  -1.3700   1.0500     4.9288 0.3180    0.7461 0.5257",
    "s  -0.2400  -1.6700   1.3500     0.1228 0.1478",
    # Monomer 2 (Acceptor, shells 13..25, equilibrium O2 = (0, 4.40, 3.30))
    "s   0.0000   4.4000   3.3000   393.3369 3.2603   53.5243 5.3207   11.5165 3.0683",
    "s   0.0000   4.4000   3.3000     9.0420 -1.3573   1.5762 1.1784",
    "s   0.0000   4.4600   3.2400     0.4130 0.3672",
    "px  0.0000   4.4000   3.3000     7.4029 4.2572    1.5762 2.1498",
    "py  0.0000   4.4000   3.3000     8.1815 4.4737    1.7420 2.4707",
    "pz  0.0000   4.4000   3.3000     8.1815 4.4737    1.7420 2.4707",
    "px  0.0000   4.1600   3.3600     0.4130 0.4719",
    "py  0.0000   4.5200   3.2400     0.3737 0.4165",
    "pz  0.0000   4.5200   3.1800     0.3737 0.4165",
    "s   1.3700   5.0900   2.7100     4.4598 0.3167    0.6751 0.4842",
    "s   1.6700   4.9100   2.4100     0.1228 0.1478",
    "s  -1.3700   5.0900   2.7100     4.4598 0.3167    0.6751 0.4842",
    "s  -1.6700   5.2700   2.4100     0.1228 0.1478",
]

MONO1_ATOMS = [
    (8, 0.000000,  0.000000, 0.000000, 9.20),
    (1, 0.000000,  1.430000, 1.110000, 0.85),
    (1, 0.000000, -1.430000, 1.110000, 0.85),
]
MONO2_ATOMS = [
    (8,  0.000000, 4.400000, 3.300000, 9.20),
    (1,  1.430000, 5.150000, 2.650000, 0.85),
    (1, -1.430000, 5.150000, 2.650000, 0.85),
]

def run_single(name, atoms, shells):
    lines = [
        f"molecule_name    = {name}",
        "basis_set        = floating",
        "optimize_geom    = false",
        "optimize_basis   = false",
        "L_type           = slater_1b",
        "macro_cycles     = 1",
        "optimize_L       = false",
        "slater_cusp      = true",
        "begin_atoms",
    ]
    for z, x, y, zv, a in atoms:
        lines.append(f"  {z}  {x:.6f}  {y:.6f}  {zv:.6f}  {a:.4f}")
    lines.append("end_atoms")
    lines.append("begin_shells")
    lines.extend("  " + s for s in shells)
    lines.append("end_shells")
    inp = f"{name}.dat"
    with open(inp, "w") as f:
        f.write("\n".join(lines) + "\n")
    out = subprocess.check_output(["./hf_solver", inp], text=True)
    e_tc = float(re.search(r"Step\s+0\s+\|\s+E\s+=\s+([-\d.]+)", out).group(1))
    e_rhf = float(re.search(r"Floating Basis RHF Energy E_FGO\s+=\s+([-\d.]+)", out).group(1))
    return e_rhf, e_tc

# --- TASK 1: Counterpoise BSSE-Free Binding Energy ---
print("=== 1. Counterpoise (BSSE-Free) Water Dimer Binding Energy ===")
e_rhf_ab, e_tc_ab = run_single("tmp_cp_dimer", MONO1_ATOMS + MONO2_ATOMS, DIMER_SHELLS)
ghost2 = [(0, x, y, z, a) for (_, x, y, z, a) in MONO2_ATOMS]
ghost1 = [(0, x, y, z, a) for (_, x, y, z, a) in MONO1_ATOMS]
e_rhf_a, e_tc_a = run_single("tmp_cp_mono1", MONO1_ATOMS + ghost2, DIMER_SHELLS)
e_rhf_b, e_tc_b = run_single("tmp_cp_mono2", ghost1 + MONO2_ATOMS, DIMER_SHELLS)

de_rhf_mha = (e_rhf_ab - (e_rhf_a + e_rhf_b)) * 1000.0
de_tc_mha  = (e_tc_ab  - (e_tc_a  + e_tc_b))  * 1000.0
H2KCAL = 627.509474
print(f"Dimer AB     : E_RHF = {e_rhf_ab:.8f} Ha | E_HallTC = {e_tc_ab:.8f} Ha")
print(f"Monomer A(AB): E_RHF = {e_rhf_a:.8f} Ha | E_HallTC = {e_tc_a:.8f} Ha")
print(f"Monomer B(AB): E_RHF = {e_rhf_b:.8f} Ha | E_HallTC = {e_tc_b:.8f} Ha")
print(f"BSSE-Free Bind (RHF)    : {de_rhf_mha:+.4f} mHa ({de_rhf_mha/1000*H2KCAL:+.3f} kcal/mol)")
print(f"BSSE-Free Bind (Hall-TC): {de_tc_mha:+.4f} mHa ({de_tc_mha/1000*H2KCAL:+.3f} kcal/mol)\n")

# --- TASK 2: 1D O...O Dissociation Curve ---
print("=== 2. 1D O...O Hydrogen-Bond Dissociation Curve ===")
r0_vec = np.array([0.0, 4.40, 3.30])
r0_len = np.linalg.norm(r0_vec)
u_hat  = r0_vec / r0_len

r_grid = [4.5, 4.8, 5.1, 5.3, 5.5, 5.7, 6.0, 6.5, 7.0, 8.0, 9.0, 10.0]
with open("h2o_dimer_pes.csv", "w") as f:
    f.write("R_OO_Bohr,E_RHF,E_HallTC\n")
    for R in r_grid:
        shift = (R - r0_len) * u_hat
        atoms_r = list(MONO1_ATOMS)
        for z, x, y, zv, a in MONO2_ATOMS:
            atoms_r.append((z, x + shift[0], y + shift[1], zv + shift[2], a))
        shells_r = list(DIMER_SHELLS[:13])
        for s in DIMER_SHELLS[13:]:
            toks = s.split()
            st = toks[0]
            cx, cy, cz = float(toks[1]) + shift[0], float(toks[2]) + shift[1], float(toks[3]) + shift[2]
            rest = "  ".join(toks[4:])
            shells_r.append(f"{st:<3} {cx:8.4f} {cy:8.4f} {cz:8.4f}   {rest}")
        er, et = run_single("tmp_pes_pt", atoms_r, shells_r)
        f.write(f"{R:.4f},{er:.8f},{et:.8f}\n")
        print(f"R(O...O) = {R:5.2f} Bohr | E_RHF = {er:.8f} Ha | E_HallTC = {et:.8f} Ha")

print("\nSaved h2o_dimer_pes.csv")
