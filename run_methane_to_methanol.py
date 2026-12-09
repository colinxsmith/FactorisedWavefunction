import subprocess, re
import numpy as np

C_SHELLS = [
    ("s",  "172.25600 0.0617669  25.910900 0.3587940   5.533350 0.7007130"),
    ("s",  "  3.66498 -0.3958970   0.770545 1.2158400"),
    ("s",  "  0.195857 1.0000000"),
    ("px", "  3.66498  0.2364600   0.770545 0.8606190"),
    ("py", "  3.66498  0.2364600   0.770545 0.8606190"),
    ("pz", "  3.66498  0.2364600   0.770545 0.8606190"),
    ("px", "  0.195857 1.0000000"),
    ("py", "  0.195857 1.0000000"),
    ("pz", "  0.195857 1.0000000"),
]

O_SHELLS = [
    ("s",  "322.03700 0.0592394  48.430800 0.3515000  10.420600 0.7076580"),
    ("s",  "  7.40294 -0.4044530   1.576200 1.2215600"),
    ("s",  "  0.373684 1.0000000"),
    ("px", "  7.40294  0.2445860   1.576200 0.8539550"),
    ("py", "  7.40294  0.2445860   1.576200 0.8539550"),
    ("pz", "  7.40294  0.2445860   1.576200 0.8539550"),
    ("px", "  0.373684 1.0000000"),
    ("py", "  0.373684 1.0000000"),
    ("pz", "  0.373684 1.0000000"),
]

H_SHELLS = [
    ("s",  "5.447178 0.1562850   0.824547 0.9046910"),
    ("s",  "0.183192 1.0000000"),
]

def run_mol(name, atoms_list, opt_basis=True, opt_cycles=2, macro=2):
    lines = [
        f"molecule_name    = {name}",
        "basis_set        = floating",
        "optimize_geom    = false",
        f"optimize_basis   = {'true' if opt_basis else 'false'}",
        f"basis_opt_cycles = {opt_cycles}",
        "L_type           = slater_1b",
        f"macro_cycles     = {macro}",
        "optimize_L       = false",
        "slater_cusp      = true",
        "begin_atoms",
    ]
    sh_lines = ["begin_shells"]
    for z, pos, a in atoms_list:
        lines.append(f"  {z}  {pos[0]:10.6f}  {pos[1]:10.6f}  {pos[2]:10.6f}  {a:.3f}")
        tmpl = C_SHELLS if z == 6 else (O_SHELLS if z == 8 else H_SHELLS)
        for st, prims in tmpl:
            sh_lines.append(f"  {st:<3} {pos[0]:8.4f} {pos[1]:8.4f} {pos[2]:8.4f}   {prims}")
    lines.append("end_atoms")
    sh_lines.append("end_shells")
    with open(f"{name}.dat", "w") as f:
        f.write("\n".join(lines + sh_lines) + "\n")
    out = subprocess.check_output(["./hf_solver", f"{name}.dat"], text=True)
    m_opt = re.search(r"E_opt\s+=\s+([-\d.]+)", out)
    e_tc = float(m_opt.group(1)) if (opt_basis and m_opt) else float(re.search(r"Step\s+0\s+\|\s+E\s+=\s+([-\d.]+)", out).group(1))
    e_rhf = float(re.search(r"Floating Basis RHF Energy E_FGO\s+=\s+([-\d.]+)", out).group(1))
    return e_rhf, e_tc

# 1. Reactant Reference Energies at consistent Slater exponents (a_C=7.20, a_O=9.20, a_H=1.65)
print("=== 1. Computing Reactants: CH4 and O2 (Singlet) ===")
ch4_atoms = [
    (6, np.array([ 0.0000,  0.0000,  0.0000]), 7.20),
    (1, np.array([ 0.0000,  0.0000,  2.0542]), 1.65),
    (1, np.array([ 0.0000, -1.9367, -0.6847]), 1.65),
    (1, np.array([ 1.6772,  0.9684, -0.6847]), 1.65),
    (1, np.array([-1.6772,  0.9684, -0.6847]), 1.65),
]
o2_atoms = [
    (8, np.array([0.0, 0.0, -1.140]), 9.20),
    (8, np.array([0.0, 0.0,  1.140]), 9.20),
]

er_ch4, et_ch4 = run_mol("tmp_rxn_ch4", ch4_atoms, opt_basis=True, opt_cycles=2, macro=1)
er_o2,  et_o2  = run_mol("tmp_rxn_o2",  o2_atoms,  opt_basis=True, opt_cycles=2, macro=1)
er_meoh, et_meoh = -114.39642354, -124.58381235  # From your converged CH3OH run

H2KCAL = 627.509474
de_rhf = (er_meoh - er_ch4 - 0.5 * er_o2) * H2KCAL
de_tc  = (et_meoh - et_ch4 - 0.5 * et_o2) * H2KCAL
print(f"CH4    : E_RHF = {er_ch4:.8f} Ha | E_HallTC = {et_ch4:.8f} Ha")
print(f"O2     : E_RHF = {er_o2:.8f} Ha | E_HallTC = {et_o2:.8f} Ha")
print(f"CH3OH  : E_RHF = {er_meoh:.8f} Ha | E_HallTC = {et_meoh:.8f} Ha")
print(f"Reaction CH4 + 1/2 O2 -> CH3OH:")
print(f"  ΔE_rxn (Floating-RHF) : {de_rhf:+.2f} kcal/mol")
print(f"  ΔE_rxn (Hall-TC 1B)   : {de_tc:+.2f} kcal/mol\n")

# 2. Concerted O-atom insertion reaction coordinate: CH4 + O -> [CH3...H...O]‡ -> CH3OH
print("=== 2. Scanning O-Atom Insertion Pathway: CH4 + O -> CH3OH ===")
# Reaction coordinate R_CO from 6.5 Bohr (separated CH4 + O) down to 2.695 Bohr (product CH3OH)
r_co_grid = [6.50, 5.50, 4.70, 4.10, 3.70, 3.40, 3.15, 2.95, 2.80, 2.695]
with open("ch4_o_insertion_pes.csv", "w") as f:
    f.write("R_CO_Bohr,E_RHF,E_HallTC\n")
    for r_co in r_co_grid:
        # Smooth interpolation from tetrahedral CH4 (r_co >= 4.5) through 3-center TS (r_co ~ 3.5) to CH3OH (2.695)
        xi = np.clip((4.70 - r_co) / (4.70 - 2.695), 0.0, 1.0)
        # Inserted H migrates from C-H bond (0, 0, 2.054) sideways out to hydroxyl H (0, 1.720, 3.271)
        h_ins = (1.0 - xi) * np.array([0.0, 0.25 * np.sin(np.pi * xi), 2.0542 + 0.35 * xi]) \
              + xi * np.array([0.0, 1.7199, 3.2706])
        # Umbrella inversion / flattening of the 3 spectator methyl hydrogens
        z_spec = -0.6847 - 0.0050 * xi
        r_xy   = 1.9367 + 0.0121 * xi
        rxn_atoms = [
            (6, np.array([0.0, 0.0, 0.0]), 7.20),
            (8, np.array([0.0, 0.0, r_co]), 9.20),
            (1, h_ins, 1.65),
            (1, np.array([0.0, -r_xy, z_spec]), 1.65),
            (1, np.array([0.866025 * r_xy, 0.5 * r_xy, z_spec]), 1.65),
            (1, np.array([-0.866025 * r_xy, 0.5 * r_xy, z_spec]), 1.65),
        ]
        er, et = run_mol("tmp_rxn_pt", rxn_atoms, opt_basis=False, opt_cycles=1, macro=1)
        f.write(f"{r_co:.4f},{er:.8f},{et:.8f}\n")
        print(f"R(C...O) = {r_co:5.3f} Bohr | E_RHF = {er:.8f} Ha | E_HallTC = {et:.8f} Ha")

print("\nSaved ch4_o_insertion_pes.csv")
