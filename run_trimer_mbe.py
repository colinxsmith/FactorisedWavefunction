import subprocess, re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Parse atoms and converged shells from h2o_trimer_clean.dat
with open("h2o_trimer_clean.dat") as f:
    lines = [l.strip() for l in f if l.strip() and not l.strip().startswith("#")]

i0 = lines.index("begin_atoms") + 1
i1 = lines.index("end_atoms")
s0 = lines.index("begin_shells") + 1
s1 = lines.index("end_shells")

atoms = []
for l in lines[i0:i1]:
    toks = l.split()
    atoms.append((int(toks[0]), float(toks[1]), float(toks[2]), float(toks[3]), float(toks[4])))

shells = lines[s0:s1]

def run_cp_subset(tag, active_monomers):
    sub_atoms = []
    for m_idx in range(3):
        for a_idx in range(3):
            z, x, y, zv, a = atoms[m_idx * 3 + a_idx]
            z_eff = z if m_idx in active_monomers else 0
            sub_atoms.append((z_eff, x, y, zv, a))

    cfg_lines = [
        f"molecule_name    = {tag}",
        "basis_set        = floating",
        "optimize_geom    = false",
        "optimize_basis   = false",
        "L_type           = slater_1b",
        "macro_cycles     = 1",
        "optimize_L       = false",
        "slater_cusp      = true",
        "begin_atoms",
    ]
    for z, x, y, zv, a in sub_atoms:
        cfg_lines.append(f"  {z}  {x:10.6f}  {y:10.6f}  {zv:10.6f}  {a:.2f}")
    cfg_lines.append("end_atoms")
    cfg_lines.append("begin_shells")
    cfg_lines.extend("  " + s for s in shells)
    cfg_lines.append("end_shells")

    inp = f"{tag}.dat"
    with open(inp, "w") as f:
        f.write("\n".join(cfg_lines) + "\n")

    out = subprocess.check_output(["./hf_solver", inp], text=True)
    e_tc = float(re.search(r"Step\s+0\s+\|\s+E\s+=\s+([-\d.]+)", out).group(1))
    e_rhf = float(re.search(r"Floating Basis RHF Energy E_FGO\s+=\s+([-\d.]+)", out).group(1))
    return e_rhf, e_tc

print("Running 7 single-point counterpoise evaluations in full 39-shell trimer basis...")
subsets = {
    "ABC": (0, 1, 2),
    "AB":  (0, 1),
    "BC":  (1, 2),
    "AC":  (0, 2),
    "A":   (0,),
    "B":   (1,),
    "C":   (2,),
}

res_rhf, res_tc = {}, {}
for key, mons in subsets.items():
    er, et = run_cp_subset(f"tmp_mbe_{key}", mons)
    res_rhf[key], res_tc[key] = er, et
    print(f"  Subset {key:<3}: E_RHF = {er:.8f} Ha | E_HallTC = {et:.8f} Ha")

def mbe_breakdown(E):
    e1 = E["A"] + E["B"] + E["C"]
    de_ab = E["AB"] - E["A"] - E["B"]
    de_bc = E["BC"] - E["B"] - E["C"]
    de_ac = E["AC"] - E["A"] - E["C"]
    d2e = de_ab + de_bc + de_ac
    de_tot = E["ABC"] - e1
    d3e = de_tot - d2e
    return e1, de_ab, de_bc, de_ac, d2e, de_tot, d3e

H2KCAL = 627.509474
for label, E in [("Floating-RHF", res_rhf), ("Hall-TC (Slater-1B)", res_tc)]:
    e1, dab, dbc, dac, d2e, dtot, d3e = mbe_breakdown(E)
    print(f"\n=== {label} BSSE-Free Many-Body Expansion ===")
    print(f"  1-Body Sum (E_A+E_B+E_C) : {e1:.8f} Ha")
    print(f"  2-Body Pair AB           : {dab*1000:+.4f} mHa ({dab*H2KCAL:+.3f} kcal/mol)")
    print(f"  2-Body Pair BC           : {dbc*1000:+.4f} mHa ({dbc*H2KCAL:+.3f} kcal/mol)")
    print(f"  2-Body Pair AC           : {dac*1000:+.4f} mHa ({dac*H2KCAL:+.3f} kcal/mol)")
    print(f"  Total 2-Body (Δ²E)       : {d2e*1000:+.4f} mHa ({d2e*H2KCAL:+.3f} kcal/mol)")
    print(f"  3-Body Coop. (Δ³E)       : {d3e*1000:+.4f} mHa ({d3e*H2KCAL:+.3f} kcal/mol)")
    print(f"  Total Binding (ΔE_bind)  : {dtot*1000:+.4f} mHa ({dtot*H2KCAL:+.3f} kcal/mol)")

# Plot clean BSSE-free MBE comparison
_, _, _, _, d2_r, dt_r, d3_r = mbe_breakdown(res_rhf)
_, _, _, _, d2_t, dt_t, d3_t = mbe_breakdown(res_tc)

cats = ["2-Body Sum\n(Δ²E)", "3-Body Cooperative\n(Δ³E)", "Total Binding\n(ΔE = Δ²E + Δ³E)"]
rhf_mha = [d2_r * 1000.0, d3_r * 1000.0, dt_r * 1000.0]
tc_mha  = [d2_t * 1000.0, d3_t * 1000.0, dt_t * 1000.0]

x = np.arange(len(cats))
w = 0.35
fig, ax = plt.subplots(figsize=(9.0, 4.8), constrained_layout=True)
b1 = ax.bar(x - w/2, rhf_mha, w, label="Floating-RHF (BSSE-free)", color="#1f77b4")
b2 = ax.bar(x + w/2, tc_mha,  w, label="Hall-TC Slater-1B (BSSE-free)", color="#d62728")

ax.axhline(0, color="k", lw=0.9)
for bars in (b1, b2):
    for bar in bars:
        h = bar.get_height()
        va = "top" if h < 0 else "bottom"
        dy = -0.6 if h < 0 else 0.6
        ax.text(bar.get_x() + bar.get_width()/2, h + dy, f"{h:+.2f}",
                ha="center", va=va, fontsize=9, fontweight="bold")

ax.set_xticks(x)
ax.set_xticklabels(cats)
ax.set_ylabel("Interaction Energy (mHa)")
ax.set_title("Cyclic Water Trimer: BSSE-Free Many-Body Decomposition (Fixed a_O=9.20, a_H=0.88)")
ax.grid(axis="y", alpha=0.3)
ax.legend()
fig.savefig("trimer_bsse_free_mbe.png", dpi=220)
print("\nSaved trimer_bsse_free_mbe.png")
