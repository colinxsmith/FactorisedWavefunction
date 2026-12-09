#!/usr/bin/env python3
"""
plot_results.py — Universal plotter for Hall-TC electron density grids (*_density.csv)
and 1D / 2D potential energy surfaces (*_pes.csv, *_2d_pes.csv).

Usage:
  ./plot_results.py H2O_Floating_Hybrid_density.csv
  ./plot_results.py ch4_pes.csv nh3_pes.csv
  ./plot_results.py nh3_2d_pes.csv
  ./plot_results.py --all
"""
import csv
import glob
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _render_density_panel(Z_grid, Y_grid, rho_rhf, rho_tc, drho, title_tag: str, out_png: str, unit_lbl: str):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), constrained_layout=True)

    im0 = axes[0].contourf(Z_grid, Y_grid, np.log10(np.clip(rho_rhf, 1e-9, None)), levels=28, cmap="viridis")
    axes[0].set_title(r"RHF $\log_{10}\rho(y,z)$")
    axes[0].set_xlabel("z (Bohr)")
    axes[0].set_ylabel("y (Bohr)")
    axes[0].set_aspect("equal", adjustable="box")
    plt.colorbar(im0, ax=axes[0], label=unit_lbl)

    im1 = axes[1].contourf(Z_grid, Y_grid, np.log10(np.clip(rho_tc, 1e-9, None)), levels=28, cmap="viridis")
    axes[1].set_title(r"Hall-TC $\log_{10}\rho(y,z)$")
    axes[1].set_xlabel("z (Bohr)")
    axes[1].set_aspect("equal", adjustable="box")
    plt.colorbar(im1, ax=axes[1], label=unit_lbl)

    vmax = max(np.percentile(np.abs(drho), 98.5), 1e-8)
    im2 = axes[2].contourf(Z_grid, Y_grid, drho, levels=32, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    axes[2].set_title(r"Correlation Shift $\Delta\rho = \rho_{\mathrm{TC}} - \rho_{\mathrm{RHF}}$")
    axes[2].set_xlabel("z (Bohr)")
    axes[2].set_aspect("equal", adjustable="box")
    plt.colorbar(im2, ax=axes[2], label=r"$\Delta\rho$")

    fig.suptitle(title_tag, fontsize=12, fontweight="bold")
    fig.savefig(out_png, dpi=220)
    plt.close(fig)
    print(f"[Density] Saved {out_png}")


def plot_density(csv_path: str):
    with open(csv_path, encoding="utf-8") as f:
        reader = list(csv.reader(f))
    header, rows = reader[0], reader[1:]
    y_vals = sorted({float(r[0]) for r in rows})
    z_vals = sorted({float(r[1]) for r in rows})
    ny, nz = len(y_vals), len(z_vals)
    Z_grid, Y_grid = np.meshgrid(z_vals, y_vals)

    stem = os.path.splitext(os.path.basename(csv_path))[0]

    rho_rhf = np.array([float(r[2]) for r in rows]).reshape(ny, nz)
    rho_tc  = np.array([float(r[3]) for r in rows]).reshape(ny, nz)
    drho    = np.array([float(r[4]) for r in rows]).reshape(ny, nz)
    _render_density_panel(
        Z_grid, Y_grid, rho_rhf, rho_tc, drho,
        f"2D Electron Density (x=0 Slice): {stem}",
        f"{stem}_plot.png",
        r"$\log_{10}(\rho / a_0^{-3})$",
    )

    if len(header) >= 8 and "rho_HallTC_proj" in header:
        pr_rhf = np.array([float(r[5]) for r in rows]).reshape(ny, nz)
        pr_tc  = np.array([float(r[6]) for r in rows]).reshape(ny, nz)
        pdrho  = np.array([float(r[7]) for r in rows]).reshape(ny, nz)
        _render_density_panel(
            Z_grid, Y_grid, pr_rhf, pr_tc, pdrho,
            f"2D Electron Density (x-Integrated Projection): {stem}",
            f"{stem}_proj_plot.png",
            r"$\log_{10}(\int\rho\,dx / a_0^{-2})$",
        )


def plot_1d_pes(csv_path: str):
    with open(csv_path, encoding="utf-8") as f:
        reader = list(csv.reader(f))
    header, rows = reader[0], reader[1:]
    R = np.array([float(r[0]) for r in rows])
    E_rhf = np.array([float(r[1]) for r in rows])
    E_tc  = np.array([float(r[2]) for r in rows])

    stem = os.path.splitext(os.path.basename(csv_path))[0]
    out_png = f"{stem}_plot.png"

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(12.5, 4.5), constrained_layout=True)

    ax0.plot(R, E_rhf, "o--", color="#1f77b4", lw=2, label="RHF")
    ax0.plot(R, E_tc,  "s-",  color="#d62728", lw=2.2, label="Hall-TC")
    i_min = int(np.argmin(E_tc))
    ax0.plot(R[i_min], E_tc[i_min], "*", markersize=13, color="gold", markeredgecolor="k",
             label=f"Min: {R[i_min]:.2f} Bohr ({E_tc[i_min]:.6f} Ha)")
    ax0.set_title(f"Total Energy Curve ({stem})")
    ax0.set_xlabel(f"{header[0]} (Bohr)")
    ax0.set_ylabel("Energy (Ha)")
    ax0.grid(True, alpha=0.3)
    ax0.legend()

    dE_mha = (E_tc - E_rhf) * 1000.0
    ax1.plot(R, dE_mha, "^-", color="#2ca02c", lw=2)
    ax1.set_title(r"Correlation Shift $\Delta E = E_{\mathrm{Hall\text{-}TC}} - E_{\mathrm{RHF}}$")
    ax1.set_xlabel(f"{header[0]} (Bohr)")
    ax1.set_ylabel(r"$\Delta E$ (mHa)")
    ax1.grid(True, alpha=0.3)

    fig.savefig(out_png, dpi=220)
    plt.close(fig)
    print(f"[1D PES]  Saved {out_png}")


def plot_2d_pes(csv_path: str):
    with open(csv_path, encoding="utf-8") as f:
        reader = list(csv.reader(f))
    header, rows = reader[0], reader[1:]
    x_vals = sorted({float(r[0]) for r in rows})
    y_vals = sorted({float(r[1]) for r in rows})
    E = np.array([float(r[2]) for r in rows]).reshape(len(x_vals), len(y_vals)).T
    X, Y = np.meshgrid(x_vals, y_vals)
    dE_mha = (E - E.min()) * 1000.0

    stem = os.path.splitext(os.path.basename(csv_path))[0]
    out_png = f"{stem}_plot.png"

    fig = plt.figure(figsize=(13.5, 5.0), constrained_layout=True)
    ax0 = fig.add_subplot(1, 2, 1)
    ax1 = fig.add_subplot(1, 2, 2, projection="3d")

    vmax = np.percentile(dE_mha, 95)
    cs = ax0.contourf(X, Y, np.clip(dE_mha, 0, vmax), levels=24, cmap="plasma_r")
    ax0.contour(X, Y, np.clip(dE_mha, 0, vmax), levels=12, colors="k", linewidths=0.5, alpha=0.45)
    iy, ix = np.unravel_index(np.argmin(E), E.shape)
    ax0.plot(X[iy, ix], Y[iy, ix], "w*", markersize=12, markeredgecolor="k",
             label=f"Min ({X[iy,ix]:.2f}, {Y[iy,ix]:.2f})")
    ax0.set_title(f"2D Contour Map: {stem}")
    ax0.set_xlabel(header[0])
    ax0.set_ylabel(header[1])
    ax0.legend()
    plt.colorbar(cs, ax=ax0, label=r"$\Delta E$ above min (mHa)")

    surf = ax1.plot_surface(X, Y, np.clip(dE_mha, 0, vmax), cmap="plasma_r", edgecolor="none", alpha=0.92)
    ax1.set_title(f"3D Energy Surface: {stem}")
    ax1.set_xlabel(header[0])
    ax1.set_ylabel(header[1])
    ax1.set_zlabel(r"$\Delta E$ (mHa)")

    fig.savefig(out_png, dpi=220)
    plt.close(fig)
    print(f"[2D PES]  Saved {out_png}")


def dispatch(path: str):
    with open(path, encoding="utf-8") as f:
        header = next(csv.reader(f), [])
    if "rho_RHF" in header:
        plot_density(path)
    elif len(header) >= 3 and "E_RHF" in header[1]:
        plot_1d_pes(path)
    elif "2d_pes" in os.path.basename(path).lower() or (len(header) == 3 and "E_" in header[2]):
        plot_2d_pes(path)
    else:
        print(f"Skipping unrecognized CSV format: {path}")


if __name__ == "__main__":
    targets = sys.argv[1:]
    if not targets or "--all" in targets:
        targets = sorted(glob.glob("*_density.csv") + glob.glob("*_pes.csv"))
    for t in targets:
        if os.path.isfile(t):
            dispatch(t)
