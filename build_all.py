import os

tex = r"""\documentclass[11pt,a4paper]{article}
\usepackage[utf8]{inputenc}
\usepackage[T1]{fontenc}
\usepackage[margin=2.0cm]{geometry}
\usepackage{amsmath,amssymb}
\usepackage{graphicx}

\title{\textbf{G. G. Hall's Factorised Wave Function in C++17}\\
\large Arbitrary Angular Momentum ($s,p,d$) Gaussian Integrals, Explicitly Correlated Geminals, Biorthogonal Transcorrelated SCF, Potential Energy Surfaces, and Analytic Nuclear Gradients}
\date{\today}

\begin{document}
\maketitle
\tableofcontents
\newpage

\section{Theoretical Foundation}
\subsection{G. G. Hall's Factorised Wave Function}
In his 1978 paper (\textit{Phys.\ Rev.\ A} \textbf{18}, 889), George G. Hall expressed an exact many-electron wave function $\Psi$ as the product of an antisymmetric single-determinant reference $\Phi$ and a symmetric exponential correlation factor $e^L$:
\begin{equation}
\Psi(\mathbf{x}_1,\dots,\mathbf{x}_N) = \Phi(\mathbf{x}_1,\dots,\mathbf{x}_N)\,e^{L(\mathbf{r}_1,\dots,\mathbf{r}_N)},
\qquad
L = \sum_{i=1}^N u(\mathbf{r}_i) + \sum_{i<j}^N f(r_{ij}).
\end{equation}
Substituting $\Psi = \Phi e^L$ into $\hat{H}\Psi = E\Psi$ and multiplying on the left by $e^{-L}$ yields the similarity-transformed (transcorrelated) eigenvalue problem $\tilde{H}\Phi = E\Phi$, where the Baker--Campbell--Hausdorff expansion truncates exactly at the second commutator:
\begin{equation}
\tilde{H} = e^{-L}\hat{H}e^L = \hat{H} + [\hat{H},L] + \frac{1}{2}[[\hat{H},L],L]
= \hat{H} - \sum_{i=1}^N \left( \frac{1}{2}\nabla_i^2 L + \frac{1}{2}(\nabla_i L)^2 + (\nabla_i L)\cdot\nabla_i \right).
\end{equation}

\subsection{Analytic Nuclear Gradients and Pulay Forces}
Differentiating any primitive Gaussian $(x - A_x)^{l_x} e^{-\alpha(x-A_x)^2}$ with respect to its atomic center coordinate $A_x$ maps directly to shifted angular-momentum primitives:
\begin{equation}
\frac{\partial}{\partial A_x}\left[(x-A_x)^{l_x}e^{-\alpha(x-A_x)^2}\right]
= 2\alpha(x-A_x)^{l_x+1}e^{-\alpha(x-A_x)^2} - l_x(x-A_x)^{l_x-1}e^{-\alpha(x-A_x)^2},
\end{equation}
enabling exact evaluation of Pulay basis derivatives ($\partial S/\partial R_A$, $\partial T/\partial R_A$, $\partial V/\partial R_A$, $\partial\text{ERI}/\partial R_A$), geminal correlation gradients, and Hellmann--Feynman forces for $s, p, d$ basis sets.

\section{Summary of Benchmarks, Surfaces \& Optimisations}
\subsection{Helium Atom Progression ($s \to p \to d$ \& Self-Consistent $\Phi \leftrightarrow L$)}
\begin{table}[h!]
\centering
\begin{tabular}{llcc}
\hline
\textbf{Basis Set} & \textbf{Method} & \textbf{Total Energy (Ha)} & \textbf{Correlation Energy (Ha)} \\
\hline
STO-3G ($N=1$) & RHF & $-2.80780107$ & $0.00000000$ \\
$(3s1p)$ ($N=6$) & RHF & $-2.81030103$ & $0.00000000$ \\
$(3s1p)$ ($N=6$) & Hall--Geminal (Frozen $\Phi$) & $-2.84367044$ & $-0.03336941$ \\
$(5s1p)$ ($N=8$) & RHF & $-2.85721285$ & $0.00000000$ \\
$(5s1p)$ ($N=8$) & Hall--Geminal (Relaxed $\Phi \leftrightarrow L$) & $-2.88971121$ & $-0.03249836$ \\
$(5s2p1d)$ ($N=17$) & RHF & $-2.85728115$ & $0.00000000$ \\
$(5s2p1d)$ ($N=17$) & \textbf{Hall--Geminal (Relaxed $\Phi \leftrightarrow L$, $d$-orbitals)} & $\mathbf{-2.88976204}$ & $\mathbf{-0.03248088}$ \\
Exact Limit & Non-Relativistic Exact & $-2.90372438$ & $-0.04204438$ \\
\hline
\end{tabular}
\caption{Helium atom ground-state energies across basis sets and orbital relaxation.}
\end{table}

\subsection{1D \& 2D Potential Energy Surfaces ($\text{H}_2$ and $\text{H}_2\text{O}$)}
\begin{figure}[h!]
\centering
\includegraphics[width=\textwidth]{pes_surfaces.png}
\caption{(a) $\text{H}_2$ dissociation curve in $(2s1p)$; (b) $\text{H}_2\text{O}$ symmetric stretch in 3-21G; (c) 2D RHF $(R_{\text{OH}},\theta_{\text{HOH}})$ surface; (d) 2D Hall-TC $(R_{\text{OH}},\theta_{\text{HOH}})$ surface.}
\end{figure}

\subsection{Molecular Electron Density Surfaces ($\text{H}_2\text{O}$ at Optimised Geometry)}
Evaluating the one-electron density $\rho(\mathbf{r}) = \sum_{\mu\nu} P_{\mu\nu}\chi_\mu(\mathbf{r})\chi_\nu(\mathbf{r})$ in the molecular $yz$-plane at the optimised water geometry ($R_{\text{OH}} = 1.8439\text{ Bohr}$, $\theta_{\text{HOH}} = 102.70^\circ$) illustrates both the bonding/lone-pair topology and the correlation-induced charge redistribution $\Delta\rho = \rho_{\text{Hall-TC}} - \rho_{\text{RHF}}$:
\begin{figure}[h!]
\centering
\includegraphics[width=\textwidth]{h2o_density_surfaces.png}
\caption{(a) 3D electron density surface $\rho_{\text{Hall-TC}}(0,y,z)$ (clipped at $0.8\,e/\text{Bohr}^3$ to highlight O--H bonds and lone pairs); (b) logarithmic contour map $\log_{10}\rho_{\text{Hall-TC}}$ in the $yz$-plane; (c) correlation density shift $\Delta\rho = \rho_{\text{Hall-TC}} - \rho_{\text{RHF}}$.}
\end{figure}

\subsection{Molecular Electron Density Surfaces ($\text{H}_2\text{O}$ at Optimised Geometry)}
Evaluating the one-electron density $\rho(\mathbf{r}) = \sum_{\mu\nu} P_{\mu\nu}\chi_\mu(\mathbf{r})\chi_\nu(\mathbf{r})$ in the molecular $yz$-plane at the optimised water geometry ($R_{\text{OH}} = 1.8439\text{ Bohr}$, $\theta_{\text{HOH}} = 102.70^\circ$) illustrates both the bonding/lone-pair topology and the correlation-induced charge redistribution $\Delta\rho = \rho_{\text{Hall-TC}} - \rho_{\text{RHF}}$:
\begin{figure}[h!]
\centering
\includegraphics[width=\textwidth]{h2o_density_surfaces.png}
\caption{(a) 3D electron density surface $\rho_{\text{Hall-TC}}(0,y,z)$ (clipped at $0.8\,e/\text{Bohr}^3$ to highlight O--H bonds and lone pairs); (b) logarithmic contour map $\log_{10}\rho_{\text{Hall-TC}}$ in the $yz$-plane; (c) correlation density shift $\Delta\rho = \rho_{\text{Hall-TC}} - \rho_{\text{RHF}}$.}
\end{figure}

\subsection{Molecular Electron Density Surfaces ($\text{H}_2\text{O}$ at Optimised Geometry)}
Evaluating the one-electron density $\rho(\mathbf{r}) = \sum_{\mu\nu} P_{\mu\nu}\chi_\mu(\mathbf{r})\chi_\nu(\mathbf{r})$ in the molecular $yz$-plane at the optimised water geometry ($R_{\text{OH}} = 1.8439\text{ Bohr}$, $\theta_{\text{HOH}} = 102.70^\circ$) illustrates both the bonding/lone-pair topology and the correlation-induced charge redistribution $\Delta\rho = \rho_{\text{Hall-TC}} - \rho_{\text{RHF}}$:
\begin{figure}[h!]
\centering
\includegraphics[width=\textwidth]{h2o_density_surfaces.png}
\caption{(a) 3D electron density surface $\rho_{\text{Hall-TC}}(0,y,z)$ (clipped at $0.8\,e/\text{Bohr}^3$ to highlight O--H bonds and lone pairs); (b) logarithmic contour map $\log_{10}\rho_{\text{Hall-TC}}$ in the $yz$-plane; (c) correlation density shift $\Delta\rho = \rho_{\text{Hall-TC}} - \rho_{\text{RHF}}$.}
\end{figure}

\subsection{Molecular Electron Density Surfaces ($\text{H}_2\text{O}$ at Optimised Geometry)}
Evaluating the one-electron density $\rho(\mathbf{r}) = \sum_{\mu\nu} P_{\mu\nu}\chi_\mu(\mathbf{r})\chi_\nu(\mathbf{r})$ in the molecular $yz$-plane at the optimised water geometry ($R_{\text{OH}} = 1.8439\text{ Bohr}$, $\theta_{\text{HOH}} = 102.70^\circ$) illustrates both the bonding/lone-pair topology and the correlation-induced charge redistribution $\Delta\rho = \rho_{\text{Hall-TC}} - \rho_{\text{RHF}}$:
\begin{figure}[h!]
\centering
\includegraphics[width=\textwidth]{h2o_density_surfaces.png}
\caption{(a) 3D electron density surface $\rho_{\text{Hall-TC}}(0,y,z)$ (clipped at $0.8\,e/\text{Bohr}^3$ to highlight O--H bonds and lone pairs); (b) logarithmic contour map $\log_{10}\rho_{\text{Hall-TC}}$ in the $yz$-plane; (c) correlation density shift $\Delta\rho = \rho_{\text{Hall-TC}} - \rho_{\text{RHF}}$.}
\end{figure}

\subsection{Analytic Nuclear Gradient Geometry Optimisation}
\begin{table}[h!]
\centering
\begin{tabular}{lcccc}
\hline
\textbf{Molecule} & \textbf{Initial Geometry} & \textbf{Optimised Geometry} & \textbf{Final Energy (Ha)} & \textbf{Final $\max|\nabla E|$} \\
\hline
$\text{H}_2$ $(2s1p)$ & $R_{\text{HH}} = 1.6500\text{ Bohr}$ & $R_{\text{HH}} = 1.2889\text{ Bohr}$ & $-1.06305223$ & $4.41 \times 10^{-4}$ \\
$\text{H}_2\text{O}$ (3-21G) & $R_{\text{OH}} = 1.8500\text{ Bohr}, \theta = 96.0^\circ$ & $R_{\text{OH}} = 1.8439\text{ Bohr}, \theta = 102.7^\circ$ & $-75.62656810$ & $8.64 \times 10^{-3}$ \\
\hline
\end{tabular}
\caption{Geometry relaxation trajectories driven by analytic nuclear gradients.}
\end{table}

\section{Complete C++17 Source Code}
"""

files = [
    "Makefile",
    "integrals.hpp",
    "integrals.cpp",
    "geminals.hpp",
    "geminals.cpp",
    "geminals_extra.cpp",
    "h2o_solver.cpp",
    "gradients.hpp",
    "gradients.cpp",
    "main.cpp",
]

with open("hall_factorised_wavefunction.tex", "w") as out:
    out.write(tex)
    for fname in files:
        if os.path.exists(fname):
            out.write(f"\\subsection*{{{fname.replace('_', '\\_')}}}\n")
            out.write("\\begin{verbatim}\n")
            with open(fname) as f:
                out.write(f.read())
            out.write("\n\\end{verbatim}\n\n")
    out.write("\\end{document}\n")

print("Generated complete monograph hall_factorised_wavefunction.tex")
