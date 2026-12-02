import os

header = r"""\documentclass[11pt,a4paper]{article}
\usepackage[utf8]{inputenc}
\usepackage[T1]{fontenc}
\usepackage[margin=2.0cm]{geometry}
\usepackage{amsmath,amssymb}

\title{\textbf{G. G. Hall's Factorised Wave Function in C++17}\\
\large Gaussian-Type Orbital SCF, Explicitly Correlated Geminals, Biorthogonal Transcorrelated Solver, and Molecular Potential Energy Surfaces}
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

\subsection{Variational Gaussian Geminal Formulation (2-Electron Systems)}
Expanding the pair correlation factor in a linear basis of Gaussian geminals $g_0(r_{12}) = 1$ ($\gamma_0 = 0$) and $g_k(r_{12}) = e^{-\gamma_k r_{12}^2}$ ($k = 1,\dots,M$) gives $\Psi(1,2) = \phi(1)\phi(2)\sum_{a=0}^M c_a g_a(r_{12})$. Integration by parts yields a strictly bounded generalised eigenvalue problem:
\begin{equation}
\mathbf{H}(\boldsymbol{\phi})\mathbf{c} = E\,\mathbf{M}(\boldsymbol{\phi})\mathbf{c},
\qquad
M_{ab} = \langle \phi\phi | e^{-(\gamma_a+\gamma_b)r_{12}^2} | \phi\phi \rangle,
\end{equation}
\begin{equation}
H_{ab} = \langle \phi\phi | e^{-(\gamma_a+\gamma_b)r_{12}^2}(\hat{h}_1 + \hat{h}_2) | \phi\phi \rangle
+ \left\langle \phi\phi \left| \frac{e^{-(\gamma_a+\gamma_b)r_{12}^2}}{r_{12}} \right| \phi\phi \right\rangle
+ 4\gamma_a\gamma_b \langle \phi\phi | r_{12}^2 e^{-(\gamma_a+\gamma_b)r_{12}^2} | \phi\phi \rangle.
\end{equation}
Coupling this step with the correlated Fock equation $\mathbf{F}_{\text{corr}}(\boldsymbol{\phi},\mathbf{c})\boldsymbol{\phi} = \epsilon\,\mathbf{S}_{\text{corr}}(\boldsymbol{\phi},\mathbf{c})\boldsymbol{\phi}$ achieves full self-consistent $\Phi \leftrightarrow L$ relaxation.

\subsection{Multi-Electron Non-Hermitian SCF and Hall's Brillouin Residual}
For $N > 2$ electrons, $\tilde{H}$ contains the anti-Hermitian drift term $-(\nabla_1 f\cdot\nabla_1 + \nabla_2 f\cdot\nabla_2)$ and a three-electron coupling $-\nabla_1 f(r_{12})\cdot\nabla_1 f(r_{13})$ evaluated via Resolution of the Identity ($\mathbf{F}^{(3e)} = -\sum_d \mathbf{J}^{(d)}\mathbf{S}^{-1}\mathbf{J}^{(d)}$). Because $\tilde{\mathbf{F}}$ is non-Hermitian, left and right molecular orbitals satisfy $\mathbf{C}_L^T \mathbf{S}\mathbf{C}_R = \mathbf{I}$, and the linear geminal weights $c_k$ are determined by minimising Hall's doubles Brillouin residual:
\begin{equation}
\mathcal{R}(\mathbf{c}) = \sum_{i \le j}^{\text{occ}} \sum_{a \le b}^{\text{virt}} \left| \langle \Phi_L^{ab} | \tilde{g} | \Phi_R^{ij} \rangle \right|^2.
\end{equation}

\section{Benchmark Results (Milestones 1--6)}
\subsection{Helium Atom: Frozen vs. Self-Consistent $\Phi \leftrightarrow L$ Relaxation}
\begin{table}[h!]
\centering
\begin{tabular}{llcc}
\hline
\textbf{Basis Set} & \textbf{Method} & \textbf{Total Energy (Ha)} & \textbf{Correlation Energy (Ha)} \\
\hline
STO-3G & RHF & $-2.80780107$ & $0.00000000$ \\
$(3s1p)$ & RHF & $-2.81030103$ & $0.00000000$ \\
$(3s1p)$ & Hall--Geminal (Frozen $\Phi$) & $-2.84367044$ & $-0.03336941$ \\
$(5s1p)$ & RHF & $-2.85721285$ & $0.00000000$ \\
$(5s1p)$ & Hall--Geminal (Frozen $\Phi$) & $-2.88474774$ & $-0.02753489$ \\
$(5s1p)$ & \textbf{Hall--Geminal (Relaxed $\Phi \leftrightarrow L$)} & $\mathbf{-2.88971121}$ & $\mathbf{-0.03249836}$ \\
Exact Limit & Non-Relativistic Exact & $-2.90372438$ & $-0.04204438$ \\
\hline
\end{tabular}
\caption{Helium atom energies demonstrating an extra $-0.00496347\text{ Ha}$ gain from orbital relaxation.}
\end{table}

\subsection{Hydrogen Molecule ($\text{H}_2$) Dissociation Potential Energy Surface}
\begin{table}[h!]
\centering
\begin{tabular}{cccc}
\hline
$R_{\text{HH}}$ (Bohr) & $E_{\text{RHF}}$ (Ha) & $E_{\text{Hall-TC}}$ (Ha) & $\Delta E_{\text{corr}}$ (Ha) \\
\hline
$0.80$ & $-0.92265478$ & $-0.94064773$ & $-0.01799295$ \\
$1.10$ & $-1.04421809$ & $-1.05730097$ & $-0.01308288$ \\
$1.40$ & $-1.05605104$ & $-1.07643738$ & $-0.02038634$ \\
$1.80$ & $-1.01397889$ & $-1.03193792$ & $-0.01795903$ \\
$2.40$ & $-0.91365538$ & $-0.92817386$ & $-0.01451848$ \\
$3.20$ & $-0.76178333$ & $-0.76852149$ & $-0.00673816$ \\
\hline
\end{tabular}
\caption{$\text{H}_2$ potential energy surface in a $(2s1p)$ basis with $\gamma=\{0.35, 1.50, 5.50\}$.}
\end{table}

\subsection{Water Molecule ($\text{H}_2\text{O}$, 3-21G, 10 Electrons) Symmetric Stretch}
At equilibrium geometry, minimising Hall's doubles Brillouin residual reduces $\mathcal{R}(\mathbf{c})$ from $0.23860354$ (RHF) to $0.23147063$ with $c_k = \{-0.008, -0.005, -0.002\}$. Because a pure pair factor $f(r_{ij})$ without the one-body orbital-relaxation term $u(\mathbf{r}_i)$ slightly contracts the Oxygen $1s$ core in a split-valence basis, $E_{\text{Hall-TC}}$ tracks parallel to $E_{\text{RHF}}$ across the symmetric stretch ($\angle\text{HOH} = 104.5^\circ$):
\begin{table}[h!]
\centering
\begin{tabular}{cccc}
\hline
$R_{\text{OH}}$ (Bohr) & $E_{\text{RHF}}$ (Ha) & $E_{\text{Hall-TC}}$ (Ha) & $\Delta E$ (Ha) \\
\hline
$1.50$ & $-75.49836255$ & $-75.45644467$ & $+0.04191788$ \\
$1.81$ & $-75.48458820$ & $-75.44352597$ & $+0.04106223$ \\
$2.10$ & $-75.45691611$ & $-75.41429945$ & $+0.04261667$ \\
$2.40$ & $-75.42839843$ & $-75.39166953$ & $+0.03672890$ \\
\hline
\end{tabular}
\caption{$\text{H}_2\text{O}$ (3-21G, $s,p_x,p_y,p_z$) symmetric stretch potential energy surface.}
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
    "main.cpp",
]

with open("hall_factorised_wavefunction.tex", "w") as out:
    out.write(header)
    for fname in files:
        if os.path.exists(fname):
            out.write(f"\\subsection*{{{fname.replace('_', '\\_')}}}\n")
            out.write("\\begin{verbatim}\n")
            with open(fname) as f:
                out.write(f.read())
            out.write("\n\\end{verbatim}\n\n")
    out.write("\\end{document}\n")

print("Generated complete hall_factorised_wavefunction.tex")
