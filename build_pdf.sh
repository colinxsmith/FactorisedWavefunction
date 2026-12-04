#!/usr/bin/env bash
set -e
pdflatex -interaction=nonstopmode hall_factorised_wavefunction.tex
pdflatex -interaction=nonstopmode hall_factorised_wavefunction.tex
echo "Successfully built hall_factorised_wavefunction.pdf"
