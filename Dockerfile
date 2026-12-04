# --- Stage 1: Build hf_solver on Fedora ---
FROM fedora:latest AS builder

RUN dnf -y install \
    gcc-c++ \
    make \
    eigen3-devel \
    && dnf clean all

WORKDIR /build
COPY Makefile *.hpp *.cpp ./
RUN make clean && make -j"$(nproc)"

# --- Stage 2: Runtime image with solver, Python plotting, and LaTeX PDF builder ---
FROM fedora:latest

RUN dnf -y install \
    libstdc++ \
    python3 \
    python3-numpy \
    python3-matplotlib \
    texlive-scheme-basic \
    texlive-latex-bin \
    texlive-booktabs \
    texlive-hyperref \
    texlive-amsmath \
    texlive-amsfonts \
    texlive-graphics \
    texlive-geometry \
    texlive-listings \
    texlive-xcolor \
    texlive-caption \
    texlive-float \
    && dnf clean all

WORKDIR /app
COPY --from=builder /build/hf_solver /usr/local/bin/hf_solver
COPY *.dat *.tex *.png plot_results.py build_pdf.sh ./
RUN chmod +x /app/plot_results.py /app/build_pdf.sh

ENTRYPOINT ["hf_solver"]
CMD ["hf.dat"]
