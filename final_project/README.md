# ESE 6450 final project

- [Report LaTeX source](report/main.tex)
- [Matched 12-image experiment and reproduction commands](shared_inversion_comparison/README.md)
- [Study notes](shared_inversion_comparison/study_notes.md) and [per-image scores](shared_inversion_comparison/metrics.csv)
- [Three-image pilot](controlnet_comparison/README.md)
- [Part 1 prototype](PnPInversion/kevin_implementations/part_one.py)

## Dataset and models

Clone the course repository with `git clone --recurse-submodules https://github.com/theKevKev/ESE6450Homework.git`. In an existing checkout, run `git submodule update --init --recursive` from the repository root.

Obtain PIE-Bench using the link in the [assignment](final-project-dgm26.pdf). For local reproduction, extract the dataset so that `PnPInversion/data/PIE-Bench_v1/mapping_file.json` and `PnPInversion/data/PIE-Bench_v1/annotation_images/` exist. The preparation stage recreates the cohort image links and the baseline stage regenerates the inversion latents. Model weights are downloaded by the reference runners.

## Report

Compile the report with `latexmk -pdf main.tex` from `final_project/report/`. For Overleaf, upload the contents of that folder, including `figures/`, and set `main.tex` as the main document.
