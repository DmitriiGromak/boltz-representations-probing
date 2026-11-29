# Geometry and Atom-Type Contacts Inside Boltz-2

This repository contains the analysis code for a study of geometric and atom-type contact information in Boltz-2 Pairformer representations. The benchmark comprises 900 post-cutoff structures in three novelty splits. The experiments cover layer-wise probing, control trunks, cross-split transfer, and interventions on the MSA and pair activations.

## What is in this repository

| Path | Purpose |
| --- | --- |
| `configs/benchmark/` | Frozen structure manifest, cross-validation folds, and transfer holdouts |
| `boltz_probing/benchmark/` | Structure download, novelty classification, cohort matching, and split construction |
| `boltz_probing/experiments/` | Representation capture, geometry generation, probe fitting, and perturbations |
| `boltz_probing/analysis/` | Bootstrap intervals, meta-regressions, recovery analyses, and robustness checks |
| `boltz_probing/figures/` | Figure generation and paper table exports |
| `boltz_probing/core/` | Shared implementations for representations, geometry, and probes |

The historical `scripts/` directory is a local workspace excluded from Git. Obtain the structure files, MSAs, model checkpoint, manuscript source, and supplementary result tables separately. Local manuscript trees, compiled PDFs, generated outputs, and CSVs are ignored by Git.

## Environment

The server environment runs Python 3.11, Boltz 2.2.1, and PyTorch 2.6.0 with CUDA 12.4. Use the `boltz2_conf.ckpt` checkpoint and the pinned Boltz revision below. [Upstream revision](https://github.com/jwohlwend/boltz/commit/b1ebfc46ecf57f5414e0d1a6f9027bbb122c53bc)

The table gives the analysis package versions in the server environment. Dataset preparation also uses MMseqs2 and Foldseek. The relaxed-coordinate control requires PyRosetta, and the rotamer control requires the Dunbrack library.

| Use | Installed packages |
| --- | --- |
| Numerical analysis | NumPy 1.26.4, pandas 3.0.3, SciPy 1.16.3, scikit-learn 1.9.0 |
| Plotting and structures | Matplotlib 3.11.1, Biopython 1.84 |
| Utilities | Click 8.4.2, joblib 1.5.3, Requests 2.32.3, threadpoolctl 3.6.0, PyYAML 6.0.3 |

After provisioning the research environment, install the pinned source into it:

```bash
git clone https://github.com/jwohlwend/boltz.git scripts/boltz
git -C scripts/boltz checkout --detach b1ebfc46ecf57f5414e0d1a6f9027bbb122c53bc
python -m pip install --no-deps -e scripts/boltz
python -m pip install --no-deps -e .
```

## Reproduce the analysis

Run the commands from the repository root. Start with `configs/benchmark/selected_manifest.json` and place the listed structures in `exp_1_upd_300/data/<split>/<structure_id>.cif`. Preserve the original MSAs and checkpoint when reproducing paper values. Copy the frozen folds and holdouts into the experiment before fitting probes.

```bash
experiment=exp_1_upd_300
mkdir -p "$experiment/results/cvfolds" "$experiment/results/holdout"
cp configs/benchmark/cvfolds/*.json "$experiment/results/cvfolds/"
cp configs/benchmark/holdout/*.json "$experiment/results/holdout/"

python -m boltz_probing.experiments.capture_representations --exp-dir "$experiment" \
  --checkpoint /path/to/boltz2_conf.ckpt --msa '/path/to/msas/{structure_id}.a3m' \
  --recycling-steps 1
python -m boltz_probing.experiments.compute_geometry --exp-dir "$experiment"
python -m boltz_probing.experiments.fit_probes --exp-dir "$experiment" --split-strategies cv \
  --cv-folds-dir "$experiment/results/cvfolds" --cv-folds 5 --cv-repeats 1 \
  --seqsep-edges 7 12 --max-train 200000 \
  --metrics contact min_atom_contact distance min_atom_distance atom_contact_count
```

The capture command writes trunk representations to `$experiment/results/<split>/reps/` at layers 7, 15, 23, 31, 39, 47, 55, and 63. You can reuse saved representations and scores from the original experiment. Refit probe models when you need to load them under the public package, since old serialized models can refer to historical module paths.

The paper uses the following modules after preparing the primary inputs. Run each with `python -m`. Most experiment modules provide `--help`. The paper-specific export modules use the published experiment directory name.

| Task | Module |
| --- | --- |
| Matched cross-split probes | `boltz_probing.experiments.fit_transfer_probes` |
| Random-weight control completion | `boltz_probing.experiments.complete_random_control` |
| Named-site perturbation sweep | `boltz_probing.experiments.run_perturbations` |
| Bootstrap intervals | `boltz_probing.analysis.bootstrap_scores` |
| Damage and recovery | `boltz_probing.analysis.measure_perturbation_damage`, `boltz_probing.analysis.summarize_recovery` |
| Final model comparisons and regressions | `boltz_probing.figures.export_control_results`, `boltz_probing.figures.export_meta_tables` |
| Main and appendix figures | `boltz_probing.figures.plot_main_figures`, `boltz_probing.figures.export_appendix_results`, `boltz_probing.figures.plot_appendix_panels` |

See `supplement/run_configurations.json` and `supplement/REPRODUCIBILITY.txt` in the manuscript supplement for the original arguments and input files. The historical entries `paper_final_cross.py` and `paper_final_random.py` correspond to `fit_transfer_probes` and `complete_random_control` above.

## Build the paper

Extract the paper release archive into a local manuscript directory such as `paper_latex`. Run the following in that directory with TeX Live installed:

```bash
pdflatex -interaction=nonstopmode -halt-on-error main.tex
bibtex main
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
```

The compiled manuscript is `main.pdf`. The paper export scripts write tables and figures into the local manuscript workspace and expect the original experiment directory layout.

## Code style

The Python code follows the Boltz checkout's Ruff formatting and import conventions. Use NumPy-style docstrings for interfaces that need to document array shapes or return values.

```bash
python -m pip install -e '.[lint]'
ruff format boltz_probing
ruff check boltz_probing
```
