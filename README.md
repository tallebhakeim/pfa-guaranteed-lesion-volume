# pfa-guaranteed-lesion-volume

Code of the article

> H. Talleb, "Guaranteed bounds on the lesion volume in finite element models of cardiac pulsed field ablation", manuscript submitted for publication.

The model is the axisymmetric electroquasistatic problem of a focal pulsed field ablation catheter in contact with the
myocardium, with a conductivity that increases with the electric field. The code computes an upper and a lower bound of
the energy of the continuous model, and from them an interval that is guaranteed to contain the lesion volume
(tissue volume where the field exceeds a lethal threshold). The local terms of the gap between the two bounds drive
an adaptive mesh refinement.

## Requirements

Python 3.9 or later, and `pip install -r requirements.txt` (numpy, scipy, gmsh, pyamg, matplotlib).
The results of the article were computed with numpy 2.0.2, scipy 1.13.1, gmsh 4.15.2, pyamg 5.3.0.

## Quick check (about one minute)

```
python3 verify.py
```

It solves the first mesh level of the reference case, of the linear case and of one oesophagus case, checks that the
lower bound is below the upper bound, that the local terms are non-negative and sum to the gap, and compares the
bounds with the stored results.

## Reproducing the article (about 4 h 30 on a workstation, 16 GB of memory)

```
python3 validation_porcine.py 1500000 400000   # comparison with published porcine lesions, 19 / 22 / 25 A (Table 4, Figs. 5 and 6)
python3 article_runs.py all                    # reference adaptive run, uniform refinement, linear case, flat-top electrode
python3 oesophagus_runs.py all                 # oesophageal wall behind the atrial wall, 15 cases (Table 5, Fig. 7), about 3 h
python3 extract_numbers.py                     # secondary numbers quoted in the text -> results/extra.json
python3 make_figures.py                        # Figures 1 to 7 -> figures/
```

`article_runs.py` writes the field files `article_ref_fields.npz` and `article_hemi_fields.npz` (about 400 MB each,
not stored in the repository); `extract_numbers.py` and Figure 1 need them.

## Files

| File | Content |
|---|---|
| `poc_pfa_v2.py` | solver: conductivity law and safe tables of the energy densities, gmsh mesh, primal P1 solution, dual solution by a stream function, bounds, guaranteed volume interval, local indicators, adaptive loop, CG + algebraic multigrid |
| `validation_porcine.py` | current-driven runs and comparison with the measurements of Verma et al. (2023) and Miklavčič et al. (2024) |
| `article_runs.py` | reference, uniform, linear and flat-top runs of the article |
| `oesophagus_runs.py` | layered atrial geometry (atrial wall, fat, oesophageal wall) and guaranteed upper bound of the exposed volume of the oesophageal wall |
| `oesophagus_runs/res_*.json`, `results/oesophagus_results.json` | stored results of the 15 oesophagus cases (every mesh level) and their finest levels |
| `extract_numbers.py`, `make_figures.py` | secondary numbers and figures |
| `verify.py` | quick check |
| `article_*_results.json`, `validation_porcine_results.json` | stored results of the article (every mesh level) |
| `article_*_mesh30k.npz` | mesh and local indicators at an intermediate level (Figure 3) |
| `*_log.txt`, `validation_porcine_table.txt` | logs of the runs |

The comments inside the Python files are in French.

The animal measurements used for the comparison are the published values of
Verma et al., J. Cardiovasc. Electrophysiol. 34 (2023) 99-107, https://doi.org/10.1111/jce.15734, and
Miklavčič et al., Sci. Rep. 14 (2024) 32063, https://doi.org/10.1038/s41598-024-83683-y.
The wall thicknesses of the oesophagus case are those of Lemola et al., Circulation 110 (2004) 3655-3660,
https://doi.org/10.1161/01.CIR.0000149714.31471.FD.

Version 1.1.0 adds the oesophagus case (`oesophagus_runs.py`, its stored results and Figure 7); the solver and the
results of version 1.0.0 are unchanged.

## Citation

Code (all versions): https://doi.org/10.5281/zenodo.24128342

This version (1.1.0): https://doi.org/10.5281/zenodo.25787257

## Licence

MIT (see `LICENSE`).
