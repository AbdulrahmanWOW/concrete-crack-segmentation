# Notebooks

Notebooks are for image analysis and for presenting results; all code they use is
imported from `src/`.

- `01_image_analysis.ipynb`: the consolidated M2 image analysis. It re-measures the
  development split, gathers the study results and ends with the **findings → design
  decisions** table the pipelines build on. Runs top to bottom in about a minute once the
  dataset is organised (`data/README.md`).
- `01a_stats.ipynb` (Fares), `01b_noise_spectrum.ipynb` (Fatma), `01c_gt_check.ipynb`
  (Nour): the detailed per-member analyses that `01_image_analysis.ipynb` summarises.
  Hazem's resolution and gray-level study is run by `python -m src.baselines`.
- `02_results.ipynb`: final results

Clear all outputs before committing.
