# Learning What Matters in FHIR Graph Generation for Synthetic Patient Trajectories

Project page: **https://mibah.github.io/fhir-graph-generation/**

## Code

Code for the paper (Bahn et al., IEEE Access 2026, DOI 10.1109/ACCESS.2026.3730637).
This is the code that was used during the review phases of the paper. The most recent version is available in this repository.
The `src/` layout is kept so that the imports (`from src.… import …`) resolve with this folder as the project root.

### Structure

| Location | Content |
|---|---|
| `src/nn_models/` | Neural models. `GVAE_*.py` are the variational graph autoencoder variants (graph encoder, recurrent decoder, hazard-based termination). The ending of a file name is the name of the variant, for example `..._retrieval` (retrieval-based code prediction), `..._skip` (latent skip connections), `..._retrieval_skip` (both), `..._no_edge_clean` (dual-stream decoder), `..._plain` (plain recurrent baseline), `..._plain_temporal` and `..._plain_ft` (temporal ablations), `GVAE_sequence_dual_stream_clean.py` (sequence-encoder ablation). The remaining files are shared components (classifier heads, routing, baselines) |
| `src/paris_pyg_*.py` | Training scripts. The ending of a file name corresponds to the model variant it trains, as in `src/nn_models/` |
| `src/paper_model_evaluation.py` | Loads a trained variant and runs the generation evaluation |
| `src/evaluation/` | Evaluation of trained models: sequence generation metrics, code imputation (one script per variant), cohort classification and onset prediction (Table 10) |
| `src/analysis/` | Analyses of the data and the latent space: entropy and code-frequency structure (Table 3, Fig. 1), mutual information (Table 6), learnability and stability (Table 7), retention (Table 8), generation result aggregation (Tables 4 and 5, Fig. 2), and the runner `run_PAPER_analyses_submission.py` |
| `src/utils/` | Data loading and graph construction, vocabulary and code mapping, generation and export of synthetic patients, statistics, pattern reproduction analysis (Fig. 3), checkpoint handling |
| `src/preprocess_filter_vocabulary.py`, `src/vocabulary_filter.py` | Vocabulary filtering |
| `src/configurations/` | Configuration classes and the YAML configuration |
| `fhir_metrics/` | Hospital-wide code statistics from the FHIR database (Table 3, Fig. 1) |

TSTR (Table 10): there is no separate script. The classifiers on the synthetic data are the same scripts as for the real-data side in `src/evaluation/`, run with `DATA_PATH` set to the generated patients and the parameters adjusted by hand.

## Paper

Published in *IEEE Access*: <https://ieeexplore.ieee.org/document/11679102>
(DOI: [10.1109/ACCESS.2026.3730637](https://doi.org/10.1109/ACCESS.2026.3730637))

## Citation

If you use this work, please cite:

```bibtex
@article{bahn2026learning,
  title   = {Learning What Matters in {FHIR} Graph Generation for Synthetic Patient Trajectories},
  author  = {Bahn, Mikel and Eryilmaz, Bahadir and Sch{\"a}fer, Henning and Idrissi-Yaghir, Ahmad and Albahri, Mohamed and Hartmann, Kamyar and Borys, Katarzyna and Hosch, Ren{\'e} and Lodde, Georg and Livingstone, Elisabeth and Friedrich, Christoph M. and Nensa, Felix},
  journal = {IEEE Access},
  volume  = {14},
  pages   = {139397--139417},
  year    = {2026},
  doi     = {10.1109/ACCESS.2026.3730637}
}
```

## License

MIT, see [LICENSE](LICENSE).
