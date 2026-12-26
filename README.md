<div align="center">

# Learning What Matters in FHIR Graph Generation for Synthetic Patient Trajectories

**Mikel Bahn, Bahadir Eryilmaz, Henning Schäfer, Ahmad Idrissi-Yaghir, Mohamed Albahri, Kamyar Hartmann, Katarzyna Borys, René Hosch, Georg Lodde, Elisabeth Livingstone, Christoph M. Friedrich, Felix Nensa**

*IEEE Access, vol. 14, 2026*

[![Paper](https://img.shields.io/badge/Paper-IEEE%20Access-00629B)](https://ieeexplore.ieee.org/document/11679102)
[![Project page](https://img.shields.io/badge/Project%20page-online-2ea44f)](https://mibah.github.io/fhir-graph-generation/)
[![DOI](https://img.shields.io/badge/DOI-10.1109%2FACCESS.2026.3730637-blue)](https://doi.org/10.1109/ACCESS.2026.3730637)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

</div>

> **Rare codes are learned when they recur in a pattern, not just when they are frequent.**
> We generate synthetic longitudinal patient records as FHIR graphs: encounters linked to diagnoses and procedures, exactly as the clinical record references them. A variational graph autoencoder with a dual-stream decoder learns them. What it reproduces depends on structure: codes that recur, follow each other and appear in consistent contexts are learned; isolated events are not.

The interactive version, with the model explorer and charts, is on the **[project page](https://mibah.github.io/fhir-graph-generation/)**.

## At a glance

| | |
|---|---|
| **3,231** | melanoma patients |
| **52,905** | encounters |
| **942** | ICD-10-GM and OPS codes |
| **1998–2026** | University Hospital Essen |

Each patient is a directed graph. Encounter nodes form a temporal backbone, every encounter connects to its conditions and procedures in a star, and a terminal node marks the end. The relations come from typed FHIR references, so they are observed, not inferred.

## Model

```mermaid
flowchart LR
    G["Patient graph<br/>(FHIR references)"] --> E["Graph attention<br/>2 layers, 4 heads"]
    E --> P["Encounter pooling<br/>+ trajectory GRU"]
    P --> Z(("Latent z<br/>d = 256"))
    Z --> S["Structure stream<br/>codes per encounter"]
    Z --> H["Hazard stream<br/>p_end(t): stop or continue"]
```

The decoder separates *when to stop* from *what to generate*. Variants compared in the paper: **Baseline**, **Dual stream**, **+ Skip** (z re-injected every 5 steps), **+ Retrieval** (InfoNCE over code embeddings instead of a dense classifier) and **Skip + retrieval**.

Objective: `L = L_haz + L_code + β·KL(q(z|G) ‖ p(z))`

## Three bottlenecks

| | Problem | Remedy |
|---|---|---|
| **Data** | Power laws and redundant hierarchies dilute the signal. Even 1.78M hospital encounters leave 29.4% of codes in five encounters or fewer. | Prune code hierarchies, restrict to a disease cohort |
| **Architecture** | A whole trajectory is pooled into one latent vector. Too much capacity memorises patients, too little blurs them. | Constrained encoder |
| **Training** | If z only initialises the decoder, its influence thins out over dozens of encounters. | Skip connections, direct latent access |

## Sneak peek at the results

- **Stopping is its own problem.** Without an explicit hazard the decoder runs every trajectory to the 50-encounter limit. A separate, position-aware hazard stream puts generated lengths within about one encounter of the real mean.
- **Frequency is not the whole story.** Frequency correlates with how much a code is encoded in z (r = 0.78), but sequential dependency, recurrence and temporal spread stay significant after controlling for it.
- **Skip connections turn the pooling bottleneck into an amplifier.** In the baseline, 84% of codes lose most of their signal in pooling. With skip connections, median retention rises to 2.96 and 74% of codes gain separability.
- **Retrieval recovers masked codes best**, including rare ones. It is the only variant that beats both naive baselines on all three imputation tasks.
- **Synthetic patients train real classifiers.** Trained only on synthetic patients and tested on real ones, a classifier separates metastatic from excision-only patients with AUC 0.71, against 0.78 when trained on real data. For predicting the onset of OPS 3-82, the gap disappears.
- **The model learns processes, not people.** Recurrence rates of real and generated codes correlate at r = 0.669. Melanoma diagnoses, metastasis codes and regular CT or MRI follow-up reappear at the right rhythm; acute, episodic codes do not.

## Takeaways

1. **Structure decides learnability.** Codes with similar base rates can be learned very differently.
2. **Preprocessing sets the regime.** Pruning hierarchies and filtering to a disease cohort cut tail codes from 29.4% hospital-wide to 11.8%.
3. **Different parts fix different things.** Retrieval improves local code prediction, skip connections improve how patient information flows through long sequences. They do not simply add up.
4. **High correlation can hide weak fidelity.** Top-code correlations mostly reflect population statistics. Length fidelity, retention and imputation show what is patient-specific.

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
