from __future__ import annotations

import contextlib
import csv
import json
import os
import random
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch_geometric.loader import DataLoader
from tqdm import tqdm


SCRIPT_PATH = Path(__file__).resolve()

def _find_repo_root() -> Path:
    candidates = []
    for start in (SCRIPT_PATH.parent, Path.cwd().resolve()):
        candidates.append(start)
        candidates.extend(start.parents)

    seen = set()
    for candidate in candidates:
        candidate = candidate.resolve()
        if candidate in seen:
            continue
        seen.add(candidate)
        if (candidate / "src" / "configurations" / "sup_graph_gat_config.yaml").exists():
            return candidate

    raise FileNotFoundError(
        "Could not locate the repository root. Expected to find "
        "src/configurations/sup_graph_gat_config.yaml above either the script "
        f"location ({SCRIPT_PATH}) or the working directory ({Path.cwd()})."
    )


REPO_ROOT = _find_repo_root()
SRC_ROOT = REPO_ROOT / "src"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.configurations.configurator import Configurator
from src.nn_models.GVAE_sequence_dual_stream_clean import (
    ConditionalVGAE,
    SequentialCodeSetEncoder,
)
from src.utils.collect_model_stats import collect_and_save_model_stats
from src.utils.generation_utils import analyze_dataset
from src.utils.pyg_loader import HeteroJSONDataset


SEED = 42
MODEL_NAME = "sequence_dual_stream"
TRAIN_FRACTION = 0.8
BATCH_SIZE = 1
MAX_VISITS = 50
TOP_N = 20
FORCE_FRESH_PROCESSING = True
QUIET_MODEL_GENERATION = True

CONFIG_YAML = SRC_ROOT / "configurations" / "sup_graph_gat_config.yaml"
CONFIG_NAME = "sup_graph_gat_config.yaml"
CHECKPOINT_DIR_NAME = (
    "loss_experi_sequence_dual_stream_sup_graph_gat_read_"
    "sequence_dual_stream_some_smaller_data"
)
CHECKPOINT_GLOB = "*sequence_dual_stream*some_smaller_data*"
OUTPUT_ROOT = SRC_ROOT / "eval_results"

GRAPH_DUAL_STREAM_PAPER = {
    "Model": "Graph Dual Stream",
    "r_diag": 0.8894,
    "r_proc": 0.9203,
    "KL_diag": 4.4939,
    "KL_proc": 1.7436,
    "KL_all": 2.5090,
    "W_len": 0.7857,
    "KL_len": 0.0612,
    "Mean_real": 13.9519,
    "Mean_gen": 14.4108,
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def find_shared_vocab() -> Path:
    candidates = [
        REPO_ROOT / "shared_vocab.json",
        SRC_ROOT / "shared_vocab.json",
        SCRIPT_PATH.parent / "shared_vocab.json",
        Path.cwd() / "shared_vocab.json",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    raise FileNotFoundError(
        "shared_vocab.json was not found. Checked:\n  "
        + "\n  ".join(str(path) for path in candidates)
    )


def find_checkpoint_dir() -> Path:
    root = SRC_ROOT / "checkpoints"

    exact = root / CHECKPOINT_DIR_NAME
    if (exact / "best_model.pt").exists() and (
        exact / "best_model_config.json"
    ).exists():
        return exact

    candidates = [
        path
        for path in root.glob(CHECKPOINT_GLOB)
        if path.is_dir()
        and (path / "best_model.pt").exists()
        and (path / "best_model_config.json").exists()
    ]
    if not candidates:
        discovered = sorted(path.name for path in root.glob("*sequence_dual_stream*") if path.is_dir())
        raise FileNotFoundError(
            f"No usable Sequence Dual Stream checkpoint found below {root}\n"
            f"Expected exact folder: {CHECKPOINT_DIR_NAME}\n"
            f"Fallback pattern: {CHECKPOINT_GLOB}\n"
            f"Sequence-like folders found: {discovered}"
        )
    return max(candidates, key=lambda path: path.stat().st_mtime)


def load_dataset() -> tuple[HeteroJSONDataset, dict[str, Any]]:
    configurator = Configurator()
    configurator.get_config(str(CONFIG_YAML), CONFIG_NAME)
    main_context = configurator.get_main_context(None)
    data_path = Path(main_context["data_file_path"])

    print(f"Data path: {data_path}")
    if FORCE_FRESH_PROCESSING:
        processed_dir = data_path / "processed"
        if processed_dir.exists():
            shutil.rmtree(processed_dir)
            print(f"Deleted processed cache: {processed_dir}")

    data_meta = analyze_dataset(str(data_path / "raw"))
    vocab_path = find_shared_vocab()
    print(f"Fixed vocabulary: {vocab_path}")

    dataset = HeteroJSONDataset(
        root=str(data_path),
        label_codes=main_context["icd_codes"],
        context_drop=main_context["context_drop"],
        super_node=False,
        embedding_type=main_context["embedding_type"],
        encounter_dicts=data_meta["patient_encounter_dict"],
        use_svd_embeddings=True,
        init_feature_dim=64,
        embedding_mode="gnn",
        fixed_vocab_path=str(vocab_path),
    )

    if not getattr(dataset, "meta", None):
        dataset.meta = torch.load(Path(dataset.processed_dir) / "meta.pt")

    if not getattr(dataset, "id_to_labels_map", None):
        raise RuntimeError(
            "dataset.id_to_labels_map is missing after processing. "
            "Check that shared_vocab.json is the same file used for training."
        )

    print(
        f"Dataset ready: {len(dataset)} patients, "
        f"{len(dataset.id_to_labels_map)} labels"
    )
    return dataset, data_meta


def load_model(
    checkpoint_dir: Path,
    dataset: HeteroJSONDataset,
    device: torch.device,
) -> ConditionalVGAE:
    config_path = checkpoint_dir / "best_model_config.json"
    checkpoint_path = checkpoint_dir / "best_model.pt"

    with config_path.open() as handle:
        model_cfg = json.load(handle)

    if int(model_cfg["classes"]) != int(dataset.total_labels):
        raise RuntimeError(
            "Vocabulary/checkpoint mismatch: "
            f"checkpoint classes={model_cfg['classes']}, "
            f"dataset labels={dataset.total_labels}."
        )

    encoder = SequentialCodeSetEncoder(
        in_channels=model_cfg["in_channels"],
        out_channels=model_cfg["latent_dim"],
        context_dim=model_cfg["context_dim"],
        num_labels=model_cfg["classes"],
    ).to(device)

    model = ConditionalVGAE(
        encoder=encoder,
        in_channels=model_cfg["in_channels"],
        latent_dim=model_cfg["latent_dim"],
        classes=model_cfg["classes"],
        largest_encounter_size=model_cfg["largest_encounter_size"],
    ).to(device)

    state = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state)
    model.eval()

    print(f"Checkpoint: {checkpoint_dir}")
    print(f"Loaded model on: {device}")
    return model


def paper_eval_data(dataset: HeteroJSONDataset) -> list[Any]:
    n = len(dataset)
    cutoff = int(np.quantile(np.arange(n), TRAIN_FRACTION))
    eval_dataset = dataset[:cutoff]
    loader = DataLoader(eval_dataset, batch_size=BATCH_SIZE, shuffle=False)
    batches = list(loader)
    print(
        f"Paper evaluation cohort: first 80% = {len(eval_dataset)} patients "
        f"(cutoff={cutoff}, total={n})"
    )
    return batches


def generate_all(
    model: ConditionalVGAE,
    data_list: list[Any],
    dataset: HeteroJSONDataset,
) -> list[Any]:
    generated = []
    devnull = open(os.devnull, "w")
    try:
        for batch in tqdm(data_list, desc="Generating paper-evaluation trajectories"):
            if QUIET_MODEL_GENERATION:
                with contextlib.redirect_stdout(devnull):
                    output = model.generate_sequence(
                        batch,
                        [],
                        random_sample=False,
                        dataset=dataset,
                        max_encounters=MAX_VISITS,
                    )
            else:
                output = model.generate_sequence(
                    batch,
                    [],
                    random_sample=False,
                    dataset=dataset,
                    max_encounters=MAX_VISITS,
                )
            generated.append(output)
    finally:
        devnull.close()
    return generated


def load_json(path: Path) -> dict[str, Any]:
    with path.open() as handle:
        return json.load(handle)


def frequency_correlation(payload: dict[str, Any], top_n: int = 20) -> float:
    labels = payload["metrics"]["top_real"][:top_n]
    real = np.asarray([payload["real"].get(label, 0) for label in labels], dtype=float)
    generated = np.asarray(
        [payload["gen"].get(label, 0) for label in labels], dtype=float
    )
    if real.std() < 1e-9 or generated.std() < 1e-9:
        return float("nan")
    return float(np.corrcoef(real, generated)[0, 1])


def global_kl(payload: dict[str, Any]) -> float:
    real = payload["real"]
    generated = payload["gen"]
    labels = set(real) | set(generated)
    total_real = sum(item["total_occurrences"] for item in real.values()) or 1
    total_generated = (
        sum(item["total_occurrences"] for item in generated.values()) or 1
    )
    eps = 1e-10

    value = 0.0
    for label in labels:
        p = real.get(label, {}).get("total_occurrences", 0) / total_real + eps
        q = (
            generated.get(label, {}).get("total_occurrences", 0)
            / total_generated
            + eps
        )
        value += p * np.log(p / q)
    return float(value)


def extract_paper_metrics(model_dir: Path) -> dict[str, float | str]:
    summary = load_json(model_dir / "summary.json")
    visits = load_json(model_dir / "visit_lengths.json")
    conditions = load_json(model_dir / "condition_counts.json")
    procedures = load_json(model_dir / "procedure_counts.json")
    global_dist = load_json(model_dir / "global_code_dist.json")

    metrics = {
        "Model": "Sequence Dual Stream",
        "r_diag": frequency_correlation(conditions, TOP_N),
        "r_proc": frequency_correlation(procedures, TOP_N),
        "KL_diag": float(summary["kl_condition_all"]),
        "KL_proc": float(summary["kl_procedure_all"]),
        "KL_all": global_kl(global_dist),
        "W_len": float(visits["metrics"]["wasserstein"]),
        "KL_len": float(visits["metrics"]["kl_length"]),
        "Mean_real": float(visits["metrics"]["mean_real"]),
        "Mean_gen": float(visits["metrics"]["mean_gen"]),
    }
    return metrics


def print_metrics(metrics: dict[str, float | str]) -> None:
    print("\n" + "=" * 86)
    print("SEQUENCE DUAL STREAM — PAPER METRICS")
    print("=" * 86)
    print(
        f"r(D)={metrics['r_diag']:.4f}   r(P)={metrics['r_proc']:.4f}   "
        f"KL(D)={metrics['KL_diag']:.4f}   KL(P)={metrics['KL_proc']:.4f}   "
        f"KL(Sigma)={metrics['KL_all']:.4f}"
    )
    print(
        f"W_l={metrics['W_len']:.4f}   KL_l={metrics['KL_len']:.4f}   "
        f"T_real={metrics['Mean_real']:.4f}   T_gen={metrics['Mean_gen']:.4f}"
    )
    print("=" * 86)


def write_comparison(
    sequence_metrics: dict[str, float | str],
    output_dir: Path,
) -> None:
    rows = [GRAPH_DUAL_STREAM_PAPER, sequence_metrics]
    columns = [
        "Model",
        "r_diag",
        "r_proc",
        "KL_diag",
        "KL_proc",
        "KL_all",
        "W_len",
        "KL_len",
        "Mean_real",
        "Mean_gen",
    ]

    output_dir.mkdir(parents=True, exist_ok=True)

    with (output_dir / "paper_metrics.json").open("w") as handle:
        json.dump(sequence_metrics, handle, indent=2)

    with (output_dir / "graph_vs_sequence_comparison.csv").open(
        "w", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)

    latex_lines = [
        r"\begin{tabular}{lrrrrrrrrr}",
        r"\toprule",
        (
            r"Model & $r(D)$ & $r(P)$ & KL$(D)$ & KL$(P)$ & KL$(\Sigma)$ "
            r"& $W_\ell$ & KL$_\ell$ & $\bar T_{real}$ & $\bar T_{gen}$ \\"
        ),
        r"\midrule",
    ]
    for row in rows:
        latex_lines.append(
            f"{row['Model']} & {row['r_diag']:.4f} & {row['r_proc']:.4f} & "
            f"{row['KL_diag']:.4f} & {row['KL_proc']:.4f} & "
            f"{row['KL_all']:.4f} & {row['W_len']:.4f} & "
            f"{row['KL_len']:.4f} & {row['Mean_real']:.4f} & "
            f"{row['Mean_gen']:.4f} \\\\"
        )
    latex_lines.extend([r"\bottomrule", r"\end{tabular}"])

    with (output_dir / "graph_vs_sequence_comparison.tex").open("w") as handle:
        handle.write("\n".join(latex_lines) + "\n")

    print(f"\nSaved comparison files in: {output_dir}")
    print("  - paper_metrics.json")
    print("  - graph_vs_sequence_comparison.csv")
    print("  - graph_vs_sequence_comparison.tex")


def main() -> None:
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 86)
    print("SEQUENCE DUAL STREAM — ORIGINAL PAPER EVALUATION")
    print("=" * 86)
    print(f"Repository: {REPO_ROOT}")
    print(f"Device: {device}")

    checkpoint_dir = find_checkpoint_dir()
    dataset, _ = load_dataset()
    model = load_model(checkpoint_dir, dataset, device)
    data_list = paper_eval_data(dataset)

    generated_graphs = generate_all(model, data_list, dataset)

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    print("\nCollecting the same statistics used by the paper...")
    collect_and_save_model_stats(
        model_name=MODEL_NAME,
        data_list=data_list,
        generated_graphs_seq_all=generated_graphs,
        dataset=dataset,
        output_dir=str(OUTPUT_ROOT),
        max_visits=MAX_VISITS,
        top_n=TOP_N,
    )

    model_dir = OUTPUT_ROOT / MODEL_NAME
    required = [
        model_dir / "summary.json",
        model_dir / "visit_lengths.json",
        model_dir / "condition_counts.json",
        model_dir / "procedure_counts.json",
        model_dir / "global_code_dist.json",
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise RuntimeError(
            "collect_and_save_model_stats finished, but expected files are missing:\n  "
            + "\n  ".join(missing)
        )

    sequence_metrics = extract_paper_metrics(model_dir)
    print_metrics(sequence_metrics)
    write_comparison(sequence_metrics, model_dir)

    print("\nDone. No Graph Dual Stream rerun was performed.")


if __name__ == "__main__":
    main()
