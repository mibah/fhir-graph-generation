from __future__ import annotations

import argparse
import os
import random
import shutil
import sys
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import torch
import wandb
from torch_geometric.loader import DataLoader

CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.configurations.configurator import Configurator
from src.nn_models.GVAE_sequence_dual_stream_clean import (
    ConditionalVGAE,
    SequentialCodeSetEncoder,
)
from src.utils.model_checkpoint_manager import ModelCheckpointManager
from src.utils.pyg_loader import HeteroJSONDataset
from utils.generation_utils import analyze_dataset, visualize_generated_vs_real


EXPERIMENT = {
    "config_path": "/Users/mibahn/PycharmProjects/graph-learning/src/configurations/sup_graph_gat_config.yaml",
    "config_name": "sup_graph_gat_config.yaml",
    "in_channels": 64,
    "latent_dim": 256,
    "context_dim": 3,
    "learning_rate": 0.01,
    "batch_size": 15,
    "epochs": 250,
    "train_fraction": 0.8,
    "kl_cycles": 4,
    "kl_ratio": 0.5,
    "kl_start": 0.0,
    "kl_stop": 0.005,
    "lambda_prior": 5.0,
    "validation_interval": 5,
    "checkpoint_window": 4,
    "seed": 42,
    "fixed_vocab_path": "shared_vocab.json",
    "checkpoint_prefix": "loss_experi_sequence_dual_stream",
    "wandb_suffix": "_sequence_dual_stream",
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def count_parameters(module: torch.nn.Module) -> int:
    return sum(parameter.numel() for parameter in module.parameters() if parameter.requires_grad)


def build_dataset(main_context: dict[str, Any], in_channels: int) -> tuple[HeteroJSONDataset, dict[str, Any]]:
    processed_dir = os.path.join(main_context["data_file_path"], "processed")
    shutil.rmtree(processed_dir, ignore_errors=True)

    data_meta = analyze_dataset(os.path.join(main_context["data_file_path"], "raw"))

    dataset = HeteroJSONDataset(
        root=main_context["data_file_path"],
        label_codes=main_context["icd_codes"],
        context_drop=main_context["context_drop"],
        super_node=False,
        embedding_type=main_context["embedding_type"],
        encounter_dicts=data_meta["patient_encounter_dict"],
        use_svd_embeddings=True,
        init_feature_dim=in_channels,
        embedding_mode="gnn",
        fixed_vocab_path=EXPERIMENT["fixed_vocab_path"],
    )
    return dataset, data_meta


def build_loaders(dataset: HeteroJSONDataset) -> tuple[DataLoader, DataLoader, DataLoader]:
    n_patients = len(dataset)
    cutoff = int(np.quantile(np.arange(n_patients), EXPERIMENT["train_fraction"]))

    train_dataset = dataset[:cutoff]
    test_dataset = dataset[cutoff:]

    print(f"Patients: total={n_patients}, train={len(train_dataset)}, test={len(test_dataset)}")

    train_loader = DataLoader(
        train_dataset,
        batch_size=EXPERIMENT["batch_size"],
        shuffle=True,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=EXPERIMENT["batch_size"],
        shuffle=True,
    )
    eval_loader = DataLoader(train_dataset, batch_size=1, shuffle=False)
    return train_loader, test_loader, eval_loader


def evaluate_loss(
    model: ConditionalVGAE,
    loader: DataLoader,
    dataset: HeteroJSONDataset,
    device: torch.device,
    context: torch.Tensor | None,
) -> float:
    total_loss = 0.0
    total_graphs = 0

    for data in loader:
        batch_size = data.num_graphs
        data = data.to(device)
        test_loss = model.test_step(data, context, dataset=dataset)
        total_loss += test_loss * batch_size
        total_graphs += batch_size

    if total_graphs == 0:
        raise RuntimeError("Validation loader is empty")
    return total_loss / total_graphs


def main(params: dict[str, Any] | None = None, resume_from_checkpoint: bool = False) -> None:
    set_seed(EXPERIMENT["seed"])
    warnings.filterwarnings(
        "ignore",
        message="resource_tracker: There appear to be",
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"PyTorch: {torch.__version__}")
    print(f"Device: {device}")

    configurator = Configurator()
    configurator.get_config(EXPERIMENT["config_path"], EXPERIMENT["config_name"])
    main_context = configurator.get_main_context(params)

    wandb_enabled = bool(main_context.get("use_wandb", False))
    run_name = f"{main_context['wandb_run_name']}{EXPERIMENT['wandb_suffix']}"

    if wandb_enabled:
        wandb.init(
            project=main_context["wandb_project"],
            name=(
                f"{run_name}_fold:{main_context['fold_idx']}"
                f"_label:{main_context['graph_label_key']}"
            ),
            group=main_context["group_name"],
            config=EXPERIMENT,
        )

    dataset, data_meta = build_dataset(main_context, EXPERIMENT["in_channels"])
    train_loader, test_loader, eval_loader = build_loaders(dataset)

    classes = dataset.total_labels
    largest_encounter_size = data_meta["largest_encounter_size"]

    encoder = SequentialCodeSetEncoder(
        in_channels=EXPERIMENT["in_channels"],
        out_channels=EXPERIMENT["latent_dim"],
        context_dim=EXPERIMENT["context_dim"],
        num_labels=classes,
    ).to(device)

    model = ConditionalVGAE(
        encoder=encoder,
        in_channels=EXPERIMENT["in_channels"],
        latent_dim=EXPERIMENT["latent_dim"],
        classes=classes,
        largest_encounter_size=largest_encounter_size,
    ).to(device)
    model.gradient_tracking_enabled = True

    print(f"Encoder parameters: {count_parameters(model.encoder):,}")
    print(f"Total parameters:   {count_parameters(model):,}")

    checkpoint_dir = (
        f"checkpoints/{EXPERIMENT['checkpoint_prefix']}_{run_name}_some_smaller_data"
    )
    os.makedirs(checkpoint_dir, exist_ok=True)

    model_config = {
        "encoder_type": "sequential_code_set",
        "in_channels": EXPERIMENT["in_channels"],
        "latent_dim": EXPERIMENT["latent_dim"],
        "context_dim": EXPERIMENT["context_dim"],
        "classes": classes,
        "largest_encounter_size": largest_encounter_size,
    }
    checkpoint_manager = ModelCheckpointManager(
        checkpoint_dir=checkpoint_dir,
        window_size=EXPERIMENT["checkpoint_window"],
        model_config=model_config,
    )

    context = torch.randn(EXPERIMENT["context_dim"], device=device)

    if resume_from_checkpoint:
        print("\n" + "=" * 60)
        print("RESUMING FROM BEST SEQUENTIAL-ENCODER CHECKPOINT")
        print("=" * 60 + "\n")
        model = checkpoint_manager.load_best(model, trained=True)
    else:
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=EXPERIMENT["learning_rate"],
        )
        beta_schedule = model.make_beta_schedule(
            n_iter=EXPERIMENT["epochs"],
            n_cycle=EXPERIMENT["kl_cycles"],
            ratio=EXPERIMENT["kl_ratio"],
            start=EXPERIMENT["kl_start"],
            stop=EXPERIMENT["kl_stop"],
            mode="cyclic",
        )

        for epoch in range(EXPERIMENT["epochs"]):
            beta = float(beta_schedule[epoch])
            model.set_epoch(epoch)

            if epoch % 5 == 0:
                print(f"Beta at epoch {epoch}: {beta:.4f}")

            train_loss, kl_loss, feature_loss = model.train_step_pyg(
                optimizer=optimizer,
                context=None,
                step_counter=1,
                batches=train_loader,
                beta=beta,
                lambda_prior=EXPERIMENT["lambda_prior"],
                dataset=dataset,
                device=device,
            )

            print(
                f"Epoch {epoch + 1:03d} | loss={train_loss:.4f} | "
                f"KL={float(kl_loss):.4f} | feature={float(feature_loss):.4f}"
            )

            if wandb_enabled:
                wandb.log(
                    {
                        "epoch": epoch + 1,
                        "beta": beta,
                        "loss_epoch": train_loss,
                        "kl_loss_epoch": float(kl_loss),
                        "feature_loss_epoch": float(feature_loss),
                    }
                )

            if epoch % EXPERIMENT["validation_interval"] == 0:
                avg_loss = evaluate_loss(model, test_loader, dataset, device, context)
                print(f"Epoch {epoch:03d} | validation average loss={avg_loss:.4f}")

                if wandb_enabled:
                    wandb.log({"test_avg_loss": avg_loss})

                checkpoint_manager.save_epoch(model, epoch, avg_loss, kl_loss)

        model = checkpoint_manager.load_best(model)

    data_list = [data for data in eval_loader]
    visualize_generated_vs_real(
        model,
        data_list,
        [],
        dataset,
        num_graphs=4,
        random_sample=False,
        last_flag=False,
    )

    if wandb_enabled:
        wandb.finish()

    print("done")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Load the best existing sequential-encoder checkpoint and skip training.",
    )
    args = parser.parse_args()
    main(resume_from_checkpoint=args.resume)

