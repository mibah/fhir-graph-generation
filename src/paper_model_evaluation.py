import os
import sys
import shutil
import warnings
import importlib

import torch
import numpy as np
from torch_geometric.loader import DataLoader

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, ".."))
sys.path.append(project_root)

from src.configurations.configurator import Configurator
from src.configurations.hetero_graph_config import hetero_graph_config
from src.utils.pyg_loader import HeteroJSONDataset
from src.utils.model_checkpoint_manager import ModelCheckpointManager
from utils.generation_utils import analyze_dataset, visualize_generated_vs_real

os.environ["TORCH"] = torch.__version__
print(torch.__version__)

device = "cuda" if torch.cuda.is_available() else "cpu"
warnings.filterwarnings(
    "ignore",
    message="resource_tracker: There appear to be"
)

MODEL_SPECS = {
    "loss_skip": {
        "encoder_module": "src.nn_models.GVAE_paris_experi_loss_skip",
        "encoder_class": "VariationalGCNEncoder",
        "model_type": "conditional_vgae",
        "model_class": "ConditionalVGAE",
        "checkpoint_dir_fn": lambda main_context: f"checkpoints/skip_experi_{main_context['wandb_run_name']}",
        "train_loader_batch_size": 32,
        "print_gradient_artifacts": True,
    },
    "loss_no_edge_clean": {
        "encoder_module": "src.nn_models.GVAE_paris_experi_loss_no_edge_clean_end",
        "encoder_class": "VariationalGCNEncoder",
        "model_type": "conditional_vgae",
        "model_class": "ConditionalVGAE",
        "checkpoint_dir_fn": lambda main_context: f"checkpoints/loss_experi_no_edge_clean_end{main_context['wandb_run_name']}",
        "train_loader_batch_size": 15,
        "print_gradient_artifacts": False,
    },
    "loss_no_edge_optimized_for_z": {
        "encoder_module": "src.nn_models.GVAE_paris_experi_loss_no_edge_optimized_for_z",
        "encoder_class": "VariationalGCNEncoder",
        "model_type": "conditional_vgae",
        "model_class": "ConditionalVGAE",
        "checkpoint_dir_fn": lambda main_context: f"checkpoints/loss_experi_no_edge_optimized_for_z{main_context['wandb_run_name']}",
        "train_loader_batch_size": 15,
        "print_gradient_artifacts": False,
    },
    "retrieval": {
        "encoder_module": "src.nn_models.GVAE_paris_experi",
        "encoder_class": "VariationalGCNEncoder",
        "model_type": "retrieval",
        "retrieval_builder_module": "src.nn_models.GVAE_paris_experi_retrieval",
        "retrieval_builder_name": "build_retrieval_model",
        "checkpoint_dir_fn": lambda main_context: f"checkpoints/loss_experi_retrieval_{main_context['wandb_run_name']}",
        "train_loader_batch_size": 15,
        "print_gradient_artifacts": True,
        "embedding_dim": 768,
        "temperature": 0.07,
        "retrieval_weight": 100.0,
    },
}


def _load_attr(module_name: str, attr_name: str):
    module = importlib.import_module(module_name)
    return getattr(module, attr_name)


def _build_dataset(main_context, in_channels):
    processed_dir = os.path.join(main_context["data_file_path"], "processed")
    shutil.rmtree(processed_dir, ignore_errors=True)

    _ = hetero_graph_config()

    data_meta = analyze_dataset(os.path.join(main_context["data_file_path"], "raw"))
    largest_encounter_size = data_meta["largest_encounter_size"]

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
    )

    code = "C77"
    id_to_label = dataset.id_to_labels_map
    label_to_id = {v: k for k, v in id_to_label.items()}
    code_idx = label_to_id.get(code)
    print("Index:", code_idx)

    classes = dataset.total_labels
    return dataset, data_meta, largest_encounter_size, classes


def _build_loaders(dataset, train_batch_size):
    n = len(dataset)
    q = 0.8
    cutoff = int(np.quantile(np.arange(n), q))

    train_dataset = dataset[:cutoff]
    test_dataset = dataset[cutoff:]

    pyg_loader_train = DataLoader(train_dataset, batch_size=train_batch_size, shuffle=True)
    pyg_loader_test = DataLoader(test_dataset, batch_size=train_batch_size, shuffle=True)
    pyg_loader_eval = DataLoader(train_dataset, batch_size=1, shuffle=False)

    return pyg_loader_train, pyg_loader_test, pyg_loader_eval


def _build_model(model_name, classes, largest_encounter_size, dataset, in_channels, latent_dim, context_dim):
    spec = MODEL_SPECS[model_name]

    VariationalGCNEncoder = _load_attr(spec["encoder_module"], spec["encoder_class"])
    encoder = VariationalGCNEncoder(
        in_channels, latent_dim, context_dim, num_labels=classes
    ).to(device)

    if spec["model_type"] == "conditional_vgae":
        ConditionalVGAE = _load_attr(spec["encoder_module"], spec["model_class"])
        model = ConditionalVGAE(
            encoder,
            in_channels,
            latent_dim,
            classes,
            largest_encounter_size=largest_encounter_size
        ).to(device)

    elif spec["model_type"] == "retrieval":
        build_retrieval_model = _load_attr(
            spec["retrieval_builder_module"],
            spec["retrieval_builder_name"]
        )
        model = build_retrieval_model(
            encoder=encoder,
            in_channels=in_channels,
            latent_dim=latent_dim,
            classes=classes,
            largest_encounter_size=largest_encounter_size,
            id_to_label=dataset.id_to_labels_map,
            embedding_dim=spec["embedding_dim"],
            temperature=spec["temperature"],
            retrieval_weight=spec["retrieval_weight"]
        ).to(device)
    else:
        raise ValueError(f"Unbekannter model_type: {spec['model_type']}")

    model.gradient_tracking_enabled = True
    model = model.to(device)
    return model


def run_visual_only(model_name: str, params=None):
    if model_name not in MODEL_SPECS:
        raise ValueError(f"Unknown model_name: {model_name}. Available: {list(MODEL_SPECS.keys())}")

    configurator = Configurator()
    configurator.get_config(
        "/Users/mibahn/PycharmProjects/graph-learning/src/configurations/sup_graph_gat_config.yaml",
        "sup_graph_gat_config.yaml"
    )
    main_context = configurator.get_main_context(params)

    in_channels = 64
    latent_dim = 256
    context_dim = 3
    batch_size = 1
    window_size = 4

    spec = MODEL_SPECS[model_name]

    checkpoint_dir = spec["checkpoint_dir_fn"](main_context)
    os.makedirs(checkpoint_dir, exist_ok=True)

    dataset, data_meta, largest_encounter_size, classes = _build_dataset(
        main_context=main_context,
        in_channels=in_channels,
    )

    pyg_loader_train, pyg_loader_test, pyg_loader_eval = _build_loaders(
        dataset=dataset,
        train_batch_size=spec["train_loader_batch_size"],
    )

    model_config = {
        "in_channels": in_channels,
        "latent_dim": latent_dim,
        "context_dim": context_dim,
        "classes": classes,
        "largest_encounter_size": largest_encounter_size,
    }

    model = _build_model(
        model_name=model_name,
        classes=classes,
        largest_encounter_size=largest_encounter_size,
        dataset=dataset,
        in_channels=in_channels,
        latent_dim=latent_dim,
        context_dim=context_dim,
    )

    checkpoint_manager = ModelCheckpointManager(
        checkpoint_dir=checkpoint_dir,
        window_size=window_size,
        model_config=model_config,
    )

    context = torch.randn(context_dim)

    print("\n" + "=" * 50)
    print("RESUMING FROM CHECKPOINT - SKIPPING TRAINING")
    print("=" * 50 + "\n")

    print("Loading best checkpoint from manager...")
    model = checkpoint_manager.load_best(model, trained=True)
    model = model.to(device)
    model.eval()

    os.makedirs("results", exist_ok=True)

    if spec["print_gradient_artifacts"]:
        model.print_gradient_influence_summary()
        model.save_gradient_influence_history("results/gradient_history.csv")
        model.plot_gradient_influence_evolution(save_path="results/gradient_evolution.png")

    data_list = [data for data in pyg_loader_eval]
    context = []
    visualize_generated_vs_real(
        model,
        data_list,
        context,
        dataset,
        num_graphs=4,
        random_sample=False,
        last_flag=False
    )

    print("done")


if __name__ == "__main__":
    SELECTED_MODEL = "loss_no_edge_clean"
    run_visual_only(SELECTED_MODEL, params=None)
