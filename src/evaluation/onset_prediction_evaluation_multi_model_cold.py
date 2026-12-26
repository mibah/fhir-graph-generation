import sys
import os

from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, project_root)

import torch
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
import pandas as pd
import json
from sklearn.metrics import roc_auc_score, average_precision_score, confusion_matrix
import warnings

warnings.filterwarnings('ignore')

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.insert(0, parent_dir)

from src.configurations.configurator import Configurator
from src.utils.pyg_loader import HeteroJSONDataset
from src.utils.generation_utils import analyze_dataset
from torch_geometric.loader import DataLoader



MODEL_NAME = 'no_edge_clean'

FREEZE_ENCODER = False

TARGET_CODE = 'OPS_3_82'

DATA_PATH = '/Users/mibahn/PycharmProjects/gg/data/paris'

FIXED_VOCAB_PATH = os.path.join(project_root, 'src', 'shared_vocab.json')

TRAIN_CLASSIFIER = False

CHECKPOINT_ROOT = os.path.normpath(os.path.join(current_dir, '..', 'checkpoints'))

EPOCHS = 50
LR = 0.001
BATCH_SIZE = 16
HIDDEN_DIM = 64
BALANCE = False

FALLBACK_IN_CHANNELS = 50
FALLBACK_LATENT_DIM = 256
FALLBACK_CONTEXT_DIM = 3

SAMPLE_STRATEGY = 'all'

TASK_MODE = 'task3'




def _build_old_encoder():
    from src.nn_models.GVAE_paris_experi import VariationalGCNEncoder
    return VariationalGCNEncoder(
        in_channels=FALLBACK_IN_CHANNELS,
        out_channels=FALLBACK_LATENT_DIM,
        context_dim=FALLBACK_CONTEXT_DIM,
    )


def _build_end_plain_real(model_cfg):
    from src.nn_models.GVAE_paris_experi_loss_no_edge_clean_end_plain import (
        VariationalGCNEncoder, ConditionalVGAE,
    )

    encoder = VariationalGCNEncoder(
        model_cfg['in_channels'],
        model_cfg['latent_dim'],
        model_cfg['context_dim'],
        num_labels=model_cfg['classes'],
    )

    model = ConditionalVGAE(
        encoder,
        model_cfg['in_channels'],
        model_cfg['latent_dim'],
        model_cfg['classes'],
        largest_encounter_size=model_cfg['largest_encounter_size'],
    )

    return model
def _build_no_edge_clean(model_cfg):
    from src.nn_models.GVAE_paris_experi_loss_no_edge_clean import (
        VariationalGCNEncoder, ConditionalVGAE,
    )
    encoder = VariationalGCNEncoder(
        model_cfg['in_channels'], model_cfg['latent_dim'],
        model_cfg['context_dim'], num_labels=model_cfg['classes'],
    )
    model = ConditionalVGAE(
        encoder,
        model_cfg['in_channels'], model_cfg['latent_dim'], model_cfg['classes'],
        largest_encounter_size=model_cfg['largest_encounter_size'],
    )
    return model


def _build_loss_skip(model_cfg):
    from src.nn_models.GVAE_paris_experi_loss_skip import (
        VariationalGCNEncoder, ConditionalVGAE,
    )
    encoder = VariationalGCNEncoder(
        model_cfg['in_channels'], model_cfg['latent_dim'],
        model_cfg['context_dim'], num_labels=model_cfg['classes'],
    )
    model = ConditionalVGAE(
        encoder,
        model_cfg['in_channels'], model_cfg['latent_dim'], model_cfg['classes'],
        largest_encounter_size=model_cfg['largest_encounter_size'],
    )
    return model


def _build_retrieval(model_cfg, dataset):
    from src.nn_models.GVAE_paris_experi import VariationalGCNEncoder
    from src.nn_models.GVAE_paris_experi_retrieval import ConditionalVGAE_Retrieval
    encoder = VariationalGCNEncoder(
        model_cfg['in_channels'], model_cfg['latent_dim'],
        model_cfg['context_dim'], num_labels=model_cfg['classes'],
    )
    model = ConditionalVGAE_Retrieval(
        encoder=encoder,
        in_channels=model_cfg['in_channels'],
        latent_dim=model_cfg['latent_dim'],
        classes=model_cfg['classes'],
        largest_encounter_size=model_cfg['largest_encounter_size'],
        id_to_label=getattr(dataset, 'id_to_labels_map', None),
        embedding_dim=model_cfg.get('embedding_dim', 768),
        temperature=model_cfg.get('temperature', 0.07),
        retrieval_weight=model_cfg.get('retrieval_weight', 100.0),
    )
    return model


def _build_retrieval_skip(model_cfg):
    from src.nn_models.GVAE_paris_experi_retrieval_skip import (
        VariationalGCNEncoder, ConditionalVGAE_SkipRetrieval,
    )
    encoder = VariationalGCNEncoder(
        model_cfg['in_channels'], model_cfg['latent_dim'],
        model_cfg['context_dim'], num_labels=model_cfg['classes'],
    )
    model = ConditionalVGAE_SkipRetrieval(
        encoder=encoder,
        in_channels=model_cfg['in_channels'],
        latent_dim=model_cfg['latent_dim'],
        classes=model_cfg['classes'],
        largest_encounter_size=model_cfg['largest_encounter_size'],
        embedding_dim=model_cfg.get('embedding_dim', 768),
        temperature=model_cfg.get('temperature', 0.07),
        retrieval_weight=model_cfg.get('retrieval_weight', 100.0),
    )
    return model


def _build_end_plain(model_cfg):
    from src.nn_models.GVAE_paris_experi_loss_no_edge_clean_end import (
        VariationalGCNEncoder, ConditionalVGAE,
    )
    encoder = VariationalGCNEncoder(
        model_cfg['in_channels'], model_cfg['latent_dim'],
        model_cfg['context_dim'], num_labels=model_cfg['classes'],
    )
    model = ConditionalVGAE(
        encoder,
        model_cfg['in_channels'], model_cfg['latent_dim'], model_cfg['classes'],
        largest_encounter_size=model_cfg['largest_encounter_size'],
    )
    return model


MODEL_REGISTRY = {
    'old': {
        'description': 'Original GVAE_paris_experi encoder, trained from scratch.',
        'build_from_scratch': _build_old_encoder,
        'checkpoint_dir': None,
    },
    'no_edge_clean': {
        'description': 'GVAE_paris_experi_loss_no_edge_clean',
        'build_full_model': lambda cfg, ds: _build_no_edge_clean(cfg),
        'checkpoint_dir': 'loss_experi_no_edge_sup_graph_gat_read',
    },
    'loss_skip': {
        'description': 'GVAE_paris_experi_loss_skip',
        'build_full_model': lambda cfg, ds: _build_loss_skip(cfg),
        'checkpoint_dir': 'loss_experi_skip_sup_graph_gat_read',
    },
    'retrieval': {
        'description': 'GVAE_paris_experi_retrieval (uses encoder from GVAE_paris_experi)',
        'build_full_model': lambda cfg, ds: _build_retrieval(cfg, ds),
        'checkpoint_dir': 'loss_experi_retrieval_sup_graph_gat_read',
    },
    'retrieval_skip': {
        'description': 'GVAE_paris_experi_retrieval_skip',
        'build_full_model': lambda cfg, ds: _build_retrieval_skip(cfg),
        'checkpoint_dir': 'loss_experi_retrieval_skip_sup_graph_gat_read',
    },
    'end_plain': {
        'description': 'GVAE_paris_experi_loss_no_edge_clean_end (end_plain variant)',
        'build_full_model': lambda cfg, ds: _build_end_plain(cfg),
        'checkpoint_dir': 'loss_experi_no_edge_end_plain_sup_graph_gat_read',
    },
    'end_plain_real': {
        'description': 'GVAE_paris_experi_loss_no_edge_clean_end_plain (real plain model)',
        'build_full_model': lambda cfg, ds: _build_end_plain_real(cfg),
        'checkpoint_dir': 'loss_experi_no_edge_clean_end_plainsup_graph_gat_read',
    },
}


def load_encoder_for_model(model_name, dataset, device):
    if model_name not in MODEL_REGISTRY:
        raise ValueError(
            f"Unknown MODEL_NAME='{model_name}'. "
            f"Valid options: {list(MODEL_REGISTRY.keys())}"
        )

    entry = MODEL_REGISTRY[model_name]
    print(f"\n[MODEL] {model_name} — {entry['description']}")

    if entry.get('checkpoint_dir') is None:
        print("  No checkpoint — creating a fresh encoder.")
        encoder = entry['build_from_scratch']().to(device)
        return encoder, None

    ckpt_dir = os.path.join(CHECKPOINT_ROOT, entry['checkpoint_dir'])
    checkpoint_path = os.path.join(ckpt_dir, 'best_model.pt')
    config_path = os.path.join(ckpt_dir, 'best_model_config.json')

    if not (os.path.exists(checkpoint_path) and os.path.exists(config_path)):
        print("✗ ERROR: Checkpoint or config not found.")
        print(f"   checkpoint_path : {checkpoint_path}  exists={os.path.exists(checkpoint_path)}")
        print(f"   config_path     : {config_path}  exists={os.path.exists(config_path)}")
        raise FileNotFoundError(ckpt_dir)

    with open(config_path) as f:
        model_cfg = json.load(f)
    print(f"  Loaded model config from: {config_path}")

    full_model = entry['build_full_model'](model_cfg, dataset).to(device)
    state_dict = torch.load(checkpoint_path, map_location=device)
    full_model.load_state_dict(state_dict)
    print(f"  Loaded full-model weights from: {checkpoint_path}")

    encoder = full_model.encoder
    return encoder, model_cfg




def reconstruct_label_mappings_from_dataset(dataset):
    print("\n" + "=" * 70)
    print("RECONSTRUCTING LABEL MAPPINGS FROM DATASET")
    print("=" * 70)

    all_codes = set()
    code_type_map = {}

    for meta_id, meta in tqdm(dataset.meta.items(), desc="Scanning metadata"):
        node_code_list = meta.get("node_code_list", [])
        node_type_dict = meta.get("node_type", {})

        for node_idx, code in enumerate(node_code_list):
            if code != "None":
                all_codes.add(code)
                node_type = node_type_dict.get(node_idx, "Unknown")
                if code not in code_type_map:
                    code_type_map[code] = node_type

    all_codes.add("None")
    all_codes.add("End")
    code_type_map["None"] = "None"
    code_type_map["End"] = "End"

    sorted_codes = sorted(list(all_codes))

    id_to_labels_map = {i: code for i, code in enumerate(sorted_codes)}
    labels_to_id_map = {code: i for i, code in enumerate(sorted_codes)}
    id_to_labels_map_with_types = {code: code_type_map.get(code, "Unknown")
                                     for code in sorted_codes}

    print(f"✓ Reconstructed label mappings")
    print(f"  Total unique codes: {len(sorted_codes)}")
    print(f"  Code types found: {len(set(code_type_map.values()))}")

    type_counts = {}
    for code, node_type in id_to_labels_map_with_types.items():
        type_counts[node_type] = type_counts.get(node_type, 0) + 1

    print(f"\n  Code distribution by type:")
    for node_type, count in sorted(type_counts.items(), key=lambda x: -x[1]):
        print(f"    • {node_type}: {count}")

    print("=" * 70)

    return id_to_labels_map, labels_to_id_map, id_to_labels_map_with_types


def verify_encounter_labels(dataset, num_classes):
    print("\n" + "=" * 70)
    print("VERIFYING ENCOUNTER LABELS")
    print("=" * 70)

    missing_encs = 0
    incorrect_dims = 0
    total_encounters = 0

    for meta_id, meta in dataset.meta.items():
        y_hat_all_encs = meta.get("y_hat_batch_all_encs", {})

        if not y_hat_all_encs:
            missing_encs += 1
            continue

        for enc_name, label_vector in y_hat_all_encs.items():
            total_encounters += 1

            if len(label_vector) != num_classes:
                incorrect_dims += 1
                if incorrect_dims == 1:
                    print(f"⚠️  Dimension mismatch in patient {meta_id}, encounter {enc_name}")
                    print(f"   Expected: {num_classes}, Got: {len(label_vector)}")

    print(f"✓ Verification complete")
    print(f"  Total encounters checked: {total_encounters}")
    print(f"  Patients missing encounters: {missing_encs}")
    print(f"  Encounters with wrong dimensions: {incorrect_dims}")

    if incorrect_dims > 0:
        print(f"\n⚠️  WARNING: {incorrect_dims} encounters have incorrect dimensions!")
        print(f"   This may cause issues during training.")

    print("=" * 70)

    return missing_encs == 0 and incorrect_dims == 0



def prepare_current_encounter_samples(dataset, target_code, train_indices=None, test_indices=None,
                                      sample_strategy='all'):

    if target_code not in dataset.code_to_idx:
        raise ValueError(f"Target code '{target_code}' not found in vocabulary")

    target_idx = dataset.code_to_idx[target_code]

    train_samples = []
    test_samples = []

    indices_to_process = {
        'train': train_indices if train_indices else [],
        'test': test_indices if test_indices else []
    }

    for split, indices in indices_to_process.items():
        samples = train_samples if split == 'train' else test_samples

        for patient_idx in tqdm(indices, desc=f"Preparing samples ({split})"):
            data = dataset[patient_idx]
            meta = dataset.meta[data.meta_id.item()]

            encounters = list(meta.get("y_hat_batch_all_encs", {}).items())
            T = len(encounters)

            if sample_strategy == 'first_occurrence':

                has_code = False
                for enc_name, enc_codes in encounters:
                    if enc_codes[target_idx] == 1:
                        has_code = True
                        break

                samples.append({
                    'patient_idx': patient_idx,
                    'data': data,
                    'meta_id': data.meta_id.item(),
                    'trajectory_length': T,
                    'current_encounter_idx': T - 1,
                    'label': 1 if has_code else 0
                })

            else:

                if T < 2:
                    continue

                for enc_idx in range(1, T):
                    enc_name, enc_codes = encounters[enc_idx]

                    label = 1 if enc_codes[target_idx] == 1 else 0

                    samples.append({
                        'patient_idx': patient_idx,
                        'data': data,
                        'meta_id': data.meta_id.item(),
                        'trajectory_length': T,
                        'current_encounter_idx': enc_idx,
                        'label': label
                    })

    print(f"\n{'=' * 70}")
    print(f"DATASET PREPARATION")
    print(f"Target code: {target_code}")
    print(f"Sampling strategy: {sample_strategy}")
    print(f"{'=' * 70}")

    if sample_strategy == 'first_occurrence':
        print(f"Mode: PATIENT-LEVEL CLASSIFICATION")
        print(f"  • 1 sample per patient")
        print(f"  • Input: Complete patient graph")
        print(f"  • Task: Does patient have '{target_code}'?")
    else:
        print(f"Mode: TEMPORAL PREDICTION")
        print(f"  • n-1 samples per patient")
        print(f"  • Input: Truncated history (encounters 0...t-1)")
        print(f"  • Task: Does encounter t have '{target_code}'?")

    print(f"\nTrain samples: {len(train_samples)}")
    print(f"Test samples:  {len(test_samples)}")

    if len(train_samples) > 0:
        train_pos = sum(s['label'] for s in train_samples)
        print(f"Train positive rate: {train_pos / len(train_samples) * 100:.1f}%")

    if len(test_samples) > 0:
        test_pos = sum(s['label'] for s in test_samples)
        print(f"Test positive rate:  {test_pos / len(test_samples) * 100:.1f}%")

    print(f"{'=' * 70}\n")

    return train_samples, test_samples


def filter_patients_with_onset(dataset, target_code, patient_indices, min_onset_idx=2):
    if target_code not in dataset.code_to_idx:
        raise ValueError(f"Target code '{target_code}' not found in vocabulary")

    target_idx = dataset.code_to_idx[target_code]
    kept = []
    n_total = 0
    n_no_code = 0
    n_too_early = 0

    for patient_idx in patient_indices:
        n_total += 1
        data = dataset[patient_idx]
        meta = dataset.meta[data.meta_id.item()]

        encounters = list(meta.get("y_hat_batch_all_encs", {}).items())
        if len(encounters) < 3:
            n_no_code += 1
            continue

        onset_idx = None
        for enc_idx, (_enc_name, enc_codes) in enumerate(encounters):
            if enc_codes[target_idx] == 1:
                onset_idx = enc_idx
                break

        if onset_idx is None:
            n_no_code += 1
            continue
        if onset_idx < min_onset_idx:
            n_too_early += 1
            continue

        kept.append({
            'patient_idx': patient_idx,
            'data': data,
            'meta_id': data.meta_id.item(),
            'trajectory_length': len(encounters),
            'onset_idx': onset_idx,
        })

    return kept, {
        'total_considered': n_total,
        'dropped_no_code': n_no_code,
        'dropped_too_early': n_too_early,
        'kept': len(kept),
    }


def prepare_task2_samples(patients, seed=42):
    rng = np.random.default_rng(seed)
    samples = []
    n_class_0 = 0
    n_class_1 = 0

    for p in patients:
        onset_idx = p['onset_idx']

        is_class_1 = bool(rng.integers(0, 2))

        if is_class_1:
            cut_length = onset_idx
            label = 1
            n_class_1 += 1
        else:
            cut_length = int(rng.integers(1, onset_idx))
            label = 0
            n_class_0 += 1

        samples.append({
            'patient_idx': p['patient_idx'],
            'data': p['data'],
            'meta_id': p['meta_id'],
            'trajectory_length': p['trajectory_length'],
            'current_encounter_idx': cut_length,
            'label': label,
            'onset_idx': onset_idx,
        })

    return samples, {'class_0': n_class_0, 'class_1': n_class_1}


def prepare_task1_samples(dataset, patient_indices, target_code):
    if target_code not in dataset.code_to_idx:
        raise ValueError(f"Target code '{target_code}' not found in vocabulary")

    target_idx = dataset.code_to_idx[target_code]
    samples = []
    n_total = 0
    n_too_short = 0
    n_class_0 = 0
    n_class_1 = 0

    for patient_idx in patient_indices:
        n_total += 1
        data = dataset[patient_idx]
        meta = dataset.meta[data.meta_id.item()]

        encounters = list(meta.get("y_hat_batch_all_encs", {}).items())
        T = len(encounters)
        if T < 2:
            n_too_short += 1
            continue

        _last_name, last_codes = encounters[-1]
        label = 1 if last_codes[target_idx] == 1 else 0

        if label == 1:
            n_class_1 += 1
        else:
            n_class_0 += 1

        samples.append({
            'patient_idx': patient_idx,
            'data': data,
            'meta_id': data.meta_id.item(),
            'trajectory_length': T,
            'current_encounter_idx': T - 1,
            'label': label,
        })

    return samples, {
        'total_considered': n_total,
        'dropped_too_short': n_too_short,
        'kept': len(samples),
        'class_0': n_class_0,
        'class_1': n_class_1,
    }


def prepare_task3_samples(dataset, patient_indices, target_code):
    if target_code not in dataset.code_to_idx:
        raise ValueError(f"Target code '{target_code}' not found in vocabulary")

    target_idx = dataset.code_to_idx[target_code]
    samples = []
    n_total = 0
    n_class_0 = 0
    n_class_1 = 0

    for patient_idx in patient_indices:
        n_total += 1
        data = dataset[patient_idx]
        meta = dataset.meta[data.meta_id.item()]

        encounters = list(meta.get("y_hat_batch_all_encs", {}).items())
        T = len(encounters)

        has_code = any(enc_codes[target_idx] == 1 for _, enc_codes in encounters)
        label = 1 if has_code else 0

        if label == 1:
            n_class_1 += 1
        else:
            n_class_0 += 1

        samples.append({
            'patient_idx': patient_idx,
            'data': data,
            'meta_id': data.meta_id.item(),
            'trajectory_length': T,
            'current_encounter_idx': T,
            'label': label,
        })

    return samples, {
        'total_considered': n_total,
        'kept': len(samples),
        'class_0': n_class_0,
        'class_1': n_class_1,
    }


def balance_dataset(samples, seed=42):
    np.random.seed(seed)

    class_0 = [s for s in samples if s['label'] == 0]
    class_1 = [s for s in samples if s['label'] == 1]

    min_count = min(len(class_0), len(class_1))

    balanced = (
            list(np.random.choice(class_0, min_count, replace=False)) +
            list(np.random.choice(class_1, min_count, replace=False))
    )

    np.random.shuffle(balanced)

    print(f"✓ Balanced dataset:")
    print(f"   Class 0: {min_count}")
    print(f"   Class 1: {min_count}")
    print(f"   Total:   {len(balanced)}")

    return balanced



class EncoderMLPClassifier(torch.nn.Module):

    def __init__(self, encoder, latent_dim, hidden_dim=256):
        super().__init__()

        self.encoder = encoder

        self.classifier = torch.nn.Sequential(
            torch.nn.Linear(latent_dim, 64),
            torch.nn.ReLU(),
            torch.nn.Dropout(0.2),
            torch.nn.Linear(64, 1)
        )

        for layer in self.classifier:
            if isinstance(layer, torch.nn.Linear):
                torch.nn.init.xavier_uniform_(layer.weight)
                torch.nn.init.constant_(layer.bias, 0)

    def forward(self, x, edge_index, data, batch, context, dataset):

        mu_pool, logstd_pool, mu_local, logstd_local = self.encoder(
            x, edge_index, data, batch, context, dataset
        )

        z = mu_pool

        logits = self.classifier(z)

        return logits



def collate_truncated_batch(samples, dataset, sample_strategy='all'):

    from torch_geometric.data import Batch
    import copy

    truncated_data_list = []
    labels = []

    for sample in samples:
        data = sample['data']
        meta_id = sample['meta_id']
        current_enc_idx = sample['current_encounter_idx']

        if sample_strategy == 'first_occurrence':
            truncated_data_list.append(data)
        else:
            meta = dataset.meta[meta_id]
            original_encs = meta.get("y_hat_batch_all_encs", {})
            encounters_sorted = sorted(original_encs.items(),
                                      key=lambda x: meta["encounter_time_dict"][x[0]])

            truncated_encs = dict(encounters_sorted[:current_enc_idx])

            meta_copy = copy.deepcopy(meta)
            meta_copy["y_hat_batch_all_encs"] = truncated_encs
            dataset.meta[meta_id] = meta_copy

            truncated_data_list.append(data)

        labels.append(sample['label'])

    batch_data = Batch.from_data_list(truncated_data_list)
    labels = torch.tensor(labels, dtype=torch.float)

    return batch_data, labels



def train_encoder_mlp(
        model,
        train_samples,
        val_samples,
        dataset,
        sample_strategy='all',
        device='cpu',
        epochs=50,
        lr=0.001,
        batch_size=16,
        classifier_ckpt_path='best_onset_classifier.pt',
):

    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5
    )

    history = {
        'train_loss': [],
        'val_loss': [],
        'val_acc': [],
        'val_f1': [],
        'val_auc': [],
        'val_ap': [],
        'val_threshold': [],
    }

    best_val_acc = -1.0
    best_threshold = 0.5
    patience_counter = 0
    patience = 10

    print(f"\n{'=' * 70}")
    print(f"TRAINING ENCODER + MLP")
    print(f"{'=' * 70}")
    print(f"Epochs: {epochs}")
    print(f"Learning rate: {lr}")
    print(f"Batch size: {batch_size}")
    print(f"Train samples: {len(train_samples)}")
    print(f"Val samples: {len(val_samples)}")
    print(f"{'=' * 70}\n")

    for epoch in range(epochs):
        model.train()

        np.random.shuffle(train_samples)

        epoch_losses = []

        batch_starts = list(range(0, len(train_samples), batch_size))
        total_batches = len(batch_starts)
        print_every = max(1, total_batches // 10)

        print(f"\n── Epoch {epoch + 1:02d}/{epochs} — {total_batches} batches ──")

        for bi, i in enumerate(batch_starts):
            batch_samples = train_samples[i:i + batch_size]

            batch_data, batch_labels = collate_truncated_batch(
                batch_samples, dataset, sample_strategy
            )
            batch_data = batch_data.to(device)
            batch_labels = batch_labels.to(device).unsqueeze(-1)

            logits = model(
                batch_data.x,
                batch_data.edge_index,
                batch_data,
                batch_data.batch,
                context=None,
                dataset=dataset
            )

            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, batch_labels)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            epoch_losses.append(loss.item())

            if (bi + 1) % print_every == 0 or (bi + 1) == total_batches:
                avg = float(np.mean(epoch_losses))
                print(f"  [Epoch {epoch + 1:02d}/{epochs}] "
                      f"batch {bi + 1:>5d}/{total_batches}  "
                      f"avg_loss={avg:.4f}")

        avg_train_loss = np.mean(epoch_losses)
        history['train_loss'].append(avg_train_loss)

        val_metrics = evaluate_encoder_mlp(
            model=model,
            samples=val_samples,
            dataset=dataset,
            sample_strategy=sample_strategy,
            device=device,
            batch_size=batch_size,
            threshold=best_threshold,
            tune_threshold=True,
        )

        val_loss = val_metrics['loss']
        val_acc = val_metrics['acc']
        val_f1 = val_metrics['f1']
        val_auc = val_metrics['auc']
        val_ap = val_metrics['ap']
        best_threshold = val_metrics['threshold']

        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        history['val_f1'].append(val_f1)
        history['val_auc'].append(val_auc)
        history['val_ap'].append(val_ap)
        history['val_threshold'].append(best_threshold)

        scheduler.step(val_loss)
        print(f"Epoch {epoch + 1:02d}/{epochs} | "
              f"Train Loss: {avg_train_loss:.4f} | "
              f"Val Loss: {val_loss:.4f} | "
              f"Val Acc: {val_acc:.3f} | "
              f"Val F1: {val_f1:.3f} | "
              f"Val AUC: {val_auc:.3f} | "
              f"Val AP: {val_ap:.3f} | "
              f"Thr: {best_threshold:.2f}")

        if val_acc > best_val_acc or epoch == 0:
            if val_acc > best_val_acc:
                best_val_acc = val_acc
            patience_counter = 0
            torch.save(
                {
                    'model_state_dict': model.state_dict(),
                    'best_threshold': best_threshold,
                    'best_val_acc': best_val_acc,
                },
                classifier_ckpt_path,
            )
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"\n✓ Early stopping at epoch {epoch + 1}")
                break

    saved_threshold = 0.5

    if os.path.exists(classifier_ckpt_path):
        ckpt = torch.load(classifier_ckpt_path, map_location=device)
        model.load_state_dict(ckpt['model_state_dict'])
        saved_threshold = float(ckpt.get('best_threshold', 0.5))
        print(f"\n✓ Training complete. Best Val Acc: {best_val_acc:.3f}")
        print(f"✓ Best validation threshold: {saved_threshold:.2f}")
    else:
        print(f"\n⚠️  No checkpoint was saved — returning the in-memory model as-is.")

    return model, history, saved_threshold


def load_trained_classifier(model, classifier_ckpt_path, device='cpu'):
    if not os.path.exists(classifier_ckpt_path):
        raise FileNotFoundError(f"Classifier checkpoint not found: {classifier_ckpt_path}")

    ckpt = torch.load(classifier_ckpt_path, map_location=device)
    model.load_state_dict(ckpt['model_state_dict'])
    best_threshold = float(ckpt.get('best_threshold', 0.5))

    print(f"✓ Loaded trained classifier from: {classifier_ckpt_path}")
    print(f"✓ Loaded threshold: {best_threshold:.2f}")

    return model, best_threshold

def evaluate_encoder_mlp(
    model,
    samples,
    dataset,
    sample_strategy,
    device,
    batch_size,
    threshold=0.5,
    tune_threshold=False,
):

    model.eval()

    all_labels = []
    all_probs = []
    all_losses = []

    with torch.no_grad():
        for i in range(0, len(samples), batch_size):
            batch_samples = samples[i:i + batch_size]

            batch_data, batch_labels = collate_truncated_batch(
                batch_samples, dataset, sample_strategy
            )
            batch_data = batch_data.to(device)
            batch_labels_t = batch_labels.to(device).unsqueeze(-1)

            logits = model(
                batch_data.x,
                batch_data.edge_index,
                batch_data,
                batch_data.batch,
                context=None,
                dataset=dataset
            )

            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                logits, batch_labels_t
            )
            all_losses.append(loss.item())

            probs = torch.sigmoid(logits).cpu().numpy().flatten()
            all_probs.extend(probs.tolist())
            all_labels.extend(batch_labels.numpy().tolist())

    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)

    best_threshold = threshold
    if tune_threshold:
        thresholds = np.linspace(0.1, 0.9, 81)
        best_acc_for_threshold = -1.0

        for th in thresholds:
            preds = (all_probs > th).astype(int)
            acc_th = (preds == all_labels).mean()

            if acc_th > best_acc_for_threshold:
                best_acc_for_threshold = acc_th
                best_threshold = float(th)

    preds = (all_probs > best_threshold).astype(int)
    acc = (preds == all_labels).mean()

    tp = ((preds == 1) & (all_labels == 1)).sum()
    fp = ((preds == 1) & (all_labels == 0)).sum()
    fn = ((preds == 0) & (all_labels == 1)).sum()

    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0

    if len(np.unique(all_labels)) > 1:
        auc = roc_auc_score(all_labels, all_probs)
        ap = average_precision_score(all_labels, all_probs)
    else:
        auc = 0.0
        ap = 0.0

    return {
        'loss': float(np.mean(all_losses)),
        'acc': float(acc),
        'f1': float(f1),
        'auc': float(auc),
        'ap': float(ap),
        'threshold': float(best_threshold),
    }


def final_evaluation(
    model,
    test_samples,
    dataset,
    sample_strategy,
    device,
    batch_size=16,
    threshold=0.5,
):

    model.eval()

    all_preds = []
    all_labels = []
    all_probs = []

    print(f"\nEvaluating on {len(test_samples)} test samples...")

    with torch.no_grad():
        for i in tqdm(range(0, len(test_samples), batch_size), desc="Testing"):
            batch_samples = test_samples[i:i + batch_size]

            batch_data, batch_labels = collate_truncated_batch(
                batch_samples, dataset, sample_strategy
            )
            batch_data = batch_data.to(device)

            logits = model(
                batch_data.x,
                batch_data.edge_index,
                batch_data,
                batch_data.batch,
                context=None,
                dataset=dataset
            )

            probs = torch.sigmoid(logits).cpu().numpy()
            preds = (probs > threshold).astype(int)

            all_probs.extend(probs.flatten())
            all_preds.extend(preds.flatten())
            all_labels.extend(batch_labels.numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)

    accuracy = (all_preds == all_labels).mean()

    tn, fp, fn, tp = confusion_matrix(all_labels, all_preds).ravel()

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

    if len(np.unique(all_labels)) > 1:
        auc = roc_auc_score(all_labels, all_probs)
        ap = average_precision_score(all_labels, all_probs)
    else:
        auc = 0.0
        ap = 0.0

    results = {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'auc': auc,
        'ap': ap,
        'tp': int(tp),
        'tn': int(tn),
        'fp': int(fp),
        'fn': int(fn)
    }

    return results

def collect_test_embeddings(
    model,
    samples,
    dataset,
    sample_strategy,
    device,
    batch_size=16,
    threshold=0.5,
):

    model.eval()

    all_embeddings = []
    all_labels = []
    all_probs = []
    all_preds = []
    all_meta_ids = []
    all_patient_indices = []

    with torch.no_grad():
        for i in tqdm(range(0, len(samples), batch_size), desc="Collecting embeddings"):
            batch_samples = samples[i:i + batch_size]

            batch_data, batch_labels = collate_truncated_batch(
                batch_samples, dataset, sample_strategy
            )
            batch_data = batch_data.to(device)

            mu_pool, logstd_pool, mu_local, logstd_local = model.encoder(
                batch_data.x,
                batch_data.edge_index,
                batch_data,
                batch_data.batch,
                context=None,
                dataset=dataset
            )

            logits = model.classifier(mu_pool)
            probs = torch.sigmoid(logits).cpu().numpy().flatten()
            preds = (probs > threshold).astype(int)

            all_embeddings.append(mu_pool.cpu().numpy())
            all_labels.extend(batch_labels.numpy().tolist())
            all_probs.extend(probs.tolist())
            all_preds.extend(preds.tolist())

            for s in batch_samples:
                all_meta_ids.append(s['meta_id'])
                all_patient_indices.append(s['patient_idx'])

    embeddings = np.concatenate(all_embeddings, axis=0)

    return {
        'embeddings': embeddings,
        'labels': np.array(all_labels),
        'probs': np.array(all_probs),
        'preds': np.array(all_preds),
        'meta_ids': np.array(all_meta_ids),
        'patient_indices': np.array(all_patient_indices),
    }

def plot_embedding_space(
    embedding_dict,
    save_prefix,
    use_tsne=True,
):
    embeddings = embedding_dict['embeddings']
    labels = embedding_dict['labels']
    preds = embedding_dict['preds']
    probs = embedding_dict['probs']

    group_names = []
    for y, p in zip(labels, preds):
        if y == 0 and p == 0:
            group_names.append("TN")
        elif y == 0 and p == 1:
            group_names.append("FP")
        elif y == 1 and p == 0:
            group_names.append("FN")
        else:
            group_names.append("TP")
    group_names = np.array(group_names)

    pca = PCA(n_components=2, random_state=42)
    emb_pca = pca.fit_transform(embeddings)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    for label_value in [0, 1]:
        mask = labels == label_value
        axes[0].scatter(
            emb_pca[mask, 0],
            emb_pca[mask, 1],
            alpha=0.7,
            s=35,
            label=f"True class {label_value}"
        )
    axes[0].set_title("PCA of encoder embeddings — colored by TRUE class", fontweight='bold')
    axes[0].set_xlabel("PC1", fontweight='bold')
    axes[0].set_ylabel("PC2", fontweight='bold')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    for group in ["TN", "FP", "FN", "TP"]:
        mask = group_names == group
        if mask.sum() > 0:
            axes[1].scatter(
                emb_pca[mask, 0],
                emb_pca[mask, 1],
                alpha=0.7,
                s=35,
                label=f"{group} (n={mask.sum()})"
            )
    axes[1].set_title("PCA of encoder embeddings — prediction outcome", fontweight='bold')
    axes[1].set_xlabel("PC1", fontweight='bold')
    axes[1].set_ylabel("PC2", fontweight='bold')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    pca_path = f"{save_prefix}_pca.png"
    plt.savefig(pca_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"✓ Saved PCA embedding plot to: {pca_path}")

    if use_tsne and embeddings.shape[0] >= 10:
        tsne = TSNE(
            n_components=2,
            perplexity=min(30, max(5, embeddings.shape[0] // 4)),
            random_state=42,
            init='pca',
            learning_rate='auto'
        )
        emb_tsne = tsne.fit_transform(embeddings)

        fig, axes = plt.subplots(1, 2, figsize=(14, 6))

        for label_value in [0, 1]:
            mask = labels == label_value
            axes[0].scatter(
                emb_tsne[mask, 0],
                emb_tsne[mask, 1],
                alpha=0.7,
                s=35,
                label=f"True class {label_value}"
            )
        axes[0].set_title("t-SNE of encoder embeddings — colored by TRUE class", fontweight='bold')
        axes[0].set_xlabel("Dim 1", fontweight='bold')
        axes[0].set_ylabel("Dim 2", fontweight='bold')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        for group in ["TN", "FP", "FN", "TP"]:
            mask = group_names == group
            if mask.sum() > 0:
                axes[1].scatter(
                    emb_tsne[mask, 0],
                    emb_tsne[mask, 1],
                    alpha=0.7,
                    s=35,
                    label=f"{group} (n={mask.sum()})"
                )
        axes[1].set_title("t-SNE of encoder embeddings — prediction outcome", fontweight='bold')
        axes[1].set_xlabel("Dim 1", fontweight='bold')
        axes[1].set_ylabel("Dim 2", fontweight='bold')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)

        plt.tight_layout()
        tsne_path = f"{save_prefix}_tsne.png"
        plt.savefig(tsne_path, dpi=300, bbox_inches='tight')
        plt.close()

        print(f"✓ Saved t-SNE embedding plot to: {tsne_path}")


def plot_embedding_space(
    embedding_dict,
    save_prefix,
    use_tsne=True,
):
    embeddings = embedding_dict['embeddings']
    labels = embedding_dict['labels']
    preds = embedding_dict['preds']
    probs = embedding_dict['probs']

    group_names = []
    for y, p in zip(labels, preds):
        if y == 0 and p == 0:
            group_names.append("TN")
        elif y == 0 and p == 1:
            group_names.append("FP")
        elif y == 1 and p == 0:
            group_names.append("FN")
        else:
            group_names.append("TP")
    group_names = np.array(group_names)

    pca = PCA(n_components=2, random_state=42)
    emb_pca = pca.fit_transform(embeddings)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    for label_value in [0, 1]:
        mask = labels == label_value
        axes[0].scatter(
            emb_pca[mask, 0],
            emb_pca[mask, 1],
            alpha=0.7,
            s=35,
            label=f"True class {label_value}"
        )
    axes[0].set_title("PCA of encoder embeddings — colored by TRUE class", fontweight='bold')
    axes[0].set_xlabel("PC1", fontweight='bold')
    axes[0].set_ylabel("PC2", fontweight='bold')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    for group in ["TN", "FP", "FN", "TP"]:
        mask = group_names == group
        if mask.sum() > 0:
            axes[1].scatter(
                emb_pca[mask, 0],
                emb_pca[mask, 1],
                alpha=0.7,
                s=35,
                label=f"{group} (n={mask.sum()})"
            )
    axes[1].set_title("PCA of encoder embeddings — prediction outcome", fontweight='bold')
    axes[1].set_xlabel("PC1", fontweight='bold')
    axes[1].set_ylabel("PC2", fontweight='bold')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    pca_path = f"{save_prefix}_pca.png"
    plt.savefig(pca_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"✓ Saved PCA embedding plot to: {pca_path}")

    if use_tsne and embeddings.shape[0] >= 10:
        tsne = TSNE(
            n_components=2,
            perplexity=min(30, max(5, embeddings.shape[0] // 4)),
            random_state=42,
            init='pca',
            learning_rate='auto'
        )
        emb_tsne = tsne.fit_transform(embeddings)

        fig, axes = plt.subplots(1, 2, figsize=(14, 6))

        for label_value in [0, 1]:
            mask = labels == label_value
            axes[0].scatter(
                emb_tsne[mask, 0],
                emb_tsne[mask, 1],
                alpha=0.7,
                s=35,
                label=f"True class {label_value}"
            )
        axes[0].set_title("t-SNE of encoder embeddings — colored by TRUE class", fontweight='bold')
        axes[0].set_xlabel("Dim 1", fontweight='bold')
        axes[0].set_ylabel("Dim 2", fontweight='bold')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        for group in ["TN", "FP", "FN", "TP"]:
            mask = group_names == group
            if mask.sum() > 0:
                axes[1].scatter(
                    emb_tsne[mask, 0],
                    emb_tsne[mask, 1],
                    alpha=0.7,
                    s=35,
                    label=f"{group} (n={mask.sum()})"
                )
        axes[1].set_title("t-SNE of encoder embeddings — prediction outcome", fontweight='bold')
        axes[1].set_xlabel("Dim 1", fontweight='bold')
        axes[1].set_ylabel("Dim 2", fontweight='bold')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)

        plt.tight_layout()
        tsne_path = f"{save_prefix}_tsne.png"
        plt.savefig(tsne_path, dpi=300, bbox_inches='tight')
        plt.close()

        print(f"✓ Saved t-SNE embedding plot to: {tsne_path}")

def save_embedding_table(embedding_dict, save_path):
    embeddings = embedding_dict['embeddings']
    labels = embedding_dict['labels']
    preds = embedding_dict['preds']
    probs = embedding_dict['probs']
    meta_ids = embedding_dict['meta_ids']
    patient_indices = embedding_dict['patient_indices']

    rows = []
    for i in range(len(labels)):
        row = {
            'sample_idx': i,
            'patient_idx': int(patient_indices[i]),
            'meta_id': int(meta_ids[i]),
            'true_label': int(labels[i]),
            'pred_label': int(preds[i]),
            'pred_prob': float(probs[i]),
        }
        for d in range(embeddings.shape[1]):
            row[f'emb_{d}'] = float(embeddings[i, d])
        rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(save_path, index=False)
    print(f"✓ Saved embedding table to: {save_path}")

def main():

    print(f"\n{'=' * 70}")
    print(f"ONSET PREDICTION — MULTI-MODEL ENCODER COMPARISON")
    print(f"{'=' * 70}")
    print(f"Model name:       {MODEL_NAME}")
    print(f"Task mode:        {TASK_MODE}")
    print(f"Freeze encoder:   {FREEZE_ENCODER}")
    print(f"Target code:      {TARGET_CODE}")
    print(f"Data path:        {DATA_PATH}")
    print(f"Sample strategy:  {SAMPLE_STRATEGY}")
    if SAMPLE_STRATEGY == 'first_occurrence':
        print(f"  → Mode: Patient-level classification (1 sample per patient)")
    else:
        print(f"  → Mode: Temporal prediction (n-1 samples per patient)")
    print(f"Epochs:           {EPOCHS}")
    print(f"Learning rate:    {LR}")
    print(f"Batch size:       {BATCH_SIZE}")
    print(f"Balance dataset:  {BALANCE}")
    print(f"Hidden dim:       {HIDDEN_DIM}")
    print(f"Fixed vocab:      {FIXED_VOCAB_PATH}")
    print(f"Train classifier: {TRAIN_CLASSIFIER}")
    print(f"Checkpoint root:  {CHECKPOINT_ROOT}")
    print(f"{'=' * 70}\n")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    print("\n" + "=" * 70)
    print("LOADING DATASET")
    print("=" * 70)

    data_meta = analyze_dataset(os.path.join(DATA_PATH, "raw"))

    dataset = HeteroJSONDataset(
        root=DATA_PATH,
        label_codes=['Yes', 'No'],
        context_drop=['readmission'],
        super_node=False,
        embedding_type='type_embeddings',
        encounter_dicts=data_meta["patient_encounter_dict"],
        use_svd_embeddings=True,
        fixed_vocab_path=FIXED_VOCAB_PATH,
    )

    print(f"✓ Dataset loaded successfully")
    print(f"  Total patients: {len(dataset)}")

    if not hasattr(dataset, 'meta') or dataset.meta is None or len(dataset.meta) == 0:
        print("\n⚠️  Metadata not loaded, forcing reload...")
        meta_path = os.path.join(dataset.processed_dir, "meta.pt")
        if os.path.exists(meta_path):
            dataset.meta = torch.load(meta_path)
            print(f"✓ Loaded metadata with {len(dataset.meta)} entries")
        else:
            print(f"✗ ERROR: Metadata file not found at {meta_path}")
            return

    if FIXED_VOCAB_PATH is not None:
        print("\n" + "=" * 70)
        print("LOADING LABEL MAPPINGS FROM FIXED VOCAB")
        print("=" * 70)

        with open(FIXED_VOCAB_PATH, "r") as f:
            vocab_payload = json.load(f)

        labels_to_id_map = {k: int(v) for k, v in vocab_payload["labels_to_id_map"].items()}
        id_to_labels_map = {v: k for k, v in labels_to_id_map.items()}

        dataset.id_to_labels_map = id_to_labels_map
        dataset.code_to_idx = labels_to_id_map

        code_type_map = {}
        for _, meta in dataset.meta.items():
            node_code_list = meta.get("node_code_list", [])
            node_type_dict = meta.get("node_type", {})
            for node_idx, code in enumerate(node_code_list):
                if code not in code_type_map:
                    code_type_map[code] = node_type_dict.get(node_idx, "Unknown")

        code_type_map["None"] = "None"
        code_type_map["End"] = "End"

        dataset.id_to_labels_map_with_types = {
            code: code_type_map.get(code, "Unknown")
            for code in labels_to_id_map.keys()
        }

        num_classes = len(id_to_labels_map)

        print(f"✓ Loaded fixed vocab with {num_classes} codes from: {FIXED_VOCAB_PATH}")
    else:
        print("\n" + "=" * 70)
        print("RECONSTRUCTING LABEL MAPPINGS FROM DATASET")
        print("=" * 70)

        id_to_labels_map, labels_to_id_map, id_to_labels_map_with_types = \
            reconstruct_label_mappings_from_dataset(dataset)

        dataset.id_to_labels_map = id_to_labels_map
        dataset.id_to_labels_map_with_types = id_to_labels_map_with_types
        dataset.code_to_idx = labels_to_id_map

        num_classes = len(id_to_labels_map)

    labels_valid = verify_encounter_labels(dataset, num_classes)

    if not labels_valid:
        print("\n⚠️  WARNING: Some encounter labels have issues.")
        print("Continuing anyway, but results may be affected...")

    print(f"\n  Total codes: {len(dataset.id_to_labels_map)}")
    print(f"  Metadata entries: {len(dataset.meta)}")
    print(f"  Largest encounter size: {data_meta['largest_encounter_size']}")
    print(f"  Largest trajectory length: {data_meta['largest_trajectory_length']}")

    print(f"\n" + "=" * 70)
    print(f"VERIFYING TARGET CODE")
    print(f"=" * 70)

    if TARGET_CODE not in dataset.code_to_idx:
        print(f"\n✗ ERROR: Target code '{TARGET_CODE}' not found in vocabulary!")
        print(f"\nSearching for similar codes...")

        similar = [code for code in dataset.code_to_idx.keys()
                   if TARGET_CODE.lower() in code.lower()]

        if similar:
            print(f"\nFound {len(similar)} similar code(s):")
            for code in similar[:10]:
                print(f"  • {code}")

        if hasattr(dataset, 'id_to_labels_map_with_types'):
            condition_codes = [code for code, type_name in dataset.id_to_labels_map_with_types.items()
                               if type_name == "Condition"]
            print(f"\nAvailable Condition codes (first 20):")
            for i, code in enumerate(sorted(condition_codes)[:20]):
                print(f"  {i + 1:2d}. {code}")

        return

    print(f"✓ Target code '{TARGET_CODE}' found in vocabulary")
    target_idx = dataset.code_to_idx[TARGET_CODE]
    print(f"  Code index: {target_idx}")

    total_occurrences = 0
    patients_with_code = 0

    for patient_idx in range(len(dataset)):
        meta = dataset.meta[patient_idx]
        encounters = list(meta.get("y_hat_batch_all_encs", {}).items())

        patient_has_code = False
        for enc_name, code_vector in encounters:
            if code_vector[target_idx] == 1:
                total_occurrences += 1
                patient_has_code = True

        if patient_has_code:
            patients_with_code += 1

    print(f"  Patients with code: {patients_with_code} ({patients_with_code / len(dataset) * 100:.1f}%)")
    print(f"  Total occurrences: {total_occurrences}")

    n = len(dataset)
    cutoff_train = int(n * 0.7)
    cutoff_val = int(n * 0.8)

    train_indices = list(range(0, cutoff_train))
    val_indices = list(range(cutoff_train, cutoff_val))
    test_indices = list(range(cutoff_val, n))

    print(f"\n" + "=" * 70)
    print(f"DATA SPLIT")
    print(f"=" * 70)
    print(f"Train patients: {len(train_indices)} ({len(train_indices) / n * 100:.1f}%)")
    print(f"Val patients:   {len(val_indices)} ({len(val_indices) / n * 100:.1f}%)")
    print(f"Test patients:  {len(test_indices)} ({len(test_indices) / n * 100:.1f}%)")

    print(f"\n" + "=" * 70)
    print(f"PREPARING SAMPLES — task_mode={TASK_MODE}")
    print(f"=" * 70)

    if TASK_MODE == 'task1':
        print(f"\nBuilding Task 1 samples (target_code='{TARGET_CODE}')...")
        train_samples, train_stats = prepare_task1_samples(
            dataset, train_indices, TARGET_CODE
        )
        val_samples, val_stats = prepare_task1_samples(
            dataset, val_indices, TARGET_CODE
        )
        test_samples, test_stats = prepare_task1_samples(
            dataset, test_indices, TARGET_CODE
        )

        def _fmt1(stats):
            return (f"kept={stats['kept']}  "
                    f"class_0={stats['class_0']}  class_1={stats['class_1']}  "
                    f"dropped_too_short={stats['dropped_too_short']}  "
                    f"(of {stats['total_considered']} total)")
        print(f"  Train: {_fmt1(train_stats)}")
        print(f"  Val:   {_fmt1(val_stats)}")
        print(f"  Test:  {_fmt1(test_stats)}")

        for split_name, st in [('train', train_stats),
                               ('val', val_stats),
                               ('test', test_stats)]:
            if st['class_1'] == 0:
                print(f"\n✗ ERROR: {split_name} split has zero class-1 samples.")
                print(f"   The last encounter never contained TARGET_CODE for "
                      f"any patient in this split. Pick a more prevalent / "
                      f"more recurrent target code.")
                return
            if st['class_0'] == 0:
                print(f"\n✗ ERROR: {split_name} split has zero class-0 samples.")
                return

        train_samples = balance_dataset(train_samples, seed=42)
        val_samples = balance_dataset(val_samples, seed=43)
        test_samples = balance_dataset(test_samples, seed=44)
        print(f"\nAfter balancing:")
        print(f"  Train samples: {len(train_samples)}")
        print(f"  Val samples:   {len(val_samples)}")
        print(f"  Test samples:  {len(test_samples)}")

    elif TASK_MODE == 'task2':
        print(f"\nFiltering patients for Task 2 (target_code='{TARGET_CODE}')...")
        train_patients, train_stats = filter_patients_with_onset(
            dataset, TARGET_CODE, train_indices
        )
        val_patients, val_stats = filter_patients_with_onset(
            dataset, TARGET_CODE, val_indices
        )
        test_patients, test_stats = filter_patients_with_onset(
            dataset, TARGET_CODE, test_indices
        )

        def _fmt(stats):
            return (f"kept={stats['kept']}  "
                    f"dropped_no_code={stats['dropped_no_code']}  "
                    f"dropped_too_early={stats['dropped_too_early']}  "
                    f"(of {stats['total_considered']} total)")
        print(f"  Train: {_fmt(train_stats)}")
        print(f"  Val:   {_fmt(val_stats)}")
        print(f"  Test:  {_fmt(test_stats)}")

        if min(train_stats['kept'], val_stats['kept'], test_stats['kept']) == 0:
            print(f"\n✗ ERROR: One of the splits has zero patients with "
                  f"TARGET_CODE at encounter index >= 2. Cannot build Task 2.")
            return

        train_samples, train_counts = prepare_task2_samples(train_patients, seed=42)
        val_samples, val_counts = prepare_task2_samples(val_patients, seed=43)
        test_samples, test_counts = prepare_task2_samples(test_patients, seed=44)

        print(f"\nTask 2 samples (before balancing):")
        print(f"  Train: class_0={train_counts['class_0']}  class_1={train_counts['class_1']}")
        print(f"  Val:   class_0={val_counts['class_0']}  class_1={val_counts['class_1']}")
        print(f"  Test:  class_0={test_counts['class_0']}  class_1={test_counts['class_1']}")

        train_samples = balance_dataset(train_samples, seed=42)
        val_samples = balance_dataset(val_samples, seed=43)
        test_samples = balance_dataset(test_samples, seed=44)
        print(f"\nAfter balancing:")
        print(f"  Train samples: {len(train_samples)}")
        print(f"  Val samples:   {len(val_samples)}")
        print(f"  Test samples:  {len(test_samples)}")

    elif TASK_MODE == 'task3':
        print(f"\nBuilding Task 3 samples (target_code='{TARGET_CODE}')...")
        train_samples, train_stats = prepare_task3_samples(
            dataset, train_indices, TARGET_CODE
        )
        val_samples, val_stats = prepare_task3_samples(
            dataset, val_indices, TARGET_CODE
        )
        test_samples, test_stats = prepare_task3_samples(
            dataset, test_indices, TARGET_CODE
        )

        def _fmt3(stats):
            return (f"kept={stats['kept']}  "
                    f"class_0={stats['class_0']}  class_1={stats['class_1']}  "
                    f"(of {stats['total_considered']} total)")
        print(f"  Train: {_fmt3(train_stats)}")
        print(f"  Val:   {_fmt3(val_stats)}")
        print(f"  Test:  {_fmt3(test_stats)}")

        for split_name, st in [('train', train_stats),
                               ('val', val_stats),
                               ('test', test_stats)]:
            if st['class_1'] == 0:
                print(f"\n✗ ERROR: {split_name} split has zero class-1 samples. "
                      f"No patient in this split ever has '{TARGET_CODE}'.")
                return
            if st['class_0'] == 0:
                print(f"\n✗ ERROR: {split_name} split has zero class-0 samples. "
                      f"Every patient in this split has '{TARGET_CODE}'.")
                return

        train_samples = balance_dataset(train_samples, seed=42)
        val_samples   = balance_dataset(val_samples,   seed=43)
        test_samples  = balance_dataset(test_samples,  seed=44)
        print(f"\nAfter balancing:")
        print(f"  Train samples: {len(train_samples)}")
        print(f"  Val samples:   {len(val_samples)}")
        print(f"  Test samples:  {len(test_samples)}")

    else:
        train_samples, _ = prepare_current_encounter_samples(
            dataset, TARGET_CODE, train_indices, None,
            sample_strategy=SAMPLE_STRATEGY
        )
        val_samples, _ = prepare_current_encounter_samples(
            dataset, TARGET_CODE, val_indices, None,
            sample_strategy=SAMPLE_STRATEGY
        )
        _, test_samples = prepare_current_encounter_samples(
            dataset, TARGET_CODE, None, test_indices,
            sample_strategy=SAMPLE_STRATEGY
        )

        if BALANCE:
            print(f"\n" + "=" * 70)
            print(f"BALANCING DATASET")
            print(f"=" * 70)

            print(f"\nBefore balancing:")
            print(f"  Train samples: {len(train_samples)}")
            print(f"  Val samples:   {len(val_samples)}")
            print(f"  Test samples:  {len(test_samples)}")

            train_samples = balance_dataset(train_samples, seed=42)
            val_samples = balance_dataset(val_samples, seed=43)
            test_samples = balance_dataset(test_samples, seed=44)

            print(f"\nAfter balancing:")
            print(f"  Train samples: {len(train_samples)}")
            print(f"  Val samples:   {len(val_samples)}")
            print(f"  Test samples:  {len(test_samples)}")

    if len(train_samples) == 0 or len(val_samples) == 0 or len(test_samples) == 0:
        print(f"\n✗ ERROR: Insufficient samples!")
        print(f"  Train: {len(train_samples)}")
        print(f"  Val:   {len(val_samples)}")
        print(f"  Test:  {len(test_samples)}")
        return

    effective_sample_strategy = (
        'first_occurrence' if TASK_MODE == 'task3' else SAMPLE_STRATEGY
    )

    print(f"\n" + "=" * 70)
    print(f"CREATING MODEL")
    print(f"=" * 70)

    encoder, model_cfg = load_encoder_for_model(MODEL_NAME, dataset, device)

    if model_cfg is not None and 'latent_dim' in model_cfg:
        latent_dim_used = model_cfg['latent_dim']
    else:
        latent_dim_used = FALLBACK_LATENT_DIM
    print(f"  Encoder latent_dim: {latent_dim_used}")

    is_pretrained = model_cfg is not None
    if is_pretrained and FREEZE_ENCODER:
        for p in encoder.parameters():
            p.requires_grad = False
        encoder.eval()
        print("  Encoder parameters: FROZEN (head-only training)")
    else:
        if is_pretrained:
            print("  Encoder parameters: trainable (fine-tuning)")
        else:
            print("  Encoder parameters: trainable (training from scratch)")

    model = EncoderMLPClassifier(
        encoder=encoder,
        latent_dim=latent_dim_used,
        hidden_dim=HIDDEN_DIM,
    )

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(f"✓ Model assembled successfully")
    print(f"  Total parameters:     {total_params:,}")
    print(f"  Trainable parameters: {trainable_params:,}")
    print(f"  MLP hidden dim:       {HIDDEN_DIM}")

    script_dir = os.path.dirname(os.path.abspath(__file__))
    os.makedirs(script_dir, exist_ok=True)
    freeze_tag = 'frozen' if (is_pretrained and FREEZE_ENCODER) else 'finetune'
    suffix = f"{MODEL_NAME}_{TASK_MODE}_{freeze_tag}_{TARGET_CODE}"

    history_csv = os.path.join(script_dir, f'onset_training_history_{suffix}.csv')
    results_json = os.path.join(script_dir, f'onset_test_results_{suffix}.json')
    curves_png = os.path.join(script_dir, f'onset_training_curves_{suffix}.png')
    classifier_ckpt = os.path.join(script_dir, f'best_onset_classifier_{suffix}.pt')

    if TRAIN_CLASSIFIER:
        model, history, best_threshold = train_encoder_mlp(
            model=model,
            train_samples=train_samples,
            val_samples=val_samples,
            dataset=dataset,
            sample_strategy=effective_sample_strategy,
            device=device,
            epochs=EPOCHS,
            lr=LR,
            batch_size=BATCH_SIZE,
            classifier_ckpt_path=classifier_ckpt,
        )
    else:
        model, best_threshold = load_trained_classifier(
            model=model,
            classifier_ckpt_path=classifier_ckpt,
            device=device,
        )
        history = {
            'train_loss': [],
            'val_loss': [],
            'val_acc': [],
            'val_f1': [],
            'val_auc': [],
            'val_ap': [],
            'val_threshold': [],
        }

    print(f"\n" + "=" * 70)
    print(f"FINAL EVALUATION ON TEST SET")
    print(f"=" * 70)

    results = final_evaluation(
        model=model,
        test_samples=test_samples,
        dataset=dataset,
        sample_strategy=effective_sample_strategy,
        device=device,
        batch_size=BATCH_SIZE,
        threshold=best_threshold,
    )

    embedding_save_prefix = os.path.join(
        script_dir, f'onset_embedding_space_{suffix}'
    )
    embedding_csv = os.path.join(
        script_dir, f'onset_test_embeddings_{suffix}.csv'
    )

    embedding_dict = collect_test_embeddings(
        model=model,
        samples=test_samples,
        dataset=dataset,
        sample_strategy=effective_sample_strategy,
        device=device,
        batch_size=BATCH_SIZE,
        threshold=best_threshold,
    )

    save_embedding_table(embedding_dict, embedding_csv)
    plot_embedding_space(
        embedding_dict,
        save_prefix=embedding_save_prefix,
        use_tsne=True,
    )

    print(f"\n{'=' * 70}")
    print(f"FINAL TEST RESULTS — {MODEL_NAME} ({freeze_tag})")
    print(f"{'=' * 70}")
    print(f"Target code:  {TARGET_CODE}")
    print(f"Test samples: {len(test_samples)}")
    print(f"\nClassification Metrics:")
    print(f"  Accuracy:   {results['accuracy']:.3f}")
    print(f"  Precision:  {results['precision']:.3f}")
    print(f"  Recall:     {results['recall']:.3f}")
    print(f"  F1 Score:   {results['f1']:.3f}")
    print(f"\nRanking Metrics:")
    print(f"  AUC-ROC:    {results['auc']:.3f}")
    print(f"  AP:         {results['ap']:.3f}")
    print(f"\nConfusion Matrix:")
    print(f"  {'':>12} {'Predicted 0':>12} {'Predicted 1':>12}")
    print(f"  {'True 0':<12} {results['tn']:>12d} {results['fp']:>12d}")
    print(f"  {'True 1':<12} {results['fn']:>12d} {results['tp']:>12d}")
    print(f"{'=' * 70}")

    print(f"\n" + "=" * 70)
    print(f"SAVING RESULTS")
    print(f"=" * 70)

    history_df = pd.DataFrame(history)
    history_df.to_csv(history_csv, index=False)
    print(f"✓ Saved training history to: {history_csv}")

    results_dict = {
        'model_name': MODEL_NAME,
        'task_mode': TASK_MODE,
        'freeze_encoder': bool(is_pretrained and FREEZE_ENCODER),
        'target_code': TARGET_CODE,
        'sample_strategy': SAMPLE_STRATEGY,
        'test_samples': len(test_samples),
        'balanced': BALANCE,
        'epochs': EPOCHS,
        'learning_rate': LR,
        'batch_size': BATCH_SIZE,
        'best_threshold': best_threshold,
        **results,
    }
    with open(results_json, 'w') as f:
        json.dump(results_dict, f, indent=2)
    print(f"✓ Saved test results to: {results_json}")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    if len(history['train_loss']) > 0:
        axes[0].plot(history['train_loss'], label='Train Loss', linewidth=2)
        axes[0].plot(history['val_loss'], label='Val Loss', linewidth=2)
        axes[0].legend()

        axes[1].plot(history['val_acc'], label='Val Accuracy', linewidth=2)
        axes[1].plot(history['val_f1'], label='Val F1', linewidth=2)
        axes[1].plot(history['val_auc'], label='Val AUC', linewidth=2)
        axes[1].plot(history['val_ap'], label='Val AP', linewidth=2)
        axes[1].legend()
    else:
        axes[0].text(0.5, 0.5, 'No training run\n(checkpoint loaded)', ha='center', va='center')
        axes[1].text(0.5, 0.5, 'No training run\n(checkpoint loaded)', ha='center', va='center')

    axes[0].set_xlabel('Epoch', fontweight='bold')
    axes[0].set_ylabel('Loss', fontweight='bold')
    axes[0].set_title(f'Loss — {MODEL_NAME} ({freeze_tag})', fontweight='bold')
    axes[0].grid(True, alpha=0.3)

    axes[1].set_xlabel('Epoch', fontweight='bold')
    axes[1].set_ylabel('Score', fontweight='bold')
    axes[1].set_title(f'Val metrics — {MODEL_NAME} ({freeze_tag})', fontweight='bold')
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(curves_png, dpi=300, bbox_inches='tight')
    print(f"✓ Saved training curves to: {curves_png}")

    print(f"\n{'=' * 70}")
    print(f"✓ EVALUATION COMPLETE  —  model={MODEL_NAME}, freeze={is_pretrained and FREEZE_ENCODER}")
    print(f"{'=' * 70}")
    print(f"\nFiles created:")
    print(f"  • {history_csv}")
    print(f"  • {results_json}")
    print(f"  • {curves_png}")
    print(f"  • {classifier_ckpt}")
    print(f"  • {embedding_csv}")
    print(f"  • {embedding_save_prefix}_pca.png")
    print(f"  • {embedding_save_prefix}_tsne.png")


if __name__ == "__main__":
    main()
