import sys
import os
import torch
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
import pandas as pd
from collections import Counter
import copy
import json
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.multiclass import OneVsRestClassifier
import warnings
warnings.filterwarnings('ignore')

project_root = os.path.dirname(os.path.abspath(__file__))
sys.path.append(project_root)

from src.configurations.configurator import Configurator
from src.utils.pyg_loader import HeteroJSONDataset
import torch.nn.functional as F
from src.nn_models.GVAE_paris_experi_retrieval_skip import (
    VariationalGCNEncoder,
    ConditionalVGAE_SkipRetrieval,
)
from src.utils.generation_utils import analyze_dataset



def global_frequency_baseline(dataset, num_classes, top_k=10, restrict_to_indices=None):
    all_codes = []

    if restrict_to_indices is not None:
        allowed_meta_ids = set()
        for idx in restrict_to_indices:
            data = dataset[idx]
            allowed_meta_ids.add(data.meta_id.item())
        meta_items = {
            mid: meta for mid, meta in dataset.meta.items()
            if mid in allowed_meta_ids
        }
    else:
        meta_items = dataset.meta

    for meta_id, meta in meta_items.items():
        y_hat_all_encs = meta.get("y_hat_batch_all_encs", {})
        for enc_name, label_vector in y_hat_all_encs.items():
            active_codes = torch.nonzero(label_vector).squeeze(-1).tolist()
            if isinstance(active_codes, int):
                active_codes = [active_codes]
            all_codes.extend(active_codes)

    code_counts = Counter(all_codes)
    top_k_codes = [c for c, _ in code_counts.most_common(top_k)]

    predictions = torch.zeros(num_classes, dtype=torch.float)
    for code_idx in top_k_codes:
        if code_idx < len(predictions):
            predictions[code_idx] = 1.0

    return predictions


def compute_global_code_frequencies(dataset, restrict_to_indices=None):
    all_code_freqs = Counter()

    if restrict_to_indices is not None:
        allowed_meta_ids = set()
        for idx in restrict_to_indices:
            data = dataset[idx]
            allowed_meta_ids.add(data.meta_id.item())
        meta_items = {
            mid: meta for mid, meta in dataset.meta.items()
            if mid in allowed_meta_ids
        }
    else:
        meta_items = dataset.meta

    for meta_obj in meta_items.values():
        for vec in meta_obj["y_hat_batch_all_encs"].values():
            active = torch.nonzero(vec).squeeze(-1)
            if isinstance(active, torch.Tensor) and active.dim() > 0:
                all_code_freqs.update(active.tolist())
            elif isinstance(active, torch.Tensor) and active.dim() == 0:
                all_code_freqs[active.item()] += 1

    return all_code_freqs


def patient_history_frequency_baseline(dataset, meta_id, mask_idx, num_classes, top_k=10):
    meta = dataset.meta[meta_id]
    encounter_time_dict = meta["encounter_time_dict"]

    encounter_order = [k for k, _ in sorted(encounter_time_dict.items(), key=lambda x: x[1])]
    past_encounters = encounter_order[:mask_idx]

    all_codes = []
    for enc in past_encounters:
        label_vec = meta["y_hat_batch_all_encs"].get(enc)
        if label_vec is None:
            continue
        active = torch.nonzero(label_vec).squeeze(-1).tolist()
        if isinstance(active, int):
            active = [active]
        all_codes.extend(active)

    predictions = torch.zeros(num_classes, dtype=torch.float)
    if len(all_codes) == 0:
        return predictions

    counts = Counter(all_codes)
    top_codes = [c for c, _ in counts.most_common(top_k)]
    for c in top_codes:
        if c < num_classes:
            predictions[c] = 1.0

    return predictions


def last_encounter_persistence_baseline(dataset, meta_id, mask_idx, num_classes, top_k=10):
    meta = dataset.meta[meta_id]
    encounter_time_dict = meta["encounter_time_dict"]

    encounter_order = [k for k, _ in sorted(encounter_time_dict.items(), key=lambda x: x[1])]

    if mask_idx == 0:
        return torch.zeros(num_classes, dtype=torch.float)

    last_encounter = encounter_order[mask_idx - 1]
    label_vec = meta["y_hat_batch_all_encs"].get(last_encounter)
    if label_vec is None:
        return torch.zeros(num_classes, dtype=torch.float)

    active_codes = torch.nonzero(label_vec).squeeze(-1).tolist()
    if isinstance(active_codes, int):
        active_codes = [active_codes]

    predictions = torch.zeros(num_classes, dtype=torch.float)
    for code in active_codes[:top_k]:
        if code < num_classes:
            predictions[code] = 1.0

    return predictions



def extract_history_features(dataset, meta_id, mask_idx, num_classes):
    meta = dataset.meta[meta_id]
    encounter_time_dict = meta["encounter_time_dict"]

    encounter_order = [k for k, _ in sorted(encounter_time_dict.items(), key=lambda x: x[1])]
    past_encounters = encounter_order[:mask_idx]

    code_counts = np.zeros(num_classes)
    recency_counts = np.zeros(num_classes)
    last_occurrence = np.full(num_classes, -1.0)

    for t, enc in enumerate(past_encounters):
        label_vec = meta["y_hat_batch_all_encs"].get(enc)
        if label_vec is None:
            continue

        active = torch.nonzero(label_vec).squeeze(-1).tolist()
        if isinstance(active, int):
            active = [active]

        recency_weight = (t + 1) / len(past_encounters) if len(past_encounters) > 0 else 0

        for code in active:
            if code < num_classes:
                code_counts[code] += 1
                recency_counts[code] += recency_weight
                last_occurrence[code] = t

    if len(past_encounters) > 0:
        time_since_last = (len(past_encounters) - 1 - last_occurrence) / len(past_encounters)
        time_since_last[last_occurrence == -1] = 1.0
    else:
        time_since_last = np.ones(num_classes)

    n_past_encounters = len(past_encounters)
    total_encounters = len(encounter_order)

    features = np.concatenate([
        code_counts,
        recency_counts,
        time_since_last,
        [n_past_encounters, total_encounters]
    ])

    return features


def train_logistic_regression_baseline(dataset, train_indices, num_classes):
    print("\nTraining Logistic Regression baseline...")

    X_train = []
    y_train = []

    for patient_idx in tqdm(train_indices, desc="Extracting features"):
        data = dataset[patient_idx]
        meta = dataset.meta[data.meta_id.item()]

        T = len(meta["encounter_time_dict"])
        if T < 3:
            continue

        encounter_order = [k for k, _ in sorted(meta["encounter_time_dict"].items(), key=lambda x: x[1])]

        for mask_idx in range(1, min(T, 10)):
            features = extract_history_features(dataset, data.meta_id.item(), mask_idx, num_classes)

            mask_encounter = encounter_order[mask_idx]
            label_vec = meta["y_hat_batch_all_encs"].get(mask_encounter)

            if label_vec is None:
                continue

            X_train.append(features)
            y_train.append(label_vec.numpy())

    X_train = np.array(X_train)
    y_train = np.array(y_train)

    print(f"Training samples: {len(X_train)}")
    print(f"Feature dimensions: {X_train.shape[1]}")

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    print("Training model (this may take a while)...")

    if len(X_train) > 1000:
        rng = np.random.default_rng(42)
        subset_idx = rng.choice(len(X_train), 1000, replace=False)
        X_train_scaled = X_train_scaled[subset_idx]
        y_train = y_train[subset_idx]
        print(f"Using subset of {len(X_train_scaled)} samples for faster training")

    clf = OneVsRestClassifier(
        LogisticRegression(max_iter=100, solver='lbfgs', random_state=42, n_jobs=-1),
        n_jobs=-1
    )
    clf.fit(X_train_scaled, y_train)

    print("✓ Logistic Regression trained")
    return clf, scaler


def predict_logistic_regression(clf, scaler, dataset, meta_id, mask_idx, num_classes):
    features = extract_history_features(dataset, meta_id, mask_idx, num_classes)
    features_scaled = scaler.transform(features.reshape(1, -1))
    predictions = clf.predict_proba(features_scaled)[0]
    return torch.tensor(predictions, dtype=torch.float)



def compute_head_tail_codes(dataset, head_fraction=0.2, restrict_to_indices=None):
    all_codes = []

    if restrict_to_indices is not None:
        allowed_meta_ids = set()
        for idx in restrict_to_indices:
            data = dataset[idx]
            allowed_meta_ids.add(data.meta_id.item())
        meta_items = {mid: m for mid, m in dataset.meta.items() if mid in allowed_meta_ids}
    else:
        meta_items = dataset.meta

    for meta in meta_items.values():
        for vec in meta["y_hat_batch_all_encs"].values():
            active = torch.nonzero(vec).squeeze(-1).tolist()
            if isinstance(active, int):
                active = [active]
            all_codes.extend(active)

    counts = Counter(all_codes)
    sorted_codes = [c for c, _ in counts.most_common()]

    split = int(len(sorted_codes) * head_fraction)
    head = set(sorted_codes[:split])
    tail = set(sorted_codes[split:])

    return head, tail


def mask_ground_truth(ground_truth, allowed_codes):
    masked = torch.zeros_like(ground_truth)
    for c in allowed_codes:
        if c < len(masked):
            masked[c] = ground_truth[c]
    return masked



def _resolve_mask_idx(encounter_order, mask_position):
    T = len(encounter_order)
    if mask_position == 'early':
        return min(1, T - 2)
    elif mask_position == 'middle':
        return T // 2
    elif mask_position == 'late':
        return max(T - 2, 1)
    else:
        raise ValueError(f"Unknown mask_position: {mask_position}")


def mask_encounter_codes(data, dataset, mask_position='middle'):
    meta_id = data.meta_id.item()

    if not hasattr(dataset, 'meta') or dataset.meta is None:
        return None, None, None, None, None
    if meta_id not in dataset.meta:
        return None, None, None, None, None

    meta = dataset.meta[meta_id]
    encounter_time_dict = meta.get("encounter_time_dict", {})
    if not encounter_time_dict:
        return None, None, None, None, None

    encounter_order = [k for k, v in sorted(encounter_time_dict.items(), key=lambda x: x[1])]
    T = len(encounter_order)
    if T < 3:
        return None, None, None, None, None

    mask_idx = _resolve_mask_idx(encounter_order, mask_position)
    mask_encounter_name = encounter_order[mask_idx]

    y_hat_all_encs = meta.get("y_hat_batch_all_encs", {})
    if mask_encounter_name not in y_hat_all_encs:
        return None, None, None, None, None

    ground_truth = y_hat_all_encs[mask_encounter_name].clone()

    masked_meta = copy.deepcopy(meta)
    masked_meta["y_hat_batch_all_encs"][mask_encounter_name] = torch.zeros_like(ground_truth)

    original_meta = dataset.meta[meta_id]
    dataset.meta[meta_id] = masked_meta

    return data, ground_truth, mask_encounter_name, mask_idx, original_meta


def mask_codes_subset(
    data, dataset, mask_position='middle',
    mask_fraction=0.2, weighting='random',
    global_code_freqs=None, seed=42
):
    rng_np = np.random.default_rng(seed)

    meta_id = data.meta_id.item()
    if not hasattr(dataset, 'meta') or dataset.meta is None:
        return None, None, None, None, None, None
    if meta_id not in dataset.meta:
        return None, None, None, None, None, None

    meta = dataset.meta[meta_id]
    encounter_time_dict = meta.get("encounter_time_dict", {})
    if not encounter_time_dict:
        return None, None, None, None, None, None

    encounter_order = [k for k, v in sorted(encounter_time_dict.items(), key=lambda x: x[1])]
    T = len(encounter_order)
    if T < 3:
        return None, None, None, None, None, None

    mask_idx = _resolve_mask_idx(encounter_order, mask_position)
    mask_encounter_name = encounter_order[mask_idx]

    y_hat_all_encs = meta.get("y_hat_batch_all_encs", {})
    if mask_encounter_name not in y_hat_all_encs:
        return None, None, None, None, None, None

    gt_original = y_hat_all_encs[mask_encounter_name].clone()
    active_codes = torch.nonzero(gt_original).squeeze(-1)

    if active_codes.dim() == 0:
        active_codes = active_codes.unsqueeze(0)
    if len(active_codes) == 0:
        return None, None, None, None, None, None

    n_to_mask = max(1, int(len(active_codes) * mask_fraction))
    active_np = active_codes.numpy()

    if weighting == 'random':
        weights = None

    elif weighting == 'frequent':
        hist_freqs = Counter()
        for enc_name in encounter_order[:mask_idx]:
            hist_vec = y_hat_all_encs.get(enc_name)
            if hist_vec is not None:
                hist_active = torch.nonzero(hist_vec).squeeze(-1)
                if hist_active.dim() == 0:
                    hist_active = hist_active.unsqueeze(0)
                hist_freqs.update(hist_active.tolist())

        w = np.array([hist_freqs.get(int(c), 0) for c in active_np], dtype=float)
        total = w.sum()
        weights = w / total if total > 0 else None

    elif weighting == 'rare':
        if global_code_freqs is None:
            raise ValueError("global_code_freqs must be provided when weighting='rare'")
        w = np.array([global_code_freqs.get(int(c), 0) for c in active_np], dtype=float)
        max_freq = w.max() if w.max() > 0 else 1.0
        w_inv = (max_freq + 1.0) - w
        weights = w_inv / w_inv.sum()

    else:
        raise ValueError(f"Unknown weighting: {weighting}")

    if weights is not None:
        weights = weights / weights.sum()
    try:
        codes_to_mask = rng_np.choice(active_np, n_to_mask, replace=False, p=weights)
    except ValueError:
        codes_to_mask = rng_np.choice(active_np, n_to_mask, replace=False)

    gt_masked = gt_original.clone()
    gt_masked[codes_to_mask] = 0.0

    masked_meta = copy.deepcopy(meta)
    masked_meta["y_hat_batch_all_encs"][mask_encounter_name] = gt_masked.clone()

    original_meta = dataset.meta[meta_id]
    dataset.meta[meta_id] = masked_meta

    return data, gt_masked, gt_original, mask_encounter_name, mask_idx, original_meta



def impute_codes_with_model(model, masked_data, mask_idx, dataset, device='cpu'):
    model.eval()
    masked_data = masked_data.to(device)

    meta_id = masked_data.meta_id.item()
    meta = dataset.meta[meta_id]

    encounter_time_dict = meta["encounter_time_dict"]
    encounter_order = [k for k, v in sorted(encounter_time_dict.items(), key=lambda x: x[1])]
    y_hat_all_encs = meta["y_hat_batch_all_encs"]

    skip_interval = getattr(model, "skip_interval", 5)
    skip_weight = getattr(model, "skip_weight", 0.3)

    with torch.no_grad():
        batch_tensor = torch.zeros(masked_data.num_nodes, dtype=torch.long, device=device)

        mu_q_pool, logstd_q_pool, _, _ = model.encoder(
            masked_data.x,
            masked_data.edge_index,
            masked_data,
            batch_tensor,
            context=None,
            dataset=dataset
        )

        z_pool = model.reparametrize(mu_q_pool, logstd_q_pool)

        z_patient = z_pool[0].squeeze()

        h_hazard = model.init_hazard_mlp(z_pool[0])
        h_struct = model.init_structure_mlp(z_pool[0])

        for step_idx in range(mask_idx):
            if step_idx % skip_interval == 0 and step_idx > 0:
                h_struct = h_struct + skip_weight * z_patient

            if step_idx == 0:
                label_emb = torch.zeros(model.encoder.latent_dim, device=device)
            else:
                prev_enc_name = encounter_order[step_idx - 1]
                prev_label_vector = y_hat_all_encs[prev_enc_name].to(device)
                label_emb = model.label_embedding(prev_label_vector)

            x_node = model.decoder_step_token + label_emb + z_patient

            h_hazard_new, _ = model.hazard_gru(
                x_node.unsqueeze(0).unsqueeze(0),
                h_hazard.unsqueeze(0).unsqueeze(0)
            )
            h_hazard = model.hazard_gru_norm(h_hazard_new).squeeze(0).squeeze(0)

            h_struct_new, _ = model.structure_gru(
                x_node.unsqueeze(0).unsqueeze(0),
                h_struct.unsqueeze(0).unsqueeze(0)
            )
            h_struct = model.structure_gru_norm(h_struct_new).squeeze(0).squeeze(0)

        combined = torch.cat([h_struct, z_patient], dim=-1)
        query = model.query_generator(combined)

        query_norm = F.normalize(query.unsqueeze(0), dim=-1)
        code_embeddings = model.code_memory()
        pred_scores = (query_norm @ code_embeddings.t()).squeeze(0)

        pred_probs = pred_scores

    return pred_probs.cpu()



def evaluate_imputation_metrics(predictions, ground_truth, top_k_list=[5, 10, 20]):
    results = {}

    gt_indices = torch.nonzero(ground_truth).squeeze(-1)
    if gt_indices.dim() == 0:
        gt_indices = gt_indices.unsqueeze(0)
    n_true_codes = len(gt_indices)

    if n_true_codes == 0:
        for k in top_k_list:
            results[f'recall@{k}'] = 0.0
            results[f'precision@{k}'] = 0.0
            results[f'f1@{k}'] = 0.0
        return results

    gt_set = set(gt_indices.tolist())

    for k in top_k_list:
        if isinstance(predictions, torch.Tensor):
            _, topk_idx = predictions.topk(min(k, len(predictions)))
        else:
            topk_idx = torch.nonzero(predictions).squeeze(-1)[:k]

        pred_set = set(topk_idx.tolist())
        hits = len(gt_set & pred_set)

        recall = hits / n_true_codes
        precision = hits / k if k > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall + 1e-8)

        results[f'recall@{k}'] = recall
        results[f'precision@{k}'] = precision
        results[f'f1@{k}'] = f1

    return results


def paired_bootstrap_test(df, metric_model, metric_baseline, n_bootstrap=1000, seed=42):
    rng = np.random.default_rng(seed)
    values_model = df[metric_model].values
    values_base = df[metric_baseline].values
    n = len(df)

    diffs = []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        diffs.append(values_model[idx].mean() - values_base[idx].mean())

    diffs = np.array(diffs)
    ci_low, ci_high = np.percentile(diffs, [2.5, 97.5])
    p_value = np.mean(diffs <= 0)

    return {
        "mean_diff": diffs.mean(),
        "ci_95": (ci_low, ci_high),
        "p_value": p_value
    }



def run_complete_evaluation(
    model,
    dataset,
    train_indices,
    test_indices,
    num_classes,
    mask_positions=('early', 'middle', 'late'),
    device='cpu',
    head_codes=None,
    tail_codes=None,
    use_logistic_regression=True
):
    results = []

    print("\nComputing global frequency baseline (train split)...")
    freq_baseline_preds = global_frequency_baseline(
        dataset, num_classes, top_k=10, restrict_to_indices=train_indices
    )

    logreg_model = logreg_scaler = None
    if use_logistic_regression:
        try:
            logreg_model, logreg_scaler = train_logistic_regression_baseline(
                dataset, train_indices, num_classes
            )
        except Exception as e:
            print(f"⚠️  Logistic Regression training failed: {e}")
            print("Continuing without Logistic Regression baseline...")
            use_logistic_regression = False

    print(f"\n{'=' * 70}")
    print(f"COMPREHENSIVE IMPUTATION EVALUATION")
    print(f"{'=' * 70}")
    print(f"Test patients : {len(test_indices)}")
    print(f"Mask positions: {list(mask_positions)}")
    print(f"Device        : {device}")
    print(f"Num classes   : {num_classes}")
    print(f"Baselines     : Global Freq, Patient Hist Freq, Last Encounter, "
          + ("LogReg, " if use_logistic_regression else "") + "VGAE")
    print(f"{'=' * 70}\n")

    for patient_idx in tqdm(test_indices, desc="Evaluating"):
        data = dataset[patient_idx]
        meta = dataset.meta[data.meta_id.item()]
        T = len(meta["encounter_time_dict"])
        if T < 3:
            continue

        for mask_pos in mask_positions:
            result = mask_encounter_codes(data, dataset, mask_position=mask_pos)
            if result[0] is None:
                continue

            masked_data, ground_truth, mask_enc_name, mask_idx, original_meta = result
            n_true_codes = ground_truth.sum().item()
            if n_true_codes == 0:
                dataset.meta[data.meta_id.item()] = original_meta
                continue

            pred_probs = impute_codes_with_model(model, masked_data, mask_idx, dataset, device)
            model_metrics = evaluate_imputation_metrics(pred_probs, ground_truth)

            freq_metrics = evaluate_imputation_metrics(freq_baseline_preds, ground_truth)

            hist_freq_preds = patient_history_frequency_baseline(
                dataset, meta_id=data.meta_id.item(),
                mask_idx=mask_idx, num_classes=num_classes, top_k=10
            )
            hist_freq_metrics = evaluate_imputation_metrics(hist_freq_preds, ground_truth)

            persist_preds = last_encounter_persistence_baseline(
                dataset, meta_id=data.meta_id.item(),
                mask_idx=mask_idx, num_classes=num_classes, top_k=10
            )
            persist_metrics = evaluate_imputation_metrics(persist_preds, ground_truth)

            empty_logreg = {f'recall@{k}': 0.0 for k in [5, 10, 20]}
            empty_logreg.update({f'precision@{k}': 0.0 for k in [5, 10, 20]})
            empty_logreg.update({f'f1@{k}': 0.0 for k in [5, 10, 20]})
            if use_logistic_regression and logreg_model is not None:
                try:
                    logreg_preds = predict_logistic_regression(
                        logreg_model, logreg_scaler, dataset,
                        data.meta_id.item(), mask_idx, num_classes
                    )
                    logreg_metrics = evaluate_imputation_metrics(logreg_preds, ground_truth)
                except Exception:
                    logreg_metrics = empty_logreg
            else:
                logreg_metrics = empty_logreg

            gt_head = mask_ground_truth(ground_truth, head_codes)
            gt_tail = mask_ground_truth(ground_truth, tail_codes)
            model_head = evaluate_imputation_metrics(pred_probs, gt_head)
            model_tail = evaluate_imputation_metrics(pred_probs, gt_tail)

            results.append({
                'patient_id': patient_idx,
                'trajectory_length': T,
                'mask_position': mask_pos,
                'mask_idx': mask_idx,
                'n_true_codes': n_true_codes,
                'vgae_recall@5': model_metrics['recall@5'],
                'vgae_recall@10': model_metrics['recall@10'],
                'vgae_recall@20': model_metrics['recall@20'],
                'vgae_precision@10': model_metrics['precision@10'],
                'vgae_f1@10': model_metrics['f1@10'],
                'global_freq_recall@5': freq_metrics['recall@5'],
                'global_freq_recall@10': freq_metrics['recall@10'],
                'global_freq_recall@20': freq_metrics['recall@20'],
                'global_freq_precision@10': freq_metrics['precision@10'],
                'global_freq_f1@10': freq_metrics['f1@10'],
                'hist_freq_recall@5': hist_freq_metrics['recall@5'],
                'hist_freq_recall@10': hist_freq_metrics['recall@10'],
                'hist_freq_recall@20': hist_freq_metrics['recall@20'],
                'hist_freq_precision@10': hist_freq_metrics['precision@10'],
                'hist_freq_f1@10': hist_freq_metrics['f1@10'],
                'persist_recall@5': persist_metrics['recall@5'],
                'persist_recall@10': persist_metrics['recall@10'],
                'persist_recall@20': persist_metrics['recall@20'],
                'persist_precision@10': persist_metrics['precision@10'],
                'persist_f1@10': persist_metrics['f1@10'],
                'logreg_recall@5': logreg_metrics['recall@5'],
                'logreg_recall@10': logreg_metrics['recall@10'],
                'logreg_recall@20': logreg_metrics['recall@20'],
                'logreg_precision@10': logreg_metrics['precision@10'],
                'logreg_f1@10': logreg_metrics['f1@10'],
                'vgae_head_recall@10': model_head['recall@10'],
                'vgae_tail_recall@10': model_tail['recall@10'],
                'n_head_codes': gt_head.sum().item(),
                'n_tail_codes': gt_tail.sum().item(),
            })

            dataset.meta[data.meta_id.item()] = original_meta

    return pd.DataFrame(results)



def _run_code_level_task(
    task_name, weighting,
    model, dataset, test_indices, num_classes,
    mask_positions, device,
    train_freq_baseline_preds,
    global_code_freqs,
    mask_fraction=0.2
):
    results = []

    print(f"\n{'=' * 70}")
    print(f"{task_name}")
    print(f"{'=' * 70}\n")

    for patient_idx in tqdm(test_indices, desc=task_name):
        data = dataset[patient_idx]
        meta = dataset.meta[data.meta_id.item()]
        T = len(meta["encounter_time_dict"])
        if T < 3:
            continue

        for mask_pos in mask_positions:
            pos_offset = {'early': 0, 'middle': 1, 'late': 2}.get(mask_pos, 0)
            seed = 42 + patient_idx * 3 + pos_offset

            result = mask_codes_subset(
                data, dataset,
                mask_position=mask_pos,
                mask_fraction=mask_fraction,
                weighting=weighting,
                global_code_freqs=global_code_freqs,
                seed=seed
            )

            if result[0] is None:
                continue

            masked_data, gt_masked, gt_original, mask_enc_name, mask_idx, original_meta = result

            codes_to_recover = torch.nonzero(gt_original - gt_masked).squeeze(-1)
            if codes_to_recover.dim() == 0:
                codes_to_recover = codes_to_recover.unsqueeze(0)
            n_to_recover = len(codes_to_recover)

            if n_to_recover == 0:
                dataset.meta[data.meta_id.item()] = original_meta
                continue

            gt_recovery = torch.zeros_like(gt_original)
            gt_recovery[codes_to_recover] = 1.0

            pred_probs = impute_codes_with_model(model, masked_data, mask_idx, dataset, device)

            model_metrics = evaluate_imputation_metrics(pred_probs, gt_recovery)
            freq_metrics = evaluate_imputation_metrics(train_freq_baseline_preds, gt_recovery)

            persist_preds = last_encounter_persistence_baseline(
                dataset, data.meta_id.item(), mask_idx, num_classes, top_k=10
            )
            persist_metrics = evaluate_imputation_metrics(persist_preds, gt_recovery)

            avg_recovered_freq = float(np.mean(
                [global_code_freqs.get(int(c), 0) for c in codes_to_recover]
            ))

            n_original = int(gt_original.sum().item())

            results.append({
                'patient_id': patient_idx,
                'trajectory_length': T,
                'mask_position': mask_pos,
                'mask_idx': mask_idx,
                'task': task_name,
                'weighting': weighting,
                'n_original_codes': n_original,
                'n_codes_to_recover': n_to_recover,
                'recovery_fraction': n_to_recover / n_original if n_original > 0 else 0.0,
                'avg_code_frequency': avg_recovered_freq,

                'vgae_recall@5': model_metrics['recall@5'],
                'vgae_recall@10': model_metrics['recall@10'],
                'vgae_recall@20': model_metrics['recall@20'],
                'vgae_f1@10': model_metrics['f1@10'],

                'freq_recall@10': freq_metrics['recall@10'],
                'persist_recall@10': persist_metrics['recall@10'],

                'improvement_over_freq': model_metrics['recall@10'] - freq_metrics['recall@10'],
                'improvement_over_persist': model_metrics['recall@10'] - persist_metrics['recall@10'],
            })

            dataset.meta[data.meta_id.item()] = original_meta

    return pd.DataFrame(results)


def evaluate_code_level_imputation(
    model, dataset, test_indices, num_classes,
    mask_positions=('middle',), device='cpu',
    train_freq_baseline_preds=None,
    global_code_freqs=None,
    mask_fraction=0.2
):
    return _run_code_level_task(
        task_name="TASK 1: Code-Level Imputation (Random 20% Masking)",
        weighting='random',
        model=model, dataset=dataset, test_indices=test_indices,
        num_classes=num_classes, mask_positions=mask_positions, device=device,
        train_freq_baseline_preds=train_freq_baseline_preds,
        global_code_freqs=global_code_freqs,
        mask_fraction=mask_fraction
    )


def evaluate_frequent_code_imputation(
    model, dataset, test_indices, num_classes,
    mask_positions=('middle',), device='cpu',
    train_freq_baseline_preds=None,
    global_code_freqs=None,
    mask_fraction=0.2
):
    return _run_code_level_task(
        task_name="TASK 2a: Frequent Code Imputation (Frequency-Weighted Masking)",
        weighting='frequent',
        model=model, dataset=dataset, test_indices=test_indices,
        num_classes=num_classes, mask_positions=mask_positions, device=device,
        train_freq_baseline_preds=train_freq_baseline_preds,
        global_code_freqs=global_code_freqs,
        mask_fraction=mask_fraction
    )


def evaluate_rare_code_recovery(
    model, dataset, test_indices, num_classes,
    mask_positions=('middle',), device='cpu',
    train_freq_baseline_preds=None,
    global_code_freqs=None,
    mask_fraction=0.2
):
    return _run_code_level_task(
        task_name="TASK 2b: Rare Code Recovery (Inverse-Frequency-Weighted Masking)",
        weighting='rare',
        model=model, dataset=dataset, test_indices=test_indices,
        num_classes=num_classes, mask_positions=mask_positions, device=device,
        train_freq_baseline_preds=train_freq_baseline_preds,
        global_code_freqs=global_code_freqs,
        mask_fraction=mask_fraction
    )



def print_complete_summary(results_df, use_logreg=True):
    print(f"\n{'=' * 80}")
    print(f"{'COMPREHENSIVE IMPUTATION EVALUATION RESULTS':^80}")
    print(f"{'=' * 80}\n")

    print(f"{'DATASET STATISTICS':^80}")
    print(f"{'-' * 80}")
    print(f"Total test cases                : {len(results_df)}")
    print(f"Avg trajectory length           : {results_df['trajectory_length'].mean():.1f} encounters")
    print(f"Avg codes per encounter         : {results_df['n_true_codes'].mean():.1f} codes")
    print(f"Median codes per encounter      : {results_df['n_true_codes'].median():.1f} codes")

    print(f"\n{'OVERALL PERFORMANCE - ALL BASELINES':^80}")
    print(f"{'-' * 80}")
    print(f"{'Method':<30} {'Recall@10':>12} {'Precision@10':>12} {'F1@10':>12}")
    print(f"{'-' * 80}")

    methods = [
        ('VGAE (Ours)',            'vgae'),
        ('Patient Hist Frequency', 'hist_freq'),
        ('Last Encounter Persist', 'persist'),
        ('Global Frequency',       'global_freq'),
    ]
    if use_logreg:
        methods.insert(3, ('Logistic Regression', 'logreg'))

    for name, prefix in methods:
        r10 = results_df[f'{prefix}_recall@10'].mean()
        p10 = results_df[f'{prefix}_precision@10'].mean()
        f1  = results_df[f'{prefix}_f1@10'].mean()
        print(f"{name:<30} {r10:>12.3f} {p10:>12.3f} {f1:>12.3f}")

    print(f"\n{'PERFORMANCE BY TRAJECTORY POSITION':^80}")
    print(f"{'-' * 80}")
    print(f"{'Position':<15} {'N':>8} {'VGAE R@10':>12} {'Hist Freq R@10':>14} {'Persist R@10':>13}")
    print(f"{'-' * 80}")
    for pos in ['early', 'middle', 'late']:
        pos_df = results_df[results_df['mask_position'] == pos]
        if len(pos_df) > 0:
            print(f"{pos.capitalize():<15} {len(pos_df):>8} "
                  f"{pos_df['vgae_recall@10'].mean():>12.3f} "
                  f"{pos_df['hist_freq_recall@10'].mean():>14.3f} "
                  f"{pos_df['persist_recall@10'].mean():>13.3f}")

    print(f"\n{'HEAD VS TAIL CODE PERFORMANCE':^80}")
    print(f"{'-' * 80}")
    head_r = results_df['vgae_head_recall@10'].mean()
    tail_r = results_df['vgae_tail_recall@10'].mean()
    print(f"Avg head codes per encounter (top 20% frequent): {results_df['n_head_codes'].mean():.1f}")
    print(f"Avg tail codes per encounter (bottom 80% rare) : {results_df['n_tail_codes'].mean():.1f}")
    print(f"VGAE Recall@10 — head: {head_r:.3f}  |  tail: {tail_r:.3f}")

    print(f"\n{'=' * 80}\n")


def print_task_summary(task_label, results_df):
    print(f"\n{task_label}")
    print(f"{'-' * 70}")
    print(f"Samples: {len(results_df)}")
    for col, name in [
        ('vgae_recall@10',    'VGAE Recall@10'),
        ('freq_recall@10',    'Freq Recall@10'),
        ('persist_recall@10', 'Persist Recall@10'),
    ]:
        print(f"  {name:<22}: {results_df[col].mean():.3f} ± {results_df[col].std():.3f}")
    print(f"  Avg improvement over Freq   : {results_df['improvement_over_freq'].mean():+.3f}")
    print(f"  Avg improvement over Persist: {results_df['improvement_over_persist'].mean():+.3f}")


def plot_complete_results(results_df, save_dir='plots', use_logreg=True):
    os.makedirs(save_dir, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))

    k_values = [5, 10, 20]

    ax = axes[0, 0]
    ax.plot(k_values, [results_df[f'vgae_recall@{k}'].mean() for k in k_values],
            'o-', lw=2.5, ms=10, label='VGAE', color='#667eea')
    ax.plot(k_values, [results_df[f'hist_freq_recall@{k}'].mean() for k in k_values],
            's-', lw=2.5, ms=10, label='Patient Hist Freq', color='#f093fb')
    ax.plot(k_values, [results_df[f'persist_recall@{k}'].mean() for k in k_values],
            '^-', lw=2.5, ms=10, label='Last Encounter', color='#764ba2')
    ax.plot(k_values, [results_df[f'global_freq_recall@{k}'].mean() for k in k_values],
            'D-', lw=2.5, ms=10, label='Global Freq', color='#fad0c4', alpha=0.7)
    if use_logreg:
        lr = [results_df[f'logreg_recall@{k}'].mean() for k in k_values]
        if max(lr) > 0:
            ax.plot(k_values, lr, 'v-', lw=2.5, ms=10, label='LogReg', color='#48c6ef')
    ax.set(xlabel='K (number of predictions)', ylabel='Recall@K',
           title='Recall vs. Prediction Count')
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9)

    ax = axes[0, 1]
    positions = ['early', 'middle', 'late']
    x = np.arange(len(positions))
    width = 0.25
    ax.bar(x - width, [results_df[results_df['mask_position']==p]['vgae_f1@10'].mean() for p in positions],
           width, label='VGAE', color='#667eea', alpha=0.8)
    ax.bar(x, [results_df[results_df['mask_position']==p]['hist_freq_f1@10'].mean() for p in positions],
           width, label='Hist Freq', color='#f093fb', alpha=0.8)
    ax.bar(x + width, [results_df[results_df['mask_position']==p]['persist_f1@10'].mean() for p in positions],
           width, label='Persist', color='#764ba2', alpha=0.8)
    ax.set(xlabel='Encounter Position', ylabel='F1@10',
           title='F1 Score by Trajectory Position')
    ax.set_xticks(x)
    ax.set_xticklabels([p.capitalize() for p in positions])
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3, axis='y')

    ax = axes[1, 0]
    head_r = results_df['vgae_head_recall@10'].mean()
    tail_r = results_df['vgae_tail_recall@10'].mean()
    bars = ax.bar(['Head Codes\n(Frequent)', 'Tail Codes\n(Rare)'],
                  [head_r, tail_r], color=['#667eea', '#f093fb'], alpha=0.8, width=0.6)
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., h, f'{h:.3f}',
                ha='center', va='bottom', fontsize=11, fontweight='bold')
    ax.set(ylabel='Recall@10', title='VGAE: Frequent vs Rare Codes')
    ax.set_ylim([0, max(head_r, tail_r) * 1.2])
    ax.grid(alpha=0.3, axis='y')

    ax = axes[1, 1]
    methods  = ['VGAE', 'Hist Freq', 'Persist', 'Global Freq']
    prefixes = ['vgae', 'hist_freq', 'persist', 'global_freq']
    colors   = ['#667eea', '#f093fb', '#764ba2', '#fad0c4']
    if use_logreg and results_df['logreg_recall@10'].mean() > 0:
        methods.insert(3, 'LogReg');  prefixes.insert(3, 'logreg')
        colors.insert(3, '#48c6ef')
    recalls = [results_df[f'{p}_recall@10'].mean() for p in prefixes]
    bars = ax.barh(methods, recalls, color=colors, alpha=0.8)
    for bar in bars:
        w = bar.get_width()
        ax.text(w, bar.get_y() + bar.get_height()/2., f'{w:.3f}',
                ha='left', va='center', fontsize=10, fontweight='bold')
    ax.set(xlabel='Recall@10', title='Overall Baseline Comparison')
    ax.grid(alpha=0.3, axis='x')

    plt.tight_layout()
    save_path = os.path.join(save_dir, 'imputation_evaluation_complete.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"\nSaved comprehensive plots to: {save_path}")
    plt.close()


def plot_task_results(code_level_df, freq_df, rare_df, save_dir='plots'):
    os.makedirs(save_dir, exist_ok=True)
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))

    tasks       = ['Random\n(20%)', 'Frequent\nWeighted', 'Rare\nWeighted']
    task_dfs    = [code_level_df, freq_df, rare_df]
    task_colors = ['#667eea', '#f093fb', '#764ba2']

    ax = axes[0, 0]
    x = np.arange(len(tasks)); width = 0.25
    ax.bar(x - width, [d['vgae_recall@10'].mean() for d in task_dfs],
           width, label='VGAE', color='#667eea', alpha=0.8)
    ax.bar(x, [d['freq_recall@10'].mean() for d in task_dfs],
           width, label='Frequency', color='#f093fb', alpha=0.8)
    ax.bar(x + width, [d['persist_recall@10'].mean() for d in task_dfs],
           width, label='Persistence', color='#764ba2', alpha=0.8)
    ax.set(ylabel='Recall@10', title='Overall Performance Across Tasks')
    ax.set_xticks(x); ax.set_xticklabels(tasks, fontsize=9)
    ax.legend(fontsize=9); ax.grid(alpha=0.3, axis='y')

    ax = axes[0, 1]
    k_values = [5, 10, 20]
    for df, label, color in zip(task_dfs, tasks, task_colors):
        ax.plot(k_values, [df[f'vgae_recall@{k}'].mean() for k in k_values],
                'o-', lw=2.5, ms=8, label=label.replace('\n', ' '), color=color)
    ax.set(xlabel='K', ylabel='Recall@K', title='VGAE Recall@K Across Tasks')
    ax.legend(fontsize=9); ax.grid(alpha=0.3)

    ax = axes[0, 2]
    imp_freq    = [d['improvement_over_freq'].mean() for d in task_dfs]
    imp_persist = [d['improvement_over_persist'].mean() for d in task_dfs]
    x = np.arange(len(tasks)); width = 0.35
    ax.bar(x - width/2, imp_freq,    width, label='vs Frequency',  color='#48c6ef', alpha=0.8)
    ax.bar(x + width/2, imp_persist, width, label='vs Persistence', color='#fa709a', alpha=0.8)
    ax.axhline(0, color='black', lw=0.8)
    ax.set(ylabel='Mean Δ Recall@10', title='VGAE Advantage Over Baselines')
    ax.set_xticks(x); ax.set_xticklabels(tasks, fontsize=9)
    ax.legend(fontsize=9); ax.grid(alpha=0.3, axis='y')

    ax = axes[1, 0]
    for df, label, color in zip(task_dfs, tasks, task_colors):
        ax.hist(df['vgae_recall@10'], bins=15, alpha=0.6,
                label=label.replace('\n', ' '), color=color)
    ax.set(xlabel='VGAE Recall@10', ylabel='Frequency',
           title='Distribution of VGAE Performance')
    ax.legend(fontsize=9); ax.grid(alpha=0.3, axis='y')

    ax = axes[1, 1]
    bin_labels = ['0–10%', '10–20%', '>20%']
    for df, label, color in zip([code_level_df, rare_df],
                                 ['Random', 'Rare'],
                                 ['#667eea', '#764ba2']):
        df = df.copy()
        df['recovery_bin'] = pd.cut(
            df['recovery_fraction'],
            bins=[0, 0.1, 0.2, 1.0],
            labels=bin_labels,
            include_lowest=True
        )
        grouped = df.groupby('recovery_bin', observed=True)['vgae_recall@10'].mean()
        ax.plot(range(len(grouped)), grouped.values,
                'o-', lw=2, ms=8, label=label, color=color)
    ax.set(xlabel='Codes to Recover (%)', ylabel='VGAE Recall@10',
           title='Performance vs Recovery Amount')
    ax.set_xticks(range(len(bin_labels))); ax.set_xticklabels(bin_labels)
    ax.legend(fontsize=9); ax.grid(alpha=0.3)

    ax = axes[1, 2]
    rare_plot = rare_df.copy()
    try:
        rare_plot['freq_bin'] = pd.qcut(
            rare_plot['avg_code_frequency'], q=3,
            labels=['Low\n(rare)', 'Med', 'High\n(common)'],
            duplicates='drop'
        )
        freq_groups = rare_plot.groupby('freq_bin', observed=True)['vgae_recall@10'].mean()
        colors_bar = ['#f093fb', '#667eea', '#764ba2'][:len(freq_groups)]
        bars = ax.bar(range(len(freq_groups)), freq_groups.values,
                      color=colors_bar, alpha=0.8)
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., h, f'{h:.3f}',
                    ha='center', va='bottom', fontsize=10, fontweight='bold')
        ax.set_xticks(range(len(freq_groups)))
        ax.set_xticklabels(freq_groups.index)
    except Exception:
        ax.text(0.5, 0.5, 'Insufficient\nvariance', ha='center', va='center',
                transform=ax.transAxes)
    ax.set(xlabel='Code Frequency Bin', ylabel='VGAE Recall@10',
           title='Tail Robustness: Performance vs Rarity')
    ax.grid(alpha=0.3, axis='y')

    plt.tight_layout()
    save_path = os.path.join(save_dir, 'task_experiments.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved task experiment plots to: {save_path}")
    plt.close()



def main():

    configurator = Configurator()
    config = configurator.get_config(
        "/Users/mibahn/PycharmProjects/graph-learning/src/configurations/sup_graph_gat_config.yaml",
        "sup_graph_gat_config.yaml"
    )
    main_context = configurator.get_main_context(params=None)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    print("\nLoading dataset...")
    data_meta = analyze_dataset(os.path.join(main_context['data_file_path'], "raw"))

    dataset = HeteroJSONDataset(
        root=main_context['data_file_path'],
        label_codes=main_context['icd_codes'],
        context_drop=main_context['context_drop'],
        super_node=False,
        embedding_type=main_context['embedding_type'],
        encounter_dicts=data_meta["patient_encounter_dict"],
        use_svd_embeddings=True
    )
    print(f"Dataset loaded: {len(dataset)} patients")

    if not hasattr(dataset, 'meta') or not dataset.meta or len(dataset.meta) == 0:
        print("⚠️  Meta not loaded properly, forcing reload...")
        meta_path = os.path.join(dataset.processed_dir, "meta.pt")
        if os.path.exists(meta_path):
            dataset.meta = torch.load(meta_path)
            print(f"✓ Loaded meta with {len(dataset.meta)} entries")
        else:
            print("✗ ERROR: Meta file not found")
            return

    print(f"✓ Meta loaded: {len(dataset.meta)} entries")

    n = len(dataset)
    cutoff = int(n * 0.8)
    train_indices = list(range(0, cutoff))
    test_indices  = list(range(cutoff, n))
    print(f"Train: {len(train_indices)}  |  Test: {len(test_indices)}")

    print("\nLoading trained model...")
    script_dir = os.path.dirname(os.path.abspath(__file__))
    checkpoint_path = os.path.normpath(os.path.join(
        script_dir, "..", "checkpoints",
        "skip_retrieval_sup_graph_gat_read", "best_model.pt"
    ))
    config_path = os.path.normpath(os.path.join(
        script_dir, "..", "checkpoints",
        "skip_retrieval_sup_graph_gat_read", "best_model_config.json"
    ))

    if not os.path.exists(checkpoint_path) or not os.path.exists(config_path):
        print("✗ ERROR: Checkpoint or config not found")
        print(f"   checkpoint_path : {checkpoint_path}  exists={os.path.exists(checkpoint_path)}")
        print(f"   config_path     : {config_path}  exists={os.path.exists(config_path)}")
        print(f"   cwd             : {os.getcwd()}")
        print(f"   script_dir      : {script_dir}")
        return

    with open(config_path) as f:
        model_config = json.load(f)

    encoder = VariationalGCNEncoder(
        model_config['in_channels'], model_config['latent_dim'], model_config['context_dim'], num_labels=model_config['classes']
    ).to(device)

    model = ConditionalVGAE_SkipRetrieval(
        encoder=encoder,
        in_channels=model_config['in_channels'],
        latent_dim=model_config['latent_dim'],
        classes=model_config['classes'],
        largest_encounter_size=model_config['largest_encounter_size'],
        embedding_dim=model_config.get('embedding_dim', 768),
        temperature=model_config.get('temperature', 0.07),
        retrieval_weight=model_config.get('retrieval_weight', 100.0),
    ).to(device)

    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.eval()
    print(f"✓ Model loaded from: {checkpoint_path}")

    classes = model_config['classes']

    print("\nPre-computing train-split statistics...")
    head_codes, tail_codes = compute_head_tail_codes(
        dataset, head_fraction=0.2, restrict_to_indices=train_indices
    )
    print(f"  Head codes (top 20%): {len(head_codes)}  |  Tail: {len(tail_codes)}")

    train_freq_baseline_preds = global_frequency_baseline(
        dataset, classes, top_k=10, restrict_to_indices=train_indices
    )

    global_code_freqs = compute_global_code_frequencies(dataset, restrict_to_indices=train_indices)
    print(f"  Global code frequencies computed for {len(global_code_freqs)} unique codes")

    results_df = run_complete_evaluation(
        model=model,
        dataset=dataset,
        train_indices=train_indices,
        test_indices=test_indices,
        num_classes=classes,
        mask_positions=['early', 'middle', 'late'],
        device=device,
        head_codes=head_codes,
        tail_codes=tail_codes,
        use_logistic_regression=False
    )

    use_logreg = results_df['logreg_recall@10'].mean() > 0

    print("\n" + "=" * 80)
    print("STATISTICAL SIGNIFICANCE TESTS (encounter-level)")
    print("=" * 80)
    baselines = [
        ('Global Frequency',          'global_freq_f1@10'),
        ('Patient History Frequency', 'hist_freq_f1@10'),
        ('Last Encounter Persistence','persist_f1@10'),
    ]
    if use_logreg:
        baselines.append(('Logistic Regression', 'logreg_f1@10'))

    for name, metric in baselines:
        t = paired_bootstrap_test(results_df, 'vgae_f1@10', metric)
        print(f"\nVGAE vs {name} (F1@10):")
        print(f"  Mean diff : {t['mean_diff']:+.4f}")
        print(f"  95% CI    : [{t['ci_95'][0]:.4f}, {t['ci_95'][1]:.4f}]")
        print(f"  p-value   : {t['p_value']:.4f}  "
              f"{'✓ Significant' if t['p_value'] < 0.05 else '✗ Not significant'}")

    eval_dir = script_dir
    plot_dir = os.path.normpath(os.path.join(script_dir, "..", "plots"))
    os.makedirs(eval_dir, exist_ok=True)
    os.makedirs(plot_dir, exist_ok=True)

    results_df.to_csv(os.path.join(eval_dir, 'imputation_results_retrieval_skip.csv'), index=False)
    print_complete_summary(results_df, use_logreg=use_logreg)
    plot_complete_results(results_df, save_dir=plot_dir, use_logreg=use_logreg)

    print("\n" + "=" * 80)
    print("CODE-LEVEL IMPUTATION TASKS")
    print("=" * 80)

    code_level_df = evaluate_code_level_imputation(
        model=model, dataset=dataset, test_indices=test_indices,
        num_classes=classes, mask_positions=['middle'], device=device,
        train_freq_baseline_preds=train_freq_baseline_preds,
        global_code_freqs=global_code_freqs
    )

    freq_code_df = evaluate_frequent_code_imputation(
        model=model, dataset=dataset, test_indices=test_indices,
        num_classes=classes, mask_positions=['middle'], device=device,
        train_freq_baseline_preds=train_freq_baseline_preds,
        global_code_freqs=global_code_freqs
    )

    rare_code_df = evaluate_rare_code_recovery(
        model=model, dataset=dataset, test_indices=test_indices,
        num_classes=classes, mask_positions=['middle'], device=device,
        train_freq_baseline_preds=train_freq_baseline_preds,
        global_code_freqs=global_code_freqs
    )

    code_level_df.to_csv(os.path.join(eval_dir, 'task1_code_level_imputation_retrieval_skip.csv'), index=False)
    freq_code_df.to_csv(os.path.join(eval_dir, 'task2a_frequent_code_imputation_retrieval_skip.csv'), index=False)
    rare_code_df.to_csv(os.path.join(eval_dir, 'task2b_rare_code_recovery_retrieval_skip.csv'), index=False)

    print("\n" + "=" * 80)
    print("TASK SUMMARIES")
    print("=" * 80)
    print_task_summary("TASK 1 : Code-Level Imputation (Random 20%)",         code_level_df)
    print_task_summary("TASK 2a: Frequent Code Imputation (Freq-Weighted)",   freq_code_df)
    print_task_summary("TASK 2b: Rare Code Recovery (Inv-Freq-Weighted)",     rare_code_df)

    print("\n" + "=" * 80)
    print("STATISTICAL SIGNIFICANCE: CODE-LEVEL TASKS")
    print("=" * 80)
    for label, df in [
        ('Task 1 (Random)',      code_level_df),
        ('Task 2a (Frequent)',   freq_code_df),
        ('Task 2b (Rare)',       rare_code_df),
    ]:
        tf = paired_bootstrap_test(df, 'vgae_recall@10', 'freq_recall@10')
        tp = paired_bootstrap_test(df, 'vgae_recall@10', 'persist_recall@10')
        print(f"\n{label}:")
        print(f"  vs Frequency : Δ={tf['mean_diff']:+.4f}, p={tf['p_value']:.4f} "
              f"{'✓' if tf['p_value'] < 0.05 else '✗'}")
        print(f"  vs Persistence: Δ={tp['mean_diff']:+.4f}, p={tp['p_value']:.4f} "
              f"{'✓' if tp['p_value'] < 0.05 else '✗'}")

    plot_task_results(code_level_df, freq_code_df, rare_code_df, save_dir=plot_dir)

    print("\n✓ Evaluation complete.")
    print("\nFiles created:")
    print("  • imputation_results_complete.csv")
    print("  • task1_code_level_imputation.csv")
    print("  • task2a_frequent_code_imputation.csv")
    print("  • task2b_rare_code_recovery.csv")
    print("  • plots/imputation_evaluation_complete.png")
    print("  • plots/task_experiments.png")

    print("\n" + "=" * 80)
    print("BASELINE REFERENCES")
    print("=" * 80)
    print("""
[1] Choi et al. (2016). Doctor AI: Predicting clinical events via recurrent neural networks.
    JMLR W&CP 56, 301-318.  → Last Encounter Persistence baseline

[2] Rasmy et al. (2021). Med-BERT: pretrained contextualized embeddings on large-scale
    structured EHR for disease prediction. NPJ Digital Medicine 4(1), 86.
    → Frequency baselines (global and patient-specific)

[3] Mullenbach et al. (2018). Explainable prediction of medical codes from clinical text.
    NAACL-HLT, 1101-1111.  → Logistic Regression baseline
    """)
    print("=" * 80)


if __name__ == "__main__":
    main()

