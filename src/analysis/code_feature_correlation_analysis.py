import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from collections import defaultdict, Counter
import argparse
import os
import sys
from sklearn.metrics import mutual_info_score
from sklearn.cluster import KMeans
from tqdm import tqdm

from src.utils.pyg_loader import HeteroJSONDataset
from src.utils.generation_utils import analyze_dataset
from torch_geometric.loader import DataLoader


def extract_z_pool_embeddings(model, dataset, device='cpu', batch_size=15):

    print("\n" + "="*70)
    print("EXTRACTING Z_POOL EMBEDDINGS")
    print("="*70)

    model.eval()
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    z_pool_all = []
    patient_codes_all = []
    patient_ids_all = []

    with torch.no_grad():
        for batch_idx, data in enumerate(dataloader):
            data = data.to(device)

            mu_q_pool, logstd_q_pool, _, _ = model.encoder(
                data.x, data.edge_index, data, data.batch,
                context=None, dataset=dataset
            )

            z_pool = mu_q_pool

            for graph_id_idx, graph_id in enumerate(data.meta_id):
                patient_id = graph_id.item()

                z_pool_all.append(z_pool[graph_id_idx].cpu().clone())
                patient_ids_all.append(patient_id)

                all_codes_for_patient = set()
                label_vector_per_encounter = dataset.meta[patient_id]["y_hat_batch_all_encs"]

                for encounter_name, encounter_label_vector in label_vector_per_encounter.items():
                    code_indices = torch.nonzero(encounter_label_vector).squeeze(-1).tolist()
                    if isinstance(code_indices, int):
                        code_indices = [code_indices]
                    all_codes_for_patient.update(code_indices)

                patient_codes_all.append(all_codes_for_patient)

            if batch_idx % 10 == 0:
                print(f"  Processed {batch_idx * batch_size} patients...")

    print(f"\n✓ Extracted z_pool for {len(z_pool_all)} patients")
    print(f"  z_pool dimension: {z_pool_all[0].shape[0]}")
    print("="*70 + "\n")

    return z_pool_all, patient_codes_all, patient_ids_all


current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, '../..'))
sys.path.insert(0, project_root)

from src.utils.pyg_loader import HeteroJSONDataset
from src.utils.generation_utils import analyze_dataset



def extract_code_features(dataset, train_indices):

    print("\n" + "="*70)
    print("EXTRACTING STRUCTURAL FEATURES FOR EACH CODE")
    print("="*70)

    code_features = defaultdict(lambda: {
        'encounter_sizes': [],
        'relative_positions': [],
        'patient_trajectory_lengths': [],
        'co_occurrence_counts': Counter(),
        'total_occurrences': 0,
        'first_appearances': [],
        'recurrences': [],
        'predecessor_codes': [],
        'successor_codes': [],
    })

    allowed_meta_ids = set()
    for idx in train_indices:
        data = dataset[idx]
        allowed_meta_ids.add(data.meta_id.item())

    meta_items = {
        mid: meta for mid, meta in dataset.meta.items()
        if mid in allowed_meta_ids
    }

    print(f"\nProcessing {len(meta_items)} patients...")

    for patient_idx, (patient_id, meta) in enumerate(meta_items.items()):
        encounters = meta["y_hat_batch_all_encs"]
        encounter_list = list(encounters.items())
        num_encounters = len(encounter_list)

        patient_code_positions = defaultdict(list)

        for enc_idx, (enc_name, label_vector) in enumerate(encounter_list):
            code_indices = torch.nonzero(label_vector).squeeze(-1).tolist()
            if isinstance(code_indices, int):
                code_indices = [code_indices]

            for code_idx in code_indices:
                patient_code_positions[code_idx].append(enc_idx)

        for enc_idx, (enc_name, label_vector) in enumerate(encounter_list):
            code_indices = torch.nonzero(label_vector).squeeze(-1).tolist()
            if isinstance(code_indices, int):
                code_indices = [code_indices]

            encounter_size = len(code_indices)
            relative_position = enc_idx / max(num_encounters - 1, 1)

            predecessor_codes = set()
            if enc_idx > 0:
                prev_label_vector = encounter_list[enc_idx - 1][1]
                predecessor_codes = set(torch.nonzero(prev_label_vector).squeeze(-1).tolist())
                if isinstance(list(predecessor_codes)[0] if predecessor_codes else None, int):
                    pass
                else:
                    predecessor_codes = {int(c) for c in predecessor_codes}

            successor_codes = set()
            if enc_idx < num_encounters - 1:
                next_label_vector = encounter_list[enc_idx + 1][1]
                successor_codes = set(torch.nonzero(next_label_vector).squeeze(-1).tolist())
                if isinstance(list(successor_codes)[0] if successor_codes else None, int):
                    pass
                else:
                    successor_codes = {int(c) for c in successor_codes}

            for code_idx in code_indices:
                code_features[code_idx]['encounter_sizes'].append(encounter_size)
                code_features[code_idx]['relative_positions'].append(relative_position)
                code_features[code_idx]['patient_trajectory_lengths'].append(num_encounters)
                code_features[code_idx]['total_occurrences'] += 1

                code_features[code_idx]['predecessor_codes'].append(predecessor_codes)
                code_features[code_idx]['successor_codes'].append(successor_codes)

                for other_code_idx in code_indices:
                    if other_code_idx != code_idx:
                        code_features[code_idx]['co_occurrence_counts'][other_code_idx] += 1

        for code_idx, positions in patient_code_positions.items():
            first_pos = positions[0] / max(num_encounters - 1, 1)
            code_features[code_idx]['first_appearances'].append(first_pos)

            recurrence_count = len(positions) - 1
            code_features[code_idx]['recurrences'].append(recurrence_count)

        if (patient_idx + 1) % 100 == 0:
            print(f"  Processed {patient_idx + 1}/{len(meta_items)} patients...")

    print(f"\n✓ Extracted features for {len(code_features)} codes")
    print("="*70 + "\n")

    return dict(code_features)


def compute_feature_statistics(code_features):

    print("\n" + "="*70)
    print("COMPUTING FEATURE STATISTICS")
    print("="*70)

    stats_list = []

    for code_idx, features in code_features.items():
        enc_sizes = np.array(features['encounter_sizes'])
        rel_pos = np.array(features['relative_positions'])
        traj_lens = np.array(features['patient_trajectory_lengths'])
        co_occur = features['co_occurrence_counts']

        first_apps = np.array(features['first_appearances'])
        recurrences = np.array(features['recurrences'])

        if len(rel_pos) > 1:
            bins = np.histogram(rel_pos, bins=10, range=(0, 1))[0]
            probs = (bins + 1e-10) / (bins.sum() + 1e-9)
            position_entropy = -np.sum(probs * np.log(probs + 1e-10))
        else:
            position_entropy = 0.0

        recurrence_rate = (recurrences > 0).sum() / max(len(recurrences), 1)

        stats_dict = {
            'code_idx': code_idx,

            'mean_encounter_size': enc_sizes.mean(),
            'median_encounter_size': np.median(enc_sizes),
            'std_encounter_size': enc_sizes.std(),
            'min_encounter_size': enc_sizes.min(),
            'max_encounter_size': enc_sizes.max(),

            'mean_relative_position': rel_pos.mean(),
            'median_relative_position': np.median(rel_pos),
            'std_relative_position': rel_pos.std(),

            'mean_trajectory_length': traj_lens.mean(),
            'median_trajectory_length': np.median(traj_lens),
            'std_trajectory_length': traj_lens.std(),

            'num_unique_co_occurrences': len(co_occur),
            'max_co_occurrence_count': max(co_occur.values()) if co_occur else 0,
            'mean_co_occurrence_count': np.mean(list(co_occur.values())) if co_occur else 0,

            'total_occurrences': features['total_occurrences'],

            'position_entropy': position_entropy,
            'mean_first_appearance': first_apps.mean() if len(first_apps) > 0 else 0.0,
            'std_first_appearance': first_apps.std() if len(first_apps) > 0 else 0.0,
            'recurrence_rate': recurrence_rate,
            'mean_recurrence_count': recurrences.mean() if len(recurrences) > 0 else 0.0,
        }

        stats_dict['avg_predecessor_auc'] = 0.0
        stats_dict['avg_successor_auc'] = 0.0
        stats_dict['avg_neighbor_auc'] = 0.0
        stats_dict['max_neighbor_auc'] = 0.0

        stats_list.append(stats_dict)

    feature_df = pd.DataFrame(stats_list)

    print(f"\n✓ Computed statistics for {len(feature_df)} codes")
    print("="*70 + "\n")

    return feature_df



def compute_auc_based_features(code_features, feature_df, code_to_auc):

    print("\n" + "="*70)
    print("COMPUTING AUC-BASED SEQUENCE FEATURES")
    print("="*70)

    for idx, row in feature_df.iterrows():
        code_idx = row['code_idx']

        if code_idx not in code_features:
            continue

        features = code_features[code_idx]

        co_occur_aucs = []
        for neighbor_code, count in features['co_occurrence_counts'].items():
            if neighbor_code in code_to_auc:
                co_occur_aucs.append(code_to_auc[neighbor_code])

        if co_occur_aucs:
            feature_df.at[idx, 'avg_neighbor_auc'] = np.mean(co_occur_aucs)
            feature_df.at[idx, 'max_neighbor_auc'] = np.max(co_occur_aucs)

        predecessor_aucs = []
        successor_aucs = []

        for pred_codes in features['predecessor_codes']:
            for pred_code in pred_codes:
                if pred_code in code_to_auc:
                    predecessor_aucs.append(code_to_auc[pred_code])

        for succ_codes in features['successor_codes']:
            for succ_code in succ_codes:
                if succ_code in code_to_auc:
                    successor_aucs.append(code_to_auc[succ_code])

        if predecessor_aucs:
            feature_df.at[idx, 'avg_predecessor_auc'] = np.mean(predecessor_aucs)

        if successor_aucs:
            feature_df.at[idx, 'avg_successor_auc'] = np.mean(successor_aucs)

    print(f"✓ Computed AUC-based features")
    print("="*70 + "\n")

    return feature_df

def _fast_binary_mi(X, y):
    N = len(y)
    n_x1 = X.sum(axis=0).astype(np.float64)
    n_x0 = N - n_x1
    n_y1 = float(y.sum())
    n_y0 = N - n_y1
    y_f = y.astype(np.float64)

    n_11 = X.T @ y_f
    n_10 = n_x1 - n_11
    n_01 = n_y1 - n_11
    n_00 = n_x0 - n_01

    mi = np.zeros_like(n_11)
    for n_xy, n_x, n_y in [(n_11, n_x1, n_y1),
                           (n_10, n_x1, n_y0),
                           (n_01, n_x0, n_y1),
                           (n_00, n_x0, n_y0)]:
        with np.errstate(divide='ignore', invalid='ignore'):
            term = np.where(
                (n_xy > 0) & (n_x > 0) & (n_y > 0),
                (n_xy / N) * np.log((n_xy * N) / (n_x * n_y)),
                0.0
            )
        mi = mi + term
    return mi

def compute_sequential_dependency_auc(dataset, train_indices, code_indices,
                                      min_positive=10, test_size=0.3,
                                      random_state=42):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import train_test_split

    print("\n" + "=" * 70)
    print("COMPUTING SEQUENTIAL DEPENDENCY AUC (held-out predictive)")
    print("=" * 70)

    allowed = set()
    for idx in train_indices:
        allowed.add(dataset[idx].meta_id.item())

    pred_sets, curr_sets, succ_sets = [], [], []
    for pid, meta in dataset.meta.items():
        if pid not in allowed:
            continue
        encs = list(meta["y_hat_batch_all_encs"].items())
        N = len(encs)
        for i, (_, lv) in enumerate(encs):
            curr = set(torch.nonzero(lv).squeeze(-1).tolist())
            if curr and not isinstance(next(iter(curr)), int):
                curr = {int(c) for c in curr}
            pred = set()
            if i > 0:
                pv = torch.nonzero(encs[i-1][1]).squeeze(-1).tolist()
                pred = set(pv) if isinstance(pv, list) else {pv}
            succ = set()
            if i < N - 1:
                sv = torch.nonzero(encs[i+1][1]).squeeze(-1).tolist()
                succ = set(sv) if isinstance(sv, list) else {sv}
            pred_sets.append(pred); curr_sets.append(curr); succ_sets.append(succ)

    vocab = set()
    for s in pred_sets + succ_sets + curr_sets: vocab.update(s)
    vocab = sorted(vocab)
    v2i = {c: i for i, c in enumerate(vocab)}
    V, N_enc = len(vocab), len(curr_sets)

    X_pred = np.zeros((N_enc, V), dtype=np.float32)
    X_succ = np.zeros((N_enc, V), dtype=np.float32)
    for i, (ps, ss) in enumerate(zip(pred_sets, succ_sets)):
        for c in ps: X_pred[i, v2i[c]] = 1.0
        for c in ss: X_succ[i, v2i[c]] = 1.0

    print(f"  {N_enc} encounters, vocab {V}")
    print(f"  Fitting held-out AUC for {len(code_indices)} codes...")

    results = {}
    for code_idx in tqdm(code_indices, desc="Sequential AUC"):
        y = np.array([1 if code_idx in cs else 0 for cs in curr_sets],
                     dtype=np.int64)
        n_pos = int(y.sum())
        if n_pos < min_positive or (N_enc - n_pos) < min_positive:
            results[code_idx] = {'pred_cond_auc': 0.5, 'succ_cond_auc': 0.5}
            continue

        try:
            idx_tr, idx_te = train_test_split(
                np.arange(N_enc), test_size=test_size,
                stratify=y, random_state=random_state
            )
            y_tr, y_te = y[idx_tr], y[idx_te]

            lr = LogisticRegression(solver='liblinear', C=1.0, max_iter=100)
            lr.fit(X_pred[idx_tr], y_tr)
            pred_auc = roc_auc_score(y_te, lr.predict_proba(X_pred[idx_te])[:, 1])

            lr.fit(X_succ[idx_tr], y_tr)
            succ_auc = roc_auc_score(y_te, lr.predict_proba(X_succ[idx_te])[:, 1])
        except Exception:
            pred_auc, succ_auc = 0.5, 0.5

        results[code_idx] = {
            'pred_cond_auc': float(pred_auc),
            'succ_cond_auc': float(succ_auc),
        }

    print(f"✓ Done: {len(results)} codes")
    print("=" * 70 + "\n")
    return results

def compute_sequential_dependency_mi(dataset, train_indices, code_indices,
                                     min_positive=10):
    from sklearn.feature_selection import mutual_info_classif

    print("\n" + "=" * 70)
    print("COMPUTING SEQUENTIAL DEPENDENCY MI (predecessor / successor)")
    print("=" * 70)

    allowed = set()
    for idx in train_indices:
        allowed.add(dataset[idx].meta_id.item())

    pred_sets, curr_sets, succ_sets = [], [], []
    for pid, meta in dataset.meta.items():
        if pid not in allowed:
            continue
        encs = list(meta["y_hat_batch_all_encs"].items())
        N = len(encs)
        for i, (_, lv) in enumerate(encs):
            curr = set(torch.nonzero(lv).squeeze(-1).tolist())
            if curr and not isinstance(next(iter(curr)), int):
                curr = {int(c) for c in curr}

            pred = set()
            if i > 0:
                pv = torch.nonzero(encs[i-1][1]).squeeze(-1).tolist()
                pred = set(pv) if isinstance(pv, list) else {pv}

            succ = set()
            if i < N - 1:
                sv = torch.nonzero(encs[i+1][1]).squeeze(-1).tolist()
                succ = set(sv) if isinstance(sv, list) else {sv}

            pred_sets.append(pred)
            curr_sets.append(curr)
            succ_sets.append(succ)

    vocab = set()
    for s in pred_sets: vocab.update(s)
    for s in succ_sets: vocab.update(s)
    for s in curr_sets: vocab.update(s)
    vocab = sorted(vocab)
    v2i = {c: i for i, c in enumerate(vocab)}
    V, N_enc = len(vocab), len(curr_sets)

    X_pred = np.zeros((N_enc, V), dtype=np.int8)
    X_succ = np.zeros((N_enc, V), dtype=np.int8)
    for i, (ps, ss) in enumerate(zip(pred_sets, succ_sets)):
        for c in ps: X_pred[i, v2i[c]] = 1
        for c in ss: X_succ[i, v2i[c]] = 1

    print(f"  {N_enc} encounters, vocab size {V}")
    print(f"  Computing MI for {len(code_indices)} codes...")

    results = {}
    ln2 = np.log(2)
    for code_idx in tqdm(code_indices, desc="Sequential MI"):
        y = np.array([1 if code_idx in cs else 0 for cs in curr_sets],
                     dtype=np.int64)
        n_pos = int(y.sum())
        if n_pos < min_positive or (N_enc - n_pos) < min_positive:
            results[code_idx] = {'pred_mi_bits': 0.0, 'succ_mi_bits': 0.0}
            continue

        mi_p = _fast_binary_mi(X_pred, y)
        mi_s = _fast_binary_mi(X_succ, y)
        results[code_idx] = {
            'pred_mi_bits': float(np.max(mi_p) / ln2),
            'succ_mi_bits': float(np.max(mi_s) / ln2),
        }

    print(f"✓ Sequential MI computed for {len(results)} codes")
    print("=" * 70 + "\n")
    return results


def compute_mutual_information(z_pool_list, patient_codes_list, code_indices,
                               n_clusters=50, method='clustering'):

    print("\n" + "="*70)
    print("COMPUTING MUTUAL INFORMATION I(c; z_pool)")
    print("="*70)
    print(f"\nMethod: {method}")
    print(f"Number of codes: {len(code_indices)}")
    print(f"Number of patients: {len(z_pool_list)}")

    z_pool_array = torch.stack(z_pool_list).cpu().numpy()

    from sklearn.feature_selection import mutual_info_classif

    mi_scores = {}

    print("\nComputing MI scores (KSG estimator)...")
    for code_idx in tqdm(code_indices, desc="MI computation"):
        code_labels = np.array([
            1 if code_idx in patient_codes else 0
            for patient_codes in patient_codes_list
        ])

        num_positive = code_labels.sum()
        if num_positive < 10 or num_positive > len(code_labels) - 10:
            mi_scores[code_idx] = 0.0
            continue

        mi_per_dim = mutual_info_classif(
            z_pool_array, code_labels,
            discrete_features=False,
            n_neighbors=3,
            random_state=42,
        )
        mi_scores[code_idx] = float(np.max(mi_per_dim) / np.log(2))

    print(f"\n✓ Computed MI for {len(mi_scores)} codes")
    print(f"MI range: [{min(mi_scores.values()):.4f}, {max(mi_scores.values()):.4f}]")
    print(f"Mean MI: {np.mean(list(mi_scores.values())):.4f}")
    print("="*70 + "\n")

    return mi_scores


def add_mutual_information_to_features(feature_df, mi_scores):
    feature_df['mutual_information'] = feature_df['code_idx'].map(mi_scores)
    feature_df['mutual_information'] = feature_df['mutual_information'].fillna(0.0)

    return feature_df


def compare_good_vs_bad_codes(code_features, feature_df, tail_results_df, head_results_df,
                              good_threshold=0.65, bad_threshold=0.55):

    print("\n" + "="*70)
    print("COMPARING GOOD VS BAD CODE FEATURES")
    print("="*70)

    all_results = pd.concat([tail_results_df, head_results_df], ignore_index=True)

    success_df = all_results[all_results['status'] == 'success'].copy()

    code_to_auc = {}
    for _, row in success_df.iterrows():
        if not pd.isna(row['test_auc']):
            code_to_auc[row['code_idx']] = row['test_auc']

    feature_df = compute_auc_based_features(code_features, feature_df, code_to_auc)

    merged_df = feature_df.merge(
        success_df[['code_idx', 'test_auc', 'num_positive', 'code']],
        on='code_idx',
        how='inner'
    )

    print(f"\nCodes with both features and AUC: {len(merged_df)}")

    merged_df['category'] = 'medium'
    merged_df.loc[merged_df['test_auc'] >= good_threshold, 'category'] = 'good'
    merged_df.loc[merged_df['test_auc'] <= bad_threshold, 'category'] = 'bad'

    good_codes = merged_df[merged_df['category'] == 'good']
    bad_codes = merged_df[merged_df['category'] == 'bad']

    print(f"\nGood codes (AUC ≥ {good_threshold}): {len(good_codes)}")
    print(f"Bad codes (AUC ≤ {bad_threshold}): {len(bad_codes)}")

    feature_cols = [
        'mean_encounter_size', 'median_encounter_size', 'std_encounter_size',
        'mean_relative_position', 'median_relative_position',
        'mean_trajectory_length', 'median_trajectory_length',
        'num_unique_co_occurrences', 'max_co_occurrence_count',
        'total_occurrences',

        'position_entropy',
        'mean_first_appearance',
        'std_first_appearance',
        'recurrence_rate',
        'mean_recurrence_count',

        'avg_predecessor_auc',
        'avg_successor_auc',
        'avg_neighbor_auc',
        'max_neighbor_auc',

        'mutual_information',

        'predecessor_cond_auc',
        'successor_cond_auc',
    ]

    print("\n" + "="*70)
    print("STATISTICAL COMPARISON (Good vs Bad)")
    print("="*70)

    comparison_results = []

    for feature in feature_cols:
        good_values = good_codes[feature].values
        bad_values = bad_codes[feature].values

        if len(np.unique(good_values)) == 1 and len(np.unique(bad_values)) == 1:
            if good_values[0] == bad_values[0]:
                continue

        try:
            t_stat, p_value = stats.ttest_ind(good_values, bad_values, equal_var=False)
        except:
            t_stat, p_value = 0.0, 1.0

        try:
            u_stat, u_p_value = stats.mannwhitneyu(good_values, bad_values, alternative='two-sided')
        except:
            u_stat, u_p_value = 0.0, 1.0

        pooled_std = np.sqrt((good_values.std()**2 + bad_values.std()**2) / 2)
        if pooled_std > 1e-10:
            cohens_d = (good_values.mean() - bad_values.mean()) / pooled_std
        else:
            cohens_d = 0.0

        comparison_results.append({
            'feature': feature,
            'good_mean': good_values.mean(),
            'good_std': good_values.std(),
            'bad_mean': bad_values.mean(),
            'bad_std': bad_values.std(),
            'difference': good_values.mean() - bad_values.mean(),
            't_statistic': t_stat,
            'p_value': p_value,
            'u_p_value': u_p_value,
            'cohens_d': cohens_d,
            'significant': p_value < 0.05
        })

    comparison_df = pd.DataFrame(comparison_results)

    print("\nFeature                           Good Mean  Bad Mean   Diff      p-value  Cohen's d  Sig?")
    print("-" * 90)

    for _, row in comparison_df.iterrows():
        sig_marker = "***" if row['p_value'] < 0.001 else ("**" if row['p_value'] < 0.01 else ("*" if row['p_value'] < 0.05 else ""))
        print(f"{row['feature']:<32} {row['good_mean']:>8.2f}  {row['bad_mean']:>8.2f}  {row['difference']:>8.2f}  {row['p_value']:>7.4f}  {row['cohens_d']:>8.2f}  {sig_marker}")

    print("\n* p<0.05, ** p<0.01, *** p<0.001")
    print("="*70 + "\n")

    return merged_df, comparison_df



def create_comprehensive_metric_plots(merged_df, output_dir, good_threshold=0.65, bad_threshold=0.55):

    print("\n" + "🎨"*40)
    print("CREATING COMPREHENSIVE METRIC PLOTS")
    print("🎨"*40 + "\n")

    plot_df = merged_df[merged_df['category'].isin(['good', 'bad'])].copy()

    key_metrics = [
        {
            'name': 'mutual_information',
            'title': 'Mutual Information I(c; z_pool)',
            'description': 'Information content of z_pool about code occurrence',
            'interpretation': 'Higher MI = z_pool discriminates code well → better learned'
        },
        {
            'name': 'recurrence_rate',
            'title': 'Recurrence Rate',
            'description': 'Percentage of patients where code appears >1 time',
            'interpretation': 'Higher recurrence = recurring temporal patterns → better learned'
        },
        {
            'name': 'avg_predecessor_auc',
            'title': 'Average Predecessor AUC',
            'description': 'Mean AUC of codes in previous encounter',
            'interpretation': 'Higher predecessor AUC = teacher forcing benefit → better learned'
        },
        {
            'name': 'mean_first_appearance',
            'title': 'Mean First Appearance Position',
            'description': 'Where code first appears in trajectory (0=early, 1=late)',
            'interpretation': 'Earlier appearance = more temporal context → better learned'
        },
        {
            'name': 'position_entropy',
            'title': 'Position Entropy',
            'description': 'Shannon entropy of position distribution',
            'interpretation': 'Higher entropy = distributed across trajectory → better learned'
        },
        {
            'name': 'mean_encounter_size',
            'title': 'Mean Encounter Size',
            'description': 'Average number of codes in encounters where this code appears',
            'interpretation': 'Smaller encounters = more focused context → better learned'
        },
        {
            'name': 'mean_trajectory_length',
            'title': 'Mean Trajectory Length',
            'description': 'Average number of encounters in patients with this code',
            'interpretation': 'Longer trajectories = more temporal context → better learned'
        },
    ]

    for metric_info in key_metrics:
        metric = metric_info['name']

        print(f"Creating plot for: {metric_info['title']}")

        metric_values = merged_df[metric].values
        if len(np.unique(metric_values)) <= 1:
            print(f"  ⚠️  Skipping {metric} - no variance (all values are {metric_values[0]:.4f})")
            continue

        fig = plt.figure(figsize=(16, 10))
        gs = fig.add_gridspec(2, 2, hspace=0.3, wspace=0.3)

        ax1 = fig.add_subplot(gs[0, 0])

        good_vals = plot_df[plot_df['category'] == 'good'][metric].values
        bad_vals = plot_df[plot_df['category'] == 'bad'][metric].values

        parts = ax1.violinplot(
            [good_vals, bad_vals],
            positions=[0, 1],
            widths=0.7,
            showmeans=True,
            showextrema=True
        )

        parts['bodies'][0].set_facecolor('#388e3c')
        parts['bodies'][0].set_alpha(0.7)
        parts['bodies'][1].set_facecolor('#d32f2f')
        parts['bodies'][1].set_alpha(0.7)

        for cat_idx, (category, color) in enumerate([('good', '#2e7d32'), ('bad', '#c62828')]):
            values = plot_df[plot_df['category'] == category][metric].values
            x = np.random.normal(cat_idx, 0.04, size=len(values))
            ax1.scatter(x, values, alpha=0.5, s=40, c=color, edgecolors='black', linewidth=0.5)

        ax1.set_xticks([0, 1])
        ax1.set_xticklabels(['Good Codes\n(AUC≥0.65)', 'Bad Codes\n(AUC≤0.55)'], fontsize=12)
        ax1.set_ylabel(metric_info['title'], fontsize=13, fontweight='bold')

        if len(np.unique(good_vals)) > 1 or len(np.unique(bad_vals)) > 1:
            t_stat, p_val = stats.ttest_ind(good_vals, bad_vals)
        else:
            t_stat, p_val = 0.0, 1.0

        pooled_std = np.sqrt((good_vals.std()**2 + bad_vals.std()**2) / 2)

        if pooled_std > 1e-10:
            cohens_d = (good_vals.mean() - bad_vals.mean()) / pooled_std
        else:
            cohens_d = 0.0

        sig = "***" if p_val < 0.001 else ("**" if p_val < 0.01 else ("*" if p_val < 0.05 else "ns"))

        stats_text = (
            f'Good: μ={good_vals.mean():.3f}, σ={good_vals.std():.3f}\n'
            f'Bad: μ={bad_vals.mean():.3f}, σ={bad_vals.std():.3f}\n'
            f'p={p_val:.4f} {sig}, d={cohens_d:.2f}'
        )

        ax1.text(0.5, 0.98, stats_text,
                transform=ax1.transAxes, ha='center', va='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.9),
                fontsize=10, fontweight='bold')

        ax1.set_title('Good vs Bad Codes', fontsize=14, fontweight='bold', pad=10)
        ax1.grid(True, alpha=0.3, axis='y')

        ax2 = fig.add_subplot(gs[0, 1])

        scatter = ax2.scatter(
            merged_df[metric],
            merged_df['test_auc'],
            c=merged_df['test_auc'],
            s=80,
            cmap='RdYlGn',
            alpha=0.7,
            edgecolors='black',
            linewidth=0.5,
            vmin=0.45,
            vmax=0.75
        )

        if len(np.unique(merged_df[metric])) > 1:
            try:
                z = np.polyfit(merged_df[metric], merged_df['test_auc'], 1)
                p = np.poly1d(z)
                x_line = np.linspace(merged_df[metric].min(), merged_df[metric].max(), 100)
                ax2.plot(x_line, p(x_line), "r--", alpha=0.8, linewidth=2, label='Trend')
            except np.linalg.LinAlgError:
                pass

        if len(np.unique(merged_df[metric])) > 1:
            corr, corr_p = stats.pearsonr(merged_df[metric], merged_df['test_auc'])
        else:
            corr, corr_p = 0.0, 1.0

        ax2.set_xlabel(metric_info['title'], fontsize=13, fontweight='bold')
        ax2.set_ylabel('Test AUC', fontsize=13, fontweight='bold')
        ax2.set_title(f'Correlation with Code Quality\nr={corr:.3f}, p={corr_p:.4f}',
                     fontsize=14, fontweight='bold')
        ax2.grid(True, alpha=0.3)
        ax2.axhline(good_threshold, color='green', linestyle='--', alpha=0.5, linewidth=2)
        ax2.axhline(bad_threshold, color='red', linestyle='--', alpha=0.5, linewidth=2)
        ax2.legend(fontsize=10)

        cbar = plt.colorbar(scatter, ax=ax2)
        cbar.set_label('Test AUC', fontsize=11)

        ax3 = fig.add_subplot(gs[1, 0])

        bins = 30
        ax3.hist(good_vals, bins=bins, alpha=0.6, color='#388e3c',
                label=f'Good (n={len(good_vals)})', edgecolor='black')
        ax3.hist(bad_vals, bins=bins, alpha=0.6, color='#d32f2f',
                label=f'Bad (n={len(bad_vals)})', edgecolor='black')

        ax3.axvline(good_vals.mean(), color='#2e7d32', linestyle='--',
                   linewidth=2, label=f'Good mean: {good_vals.mean():.3f}')
        ax3.axvline(bad_vals.mean(), color='#c62828', linestyle='--',
                   linewidth=2, label=f'Bad mean: {bad_vals.mean():.3f}')

        ax3.set_xlabel(metric_info['title'], fontsize=13, fontweight='bold')
        ax3.set_ylabel('Frequency', fontsize=13, fontweight='bold')
        ax3.set_title('Distribution Comparison', fontsize=14, fontweight='bold')
        ax3.legend(fontsize=10)
        ax3.grid(True, alpha=0.3, axis='y')

        ax4 = fig.add_subplot(gs[1, 1])

        if len(np.unique(merged_df[metric])) > 1:
            n_bins = 5
            merged_df_temp = merged_df.copy()

            try:
                merged_df_temp['metric_bin'] = pd.qcut(merged_df_temp[metric], q=n_bins,
                                                  labels=[f'Q{i+1}' for i in range(n_bins)],
                                                  duplicates='drop')

                bin_stats = merged_df_temp.groupby('metric_bin', observed=True)['test_auc'].agg(['mean', 'std', 'count'])

                x_pos = np.arange(len(bin_stats))
                ax4.bar(x_pos, bin_stats['mean'], yerr=bin_stats['std'],
                       alpha=0.7, capsize=5, color='#1976d2', edgecolor='black', linewidth=1.5)

                for i, (idx, row) in enumerate(bin_stats.iterrows()):
                    ax4.text(i, row['mean'] + row['std'] + 0.02, f"n={int(row['count'])}",
                            ha='center', fontsize=9, fontweight='bold')

                ax4.set_xticks(x_pos)
                ax4.set_xticklabels(bin_stats.index, fontsize=11)
            except (ValueError, TypeError):
                ax4.text(0.5, 0.5, 'Insufficient variance for binning',
                        ha='center', va='center', transform=ax4.transAxes,
                        fontsize=14, bbox=dict(boxstyle='round', facecolor='wheat'))
        else:
            ax4.text(0.5, 0.5, 'No variance in metric\n(all values identical)',
                    ha='center', va='center', transform=ax4.transAxes,
                    fontsize=14, bbox=dict(boxstyle='round', facecolor='wheat'))
        ax4.set_xlabel(f'{metric_info["title"]} (Quintiles)', fontsize=13, fontweight='bold')
        ax4.set_ylabel('Mean Test AUC', fontsize=13, fontweight='bold')
        ax4.set_title('AUC by Metric Quintile', fontsize=14, fontweight='bold')
        ax4.grid(True, alpha=0.3, axis='y')
        ax4.axhline(good_threshold, color='green', linestyle='--', alpha=0.5, linewidth=2)
        ax4.axhline(bad_threshold, color='red', linestyle='--', alpha=0.5, linewidth=2)

        fig.suptitle(
            f'{metric_info["title"]}: {metric_info["description"]}\n'
            f'→ {metric_info["interpretation"]}',
            fontsize=16, fontweight='bold', y=0.995
        )

        plot_path = os.path.join(output_dir, f'METRIC_{metric}.png')
        plt.savefig(plot_path, dpi=200, bbox_inches='tight')

        pdf_path = os.path.join(output_dir, f'METRIC_{metric}.pdf')
        plt.savefig(pdf_path, bbox_inches='tight')

        print(f"  ✓ Saved to {plot_path}")
        plt.close()

    print("\n" + "="*70)
    print("COMPREHENSIVE METRIC PLOTS COMPLETE")
    print("="*70 + "\n")


def plot_feature_comparisons(merged_df, output_dir, good_threshold=0.65, bad_threshold=0.55):

    os.makedirs(output_dir, exist_ok=True)

    print("\n" + "📊"*40)
    print("CREATING VISUALIZATIONS")
    print("📊"*40 + "\n")

    create_comprehensive_metric_plots(merged_df, output_dir, good_threshold, bad_threshold)

    plot_df = merged_df[merged_df['category'].isin(['good', 'bad'])].copy()


    fig = plt.figure(figsize=(18, 12))
    gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)

    strongest_features = [
        ('recurrence_rate', 'Recurrence Rate\n(% patients with >1 occurrence)', 'Temporal Pattern'),
        ('mean_first_appearance', 'First Appearance Position\n(0=early, 1=late)', 'Temporal Onset'),
        ('avg_predecessor_auc', 'Avg Predecessor AUC\n(codes in previous encounter)', 'Teacher Forcing'),
    ]

    for idx, (feature, title, subtitle) in enumerate(strongest_features):
        ax = fig.add_subplot(gs[0, idx])

        parts = ax.violinplot(
            [plot_df[plot_df['category'] == 'good'][feature].values,
             plot_df[plot_df['category'] == 'bad'][feature].values],
            positions=[0, 1],
            widths=0.7,
            showmeans=True,
            showextrema=True
        )

        parts['bodies'][0].set_facecolor('#388e3c')
        parts['bodies'][0].set_alpha(0.7)
        parts['bodies'][1].set_facecolor('#d32f2f')
        parts['bodies'][1].set_alpha(0.7)

        for cat_idx, (category, color) in enumerate([('good', '#2e7d32'), ('bad', '#c62828')]):
            values = plot_df[plot_df['category'] == category][feature].values
            x = np.random.normal(cat_idx, 0.04, size=len(values))
            ax.scatter(x, values, alpha=0.4, s=30, c=color, edgecolors='black', linewidth=0.5)

        ax.set_xticks([0, 1])
        ax.set_xticklabels(['Good\n(AUC≥0.65)', 'Bad\n(AUC≤0.55)'], fontsize=11)
        ax.set_ylabel(feature.replace('_', ' ').title(), fontsize=11)
        ax.set_title(f'{subtitle}\n{title}', fontsize=12, fontweight='bold', pad=10)
        ax.grid(True, alpha=0.3, axis='y')

        good_vals = plot_df[plot_df['category'] == 'good'][feature].values
        bad_vals = plot_df[plot_df['category'] == 'bad'][feature].values
        _, p_val = stats.ttest_ind(good_vals, bad_vals)
        sig = "***" if p_val < 0.001 else ("**" if p_val < 0.01 else ("*" if p_val < 0.05 else "ns"))
        ax.text(0.5, 0.98, f'p={p_val:.4f} {sig}',
                transform=ax.transAxes, ha='center', va='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8),
                fontsize=10, fontweight='bold')

    ax1 = fig.add_subplot(gs[1, 0])
    scatter = ax1.scatter(
        merged_df['recurrence_rate'],
        merged_df['avg_predecessor_auc'],
        c=merged_df['test_auc'],
        s=80,
        cmap='RdYlGn',
        alpha=0.7,
        edgecolors='black',
        linewidth=0.5,
        vmin=0.45,
        vmax=0.75
    )
    ax1.set_xlabel('Recurrence Rate', fontsize=11, fontweight='bold')
    ax1.set_ylabel('Avg Predecessor AUC', fontsize=11, fontweight='bold')
    ax1.set_title('Teacher Forcing × Temporal Pattern\n(color = code AUC)',
                  fontsize=12, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    cbar = plt.colorbar(scatter, ax=ax1)
    cbar.set_label('Test AUC', fontsize=10)

    ax2 = fig.add_subplot(gs[1, 1])
    scatter = ax2.scatter(
        merged_df['mean_encounter_size'],
        merged_df['test_auc'],
        c=merged_df['recurrence_rate'],
        s=80,
        cmap='viridis',
        alpha=0.7,
        edgecolors='black',
        linewidth=0.5
    )
    ax2.set_xlabel('Mean Encounter Size', fontsize=11, fontweight='bold')
    ax2.set_ylabel('Test AUC', fontsize=11, fontweight='bold')
    ax2.set_title('Encounter Size × Code Quality\n(color = recurrence rate)',
                  fontsize=12, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    ax2.axhline(good_threshold, color='green', linestyle='--', alpha=0.5, linewidth=2)
    ax2.axhline(bad_threshold, color='red', linestyle='--', alpha=0.5, linewidth=2)
    cbar = plt.colorbar(scatter, ax=ax2)
    cbar.set_label('Recurrence Rate', fontsize=10)

    ax3 = fig.add_subplot(gs[1, 2])
    scatter = ax3.scatter(
        merged_df['position_entropy'],
        merged_df['test_auc'],
        c=merged_df['mean_trajectory_length'],
        s=80,
        cmap='plasma',
        alpha=0.7,
        edgecolors='black',
        linewidth=0.5
    )
    ax3.set_xlabel('Position Entropy (temporal spread)', fontsize=11, fontweight='bold')
    ax3.set_ylabel('Test AUC', fontsize=11, fontweight='bold')
    ax3.set_title('Temporal Distribution × Code Quality\n(color = trajectory length)',
                  fontsize=12, fontweight='bold')
    ax3.grid(True, alpha=0.3)
    ax3.axhline(good_threshold, color='green', linestyle='--', alpha=0.5, linewidth=2)
    ax3.axhline(bad_threshold, color='red', linestyle='--', alpha=0.5, linewidth=2)
    cbar = plt.colorbar(scatter, ax=ax3)
    cbar.set_label('Trajectory Length', fontsize=10)

    ax4 = fig.add_subplot(gs[2, :])

    high_recurrence = merged_df['recurrence_rate'] >= merged_df['recurrence_rate'].median()
    high_pred_auc = merged_df['avg_predecessor_auc'] >= merged_df['avg_predecessor_auc'].median()

    merged_df['group'] = 'Other'
    merged_df.loc[high_recurrence & high_pred_auc, 'group'] = 'High Recurrence\n+ High Pred AUC'
    merged_df.loc[high_recurrence & ~high_pred_auc, 'group'] = 'High Recurrence\n+ Low Pred AUC'
    merged_df.loc[~high_recurrence & high_pred_auc, 'group'] = 'Low Recurrence\n+ High Pred AUC'
    merged_df.loc[~high_recurrence & ~high_pred_auc, 'group'] = 'Low Recurrence\n+ Low Pred AUC'

    group_order = [
        'High Recurrence\n+ High Pred AUC',
        'High Recurrence\n+ Low Pred AUC',
        'Low Recurrence\n+ High Pred AUC',
        'Low Recurrence\n+ Low Pred AUC'
    ]

    colors = ['#2e7d32', '#66bb6a', '#ef5350', '#c62828']

    positions = []
    data_to_plot = []

    for group in group_order:
        if group in merged_df['group'].values:
            positions.append(len(positions))
            data_to_plot.append(merged_df[merged_df['group'] == group]['test_auc'].values)

    bp = ax4.boxplot(data_to_plot, positions=positions, widths=0.6, patch_artist=True,
                     showmeans=True, meanline=True)

    for patch, color in zip(bp['boxes'], colors[:len(positions)]):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)

    ax4.set_xticks(positions)
    ax4.set_xticklabels([group_order[i] for i in range(len(positions))], fontsize=10)
    ax4.set_ylabel('Test AUC', fontsize=12, fontweight='bold')
    ax4.set_title('Combined Effect: Recurrence × Teacher Forcing on Code Quality',
                  fontsize=14, fontweight='bold')
    ax4.grid(True, alpha=0.3, axis='y')
    ax4.axhline(good_threshold, color='green', linestyle='--', alpha=0.5, linewidth=2,
                label=f'Good threshold ({good_threshold})')
    ax4.axhline(bad_threshold, color='red', linestyle='--', alpha=0.5, linewidth=2,
                label=f'Bad threshold ({bad_threshold})')
    ax4.legend(loc='upper right', fontsize=10)

    for i, group in enumerate(group_order):
        if group in merged_df['group'].values:
            mean_auc = merged_df[merged_df['group'] == group]['test_auc'].mean()
            n = len(merged_df[merged_df['group'] == group])
            ax4.text(i, mean_auc, f'μ={mean_auc:.3f}\nn={n}',
                    ha='center', va='bottom', fontsize=9, fontweight='bold',
                    bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    plt.suptitle(
        'KEY FINDINGS: Recurrence + Teacher Forcing Drive Code Learnability\n'
        'Good codes = recurring patterns that follow well-learned codes',
        fontsize=16, fontweight='bold', y=0.995
    )

    plot_path = os.path.join(output_dir, 'KEY_FINDINGS_STORY.png')
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.savefig(os.path.join(output_dir, 'KEY_FINDINGS_STORY.pdf'), bbox_inches='tight')
    print(f"✓✓✓ Saved KEY FINDINGS plot to {plot_path}")
    plt.close()


    key_features = [
        'mean_encounter_size',
        'mean_trajectory_length',
        'position_entropy',
        'avg_neighbor_auc'
    ]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()

    for idx, feature in enumerate(key_features):
        ax = axes[idx]

        sns.boxplot(
            data=plot_df,
            x='category',
            y=feature,
            ax=ax,
            hue='category',
            palette={'good': '#388e3c', 'bad': '#d32f2f'},
            order=['good', 'bad'],
            legend=False
        )

        sns.stripplot(
            data=plot_df,
            x='category',
            y=feature,
            ax=ax,
            color='black',
            alpha=0.3,
            size=3,
            order=['good', 'bad']
        )

        ax.set_xlabel('Code Category', fontsize=12)
        ax.set_ylabel(feature.replace('_', ' ').title(), fontsize=12)
        ax.set_title(feature.replace('_', ' ').title(), fontsize=13, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='y')

    plt.suptitle(
        f'Key Features: Good (AUC≥{good_threshold}) vs Bad (AUC≤{bad_threshold}) Codes',
        fontsize=16, fontweight='bold', y=1.02
    )
    plt.tight_layout()

    plot_path = os.path.join(output_dir, 'feature_comparison_boxplots.png')
    plt.savefig(plot_path, dpi=200, bbox_inches='tight')
    plt.savefig(os.path.join(output_dir, 'feature_comparison_boxplots.pdf'), bbox_inches='tight')
    print(f"✓ Saved box plots to {plot_path}")
    plt.close()


    scatter_features = [
        'mean_encounter_size',
        'mean_trajectory_length',
        'position_entropy',
        'avg_neighbor_auc'
    ]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()

    for idx, feature in enumerate(scatter_features):
        ax = axes[idx]

        scatter = ax.scatter(
            merged_df[feature],
            merged_df['test_auc'],
            c=merged_df['test_auc'],
            cmap='RdYlGn',
            s=50,
            alpha=0.6,
            edgecolors='black',
            linewidth=0.5,
            vmin=0.45,
            vmax=0.75
        )

        corr, p_val = stats.pearsonr(merged_df[feature], merged_df['test_auc'])

        ax.set_xlabel(feature.replace('_', ' ').title(), fontsize=12)
        ax.set_ylabel('Test AUC', fontsize=12)
        ax.set_title(
            f'{feature.replace("_", " ").title()}\nr={corr:.3f}, p={p_val:.4f}',
            fontsize=13, fontweight='bold'
        )
        ax.grid(True, alpha=0.3)

        ax.axhline(good_threshold, color='green', linestyle='--', alpha=0.5, linewidth=1)
        ax.axhline(bad_threshold, color='red', linestyle='--', alpha=0.5, linewidth=1)

    plt.suptitle(
        'Code Predictability vs Structural Features',
        fontsize=16, fontweight='bold', y=1.02
    )
    plt.tight_layout()

    plot_path = os.path.join(output_dir, 'auc_vs_features_scatter.png')
    plt.savefig(plot_path, dpi=200, bbox_inches='tight')
    plt.savefig(os.path.join(output_dir, 'auc_vs_features_scatter.pdf'), bbox_inches='tight')
    print(f"✓ Saved scatter plots to {plot_path}")
    plt.close()


    temporal_features = [
        'recurrence_rate',
        'mean_first_appearance',
        'avg_predecessor_auc',
        'avg_successor_auc'
    ]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()

    for idx, feature in enumerate(temporal_features):
        ax = axes[idx]

        sns.boxplot(
            data=plot_df,
            x='category',
            y=feature,
            ax=ax,
            hue='category',
            palette={'good': '#388e3c', 'bad': '#d32f2f'},
            order=['good', 'bad'],
            legend=False
        )

        ax.set_xlabel('Code Category', fontsize=12)
        ax.set_ylabel(feature.replace('_', ' ').title(), fontsize=12)
        ax.set_title(feature.replace('_', ' ').title(), fontsize=13, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='y')

    plt.suptitle(
        f'Temporal & Sequence Features: Good vs Bad Codes',
        fontsize=16, fontweight='bold', y=1.02
    )
    plt.tight_layout()

    plot_path = os.path.join(output_dir, 'temporal_sequence_features.png')
    plt.savefig(plot_path, dpi=200, bbox_inches='tight')
    plt.savefig(os.path.join(output_dir, 'temporal_sequence_features.pdf'), bbox_inches='tight')
    print(f"✓ Saved temporal/sequence plots to {plot_path}")
    plt.close()


    feature_cols = [
        'test_auc',
        'mean_encounter_size',
        'mean_trajectory_length',
        'position_entropy',
        'recurrence_rate',
        'avg_neighbor_auc',
        'avg_predecessor_auc',
        'avg_successor_auc'
    ]

    corr_matrix = merged_df[feature_cols].corr()

    fig, ax = plt.subplots(figsize=(12, 10))

    sns.heatmap(
        corr_matrix,
        annot=True,
        fmt='.3f',
        cmap='RdBu_r',
        center=0,
        vmin=-0.5,
        vmax=0.5,
        square=True,
        ax=ax,
        cbar_kws={'label': 'Pearson Correlation'}
    )

    ax.set_title('Feature Correlation Matrix (Including Sequence Features)',
                 fontsize=16, fontweight='bold')

    plt.tight_layout()
    plot_path = os.path.join(output_dir, 'feature_correlation_heatmap.png')
    plt.savefig(plot_path, dpi=200, bbox_inches='tight')
    plt.savefig(os.path.join(output_dir, 'feature_correlation_heatmap.pdf'), bbox_inches='tight')
    print(f"✓ Saved correlation heatmap to {plot_path}")
    plt.close()


    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()

    violin_features = [
        'mean_encounter_size',
        'position_entropy',
        'recurrence_rate',
        'avg_neighbor_auc'
    ]

    for idx, feature in enumerate(violin_features):
        ax = axes[idx]

        sns.violinplot(
            data=plot_df,
            x='category',
            y=feature,
            ax=ax,
            hue='category',
            palette={'good': '#388e3c', 'bad': '#d32f2f'},
            order=['good', 'bad'],
            inner='box',
            legend=False
        )

        ax.set_xlabel('Code Category', fontsize=12)
        ax.set_ylabel(feature.replace('_', ' ').title(), fontsize=12)
        ax.set_title(feature.replace('_', ' ').title(), fontsize=13, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='y')

    plt.suptitle(
        f'Distribution Comparison: Good vs Bad Codes',
        fontsize=16, fontweight='bold', y=1.02
    )
    plt.tight_layout()

    plot_path = os.path.join(output_dir, 'feature_distribution_violins.png')
    plt.savefig(plot_path, dpi=200, bbox_inches='tight')
    plt.savefig(os.path.join(output_dir, 'feature_distribution_violins.pdf'), bbox_inches='tight')
    print(f"✓ Saved violin plots to {plot_path}")
    plt.close()

    print("\n" + "="*70)
    print("VISUALIZATION COMPLETE")
    print("="*70 + "\n")



def main():
    parser = argparse.ArgumentParser(
        description='Analyze correlation between code predictability and structural features'
    )

    parser.add_argument('--dataset_path', type=str, default='data/paris',
                       help='Path to dataset root')
    parser.add_argument('--results_dir', type=str, default='latent_analysis_results',
                       help='Directory containing tail/head results from first script')
    parser.add_argument('--output_dir', type=str, default='feature_correlation_results',
                       help='Output directory for results')
    parser.add_argument('--good_threshold', type=float, default=0.65,
                       help='AUC threshold for "good" codes')
    parser.add_argument('--bad_threshold', type=float, default=0.55,
                       help='AUC threshold for "bad" codes')
    parser.add_argument('--model_path', type=str, default='src/checkpoints/best_model.pt',
                       help='Path to trained model checkpoint')
    parser.add_argument('--compute_mi', type=bool, default=True,
                       help='Compute mutual information I(c; z_pool) - requires model (default: True)')
    parser.add_argument('--mi_clusters', type=int, default=50,
                       help='Number of clusters for MI computation')
    parser.add_argument('--device', type=str, default='cpu',
                       help='Device for model inference (cpu/cuda)')

    args = parser.parse_args()

    if not os.path.isabs(args.dataset_path):
        args.dataset_path = os.path.join(project_root, args.dataset_path)
    if not os.path.isabs(args.results_dir):
        args.results_dir = os.path.join(project_root, args.results_dir)
    if not os.path.isabs(args.output_dir):
        args.output_dir = os.path.join(project_root, args.output_dir)

    os.makedirs(args.output_dir, exist_ok=True)

    print(f"\nUsing paths:")
    print(f"  Dataset: {args.dataset_path}")
    print(f"  Results: {args.results_dir}")
    print(f"  Output: {args.output_dir}")


    print("\n" + "="*70)
    print("LOADING DATASET")
    print("="*70)

    processed_dir = os.path.join(args.dataset_path, "processed")
    if os.path.exists(processed_dir):
        import shutil
        shutil.rmtree(processed_dir)
        print(f"Deleted processed directory: {processed_dir}")

    data_meta = analyze_dataset(os.path.join(args.dataset_path, "raw"))

    dataset = HeteroJSONDataset(
        root=args.dataset_path,
        label_codes=["Yes", "No"],
        context_drop=None,
        super_node=False,
        embedding_type='svd',
        encounter_dicts=data_meta["patient_encounter_dict"],
        use_svd_embeddings=True,
        init_feature_dim=64
    )

    print(f"Loaded dataset with {len(dataset)} patients")

    n = len(dataset)
    cutoff = int(1 * n)
    train_indices = list(range(cutoff))


    print("\n" + "="*70)
    print("LOADING AUC RESULTS")
    print("="*70)

    tail_results_path = os.path.join(args.results_dir, 'tail_results.csv')
    head_results_path = os.path.join(args.results_dir, 'head_results.csv')

    if not os.path.exists(tail_results_path) or not os.path.exists(head_results_path):
        print(f"\n❌ ERROR: Results not found!")
        print(f"   Expected: {tail_results_path}")
        print(f"   Expected: {head_results_path}")
        print(f"\n   Please run latent_space_analysis.py first!")
        return

    tail_results_df = pd.read_csv(tail_results_path)
    head_results_df = pd.read_csv(head_results_path)

    print(f"Loaded tail results: {len(tail_results_df)} codes")
    print(f"Loaded head results: {len(head_results_df)} codes")


    code_features = extract_code_features(dataset, train_indices)
    feature_df = compute_feature_statistics(code_features)

    seq = compute_sequential_dependency_auc(
        dataset, train_indices, feature_df['code_idx'].tolist()
    )
    feature_df['predecessor_cond_auc'] = feature_df['code_idx'].map(
        lambda c: seq.get(c, {}).get('pred_cond_auc', 0.5)
    )
    feature_df['successor_cond_auc'] = feature_df['code_idx'].map(
        lambda c: seq.get(c, {}).get('succ_cond_auc', 0.5)
    )


    if args.compute_mi:
        print("\n" + "🔬"*40)
        print("MUTUAL INFORMATION COMPUTATION ENABLED")
        print("🔬"*40)

        print(f"\nLoading model from {args.model_path}")

        if not os.path.isabs(args.model_path):
            model_path = os.path.join(project_root, args.model_path)
        else:
            model_path = args.model_path

        print(f"Resolved path: {model_path}")
        print(f"File exists: {os.path.exists(model_path)}")

        if not os.path.exists(model_path):
            print(f"\n❌ ERROR: Model not found at {model_path}")
            print("   Skipping MI computation. Run with --model_path to specify location.")
            feature_df['mutual_information'] = 0.0
        else:
            try:
                checkpoint = torch.load(model_path, map_location=args.device)

                model_imported = False
                import_error = None

                for import_path in [
                    'src.models.GVAE_paris_experi',
                    'models.GVAE_paris_experi',
                    'GVAE_paris_experi',
                    'src.nn_models.GVAE_paris_experi'
                ]:
                    try:
                        module = __import__(import_path, fromlist=['ConditionalVGAE', 'VariationalGCNEncoder'])
                        ConditionalVGAE = module.ConditionalVGAE
                        VariationalGCNEncoder = module.VariationalGCNEncoder
                        model_imported = True
                        print(f"✓ Successfully imported from: {import_path}")
                        break
                    except (ModuleNotFoundError, ImportError) as e:
                        import_error = e
                        continue

                if not model_imported:
                    raise ImportError(f"Could not import model from any path. Last error: {import_error}")

                latent_dim = 256
                in_channels = 64

                if 'encoder.context_proj.weight' in checkpoint:
                    context_dim = checkpoint['encoder.context_proj.weight'].shape[1]
                else:
                    context_dim = 0

                if 'adj_decoder.mlp.2.weight' in checkpoint:
                    largest_encounter_size_squared = checkpoint['adj_decoder.mlp.2.weight'].shape[0]
                    largest_encounter_size = int(np.sqrt(largest_encounter_size_squared))
                else:
                    largest_encounter_size = 100

                if 'encoder.successor_type_embedding.weight' in checkpoint:
                    num_labels = checkpoint['encoder.successor_type_embedding.weight'].shape[0]
                else:
                    num_labels = dataset.total_labels if dataset.total_labels > 0 else 796

                print(f"\nInferred model parameters from checkpoint:")
                print(f"  context_dim: {context_dim}")
                print(f"  largest_encounter_size: {largest_encounter_size}")
                print(f"  num_labels: {num_labels}")

                encoder = VariationalGCNEncoder(
                    in_channels=in_channels,
                    out_channels=latent_dim,
                    context_dim=context_dim,
                    num_labels=num_labels
                )

                model = ConditionalVGAE(
                    encoder=encoder,
                    in_channels=in_channels,
                    latent_dim=latent_dim,
                    classes=num_labels,
                    largest_encounter_size=largest_encounter_size
                )

                model.load_state_dict(checkpoint)
                model.to(args.device)
                model.eval()

                print(f"✓ Model loaded successfully")
                print(f"  Latent dimension: {latent_dim}")
                print(f"  Number of labels: {num_labels}")

                z_pool_list, patient_codes_list, patient_ids = extract_z_pool_embeddings(
                    model, dataset, device=args.device
                )

                all_code_indices = list(feature_df['code_idx'].values)

                mi_scores = compute_mutual_information(
                    z_pool_list,
                    patient_codes_list,
                    all_code_indices,
                    n_clusters=args.mi_clusters
                )

                feature_df = add_mutual_information_to_features(feature_df, mi_scores)

                print(f"\n✓ Added MI scores to feature dataframe")
                print(f"  Codes with MI > 0: {(feature_df['mutual_information'] > 0).sum()}")

                print("\n" + "="*70)
                print("TOP 10 CODES BY MUTUAL INFORMATION (most discriminative in z_pool)")
                print("="*70)
                top_mi = feature_df.nlargest(10, 'mutual_information')[['code_idx', 'mutual_information', 'total_occurrences']]
                for idx, row in top_mi.iterrows():
                    print(f"  Code {int(row['code_idx']):>4d}: MI={row['mutual_information']:.4f}, occurrences={row['total_occurrences']:.0f}")

                print("\n" + "="*70)
                print("BOTTOM 10 CODES BY MUTUAL INFORMATION (least discriminative)")
                print("="*70)
                bottom_mi = feature_df[feature_df['mutual_information'] > 0].nsmallest(10, 'mutual_information')[['code_idx', 'mutual_information', 'total_occurrences']]
                for idx, row in bottom_mi.iterrows():
                    print(f"  Code {int(row['code_idx']):>4d}: MI={row['mutual_information']:.4f}, occurrences={row['total_occurrences']:.0f}")
                print("="*70 + "\n")

            except Exception as e:
                print(f"\n❌ ERROR loading model: {e}")
                print("   Skipping MI computation.")
                import traceback
                traceback.print_exc()
                feature_df['mutual_information'] = 0.0
    else:
        print("\n⚠️  MI computation disabled (use --compute_mi to enable)")
        print("   Setting mutual_information = 0 for all codes")
        feature_df['mutual_information'] = 0.0


    merged_df, comparison_df = compare_good_vs_bad_codes(
        code_features, feature_df, tail_results_df, head_results_df,
        good_threshold=args.good_threshold,
        bad_threshold=args.bad_threshold
    )


    merged_df.to_csv(os.path.join(args.output_dir, 'code_features_with_auc.csv'), index=False)
    comparison_df.to_csv(os.path.join(args.output_dir, 'statistical_comparison.csv'), index=False)

    print(f"\n✓ Saved results to {args.output_dir}")

    summary = {
        'num_codes_with_features': int(len(feature_df)),
        'num_codes_merged': int(len(merged_df)),
        'good_threshold': float(args.good_threshold),
        'bad_threshold': float(args.bad_threshold),
        'num_good_codes': int((merged_df['category'] == 'good').sum()) if 'category' in merged_df.columns else None,
        'num_bad_codes': int((merged_df['category'] == 'bad').sum()) if 'category' in merged_df.columns else None,
        'num_medium_codes': int((merged_df['category'] == 'medium').sum()) if 'category' in merged_df.columns else None,
        'mi_computed_codes': int((feature_df['mutual_information'] > 0).sum()) if 'mutual_information' in feature_df.columns else 0,
    }

    if 'mutual_information' in feature_df.columns:
        top_mi = feature_df.nlargest(10, 'mutual_information')[['code_idx', 'mutual_information', 'total_occurrences']]
        bottom_mi = feature_df[feature_df['mutual_information'] > 0].nsmallest(10, 'mutual_information')[['code_idx', 'mutual_information', 'total_occurrences']]

        summary['top_10_mi_codes'] = [
            {
                'code_idx': int(row['code_idx']),
                'mutual_information': float(row['mutual_information']),
                'total_occurrences': int(row['total_occurrences']),
            }
            for _, row in top_mi.iterrows()
        ]
        summary['bottom_10_mi_codes'] = [
            {
                'code_idx': int(row['code_idx']),
                'mutual_information': float(row['mutual_information']),
                'total_occurrences': int(row['total_occurrences']),
            }
            for _, row in bottom_mi.iterrows()
        ]

    summary_path = os.path.join(args.output_dir, 'feature_correlation_summary.json')
    import json
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"✓ Saved feature correlation summary to {summary_path}")


    plot_feature_comparisons(
        merged_df,
        args.output_dir,
        good_threshold=args.good_threshold,
        bad_threshold=args.bad_threshold
    )

    print("\n" + "✅"*40)
    print("ANALYSIS COMPLETE")
    print("✅"*40)
    print(f"\nResults saved to: {args.output_dir}")

    if (feature_df['mutual_information'] == 0).all():
        print("\n⚠️  NOTE: Mutual Information was NOT computed (all values = 0)")
        print("   Possible reasons:")
        print("   - Model loading failed (check error messages above)")
        print("   - --compute_mi was set to False")
        print("   To enable: Set --compute_mi=True and provide valid --model_path")
    else:
        mi_computed = (feature_df['mutual_information'] > 0).sum()
        print(f"\n✓ Mutual Information computed for {mi_computed} codes")

    print()


def run_code_feature_correlation_interface(
        model,
        dataset,
        device,
        max_patients=None,
        output_dir='feature_correlation_results',
        results_dir='latent_analysis_results',
        compute_mi=True,
        mi_clusters=50,
        good_threshold=0.7,
        bad_threshold=0.55,
):
    import os
    import pandas as pd
    import numpy as np
    from tqdm import tqdm

    print("\n" + "=" * 70)
    print("CODE FEATURE CORRELATION ANALYSIS")
    print("=" * 70)
    print(f"Results dir (input): {results_dir}")
    print(f"Output dir: {output_dir}")
    print(f"Compute MI: {compute_mi}")
    print(f"Good threshold: {good_threshold}")
    print(f"Bad threshold: {bad_threshold}")
    print("=" * 70 + "\n")

    os.makedirs(output_dir, exist_ok=True)


    tail_results_path = os.path.join(results_dir, 'tail_results.csv')
    head_results_path = os.path.join(results_dir, 'head_results.csv')

    if not os.path.exists(tail_results_path) or not os.path.exists(head_results_path):
        raise FileNotFoundError(
            f"Required files not found:\n"
            f"  {tail_results_path}\n"
            f"  {head_results_path}\n"
            f"Run latent_space_analysis first!"
        )

    tail_results_df = pd.read_csv(tail_results_path)
    head_results_df = pd.read_csv(head_results_path)

    print(f"✓ Loaded tail results: {len(tail_results_df)} codes")
    print(f"✓ Loaded head results: {len(head_results_df)} codes\n")


    n = len(dataset)
    cutoff = int(0.8 * n)
    train_indices = list(range(cutoff))

    code_features = extract_code_features(dataset, train_indices)

    feature_df = compute_feature_statistics(code_features)

    seq = compute_sequential_dependency_auc(
        dataset, train_indices, feature_df['code_idx'].tolist()
    )
    feature_df['predecessor_cond_auc'] = feature_df['code_idx'].map(
        lambda c: seq.get(c, {}).get('pred_cond_auc', 0.5)
    )
    feature_df['successor_cond_auc'] = feature_df['code_idx'].map(
        lambda c: seq.get(c, {}).get('succ_cond_auc', 0.5)
    )

    print(f"✓ Computed statistics for {len(feature_df)} codes\n")


    if compute_mi:
        print("=" * 70)
        print("COMPUTING MUTUAL INFORMATION I(c; z_pool)")
        print("=" * 70 + "\n")

        z_pool_list, patient_codes_list, patient_ids = extract_z_pool_embeddings(
            model, dataset, device=device
        )

        all_code_indices = list(feature_df['code_idx'].values)

        mi_scores = compute_mutual_information(
            z_pool_list,
            patient_codes_list,
            all_code_indices,
            n_clusters=mi_clusters
        )

        feature_df = add_mutual_information_to_features(feature_df, mi_scores)

        print(f"\n✓ Added MI scores to feature dataframe")
        print(f"  Codes with MI > 0: {(feature_df['mutual_information'] > 0).sum()}\n")

        print("=" * 70)
        print("TOP 10 CODES BY MUTUAL INFORMATION")
        print("=" * 70)

        top_mi = feature_df.nlargest(10, 'mutual_information')[['code_idx', 'mutual_information', 'total_occurrences']]
        for idx, row in top_mi.iterrows():
            print(
                f"  Code {int(row['code_idx']):>4d}: MI={row['mutual_information']:.4f}, occurrences={row['total_occurrences']:.0f}")

        print("\n" + "=" * 70)
        print("BOTTOM 10 CODES BY MUTUAL INFORMATION")
        print("=" * 70)
        bottom_mi = feature_df[feature_df['mutual_information'] > 0].nsmallest(10, 'mutual_information')[
            ['code_idx', 'mutual_information', 'total_occurrences']]
        for idx, row in bottom_mi.iterrows():
            print(
                f"  Code {int(row['code_idx']):>4d}: MI={row['mutual_information']:.4f}, occurrences={row['total_occurrences']:.0f}")
        print("=" * 70 + "\n")
    else:
        print("⚠️  MI computation disabled")
        feature_df['mutual_information'] = 0.0


    merged_df, comparison_df = compare_good_vs_bad_codes(
        code_features, feature_df, tail_results_df, head_results_df,
        good_threshold=good_threshold,
        bad_threshold=bad_threshold
    )


    merged_df.to_csv(os.path.join(output_dir, 'code_features_with_auc.csv'), index=False)
    comparison_df.to_csv(os.path.join(output_dir, 'statistical_comparison.csv'), index=False)

    print(f"✓ Saved results to {output_dir}\n")


    plot_feature_comparisons(
        merged_df,
        output_dir,
        good_threshold=good_threshold,
        bad_threshold=bad_threshold
    )

    print("✓ Code feature correlation analysis complete!")
    print(f"   Output: {output_dir}\n")

    return {
        'output_dir': output_dir,
        'status': 'success',
        'merged_df': merged_df,
        'comparison_df': comparison_df
    }

if __name__ == '__main__':
    main()
