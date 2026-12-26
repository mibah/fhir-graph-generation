import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.loader import DataLoader
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_auc_score
from sklearn.manifold import TSNE
from collections import Counter
from tqdm import tqdm
import argparse
import os
import sys

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, '../..'))
sys.path.insert(0, project_root)

from src.utils.pyg_loader import HeteroJSONDataset
from src.utils.generation_utils import analyze_dataset



class BinaryCodeClassifier(nn.Module):

    def __init__(self, latent_dim):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(latent_dim, latent_dim * 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(latent_dim * 2, 1)
        )

    def forward(self, mu):
        return self.mlp(mu)



@torch.no_grad()
def extract_z_pool_for_all_patients(model, dataset, device='cpu', batch_size=15):
    model.eval()

    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    z_pool_all = []
    patient_codes_all = []
    patient_ids_all = []

    print("\n" + "="*70)
    print("EXTRACTING Z_POOL (PATIENT-LEVEL LATENT SPACE)")
    print("="*70)

    for batch_idx, data in enumerate(dataloader):
        data = data.to(device)

        mu_q_pool, logstd_q_pool, _, _ = model.encoder(
            data.x, data.edge_index, data, data.batch,
            context=None, dataset=dataset
        )

        z_pool = model.reparametrize(mu_q_pool, logstd_q_pool)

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
            print(f"Processed {batch_idx * batch_size} patients...")

    print(f"\nTotal patients extracted: {len(z_pool_all)}")
    print("="*70 + "\n")

    return z_pool_all, patient_codes_all, patient_ids_all



def train_binary_classifier_for_code(
    z_pool_list,
    targets,
    code_idx,
    device='cpu',
    epochs=50,
    lr=0.001,
    weight_decay=1e-4
):

    z_pool_tensors = torch.stack(z_pool_list)

    num_positive = targets.sum().item()
    num_negative = len(targets) - num_positive

    if num_positive < 10:
        return None, None

    pos_indices = torch.nonzero(targets).squeeze(-1)
    neg_indices = torch.nonzero(1 - targets).squeeze(-1)

    test_pos_indices = pos_indices[::5]
    test_neg_indices = neg_indices[::5]

    train_pos_indices = pos_indices[[i for i in range(len(pos_indices)) if i % 5 != 0]]
    train_neg_indices = neg_indices[[i for i in range(len(neg_indices)) if i % 5 != 0]]

    train_indices = torch.cat([train_pos_indices, train_neg_indices])
    test_indices = torch.cat([test_pos_indices, test_neg_indices])

    z_train = z_pool_tensors[train_indices].to(device)
    z_test = z_pool_tensors[test_indices].to(device)
    y_train = targets[train_indices].to(device).float()
    y_test = targets[test_indices].to(device).float()

    latent_dim = z_train.shape[1]
    classifier = BinaryCodeClassifier(latent_dim).to(device)

    pos_weight = torch.tensor([num_negative / num_positive]).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(classifier.parameters(), lr=lr, weight_decay=weight_decay)

    best_test_auc = 0.0
    best_model_state = None

    for epoch in range(epochs):
        classifier.train()
        logits = classifier(z_train)
        loss = criterion(logits.squeeze(), y_train)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        classifier.eval()
        with torch.no_grad():
            train_logits = classifier(z_train).squeeze()
            test_logits = classifier(z_test).squeeze()

            train_probs = torch.sigmoid(train_logits).cpu().numpy()
            test_probs = torch.sigmoid(test_logits).cpu().numpy()

            train_auc = roc_auc_score(y_train.cpu().numpy(), train_probs)
            test_auc = roc_auc_score(y_test.cpu().numpy(), test_probs)

            if test_auc > best_test_auc:
                best_test_auc = test_auc
                best_model_state = classifier.state_dict().copy()

    if best_model_state is not None:
        classifier.load_state_dict(best_model_state)

    metrics = {
        'train_auc': train_auc,
        'test_auc': best_test_auc,
        'num_positive': num_positive,
        'num_negative': num_negative
    }

    return classifier, metrics



def get_code_frequency_info(dataset, train_indices):
    all_codes = []

    allowed_meta_ids = set()
    for idx in train_indices:
        data = dataset[idx]
        allowed_meta_ids.add(data.meta_id.item())

    meta_items = {
        mid: meta for mid, meta in dataset.meta.items()
        if mid in allowed_meta_ids
    }

    for meta in meta_items.values():
        for vec in meta["y_hat_batch_all_encs"].values():
            active = torch.nonzero(vec).squeeze(-1).tolist()
            if isinstance(active, int):
                active = [active]
            all_codes.extend(active)

    counts = Counter(all_codes)
    sorted_codes_list = counts.most_common()

    return counts, sorted_codes_list


def get_head_tail_codes(dataset, train_indices, head_fraction=0.05, tail_fraction=0.80):
    counts, sorted_codes_list = get_code_frequency_info(dataset, train_indices)

    head_split_idx = int(len(sorted_codes_list) * head_fraction)
    head_indices = [idx for idx, _ in sorted_codes_list[:head_split_idx]]

    tail_start_idx = int(len(sorted_codes_list) * (1 - tail_fraction))
    tail_indices = [idx for idx, _ in sorted_codes_list[tail_start_idx:]]

    id_to_label = dataset.id_to_labels_map
    head_codes = [id_to_label[idx] for idx in head_indices if idx in id_to_label]
    tail_codes = [id_to_label[idx] for idx in tail_indices if idx in id_to_label]

    return head_codes, tail_codes, counts, sorted_codes_list



def batch_evaluate_codes(model, dataset, code_names, device='cpu'):

    print("\n" + "🔬"*40)
    print(f"BATCH EVALUATION: {len(code_names)} CODES")
    print("🔬"*40 + "\n")

    print("Extracting z_pool embeddings for all patients...")
    z_pool_list, patient_codes_list, patient_ids = extract_z_pool_for_all_patients(
        model, dataset, device=device
    )

    label_to_id = {v: k for k, v in dataset.id_to_labels_map.items()}

    valid_codes = [c for c in code_names if c in label_to_id]

    print(f"\nTesting {len(valid_codes)} codes...\n")

    results = []

    for code_name in tqdm(valid_codes, desc="Evaluating codes"):
        code_idx = label_to_id[code_name]

        targets = torch.tensor([
            1 if code_idx in patient_codes else 0
            for patient_codes in patient_codes_list
        ], dtype=torch.float32)

        num_positive = targets.sum().item()
        num_negative = len(targets) - num_positive

        if num_positive < 10:
            results.append({
                'code': code_name,
                'code_idx': code_idx,
                'test_auc': np.nan,
                'num_positive': num_positive,
                'status': 'too_few_examples'
            })
            continue

        try:
            classifier, metrics = train_binary_classifier_for_code(
                z_pool_list, targets, code_idx, device=device, epochs=50
            )

            if metrics is None:
                test_auc = np.nan
                status = 'failed'
            else:
                test_auc = metrics['test_auc']
                status = 'success'

            results.append({
                'code': code_name,
                'code_idx': code_idx,
                'test_auc': test_auc,
                'num_positive': num_positive,
                'status': status
            })

        except Exception as e:
            print(f"  Failed for {code_name}: {e}")
            results.append({
                'code': code_name,
                'code_idx': code_idx,
                'test_auc': np.nan,
                'num_positive': num_positive,
                'status': 'error'
            })

    results_df = pd.DataFrame(results)

    return results_df, z_pool_list, patient_codes_list, patient_ids



def plot_latent_space_patient_level(
    z_pool_list,
    patient_codes_list,
    tail_results_df,
    head_results_df,
    dataset,
    output_dir='latent_analysis_results',
    perplexity=30
):

    os.makedirs(output_dir, exist_ok=True)

    print("\n" + "📊"*40)
    print("CREATING t-SNE VISUALIZATION: PATIENT-LEVEL Z_POOL")
    print("📊"*40 + "\n")

    z_pool_array = torch.stack(z_pool_list).cpu().numpy()

    print(f"Number of patients: {len(z_pool_array)}")
    print(f"z_pool dimension: {z_pool_array.shape[1]}")

    all_results = pd.concat([tail_results_df, head_results_df], ignore_index=True)

    code_to_auc = {}
    for _, row in all_results.iterrows():
        if row['status'] == 'success' and not pd.isna(row['test_auc']):
            code_to_auc[row['code_idx']] = row['test_auc']

    print(f"AUC values available for {len(code_to_auc)} codes")

    patient_mean_aucs = []
    patient_num_codes = []
    patient_num_evaluated = []

    for patient_codes in patient_codes_list:
        patient_aucs = [code_to_auc[code_idx] for code_idx in patient_codes if code_idx in code_to_auc]

        if len(patient_aucs) > 0:
            patient_mean_aucs.append(np.mean(patient_aucs))
            patient_num_evaluated.append(len(patient_aucs))
        else:
            patient_mean_aucs.append(np.nan)
            patient_num_evaluated.append(0)

        patient_num_codes.append(len(patient_codes))

    patient_mean_aucs = np.array(patient_mean_aucs)
    patient_num_codes = np.array(patient_num_codes)
    patient_num_evaluated = np.array(patient_num_evaluated)

    valid_mask = ~np.isnan(patient_mean_aucs)
    z_pool_valid = z_pool_array[valid_mask]
    mean_aucs_valid = patient_mean_aucs[valid_mask]
    num_codes_valid = patient_num_codes[valid_mask]
    num_evaluated_valid = patient_num_evaluated[valid_mask]

    print(f"\nPatients with AUC data: {valid_mask.sum()} / {len(patient_mean_aucs)}")
    print(f"Mean AUC range: [{mean_aucs_valid.min():.3f}, {mean_aucs_valid.max():.3f}]")
    print(f"Mean AUC statistics:")
    print(f"  Mean: {mean_aucs_valid.mean():.3f}")
    print(f"  Median: {np.median(mean_aucs_valid):.3f}")
    print(f"  Std: {mean_aucs_valid.std():.3f}")
    print(f"\nCodes per patient:")
    print(f"  Mean: {num_codes_valid.mean():.1f}")
    print(f"  Median: {np.median(num_codes_valid):.1f}")
    print(f"  Range: [{num_codes_valid.min()}, {num_codes_valid.max()}]")

    print(f"\nRunning t-SNE on {len(z_pool_valid)} patient z_pool embeddings...")
    tsne = TSNE(n_components=2, perplexity=min(perplexity, len(z_pool_valid)-1), random_state=42, verbose=1)
    embeddings_2d = tsne.fit_transform(z_pool_valid)


    fig, ax = plt.subplots(figsize=(14, 10))

    scatter = ax.scatter(
        embeddings_2d[:, 0],
        embeddings_2d[:, 1],
        c=mean_aucs_valid,
        cmap='RdYlGn',
        s=80,
        alpha=0.7,
        edgecolors='black',
        linewidth=0.5,
        vmin=0.45,
        vmax=0.75
    )

    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label('Mean AUC (Patient-Level)', fontsize=14)

    ax.set_xlabel('t-SNE Dimension 1', fontsize=14)
    ax.set_ylabel('t-SNE Dimension 2', fontsize=14)
    ax.set_title(
        'Patient-Level z_pool Space: Colored by Code Predictability\n'
        'Green = High mean AUC (well-learned), Red = Low mean AUC (poorly-learned)',
        fontsize=16, fontweight='bold'
    )
    ax.grid(True, alpha=0.3)

    info_text = (
        f'Patients: {len(embeddings_2d)}\n'
        f'Mean AUC: {mean_aucs_valid.mean():.3f}\n'
        f'AUC range: [{mean_aucs_valid.min():.3f}, {mean_aucs_valid.max():.3f}]\n'
        f'Hypothesis: Green clusters = smooth regions'
    )
    ax.text(
        0.02, 0.98, info_text,
        transform=ax.transAxes,
        verticalalignment='top',
        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.7),
        fontsize=11
    )

    plt.tight_layout()
    plot_path = os.path.join(output_dir, 'z_pool_patient_mean_auc_gradient.png')
    plt.savefig(plot_path, dpi=200, bbox_inches='tight')
    plt.savefig(os.path.join(output_dir, 'z_pool_patient_mean_auc_gradient.pdf'), bbox_inches='tight')
    print(f"\n✓ Saved gradient plot to {plot_path}")
    plt.close()


    fig, ax = plt.subplots(figsize=(14, 10))

    high_threshold = np.percentile(mean_aucs_valid, 75)
    low_threshold = np.percentile(mean_aucs_valid, 25)

    high_mask = mean_aucs_valid >= high_threshold
    low_mask = mean_aucs_valid <= low_threshold
    mid_mask = ~(high_mask | low_mask)

    ax.scatter(
        embeddings_2d[mid_mask, 0],
        embeddings_2d[mid_mask, 1],
        c='lightgray', alpha=0.4, s=40, label='Mid AUC'
    )

    ax.scatter(
        embeddings_2d[low_mask, 0],
        embeddings_2d[low_mask, 1],
        c='#d32f2f', alpha=0.6, s=80,
        label=f'Low AUC (≤{low_threshold:.3f}, n={low_mask.sum()})',
        edgecolors='darkred', linewidth=1
    )

    ax.scatter(
        embeddings_2d[high_mask, 0],
        embeddings_2d[high_mask, 1],
        c='#388e3c', alpha=0.7, s=100,
        label=f'High AUC (≥{high_threshold:.3f}, n={high_mask.sum()})',
        edgecolors='darkgreen', linewidth=1.5
    )

    ax.set_xlabel('t-SNE Dimension 1', fontsize=14)
    ax.set_ylabel('t-SNE Dimension 2', fontsize=14)
    ax.set_title(
        'Patient-Level z_pool: Well-Learned vs Poorly-Learned Regions',
        fontsize=16, fontweight='bold'
    )
    ax.legend(fontsize=12)
    ax.grid(True, alpha=0.3)

    info_text = (
        f'High AUC patients: {high_mask.sum()}\n'
        f'Low AUC patients: {low_mask.sum()}\n'
        f'Do green patients cluster?'
    )
    ax.text(
        0.02, 0.98, info_text,
        transform=ax.transAxes,
        verticalalignment='top',
        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.7),
        fontsize=11
    )

    plt.tight_layout()
    plot_path = os.path.join(output_dir, 'z_pool_patient_high_vs_low.png')
    plt.savefig(plot_path, dpi=200, bbox_inches='tight')
    plt.savefig(os.path.join(output_dir, 'z_pool_patient_high_vs_low.pdf'), bbox_inches='tight')
    print(f"✓ Saved discrete plot to {plot_path}")
    plt.close()


    fig, ax = plt.subplots(figsize=(14, 10))

    sizes = 20 + (num_codes_valid - num_codes_valid.min()) / (num_codes_valid.max() - num_codes_valid.min()) * 200

    scatter = ax.scatter(
        embeddings_2d[:, 0],
        embeddings_2d[:, 1],
        c=mean_aucs_valid,
        s=sizes,
        cmap='RdYlGn',
        alpha=0.6,
        edgecolors='black',
        linewidth=0.5,
        vmin=0.45,
        vmax=0.75
    )

    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label('Mean AUC', fontsize=14)

    ax.set_xlabel('t-SNE Dimension 1', fontsize=14)
    ax.set_ylabel('t-SNE Dimension 2', fontsize=14)
    ax.set_title(
        'Patient-Level z_pool: Size = Number of Codes, Color = Mean AUC\n'
        'Larger points = more codes per patient',
        fontsize=16, fontweight='bold'
    )
    ax.grid(True, alpha=0.3)

    info_text = (
        f'Patients: {len(embeddings_2d)}\n'
        f'Codes/patient: {num_codes_valid.min()}-{num_codes_valid.max()}\n'
        f'Mean codes: {num_codes_valid.mean():.1f}'
    )
    ax.text(
        0.02, 0.98, info_text,
        transform=ax.transAxes,
        verticalalignment='top',
        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.7),
        fontsize=11
    )

    plt.tight_layout()
    plot_path = os.path.join(output_dir, 'z_pool_patient_size_by_codes.png')
    plt.savefig(plot_path, dpi=200, bbox_inches='tight')
    plt.savefig(os.path.join(output_dir, 'z_pool_patient_size_by_codes.pdf'), bbox_inches='tight')
    print(f"✓ Saved size-coded plot to {plot_path}")
    plt.close()

    print("\n" + "="*70)
    print("VISUALIZATION COMPLETE")
    print("="*70 + "\n")



def print_summary(tail_results_df, head_results_df):

    print("\n" + "📊"*40)
    print("SUMMARY STATISTICS")
    print("📊"*40 + "\n")

    def print_stats(df, name):
        success = df[df['status'] == 'success']

        print(f"\n{'='*70}")
        print(f"{name.upper()} CODES")
        print(f"{'='*70}")
        print(f"Total tested: {len(df)}")
        print(f"Successful: {len(success)} ({len(success)/len(df)*100:.1f}%)")

        if len(success) > 0:
            print(f"\nTest AUC Statistics:")
            print(f"  Mean:   {success['test_auc'].mean():.3f}")
            print(f"  Median: {success['test_auc'].median():.3f}")
            print(f"  Std:    {success['test_auc'].std():.3f}")
            print(f"  Min:    {success['test_auc'].min():.3f}")
            print(f"  Max:    {success['test_auc'].max():.3f}")

            print(f"\nAUC Categories:")
            print(f"  Strong (≥0.75): {(success['test_auc'] >= 0.75).sum()}")
            print(f"  Good (≥0.65):   {(success['test_auc'] >= 0.65).sum()}")
            print(f"  Weak (<0.65):   {(success['test_auc'] < 0.65).sum()}")

            top5 = success.nlargest(5, 'test_auc')
            print(f"\nTop 5 codes by AUC:")
            for _, row in top5.iterrows():
                print(f"  {row['code']}: {row['test_auc']:.3f} (n={row['num_positive']})")

    print_stats(tail_results_df, "TAIL")
    print_stats(head_results_df, "HEAD")

    tail_success = tail_results_df[tail_results_df['status'] == 'success']
    head_success = head_results_df[head_results_df['status'] == 'success']

    if len(tail_success) > 0 and len(head_success) > 0:
        print(f"\n{'='*70}")
        print("COMPARISON")
        print(f"{'='*70}")
        print(f"Tail mean AUC: {tail_success['test_auc'].mean():.3f}")
        print(f"Head mean AUC: {head_success['test_auc'].mean():.3f}")
        print(f"Difference: {tail_success['test_auc'].mean() - head_success['test_auc'].mean():.3f}")

    print("\n")



def main():
    parser = argparse.ArgumentParser(
        description='Analyze latent space structure for tail vs head codes'
    )

    parser.add_argument('--model_path', type=str,
                       default='src/checkpoints/best_model.pt',
                       help='Path to trained model checkpoint')
    parser.add_argument('--dataset_path', type=str,
                       default='data/paris',
                       help='Path to dataset root')
    parser.add_argument('--output_dir', type=str, default='latent_analysis_results',
                       help='Output directory for results')
    parser.add_argument('--device', type=str,
                       default='cuda' if torch.cuda.is_available() else 'cpu',
                       help='Device to use')
    parser.add_argument('--head_fraction', type=float, default=0.05,
                       help='Top X%% most frequent codes (default: 0.05 = top 5%%)')
    parser.add_argument('--tail_fraction', type=float, default=0.80,
                       help='Bottom X%% least frequent codes (default: 0.80 = bottom 80%%)')
    parser.add_argument('--batch_size', type=int, default=15,
                       help='Batch size for extraction')

    args = parser.parse_args()

    if not os.path.isabs(args.model_path):
        args.model_path = os.path.join(project_root, args.model_path)
    if not os.path.isabs(args.dataset_path):
        args.dataset_path = os.path.join(project_root, args.dataset_path)
    if not os.path.isabs(args.output_dir):
        args.output_dir = os.path.join(project_root, args.output_dir)

    print(f"\nUsing paths:")
    print(f"  Model: {args.model_path}")
    print(f"  Dataset: {args.dataset_path}")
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
    print(f"Total codes: {dataset.total_labels}")


    print("\n" + "="*70)
    print("LOADING MODEL")
    print("="*70)

    if not os.path.exists(args.model_path):
        print(f"\n❌ ERROR: Model checkpoint not found at {args.model_path}")
        return

    checkpoint = torch.load(args.model_path, map_location=args.device)

    if 'model_state_dict' in checkpoint:
        state_dict = checkpoint['model_state_dict']
    else:
        state_dict = checkpoint

    label_emb_weight = state_dict.get('label_embedding.0.weight')
    if label_emb_weight is not None:
        classes = label_emb_weight.shape[1]
        print(f"✓ Extracted {classes} classes from checkpoint")

        dataset.total_labels = classes
        print(f"✓ Set dataset.total_labels = {classes}")
    else:
        print(f"⚠️  Could not extract classes from checkpoint, using dataset value")
        classes = dataset.total_labels

    from src.nn_models.GVAE_paris_experi import VariationalGCNEncoder, ConditionalVGAE

    in_channels = 64
    latent_dim = 256
    context_dim = 3
    largest_encounter_size = data_meta["largest_encounter_size"]

    print(f"\n🔍 DEBUG: Model initialization parameters:")
    print(f"   in_channels: {in_channels}")
    print(f"   latent_dim: {latent_dim}")
    print(f"   context_dim: {context_dim}")
    print(f"   classes: {classes}")
    print(f"   largest_encounter_size: {largest_encounter_size}")
    print()

    encoder = VariationalGCNEncoder(
        in_channels, latent_dim, context_dim, num_labels=classes
    ).to(args.device)

    try:
        model = ConditionalVGAE(
            encoder, in_channels, latent_dim, classes,
            largest_encounter_size=largest_encounter_size,
            dataset=dataset
        ).to(args.device)
        print("Initialized model WITH dataset parameter")
    except TypeError:
        model = ConditionalVGAE(
            encoder, in_channels, latent_dim, classes,
            largest_encounter_size=largest_encounter_size
        ).to(args.device)
        print("Initialized model WITHOUT dataset parameter")

    if 'model_state_dict' in checkpoint:
        missing_keys, unexpected_keys = model.load_state_dict(
            checkpoint['model_state_dict'], strict=False
        )
    else:
        missing_keys, unexpected_keys = model.load_state_dict(
            checkpoint, strict=False
        )

    print(f"Loaded model from {args.model_path}")

    if missing_keys:
        print(f"\n⚠️  Missing keys (not in checkpoint): {len(missing_keys)}")
        for key in missing_keys[:5]:
            print(f"   - {key}")

    if unexpected_keys:
        print(f"\n⚠️  Unexpected keys (not in model): {len(unexpected_keys)}")
        for key in unexpected_keys[:5]:
            print(f"   - {key}")


    print("\n" + "="*70)
    print("SELECTING HEAD/TAIL CODES")
    print("="*70)

    n = len(dataset)
    cutoff = int(0.8 * n)
    train_indices = list(range(cutoff))

    head_codes, tail_codes, counts, sorted_codes_list = get_head_tail_codes(
        dataset, train_indices,
        head_fraction=args.head_fraction,
        tail_fraction=args.tail_fraction
    )

    label_to_id = {v: k for k, v in dataset.id_to_labels_map.items()}

    print(f"\nHead codes (top {args.head_fraction*100:.0f}%): {len(head_codes)}")
    if len(head_codes) > 0:
        head_freqs = [counts[label_to_id[c]] for c in head_codes if c in label_to_id]
        print(f"  Example: {head_codes[:5]}")
        print(f"  Frequency range: {min(head_freqs)} to {max(head_freqs)}")
        print(f"  Mean: {np.mean(head_freqs):.1f}")

    print(f"\nTail codes (bottom {args.tail_fraction*100:.0f}%): {len(tail_codes)}")
    if len(tail_codes) > 0:
        tail_freqs = [counts[label_to_id[c]] for c in tail_codes if c in label_to_id]
        print(f"  Example: {tail_codes[:5]}")
        print(f"  Frequency range: {min(tail_freqs)} to {max(tail_freqs)}")
        print(f"  Mean: {np.mean(tail_freqs):.1f}")


    print("\n" + "🔴"*40)
    print("EVALUATING TAIL CODES (RARE)")
    print("🔴"*40)

    tail_results_df, z_pool_list, patient_codes_list, patient_ids = batch_evaluate_codes(
        model, dataset, tail_codes, args.device
    )


    print("\n" + "🔵"*40)
    print("EVALUATING HEAD CODES (FREQUENT)")
    print("🔵"*40)

    head_results = []

    valid_head_codes = [c for c in head_codes if c in label_to_id]

    for code_name in tqdm(valid_head_codes, desc="Evaluating head codes"):
        code_idx = label_to_id[code_name]

        targets = torch.tensor([
            1 if code_idx in patient_codes else 0
            for patient_codes in patient_codes_list
        ], dtype=torch.float32)

        num_positive = targets.sum().item()

        if num_positive < 10:
            head_results.append({
                'code': code_name,
                'code_idx': code_idx,
                'test_auc': np.nan,
                'num_positive': num_positive,
                'status': 'too_few_examples'
            })
            continue

        try:
            classifier, metrics = train_binary_classifier_for_code(
                z_pool_list, targets, code_idx, device=args.device, epochs=50
            )

            if metrics is None:
                test_auc = np.nan
                status = 'failed'
            else:
                test_auc = metrics['test_auc']
                status = 'success'

            head_results.append({
                'code': code_name,
                'code_idx': code_idx,
                'test_auc': test_auc,
                'num_positive': num_positive,
                'status': status
            })

        except Exception as e:
            print(f"  Failed for {code_name}: {e}")
            head_results.append({
                'code': code_name,
                'code_idx': code_idx,
                'test_auc': np.nan,
                'num_positive': num_positive,
                'status': 'error'
            })

    head_results_df = pd.DataFrame(head_results)


    os.makedirs(args.output_dir, exist_ok=True)

    tail_results_df.to_csv(
        os.path.join(args.output_dir, 'tail_results.csv'), index=False
    )
    head_results_df.to_csv(
        os.path.join(args.output_dir, 'head_results.csv'), index=False
    )

    print(f"\nResults saved to {args.output_dir}")


    print_summary(tail_results_df, head_results_df)


    plot_latent_space_patient_level(
        z_pool_list,
        patient_codes_list,
        tail_results_df,
        head_results_df,
        dataset,
        output_dir=args.output_dir
    )

    print("\n" + "✅"*40)
    print("ANALYSIS COMPLETE")
    print("✅"*40)
    print(f"\nResults saved to: {args.output_dir}\n")


def run_latent_space_analysis_interface(
        model,
        dataset,
        device,
        max_patients=None,
        output_dir='latent_analysis_results',
        auc_threshold=0.65,
        head_fraction=0.05,
        tail_fraction=0.80,
):
    import os
    import numpy as np

    print("\n" + "=" * 70)
    print("LATENT SPACE ANALYSIS")
    print("=" * 70)
    print(f"Output dir: {output_dir}")
    print(f"AUC threshold: {auc_threshold}")
    print(f"Head fraction: {head_fraction}")
    print(f"Tail fraction: {tail_fraction}")
    print("=" * 70 + "\n")

    os.makedirs(output_dir, exist_ok=True)


    n = len(dataset)
    cutoff = int(0.8 * n)
    train_indices = list(range(cutoff))

    head_codes, tail_codes, counts, sorted_codes_list = get_head_tail_codes(
        dataset, train_indices,
        head_fraction=head_fraction,
        tail_fraction=tail_fraction
    )

    label_to_id = {v: k for k, v in dataset.id_to_labels_map.items()}

    print(f"Head codes: {len(head_codes)}")
    print(f"Tail codes: {len(tail_codes)}\n")


    print("Evaluating TAIL codes...")
    tail_results_df, z_pool_list, patient_codes_list, patient_ids = batch_evaluate_codes(
        model, dataset, tail_codes, device
    )


    print("Evaluating HEAD codes...")
    head_results = []
    valid_head_codes = [c for c in head_codes if c in label_to_id]

    from tqdm import tqdm
    for code_name in tqdm(valid_head_codes, desc="Evaluating head codes"):
        code_idx = label_to_id[code_name]

        targets = torch.tensor([
            1 if code_idx in patient_codes else 0
            for patient_codes in patient_codes_list
        ], dtype=torch.float32)

        num_positive = targets.sum().item()

        if num_positive < 10:
            head_results.append({
                'code': code_name,
                'code_idx': code_idx,
                'test_auc': np.nan,
                'num_positive': num_positive,
                'status': 'too_few_examples'
            })
            continue

        try:
            classifier, metrics = train_binary_classifier_for_code(
                z_pool_list, targets, code_idx, device=device, epochs=50
            )

            if metrics is None:
                test_auc = np.nan
                status = 'failed'
            else:
                test_auc = metrics['test_auc']
                status = 'success'

            head_results.append({
                'code': code_name,
                'code_idx': code_idx,
                'test_auc': test_auc,
                'num_positive': num_positive,
                'status': status
            })

        except Exception as e:
            head_results.append({
                'code': code_name,
                'code_idx': code_idx,
                'test_auc': np.nan,
                'num_positive': num_positive,
                'status': 'error'
            })

    head_results_df = pd.DataFrame(head_results)


    tail_results_df.to_csv(
        os.path.join(output_dir, 'tail_results.csv'), index=False
    )
    head_results_df.to_csv(
        os.path.join(output_dir, 'head_results.csv'), index=False
    )

    print(f"\n✓ Results saved to {output_dir}")


    print_summary(tail_results_df, head_results_df)

    def build_summary(df):
        success = df[df['status'] == 'success']
        if len(success) == 0:
            return {
                'total_tested': int(len(df)),
                'successful': 0,
                'success_rate': 0.0,
            }

        return {
            'total_tested': int(len(df)),
            'successful': int(len(success)),
            'success_rate': float(len(success) / len(df)),
            'test_auc_mean': float(success['test_auc'].mean()),
            'test_auc_median': float(success['test_auc'].median()),
            'test_auc_std': float(success['test_auc'].std()),
            'test_auc_min': float(success['test_auc'].min()),
            'test_auc_max': float(success['test_auc'].max()),
            'n_strong_ge_075': int((success['test_auc'] >= 0.75).sum()),
            'n_good_ge_065': int((success['test_auc'] >= 0.65).sum()),
            'n_weak_lt_065': int((success['test_auc'] < 0.65).sum()),
            'top5_codes': [
                {
                    'code': row['code'],
                    'code_idx': int(row['code_idx']),
                    'test_auc': float(row['test_auc']),
                    'num_positive': int(row['num_positive']),
                }
                for _, row in success.nlargest(5, 'test_auc').iterrows()
            ]
        }

    tail_summary = build_summary(tail_results_df)
    head_summary = build_summary(head_results_df)

    comparison = {}
    tail_success = tail_results_df[tail_results_df['status'] == 'success']
    head_success = head_results_df[head_results_df['status'] == 'success']
    if len(tail_success) > 0 and len(head_success) > 0:
        comparison = {
            'tail_mean_auc': float(tail_success['test_auc'].mean()),
            'head_mean_auc': float(head_success['test_auc'].mean()),
            'difference': float(tail_success['test_auc'].mean() - head_success['test_auc'].mean()),
        }

    summary = {
        'tail': tail_summary,
        'head': head_summary,
        'comparison': comparison,
        'head_fraction': float(head_fraction),
        'tail_fraction': float(tail_fraction),
        'auc_threshold': float(auc_threshold),
    }

    summary_path = os.path.join(output_dir, 'latent_analysis_summary.json')
    import json
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"✓ Saved latent summary to {summary_path}")


    plot_latent_space_patient_level(
        z_pool_list,
        patient_codes_list,
        tail_results_df,
        head_results_df,
        dataset,
        output_dir=output_dir
    )

    print(f"\n✓ Latent space analysis complete!")
    print(f"   Output: {output_dir}\n")

    return {
        'output_dir': output_dir,
        'status': 'success',
        'tail_results': tail_results_df,
        'head_results': head_results_df
    }


if __name__ == '__main__':
    main()
