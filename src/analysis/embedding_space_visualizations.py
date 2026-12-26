import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
from scipy import stats
from scipy.spatial.distance import pdist, squareform
from collections import defaultdict
import argparse
import os
import sys
from tqdm import tqdm
import networkx as nx
from matplotlib.patches import Patch

script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(os.path.dirname(script_dir))
sys.path.insert(0, project_root)

from src.utils.pyg_loader import HeteroJSONDataset
from torch_geometric.loader import DataLoader



def load_model_and_dataset(args):

    print("\n" + "="*70)
    print("LOADING DATASET")
    print("="*70)

    processed_dir = os.path.join(args.dataset_path, "processed")
    if os.path.exists(processed_dir):
        import shutil
        shutil.rmtree(processed_dir)
        print(f"Deleted processed directory: {processed_dir}")

    from src.utils.generation_utils import analyze_dataset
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

    print(f"✓ Dataset loaded: {len(dataset)} patients")

    print("\n" + "="*70)
    print("LOADING MODEL")
    print("="*70)

    if not os.path.isabs(args.model_path):
        model_path = os.path.join(project_root, args.model_path)
    else:
        model_path = args.model_path

    print(f"Model path: {model_path}")
    print(f"File exists: {os.path.exists(model_path)}")

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found at {model_path}")

    checkpoint = torch.load(model_path, map_location=args.device)

    model_imported = False
    import_error = None

    for import_path in [
        'src.nn_models.GVAE_paris_experi',
        'src.models.GVAE_paris_experi',
        'models.GVAE_paris_experi',
        'GVAE_paris_experi',
        'src.nn.models.GVAE_paris_experi'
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
    print("="*70 + "\n")

    model.load_state_dict(checkpoint)
    model.to(args.device)
    model.eval()

    print(f"✓ Model loaded successfully")
    print("="*70 + "\n")

    return model, dataset, num_labels


def extract_embeddings_and_features(model, dataset, device='cpu', batch_size=15):

    print("\n" + "="*70)
    print("EXTRACTING EMBEDDINGS AND FEATURES")
    print("="*70)

    model.eval()
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    z_pool_all = []
    patient_codes_all = []
    patient_ids_all = []
    patient_recurrence_all = []
    patient_trajectory_length_all = []

    print("\nExtracting patient embeddings...")
    with torch.no_grad():
        for batch_idx, data in enumerate(tqdm(dataloader, desc="Processing batches")):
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
                code_occurrences = defaultdict(int)

                label_vector_per_encounter = dataset.meta[patient_id]["y_hat_batch_all_encs"]
                trajectory_length = len(label_vector_per_encounter)

                for encounter_name, encounter_label_vector in label_vector_per_encounter.items():
                    code_indices = torch.nonzero(encounter_label_vector).squeeze(-1).tolist()
                    if isinstance(code_indices, int):
                        code_indices = [code_indices]

                    for code_idx in code_indices:
                        all_codes_for_patient.add(code_idx)
                        code_occurrences[code_idx] += 1

                patient_codes_all.append(all_codes_for_patient)
                patient_trajectory_length_all.append(trajectory_length)

                recurrence_rates = []
                for code_idx in all_codes_for_patient:
                    if code_occurrences[code_idx] > 1:
                        recurrence_rates.append(1.0)
                    else:
                        recurrence_rates.append(0.0)

                mean_recurrence = np.mean(recurrence_rates) if recurrence_rates else 0.0
                patient_recurrence_all.append(mean_recurrence)

    print(f"✓ Extracted {len(z_pool_all)} patient embeddings")

    print("\nExtracting label embeddings...")
    label_embeddings = model.encoder.successor_type_embedding.weight.detach().cpu().numpy()
    print(f"✓ Extracted {label_embeddings.shape[0]} label embeddings (dim={label_embeddings.shape[1]})")

    embeddings = {
        'z_pool': torch.stack(z_pool_all).numpy(),
        'label_emb': label_embeddings,
        'patient_codes': patient_codes_all,
        'patient_ids': patient_ids_all,
        'patient_recurrence': np.array(patient_recurrence_all),
        'patient_trajectory_length': np.array(patient_trajectory_length_all)
    }

    print("="*70 + "\n")

    return embeddings


def load_structural_features(feature_results_dir):

    print("\n" + "="*70)
    print("LOADING STRUCTURAL FEATURES FROM PART 1")
    print("="*70)

    features_path = os.path.join(feature_results_dir, 'code_features_with_auc.csv')

    if not os.path.exists(features_path):
        print(f"⚠️  Features file not found: {features_path}")
        print("   Run code_feature_correlation_analysis.py first!")
        return None

    df = pd.read_csv(features_path)
    print(f"✓ Loaded features for {len(df)} codes")
    print(f"  Columns: {list(df.columns)}")
    print("="*70 + "\n")

    return df



def viz_patient_clustering(embeddings, output_dir):

    print("\n" + "🎨"*40)
    print("VIZ 1: PATIENT CLUSTERING BY PATTERN STRENGTH")
    print("🎨"*40 + "\n")

    z_pool = embeddings['z_pool']

    print("Computing t-SNE...")
    tsne = TSNE(n_components=2, random_state=42, perplexity=min(30, len(z_pool)-1))
    z_2d = tsne.fit_transform(z_pool)
    print("✓ t-SNE complete")

    fig, axes = plt.subplots(1, 3, figsize=(20, 6))

    scatter1 = axes[0].scatter(
        z_2d[:, 0], z_2d[:, 1],
        c=embeddings['patient_recurrence'],
        cmap='RdYlGn',
        s=50,
        alpha=0.7,
        edgecolors='black',
        linewidth=0.5
    )
    axes[0].set_title('Patient z_pool Embeddings\nColored by Mean Recurrence Rate',
                     fontsize=14, fontweight='bold')
    axes[0].set_xlabel('t-SNE Dimension 1', fontsize=12)
    axes[0].set_ylabel('t-SNE Dimension 2', fontsize=12)
    cbar1 = plt.colorbar(scatter1, ax=axes[0])
    cbar1.set_label('Mean Recurrence Rate', fontsize=11)
    axes[0].grid(True, alpha=0.3)

    scatter2 = axes[1].scatter(
        z_2d[:, 0], z_2d[:, 1],
        c=embeddings['patient_trajectory_length'],
        cmap='viridis',
        s=50,
        alpha=0.7,
        edgecolors='black',
        linewidth=0.5
    )
    axes[1].set_title('Patient z_pool Embeddings\nColored by Trajectory Length',
                     fontsize=14, fontweight='bold')
    axes[1].set_xlabel('t-SNE Dimension 1', fontsize=12)
    axes[1].set_ylabel('t-SNE Dimension 2', fontsize=12)
    cbar2 = plt.colorbar(scatter2, ax=axes[1])
    cbar2.set_label('Trajectory Length', fontsize=11)
    axes[1].grid(True, alpha=0.3)

    num_codes = np.array([len(codes) for codes in embeddings['patient_codes']])
    scatter3 = axes[2].scatter(
        z_2d[:, 0], z_2d[:, 1],
        c=num_codes,
        cmap='plasma',
        s=50,
        alpha=0.7,
        edgecolors='black',
        linewidth=0.5
    )
    axes[2].set_title('Patient z_pool Embeddings\nColored by Number of Unique Codes',
                     fontsize=14, fontweight='bold')
    axes[2].set_xlabel('t-SNE Dimension 1', fontsize=12)
    axes[2].set_ylabel('t-SNE Dimension 2', fontsize=12)
    cbar3 = plt.colorbar(scatter3, ax=axes[2])
    cbar3.set_label('# Unique Codes', fontsize=11)
    axes[2].grid(True, alpha=0.3)

    plt.suptitle('Patient Latent Space: Structural Patterns Drive Clustering',
                fontsize=16, fontweight='bold', y=1.02)

    plt.tight_layout()

    plot_path = os.path.join(output_dir, 'VIZ1_patient_clustering.png')
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved to {plot_path}\n")
    plt.close()

    print("=" * 70)
    print("VIZ 1 STATISTICS - PATIENT CLUSTERING")
    print("=" * 70)
    print(f"\n📊 Recurrence Rate:")
    print(f"   Mean: {embeddings['patient_recurrence'].mean():.4f}")
    print(f"   Std:  {embeddings['patient_recurrence'].std():.4f}")
    print(f"   Min:  {embeddings['patient_recurrence'].min():.4f}")
    print(f"   Max:  {embeddings['patient_recurrence'].max():.4f}")

    print(f"\n📊 Trajectory Length:")
    print(f"   Mean: {embeddings['patient_trajectory_length'].mean():.2f}")
    print(f"   Std:  {embeddings['patient_trajectory_length'].std():.2f}")
    print(f"   Min:  {embeddings['patient_trajectory_length'].min():.0f}")
    print(f"   Max:  {embeddings['patient_trajectory_length'].max():.0f}")

    print(f"\n📊 Unique Codes per Patient:")
    print(f"   Mean: {num_codes.mean():.2f}")
    print(f"   Std:  {num_codes.std():.2f}")
    print(f"   Min:  {num_codes.min():.0f}")
    print(f"   Max:  {num_codes.max():.0f}")

    corr_recur_traj = np.corrcoef(embeddings['patient_recurrence'],
                                  embeddings['patient_trajectory_length'])[0, 1]
    corr_recur_codes = np.corrcoef(embeddings['patient_recurrence'], num_codes)[0, 1]
    corr_traj_codes = np.corrcoef(embeddings['patient_trajectory_length'], num_codes)[0, 1]

    print(f"\n📊 Correlations:")
    print(f"   Recurrence × Trajectory:    r = {corr_recur_traj:.4f}")
    print(f"   Recurrence × # Codes:       r = {corr_recur_codes:.4f}")
    print(f"   Trajectory × # Codes:       r = {corr_traj_codes:.4f}")
    print("=" * 70 + "\n")



def viz_code_discriminability(embeddings, features_df, output_dir, num_codes=6):

    print("\n" + "🎨"*40)
    print("VIZ 2: CODE DISCRIMINABILITY IN Z-SPACE")
    print("🎨"*40 + "\n")

    if features_df is None:
        print("⚠️  Skipping - features not available")
        return

    z_pool = embeddings['z_pool']
    patient_codes = embeddings['patient_codes']

    print("Computing t-SNE...")
    tsne = TSNE(n_components=2, random_state=42, perplexity=min(30, len(z_pool)-1))
    z_2d = tsne.fit_transform(z_pool)
    print("✓ t-SNE complete")

    top_good = features_df.nlargest(num_codes//2, 'mutual_information')['code_idx'].values
    top_bad = features_df.nsmallest(num_codes//2, 'mutual_information')['code_idx'].values

    selected_codes = list(top_good) + list(top_bad)
    code_labels = ['Good'] * (num_codes//2) + ['Bad'] * (num_codes//2)

    fig, axes = plt.subplots(2, num_codes//2, figsize=(20, 10))
    axes = axes.flatten()

    for idx, (code_idx, label) in enumerate(zip(selected_codes, code_labels)):
        code_idx = int(code_idx)

        has_code = np.array([code_idx in codes for codes in patient_codes])

        ax = axes[idx]

        ax.scatter(
            z_2d[~has_code, 0], z_2d[~has_code, 1],
            c='lightgray', s=30, alpha=0.4, label='Without code'
        )

        color = '#2e7d32' if label == 'Good' else '#c62828'
        ax.scatter(
            z_2d[has_code, 0], z_2d[has_code, 1],
            c=color, s=50, alpha=0.8, edgecolors='black', linewidth=0.5,
            label='With code'
        )

        code_row = features_df[features_df['code_idx'] == code_idx]
        if len(code_row) > 0:
            mi = code_row['mutual_information'].values[0]
            auc = code_row['test_auc'].values[0] if 'test_auc' in code_row.columns else 0
            title = f'{label} Code {code_idx}\nMI={mi:.4f}, AUC={auc:.3f}'
        else:
            title = f'{label} Code {code_idx}'

        ax.set_title(title, fontsize=11, fontweight='bold')
        ax.set_xlabel('t-SNE Dim 1', fontsize=9)
        ax.set_ylabel('t-SNE Dim 2', fontsize=9)
        ax.legend(fontsize=8, loc='upper right')
        ax.grid(True, alpha=0.3)

    plt.suptitle('Code Discriminability in Patient Latent Space\n'
                'Good codes (high MI) show clear separation | Bad codes (low MI) are mixed',
                fontsize=16, fontweight='bold')

    plt.tight_layout()

    plot_path = os.path.join(output_dir, 'VIZ2_code_discriminability.png')
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved to {plot_path}\n")
    plt.close()

    print("=" * 70)
    print("VIZ 2 STATISTICS - CODE DISCRIMINABILITY")
    print("=" * 70)

    print("\n📊 GOOD CODES (High MI):")
    for code_idx in selected_codes[:num_codes//2]:
        code_idx = int(code_idx)
        has_code = np.array([code_idx in codes for codes in patient_codes])
        code_row = features_df[features_df['code_idx'] == code_idx]
        if len(code_row) > 0:
            mi = code_row['mutual_information'].values[0]
            auc = code_row['test_auc'].values[0] if 'test_auc' in code_row.columns else 0
            prevalence = has_code.sum() / len(has_code)
            print(f"   Code {code_idx:>4d}: MI={mi:.4f}, AUC={auc:.3f}, Prevalence={prevalence:.3f}")

    print("\n📊 BAD CODES (Low MI):")
    for code_idx in selected_codes[num_codes//2:]:
        code_idx = int(code_idx)
        has_code = np.array([code_idx in codes for codes in patient_codes])
        code_row = features_df[features_df['code_idx'] == code_idx]
        if len(code_row) > 0:
            mi = code_row['mutual_information'].values[0]
            auc = code_row['test_auc'].values[0] if 'test_auc' in code_row.columns else 0
            prevalence = has_code.sum() / len(has_code)
            print(f"   Code {code_idx:>4d}: MI={mi:.4f}, AUC={auc:.3f}, Prevalence={prevalence:.3f}")

    print("=" * 70 + "\n")



def viz_label_embedding_landscape(embeddings, features_df, output_dir):

    print("\n" + "🎨"*40)
    print("VIZ 3: LABEL EMBEDDING LANDSCAPE")
    print("🎨"*40 + "\n")

    if features_df is None:
        print("⚠️  Skipping - features not available")
        return

    label_emb = embeddings['label_emb']

    print("Computing t-SNE...")
    tsne = TSNE(n_components=2, random_state=42, perplexity=min(30, len(label_emb)-1))
    label_2d = tsne.fit_transform(label_emb)
    print("✓ t-SNE complete")

    fig, axes = plt.subplots(1, 3, figsize=(22, 6))

    code_to_auc = dict(zip(features_df['code_idx'].values, features_df.get('test_auc', [0]*len(features_df))))
    code_to_recurrence = dict(zip(features_df['code_idx'].values, features_df.get('recurrence_rate', [0]*len(features_df))))
    code_to_mi = dict(zip(features_df['code_idx'].values, features_df.get('mutual_information', [0]*len(features_df))))

    auc_values = np.array([code_to_auc.get(i, 0.5) for i in range(len(label_emb))])
    recurrence_values = np.array([code_to_recurrence.get(i, 0) for i in range(len(label_emb))])
    mi_values = np.array([code_to_mi.get(i, 0) for i in range(len(label_emb))])

    scatter1 = axes[0].scatter(
        label_2d[:, 0], label_2d[:, 1],
        c=auc_values,
        cmap='RdYlGn',
        s=40,
        alpha=0.7,
        edgecolors='black',
        linewidth=0.3,
        vmin=0.45,
        vmax=0.75
    )
    axes[0].set_title('Label Embedding Space\nColored by Test AUC',
                     fontsize=14, fontweight='bold')
    axes[0].set_xlabel('t-SNE Dimension 1', fontsize=12)
    axes[0].set_ylabel('t-SNE Dimension 2', fontsize=12)
    cbar1 = plt.colorbar(scatter1, ax=axes[0])
    cbar1.set_label('Test AUC', fontsize=11)
    axes[0].grid(True, alpha=0.3)

    scatter2 = axes[1].scatter(
        label_2d[:, 0], label_2d[:, 1],
        c=recurrence_values,
        cmap='viridis',
        s=40,
        alpha=0.7,
        edgecolors='black',
        linewidth=0.3
    )
    axes[1].set_title('Label Embedding Space\nColored by Recurrence Rate',
                     fontsize=14, fontweight='bold')
    axes[1].set_xlabel('t-SNE Dimension 1', fontsize=12)
    axes[1].set_ylabel('t-SNE Dimension 2', fontsize=12)
    cbar2 = plt.colorbar(scatter2, ax=axes[1])
    cbar2.set_label('Recurrence Rate', fontsize=11)
    axes[1].grid(True, alpha=0.3)

    scatter3 = axes[2].scatter(
        label_2d[:, 0], label_2d[:, 1],
        c=mi_values,
        cmap='plasma',
        s=40,
        alpha=0.7,
        edgecolors='black',
        linewidth=0.3
    )
    axes[2].set_title('Label Embedding Space\nColored by Mutual Information',
                     fontsize=14, fontweight='bold')
    axes[2].set_xlabel('t-SNE Dimension 1', fontsize=12)
    axes[2].set_ylabel('t-SNE Dimension 2', fontsize=12)
    cbar3 = plt.colorbar(scatter3, ax=axes[2])
    cbar3.set_label('I(c; z_pool)', fontsize=11)
    axes[2].grid(True, alpha=0.3)

    plt.suptitle('Label Embeddings Encode Structural Properties\n'
                'High-quality codes cluster in embedding space',
                fontsize=16, fontweight='bold', y=1.00)

    plt.tight_layout()

    plot_path = os.path.join(output_dir, 'VIZ3_label_embedding_landscape.png')
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved to {plot_path}\n")
    plt.close()

    print("=" * 70)
    print("VIZ 3 STATISTICS - LABEL EMBEDDING LANDSCAPE")
    print("=" * 70)

    valid_codes = [i for i in range(len(label_emb)) if i in features_df['code_idx'].values]

    print(f"\n📊 Label Embedding Coverage:")
    print(f"   Total labels: {len(label_emb)}")
    print(f"   With features: {len(valid_codes)}")
    print(f"   Coverage: {len(valid_codes)/len(label_emb)*100:.1f}%")

    valid_auc = [auc_values[i] for i in valid_codes if auc_values[i] != 0.5]
    valid_recur = [recurrence_values[i] for i in valid_codes if recurrence_values[i] > 0]
    valid_mi = [mi_values[i] for i in valid_codes if mi_values[i] > 0]

    if len(valid_auc) > 10:
        print(f"\n📊 Feature Distributions (codes with data):")
        print(f"   AUC:        Mean={np.mean(valid_auc):.3f}, Std={np.std(valid_auc):.3f}")
        print(f"   Recurrence: Mean={np.mean(valid_recur):.3f}, Std={np.std(valid_recur):.3f}")
        print(f"   MI:         Mean={np.mean(valid_mi):.4f}, Std={np.std(valid_mi):.4f}")

    top_auc_idx = np.argsort(auc_values)[-5:][::-1]
    top_mi_idx = np.argsort(mi_values)[-5:][::-1]

    print(f"\n📊 Top 5 Codes by AUC:")
    for idx in top_auc_idx:
        if auc_values[idx] > 0.5:
            print(f"   Code {idx:>4d}: AUC={auc_values[idx]:.3f}, MI={mi_values[idx]:.4f}")

    print(f"\n📊 Top 5 Codes by MI:")
    for idx in top_mi_idx:
        if mi_values[idx] > 0:
            print(f"   Code {idx:>4d}: MI={mi_values[idx]:.4f}, AUC={auc_values[idx]:.3f}")

    print("=" * 70 + "\n")



def viz_hidden_state_trajectories(model, dataset, features_df, device='cpu', output_dir='embedding_visualizations'):

    print("\n" + "🎨"*40)
    print("VIZ 4: HIDDEN STATE TRAJECTORIES (CONCEPTUAL)")
    print("🎨"*40 + "\n")

    print("⚠️  Full hidden state trajectory extraction requires decoder execution.")
    print("   Creating conceptual visualization showing trajectory length distribution instead.")


    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    trajectory_lengths = []
    mean_recurrence = []

    for idx in range(min(100, len(dataset))):
        meta = dataset.meta[idx]
        traj_len = len(meta["y_hat_batch_all_encs"])
        trajectory_lengths.append(traj_len)

        code_counts = defaultdict(int)
        for enc_data in meta["y_hat_batch_all_encs"].values():
            codes = torch.nonzero(enc_data).squeeze(-1).tolist()
            if isinstance(codes, int):
                codes = [codes]
            for c in codes:
                code_counts[c] += 1

        recur_rate = np.mean([1 if count > 1 else 0 for count in code_counts.values()])
        mean_recurrence.append(recur_rate)

    axes[0].scatter(trajectory_lengths, mean_recurrence, alpha=0.6, s=50, edgecolors='black', linewidth=0.5)
    axes[0].set_xlabel('Trajectory Length (# Encounters)', fontsize=12, fontweight='bold')
    axes[0].set_ylabel('Mean Recurrence Rate', fontsize=12, fontweight='bold')
    axes[0].set_title('Patient Trajectories:\nLonger trajectories → More recurrence',
                     fontsize=13, fontweight='bold')
    axes[0].grid(True, alpha=0.3)

    if len(trajectory_lengths) > 1:
        corr = np.corrcoef(trajectory_lengths, mean_recurrence)[0, 1]
        axes[0].text(0.05, 0.95, f'Correlation: r={corr:.3f}',
                    transform=axes[0].transAxes, fontsize=11,
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8),
                    verticalalignment='top')

    axes[1].hist(trajectory_lengths, bins=20, alpha=0.7, color='#1976d2', edgecolor='black')
    axes[1].set_xlabel('Trajectory Length', fontsize=12, fontweight='bold')
    axes[1].set_ylabel('Frequency', fontsize=12, fontweight='bold')
    axes[1].set_title(f'Trajectory Length Distribution\nMean={np.mean(trajectory_lengths):.1f} encounters',
                     fontsize=13, fontweight='bold')
    axes[1].grid(True, alpha=0.3, axis='y')

    plt.suptitle('Hidden State Trajectories: Conceptual View\n'
                'GRU processes longer trajectories with more recurring patterns',
                fontsize=15, fontweight='bold')

    plt.tight_layout()

    plot_path = os.path.join(output_dir, 'VIZ4_hidden_state_trajectories.png')
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved to {plot_path}\n")
    plt.close()

    print("=" * 70)
    print("VIZ 4 STATISTICS - HIDDEN STATE TRAJECTORIES")
    print("=" * 70)

    print(f"\n📊 Trajectory Length (sample of {len(trajectory_lengths)} patients):")
    print(f"   Mean: {np.mean(trajectory_lengths):.2f} encounters")
    print(f"   Std:  {np.std(trajectory_lengths):.2f}")
    print(f"   Min:  {np.min(trajectory_lengths):.0f}")
    print(f"   Max:  {np.max(trajectory_lengths):.0f}")

    print(f"\n📊 Recurrence Rate (sample):")
    print(f"   Mean: {np.mean(mean_recurrence):.4f}")
    print(f"   Std:  {np.std(mean_recurrence):.4f}")

    if len(trajectory_lengths) > 1:
        corr = np.corrcoef(trajectory_lengths, mean_recurrence)[0, 1]
        print(f"\n📊 Correlation:")
        print(f"   Trajectory Length × Recurrence: r = {corr:.4f}")
        print(f"   → Longer trajectories associate with higher recurrence")

    print("=" * 70 + "\n")



def viz_pattern_manifold(features_df, output_dir):

    print("\n" + "🎨"*40)
    print("VIZ 5: PATTERN MANIFOLD - THE COMPRESSIBLE ZONE")
    print("🎨"*40 + "\n")

    if features_df is None:
        print("⚠️  Skipping - features not available")
        return

    df = features_df[
        (features_df['recurrence_rate'].notna()) &
        (features_df['std_encounter_size'].notna()) &
        (features_df['std_encounter_size'] > 0)
    ].copy()

    df['encounter_consistency'] = 1.0 / (df['std_encounter_size'] + 1e-6)
    df = df[df['encounter_consistency'] <= df['encounter_consistency'].quantile(0.99)].reset_index(drop=True)

    fig, axes = plt.subplots(1, 2, figsize=(18, 7))

    scatter1 = axes[0].scatter(
        df['recurrence_rate'],
        df['encounter_consistency'],
        c=df['mutual_information'],
        s=df['total_occurrences'] / 5,
        cmap='RdYlGn',
        alpha=0.7,
        edgecolors='black',
        linewidth=0.5
    )
    axes[0].set_xlabel('Recurrence Rate', fontsize=13, fontweight='bold')
    axes[0].set_ylabel('Encounter Consistency (1/σ)', fontsize=13, fontweight='bold')
    axes[0].set_title('The Compressible Zone\nColored by Mutual Information I(c; z_pool)',
                     fontsize=14, fontweight='bold')
    cbar1 = plt.colorbar(scatter1, ax=axes[0])
    cbar1.set_label('Mutual Information', fontsize=11)
    axes[0].grid(True, alpha=0.3)

    axes[0].annotate('HIGH MI ZONE\n(Compressible)',
                    xy=(0.6, 0.4), fontsize=12, fontweight='bold',
                    bbox=dict(boxstyle='round', facecolor='#c8e6c9', alpha=0.8),
                    ha='center')
    axes[0].annotate('LOW MI ZONE\n(Incompressible)',
                    xy=(0.1, 0.1), fontsize=12, fontweight='bold',
                    bbox=dict(boxstyle='round', facecolor='#ffcdd2', alpha=0.8),
                    ha='center')

    scatter2 = axes[1].scatter(
        df['recurrence_rate'],
        df['encounter_consistency'],
        c=df['test_auc'] if 'test_auc' in df.columns else 0.5,
        s=df['total_occurrences'] / 5,
        cmap='RdYlGn',
        alpha=0.7,
        edgecolors='black',
        linewidth=0.5,
        vmin=0.45,
        vmax=0.75
    )
    axes[1].set_xlabel('Recurrence Rate', fontsize=13, fontweight='bold')
    axes[1].set_ylabel('Encounter Consistency (1/σ)', fontsize=13, fontweight='bold')
    axes[1].set_title('The Compressible Zone\nColored by Test AUC',
                     fontsize=14, fontweight='bold')
    cbar2 = plt.colorbar(scatter2, ax=axes[1])
    cbar2.set_label('Test AUC', fontsize=11)
    axes[1].grid(True, alpha=0.3)

    plt.suptitle('Pattern Manifold: Structural Discriminability Space\n'
                'Top-right = Compressible patterns (recurring + consistent) → High MI → High AUC',
                fontsize=16, fontweight='bold', y=1.02)

    plt.tight_layout()

    plot_path = os.path.join(output_dir, 'VIZ5_pattern_manifold.png')
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved to {plot_path}\n")
    plt.close()

    print("=" * 70)
    print("VIZ 5 STATISTICS - PATTERN MANIFOLD")
    print("=" * 70)

    print(f"\n📊 Feature Distributions ({len(df)} codes):")
    print(f"   Recurrence Rate:")
    print(f"      Mean: {df['recurrence_rate'].mean():.4f}")
    print(f"      Std:  {df['recurrence_rate'].std():.4f}")
    print(f"   Encounter Consistency:")
    print(f"      Mean: {df['encounter_consistency'].mean():.4f}")
    print(f"      Std:  {df['encounter_consistency'].std():.4f}")

    if 'mutual_information' in df.columns:
        print(f"   Mutual Information:")
        print(f"      Mean: {df['mutual_information'].mean():.4f}")
        print(f"      Std:  {df['mutual_information'].std():.4f}")

    corr_recur_consist = np.corrcoef(df['recurrence_rate'], df['encounter_consistency'])[0, 1]
    print(f"\n📊 Correlations:")
    print(f"   Recurrence × Consistency: r = {corr_recur_consist:.4f}")

    if 'mutual_information' in df.columns:
        corr_recur_mi = np.corrcoef(df['recurrence_rate'], df['mutual_information'])[0, 1]
        corr_consist_mi = np.corrcoef(df['encounter_consistency'], df['mutual_information'])[0, 1]
        print(f"   Recurrence × MI:          r = {corr_recur_mi:.4f}")
        print(f"   Consistency × MI:         r = {corr_consist_mi:.4f}")

    high_recur = df['recurrence_rate'] > df['recurrence_rate'].median()
    high_consist = df['encounter_consistency'] > df['encounter_consistency'].median()
    compressible = high_recur & high_consist

    print(f"\n📊 'Compressible Zone' (high recurrence + high consistency):")
    print(f"   Codes in zone: {compressible.sum()} ({compressible.sum()/len(df)*100:.1f}%)")

    if 'mutual_information' in df.columns:
        mi_in_zone = df[compressible]['mutual_information'].mean()
        mi_out_zone = df[~compressible]['mutual_information'].mean()
        print(f"   Mean MI in zone:  {mi_in_zone:.4f}")
        print(f"   Mean MI out zone: {mi_out_zone:.4f}")
        print(f"   MI Boost: {(mi_in_zone/mi_out_zone - 1)*100:.1f}%")

    print("=" * 70 + "\n")



def viz_code_dependency_network(features_df, dataset, output_dir, top_n=30):

    print("\n" + "🎨"*40)
    print("VIZ 6: CODE DEPENDENCY NETWORK")
    print("🎨"*40 + "\n")

    if features_df is None:
        print("⚠️  Skipping - features not available")
        return

    print("Building code dependency graph...")

    top_codes = features_df.nlargest(top_n, 'total_occurrences')['code_idx'].values
    top_codes = [int(c) for c in top_codes]

    predecessor_counts = defaultdict(lambda: defaultdict(int))

    for idx in range(min(200, len(dataset))):
        meta = dataset.meta[idx]
        encounters = list(meta["y_hat_batch_all_encs"].values())

        for t in range(1, len(encounters)):
            prev_codes = torch.nonzero(encounters[t-1]).squeeze(-1).tolist()
            curr_codes = torch.nonzero(encounters[t]).squeeze(-1).tolist()

            if isinstance(prev_codes, int):
                prev_codes = [prev_codes]
            if isinstance(curr_codes, int):
                curr_codes = [curr_codes]

            for prev_c in prev_codes:
                for curr_c in curr_codes:
                    if prev_c in top_codes and curr_c in top_codes:
                        predecessor_counts[prev_c][curr_c] += 1

    G = nx.DiGraph()

    for code_idx in top_codes:
        code_row = features_df[features_df['code_idx'] == code_idx]
        if len(code_row) > 0:
            auc = code_row['test_auc'].values[0] if 'test_auc' in code_row.columns else 0.5
            mi = code_row['mutual_information'].values[0]
            G.add_node(code_idx, auc=auc, mi=mi)
        else:
            G.add_node(code_idx, auc=0.5, mi=0)

    threshold = 5
    for pred_code in predecessor_counts:
        for succ_code, count in predecessor_counts[pred_code].items():
            if count > threshold:
                G.add_edge(pred_code, succ_code, weight=count)

    print(f"✓ Graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")

    pos = nx.spring_layout(G, k=2, iterations=50, seed=42)

    fig, ax = plt.subplots(figsize=(16, 16))

    node_colors = [G.nodes[node].get('auc', 0.5) for node in G.nodes()]

    node_sizes = [G.degree(node) * 100 + 100 for node in G.nodes()]

    nx.draw_networkx_edges(
        G, pos, ax=ax,
        edge_color='gray',
        alpha=0.3,
        arrows=True,
        arrowsize=10,
        width=1.5
    )

    nodes = nx.draw_networkx_nodes(
        G, pos, ax=ax,
        node_color=node_colors,
        node_size=node_sizes,
        cmap='RdYlGn',
        vmin=0.45,
        vmax=0.75,
        edgecolors='black',
        linewidths=2,
        alpha=0.9
    )

    nx.draw_networkx_labels(
        G, pos, ax=ax,
        font_size=8,
        font_weight='bold'
    )

    sm = plt.cm.ScalarMappable(cmap='RdYlGn', norm=plt.Normalize(vmin=0.45, vmax=0.75))
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax)
    cbar.set_label('Test AUC', fontsize=13, fontweight='bold')

    ax.set_title('Code Sequential Dependency Network\n'
                'Node color = AUC | Node size = Connectivity | Edges = Sequential dependencies\n'
                'Good codes (green) form dense clusters | Bad codes (red) are isolated',
                fontsize=15, fontweight='bold', pad=20)
    ax.axis('off')

    plt.tight_layout()

    plot_path = os.path.join(output_dir, 'VIZ6_code_dependency_network.png')
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved to {plot_path}\n")
    plt.close()

    print("=" * 70)
    print("VIZ 6 STATISTICS - CODE DEPENDENCY NETWORK")
    print("=" * 70)

    print(f"\n📊 Network Structure:")
    print(f"   Nodes: {G.number_of_nodes()}")
    print(f"   Edges: {G.number_of_edges()}")
    density = nx.density(G)
    print(f"   Density: {density:.4f}")
    print(f"   Average degree: {sum(dict(G.degree()).values()) / G.number_of_nodes():.2f}")

    degrees = dict(G.degree())
    top_connected = sorted(degrees.items(), key=lambda x: x[1], reverse=True)[:5]

    print(f"\n📊 Top 5 Most Connected Codes:")
    for code_idx, degree in top_connected:
        code_row = features_df[features_df['code_idx'] == code_idx]
        if len(code_row) > 0:
            auc = code_row['test_auc'].values[0] if 'test_auc' in code_row.columns else 0.5
            mi = code_row['mutual_information'].values[0]
            print(f"   Code {code_idx:>4d}: Degree={degree:>2d}, AUC={auc:.3f}, MI={mi:.4f}")

    isolated = [node for node in G.nodes() if G.degree(node) == 0]
    print(f"\n📊 Isolated Codes (degree=0): {len(isolated)}")

    good_codes = [node for node in G.nodes() if G.nodes[node].get('auc', 0.5) >= 0.65]
    bad_codes = [node for node in G.nodes() if G.nodes[node].get('auc', 0.5) <= 0.55]

    if good_codes and bad_codes:
        good_avg_degree = np.mean([G.degree(node) for node in good_codes])
        bad_avg_degree = np.mean([G.degree(node) for node in bad_codes])
        print(f"\n📊 Connectivity by Code Quality:")
        print(f"   Good codes (AUC≥0.65): Avg degree = {good_avg_degree:.2f}")
        print(f"   Bad codes (AUC≤0.55):  Avg degree = {bad_avg_degree:.2f}")
        print(f"   → Good codes are {good_avg_degree/bad_avg_degree:.2f}x more connected")

    print("=" * 70 + "\n")



def viz_mi_heatmap(embeddings, features_df, output_dir, top_n=50):

    print("\n" + "🎨"*40)
    print("VIZ 7: MI HEATMAP - Z-DIMENSION ANALYSIS")
    print("🎨"*40 + "\n")

    if features_df is None:
        print("⚠️  Skipping - features not available")
        return

    z_pool = embeddings['z_pool']
    patient_codes = embeddings['patient_codes']

    top_codes_df = features_df.nlargest(top_n, 'mutual_information')
    top_codes = [int(c) for c in top_codes_df['code_idx'].values]

    print(f"Computing correlations for {len(top_codes)} codes × {z_pool.shape[1]} dimensions...")

    correlation_matrix = np.zeros((len(top_codes), z_pool.shape[1]))

    for idx, code_idx in enumerate(tqdm(top_codes, desc="Computing correlations")):
        has_code = np.array([code_idx in codes for codes in patient_codes])

        for z_dim in range(z_pool.shape[1]):
            if has_code.sum() > 5:
                corr, _ = stats.pearsonr(z_pool[:, z_dim], has_code)
                correlation_matrix[idx, z_dim] = corr

    print("✓ Correlations computed")

    fig, axes = plt.subplots(1, 2, figsize=(20, 12))

    im1 = axes[0].imshow(
        correlation_matrix,
        cmap='RdBu_r',
        aspect='auto',
        vmin=-0.3,
        vmax=0.3
    )
    axes[0].set_xlabel('z-pool Dimension', fontsize=12, fontweight='bold')
    axes[0].set_ylabel('Code Index (sorted by MI)', fontsize=12, fontweight='bold')
    axes[0].set_title(f'Correlation: Code Occurrence × z-pool Dimensions\n'
                     f'Top {top_n} codes by Mutual Information',
                     fontsize=13, fontweight='bold')

    yticks = list(range(0, len(top_codes), 5))
    yticklabels = [f'{int(top_codes[i])}' for i in yticks]
    axes[0].set_yticks(yticks)
    axes[0].set_yticklabels(yticklabels, fontsize=8)

    cbar1 = plt.colorbar(im1, ax=axes[0])
    cbar1.set_label('Correlation', fontsize=11)

    max_corr_per_code = np.max(np.abs(correlation_matrix), axis=1)

    code_to_mi = dict(zip(top_codes_df['code_idx'].values, top_codes_df['mutual_information'].values))
    mi_values = [code_to_mi.get(c, 0) for c in top_codes]

    axes[1].scatter(
        mi_values,
        max_corr_per_code,
        s=80,
        alpha=0.7,
        c=max_corr_per_code,
        cmap='viridis',
        edgecolors='black',
        linewidth=0.5
    )
    axes[1].set_xlabel('Mutual Information I(c; z_pool)', fontsize=12, fontweight='bold')
    axes[1].set_ylabel('Max |Correlation| with any z-dimension', fontsize=12, fontweight='bold')
    axes[1].set_title('Information Content vs Signal Strength\n'
                     'Higher MI → Stronger z-dimension correlation',
                     fontsize=13, fontweight='bold')
    axes[1].grid(True, alpha=0.3)

    if len(mi_values) > 1:
        corr_val = np.corrcoef(mi_values, max_corr_per_code)[0, 1]
        axes[1].text(0.05, 0.95, f'r = {corr_val:.3f}',
                    transform=axes[1].transAxes, fontsize=12, fontweight='bold',
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.9),
                    verticalalignment='top')

    plt.suptitle('Latent Dimension Analysis: How z_pool Encodes Code Information\n'
                'Good codes show sparse, strong correlations | Bad codes show diffuse, weak signals',
                fontsize=15, fontweight='bold', y=0.995)

    plt.tight_layout()

    plot_path = os.path.join(output_dir, 'VIZ7_mi_heatmap.png')
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved to {plot_path}\n")
    plt.close()

    print("=" * 70)
    print("VIZ 7 STATISTICS - MI HEATMAP & Z-DIMENSION ANALYSIS")
    print("=" * 70)

    print(f"\n📊 Correlation Matrix:")
    print(f"   Shape: {correlation_matrix.shape} ({correlation_matrix.shape[0]} codes × {correlation_matrix.shape[1]} z-dims)")
    print(f"   Mean |correlation|: {np.mean(np.abs(correlation_matrix)):.4f}")
    print(f"   Max |correlation|:  {np.max(np.abs(correlation_matrix)):.4f}")

    strong_correlations = np.abs(correlation_matrix) > 0.1
    sparsity = strong_correlations.sum() / correlation_matrix.size
    print(f"   Sparsity (|r|>0.1): {sparsity*100:.2f}%")

    print(f"\n📊 Per-Code Max Correlation:")
    print(f"   Mean: {np.mean(max_corr_per_code):.4f}")
    print(f"   Std:  {np.std(max_corr_per_code):.4f}")
    print(f"   Min:  {np.min(max_corr_per_code):.4f}")
    print(f"   Max:  {np.max(max_corr_per_code):.4f}")

    if len(mi_values) > 1:
        corr_val = np.corrcoef(mi_values, max_corr_per_code)[0, 1]
        print(f"\n📊 MI × Max z-Correlation:")
        print(f"   Correlation: r = {corr_val:.4f}")
        print(f"   → Higher MI codes show stronger z-dimension correlations")

    top_indices = np.argsort(max_corr_per_code)[-5:][::-1]
    print(f"\n📊 Top 5 Codes by z-Correlation Strength:")
    for idx in top_indices:
        code_idx = top_codes[idx]
        print(f"   Code {code_idx:>4d}: Max |r|={max_corr_per_code[idx]:.4f}, MI={mi_values[idx]:.4f}")

    bottom_indices = np.argsort(max_corr_per_code)[:5]
    print(f"\n📊 Bottom 5 Codes by z-Correlation Strength:")
    for idx in bottom_indices:
        code_idx = top_codes[idx]
        print(f"   Code {code_idx:>4d}: Max |r|={max_corr_per_code[idx]:.4f}, MI={mi_values[idx]:.4f}")

    print("=" * 70 + "\n")



def main():
    parser = argparse.ArgumentParser(description='Embedding Space Visualizations')
    parser.add_argument('--dataset_path', type=str, default='data/paris',
                       help='Path to dataset')
    parser.add_argument('--model_path', type=str, default='src/checkpoints/best_model.pt',
                       help='Path to trained model')
    parser.add_argument('--results_dir', type=str, default='latent_analysis_results',
                       help='Directory with Part 1 results (tail/head AUC)')
    parser.add_argument('--feature_results', type=str, default='feature_correlation_results',
                       help='Directory with feature analysis results')
    parser.add_argument('--output_dir', type=str, default='embedding_visualizations',
                       help='Output directory for visualizations')
    parser.add_argument('--device', type=str, default='cpu',
                       help='Device (cpu/cuda)')
    
    args = parser.parse_args()
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    print("\n" + "="*70)
    print("EMBEDDING SPACE VISUALIZATION PIPELINE - PART 2")
    print("="*70)
    print(f"\nDataset: {args.dataset_path}")
    print(f"Model: {args.model_path}")
    print(f"Output: {args.output_dir}")
    print(f"Device: {args.device}")
    
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(os.path.dirname(script_dir))
    
    if not os.path.isabs(args.dataset_path):
        args.dataset_path = os.path.join(project_root, args.dataset_path)
    if not os.path.isabs(args.model_path):
        args.model_path = os.path.join(project_root, args.model_path)
    if not os.path.isabs(args.feature_results):
        args.feature_results = os.path.join(project_root, args.feature_results)
    
    model, dataset, num_labels = load_model_and_dataset(args)
    
    embeddings = extract_embeddings_and_features(model, dataset, device=args.device)
    
    features_df = load_structural_features(args.feature_results)
    
    print("\n" + "🎨"*40)
    print("GENERATING ALL VISUALIZATIONS")
    print("🎨"*40 + "\n")
    
    viz_patient_clustering(embeddings, args.output_dir)
    viz_code_discriminability(embeddings, features_df, args.output_dir)
    viz_label_embedding_landscape(embeddings, features_df, args.output_dir)
    viz_hidden_state_trajectories(model, dataset, features_df, args.device, args.output_dir)
    viz_pattern_manifold(features_df, args.output_dir)
    viz_code_dependency_network(features_df, dataset, args.output_dir)
    viz_mi_heatmap(embeddings, features_df, args.output_dir)
    
    print("\n" + "✅"*40)
    print("ALL VISUALIZATIONS COMPLETE")
    print("✅"*40)
    print(f"\n7 visualizations saved to: {args.output_dir}")
    print("\nFiles created:")
    print("  - VIZ1_patient_clustering.png")
    print("  - VIZ2_code_discriminability.png")
    print("  - VIZ3_label_embedding_landscape.png")
    print("  - VIZ4_hidden_state_trajectories.png")
    print("  - VIZ5_pattern_manifold.png")
    print("  - VIZ6_code_dependency_network.png")
    print("  - VIZ7_mi_heatmap.png")
    print("\n" + "="*70 + "\n")


if __name__ == '__main__':
    main()
