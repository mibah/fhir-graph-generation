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
import os
import sys
from tqdm import tqdm
import networkx as nx
from matplotlib.patches import Patch
from torch_geometric.loader import DataLoader

from src.analysis.embedding_space_visualizations import viz_pattern_manifold


def extract_embeddings_and_features(model, dataset, device='cpu', batch_size=15):
    
    print("\nExtracting patient embeddings...")
    
    model.eval()
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    
    z_pool_all = []
    patient_codes_all = []
    patient_ids_all = []
    
    with torch.no_grad():
        for batch_idx, data in enumerate(tqdm(dataloader, desc="Processing batches")):
            data = data.to(device)
            
            try:
                mu_q_pool, logstd_q_pool, _, _ = model.encoder(
                    data.x, data.edge_index, data, data.batch,
                    context=None, dataset=dataset
                )
            except TypeError:
                try:
                    mu_q_pool, logstd_q_pool, _, _ = model.encoder(
                        data.x, data.edge_index, data, data.batch,
                        context=None
                    )
                except:
                    mu_q_pool, logstd_q_pool, _, _ = model.encoder(
                        data.x, data.edge_index, data, data.batch
                    )
            
            z_pool = mu_q_pool
            
            for graph_id_idx, graph_id in enumerate(data.meta_id):
                patient_id = graph_id.item()
                
                z_pool_all.append(z_pool[graph_id_idx].cpu().clone())
                patient_ids_all.append(patient_id)
                
                all_codes_for_patient = set()
                
                if hasattr(dataset, 'meta') and patient_id in dataset.meta:
                    label_vector_per_encounter = dataset.meta[patient_id]["y_hat_batch_all_encs"]
                    
                    for encounter_name, encounter_label_vector in label_vector_per_encounter.items():
                        code_indices = torch.nonzero(encounter_label_vector).squeeze(-1).tolist()
                        if isinstance(code_indices, int):
                            code_indices = [code_indices]
                        
                        all_codes_for_patient.update(code_indices)
                
                patient_codes_all.append(sorted(list(all_codes_for_patient)))
    
    z_pool = torch.stack(z_pool_all).numpy()
    
    print(f"✓ Extracted embeddings for {len(patient_codes_all)} patients")
    print(f"  z_pool shape: {z_pool.shape}")
    
    label_emb = None
    if hasattr(model.encoder, 'successor_type_embedding'):
        label_emb = model.encoder.successor_type_embedding.weight.detach().cpu().numpy()
        print(f"  Label embeddings: {label_emb.shape}")
    elif hasattr(model, 'successor_type_embedding'):
        label_emb = model.successor_type_embedding.weight.detach().cpu().numpy()
        print(f"  Label embeddings: {label_emb.shape}")
    
    return {
        'z_pool': z_pool,
        'label_emb': label_emb,
        'patient_codes': patient_codes_all,
        'patient_ids': patient_ids_all
    }


def load_structural_features(feature_results_dir):
    
    features_path = os.path.join(feature_results_dir, 'code_features_with_auc.csv')
    
    if not os.path.exists(features_path):
        raise FileNotFoundError(
            f"Feature results not found at {features_path}. "
            f"Please run 'code_feature_correlation' analysis first!"
        )
    
    features_df = pd.read_csv(features_path)
    print(f"✓ Loaded features for {len(features_df)} codes")
    
    return features_df


def viz_patient_clustering(embeddings, output_dir):
    
    print("\n" + "="*70)
    print("VIZ 1: Patient Clustering (t-SNE)")
    print("="*70)
    
    z_pool = embeddings['z_pool']
    patient_codes = embeddings['patient_codes']
    
    recurrence_scores = np.array([len(codes) for codes in patient_codes])
    
    print("Running t-SNE...")
    tsne = TSNE(n_components=2, random_state=42, perplexity=min(30, len(z_pool)-1))
    z_2d = tsne.fit_transform(z_pool)
    
    fig, ax = plt.subplots(figsize=(12, 10))
    scatter = ax.scatter(
        z_2d[:, 0], z_2d[:, 1],
        c=recurrence_scores,
        cmap='viridis',
        s=50,
        alpha=0.6,
        edgecolors='black',
        linewidth=0.5
    )
    
    ax.set_xlabel('t-SNE Dimension 1', fontsize=12, fontweight='bold')
    ax.set_ylabel('t-SNE Dimension 2', fontsize=12, fontweight='bold')
    ax.set_title('Patient Clustering: z_pool Embeddings\nColored by Pattern Complexity',
                fontsize=14, fontweight='bold')
    
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label('Number of Codes', fontsize=11)
    
    plt.tight_layout()
    plot_path = os.path.join(output_dir, 'VIZ1_patient_clustering.png')
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.savefig(os.path.join(output_dir, 'VIZ1_patient_clustering.pdf'), bbox_inches='tight')
    plt.close()
    
    print(f"✓ Saved to {plot_path}\n")


def viz_code_discriminability(embeddings, features_df, output_dir, top_n=10):
    
    print("\n" + "="*70)
    print("VIZ 2: Code Discriminability")
    print("="*70)
    
    z_pool = embeddings['z_pool']
    patient_codes = embeddings['patient_codes']
    
    top_codes_df = features_df.nlargest(top_n, 'auc_score')
    top_codes = [int(c) for c in top_codes_df['code_idx'].values]
    
    print("Running PCA...")
    pca = PCA(n_components=2, random_state=42)
    z_2d = pca.fit_transform(z_pool)
    
    fig, axes = plt.subplots(2, 5, figsize=(20, 8))
    axes = axes.flatten()
    
    for idx, code_idx in enumerate(top_codes):
        has_code = np.array([code_idx in codes for codes in patient_codes])
        
        ax = axes[idx]
        
        ax.scatter(z_2d[~has_code, 0], z_2d[~has_code, 1],
                  c='lightgray', s=20, alpha=0.5, label='No code')
        
        ax.scatter(z_2d[has_code, 0], z_2d[has_code, 1],
                  c='red', s=50, alpha=0.8, edgecolors='black',
                  linewidth=0.5, label='Has code')
        
        auc = features_df[features_df['code_idx'] == code_idx]['auc_score'].values[0]
        ax.set_title(f'Code {code_idx}\nAUC={auc:.3f}', fontsize=10, fontweight='bold')
        ax.set_xlabel('PC1', fontsize=9)
        ax.set_ylabel('PC2', fontsize=9)
        ax.legend(fontsize=7, loc='upper right')
    
    plt.suptitle('Code Discriminability: Top 10 Codes by AUC\n'
                'Red = Patients with code | Gray = Patients without code',
                fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    plot_path = os.path.join(output_dir, 'VIZ2_code_discriminability.png')
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.savefig(os.path.join(output_dir, 'VIZ2_code_discriminability.pdf'), bbox_inches='tight')
    plt.close()
    
    print(f"✓ Saved to {plot_path}\n")


def viz_label_embedding_landscape(embeddings, features_df, output_dir, top_n=50):
    
    print("\n" + "="*70)
    print("VIZ 3: Label Embedding Landscape")
    print("="*70)
    
    if embeddings['label_emb'] is None:
        print("⚠ Label embeddings not available, skipping VIZ 3\n")
        return
    
    label_emb = embeddings['label_emb']
    
    top_codes_df = features_df.nlargest(top_n, 'mutual_information')
    top_codes = [int(c) for c in top_codes_df['code_idx'].values]
    
    label_emb_subset = label_emb[top_codes]
    
    print("Running t-SNE on label embeddings...")
    tsne = TSNE(n_components=2, random_state=42, perplexity=min(30, len(label_emb_subset)-1))
    label_2d = tsne.fit_transform(label_emb_subset)
    
    mi_values = [features_df[features_df['code_idx'] == c]['mutual_information'].values[0] 
                 for c in top_codes]
    
    fig, ax = plt.subplots(figsize=(14, 10))
    scatter = ax.scatter(
        label_2d[:, 0], label_2d[:, 1],
        c=mi_values,
        cmap='viridis',
        s=100,
        alpha=0.7,
        edgecolors='black',
        linewidth=0.5
    )
    
    ax.set_xlabel('t-SNE Dimension 1', fontsize=12, fontweight='bold')
    ax.set_ylabel('t-SNE Dimension 2', fontsize=12, fontweight='bold')
    ax.set_title(f'Label Embedding Landscape: Top {top_n} Codes\n'
                'Colored by Mutual Information',
                fontsize=14, fontweight='bold')
    
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label('Mutual Information', fontsize=11)
    
    plt.tight_layout()
    plot_path = os.path.join(output_dir, 'VIZ3_label_embedding_landscape.png')
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.savefig(os.path.join(output_dir, 'VIZ3_label_embedding_landscape.pdf'), bbox_inches='tight')
    plt.close()
    
    print(f"✓ Saved to {plot_path}\n")


def viz_mi_heatmap(embeddings, features_df, output_dir, top_n=50):
    
    print("\n" + "="*70)
    print("VIZ 7: MI Heatmap")
    print("="*70)
    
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
    
    fig, axes = plt.subplots(1, 2, figsize=(20, 12))
    
    im = axes[0].imshow(
        correlation_matrix,
        cmap='RdBu_r',
        aspect='auto',
        vmin=-0.3,
        vmax=0.3
    )
    axes[0].set_xlabel('z-pool Dimension', fontsize=12, fontweight='bold')
    axes[0].set_ylabel('Code Index (sorted by MI)', fontsize=12, fontweight='bold')
    axes[0].set_title(f'Correlation: Code Occurrence × z-pool\nTop {top_n} codes',
                     fontsize=13, fontweight='bold')
    
    plt.colorbar(im, ax=axes[0], label='Correlation')
    
    max_corr = np.max(np.abs(correlation_matrix), axis=1)
    mi_values = [features_df[features_df['code_idx'] == c]['mutual_information'].values[0]
                 for c in top_codes]
    
    axes[1].scatter(mi_values, max_corr, s=80, alpha=0.7, c=max_corr,
                   cmap='viridis', edgecolors='black', linewidth=0.5)
    axes[1].set_xlabel('Mutual Information', fontsize=12, fontweight='bold')
    axes[1].set_ylabel('Max |Correlation|', fontsize=12, fontweight='bold')
    axes[1].set_title('Information Content vs Signal Strength',
                     fontsize=13, fontweight='bold')
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plot_path = os.path.join(output_dir, 'VIZ7_mi_heatmap.png')
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.savefig(os.path.join(output_dir, 'VIZ7_mi_heatmap.pdf'), bbox_inches='tight')
    plt.close()
    
    print(f"✓ Saved to {plot_path}\n")


def run_embedding_space_viz_interface(model, dataset, device='cpu', 
                                      max_patients=None,
                                      output_dir='embedding_visualizations',
                                      feature_results_dir='feature_correlation_results'):
    
    print("\n" + "="*70)
    print("EMBEDDING SPACE VISUALIZATION")
    print("="*70)
    print(f"Output dir: {output_dir}")
    print(f"Feature results: {feature_results_dir}")
    
    os.makedirs(output_dir, exist_ok=True)
    
    if max_patients and max_patients < len(dataset):
        print(f"Limiting to {max_patients} patients")
        dataset = dataset[:max_patients]
    
    print("\nExtracting embeddings...")
    embeddings = extract_embeddings_and_features(model, dataset, device)
    
    print("\nLoading structural features...")
    features_df = load_structural_features(feature_results_dir)
    
    print("\n" + "🎨"*35)
    print("GENERATING VISUALIZATIONS")
    print("🎨"*35)
    
    viz_paths = {}
    
    try:
        viz_patient_clustering(embeddings, output_dir)
        viz_paths['patient_clustering'] = os.path.join(output_dir, 'VIZ1_patient_clustering.png')
    except Exception as e:
        print(f"⚠ VIZ1 failed: {e}")
    
    try:
        viz_code_discriminability(embeddings, features_df, output_dir)
        viz_paths['code_discriminability'] = os.path.join(output_dir, 'VIZ2_code_discriminability.png')
    except Exception as e:
        print(f"⚠ VIZ2 failed: {e}")
    
    try:
        viz_label_embedding_landscape(embeddings, features_df, output_dir)
        viz_paths['label_embedding'] = os.path.join(output_dir, 'VIZ3_label_embedding_landscape.png')
    except Exception as e:
        print(f"⚠ VIZ3 failed: {e}")

    try:
        viz_pattern_manifold(features_df, output_dir)
        viz_paths['pattern_manifold'] = os.path.join(output_dir, 'VIZ5_pattern_manifold.png')
    except Exception as e:
        print(f"⚠ VIZ5 failed: {e}")

    try:
        viz_mi_heatmap(embeddings, features_df, output_dir)
        viz_paths['mi_heatmap'] = os.path.join(output_dir, 'VIZ7_mi_heatmap.png')
    except Exception as e:
        print(f"⚠ VIZ7 failed: {e}")
    
    print("\n" + "✅"*35)
    print("EMBEDDING VISUALIZATIONS COMPLETE")
    print("✅"*35)
    print(f"\nCreated {len(viz_paths)} visualizations in: {output_dir}")

    summary = {
        'output_dir': output_dir,
        'visualization_paths': viz_paths,
        'num_visualizations': int(len(viz_paths)),
        'num_patients': int(len(embeddings['patient_codes'])),
        'latent_dim': int(embeddings['z_pool'].shape[1]),
        'has_label_embeddings': bool(embeddings['label_emb'] is not None),
    }

    import json
    summary_path = os.path.join(output_dir, 'embedding_viz_summary.json')
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)

    print(f"✓ Saved embedding visualization summary to {summary_path}")

    return {
        'output_dir': output_dir,
        'visualization_paths': viz_paths,
        'num_patients': len(embeddings['patient_codes']),
        'latent_dim': embeddings['z_pool'].shape[1]
    }

