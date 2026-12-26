import sys
import os

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, '../..'))
sys.path.append(project_root)

import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score, mutual_info_score
from sklearn.cluster import KMeans
from collections import defaultdict, Counter
from tqdm import tqdm
import warnings
import json

warnings.filterwarnings('ignore')

from torch_geometric.loader import DataLoader
from src.utils.pyg_loader import HeteroJSONDataset
from src.nn_models.GVAE_paris_experi import VariationalGCNEncoder, ConditionalVGAE



class BottleneckExtractor:

    def __init__(self, model, dataset, device='cpu'):
        self.model = model
        self.dataset = dataset
        self.device = device
        self.encoder = model.encoder

        self.h_enc_per_patient = {}
        self.z_pool_per_patient = {}
        self.codes_per_patient = {}
        self.chapter_per_patient = {}

    def extract_embeddings(self, data_list, max_patients=None):
        self.model.eval()

        if max_patients is None:
            max_patients = len(data_list)

        print(f"\n{'=' * 70}")
        print(f"EXTRACTING EMBEDDINGS FOR {max_patients} PATIENTS")
        print(f"{'=' * 70}\n")

        with torch.no_grad():
            for patient_idx, data in enumerate(tqdm(data_list[:max_patients],
                                                    desc="Extracting embeddings")):
                data = data.to(self.device)

                x = data.x
                edge_index = data.edge_index

                x = self.encoder.gat1(x, edge_index).relu()
                x = self.encoder.bn1(x)
                x = self.encoder.gat2(x, edge_index).relu()
                x = self.encoder.bn2(x)

                h_enc_list = self._extract_encounter_embeddings(
                    x, data.meta_id.item()
                )

                z_pool = self._extract_patient_embedding(
                    x, data.meta_id.item()
                )

                meta = self.dataset.meta[data.meta_id.item()]
                patient_codes = set(meta["node_code_list"])
                patient_codes.discard("None")

                chapter_counts = Counter()
                for code in patient_codes:
                    if code and len(code) > 0:
                        chapter = code[0]
                        chapter_counts[chapter] += 1

                primary_chapter = chapter_counts.most_common(1)[0][0] if chapter_counts else 'Unknown'

                self.h_enc_per_patient[patient_idx] = h_enc_list
                self.z_pool_per_patient[patient_idx] = z_pool
                self.codes_per_patient[patient_idx] = patient_codes
                self.chapter_per_patient[patient_idx] = primary_chapter

        print(f"\n✓ Extracted embeddings for {len(self.h_enc_per_patient)} patients")
        print(f"  - h_enc: {sum(len(v) for v in self.h_enc_per_patient.values())} total encounters")
        print(f"  - z_pool: {len(self.z_pool_per_patient)} patients")

    def _extract_encounter_embeddings(self, x, meta_id):
        meta = self.dataset.meta[meta_id]
        encounter_to_nodes_idx = meta["encounter_to_nodes_idx"]
        encounter_time_dict = meta["encounter_time_dict"]
        encounter_order = [
            k for k, v in sorted(encounter_time_dict.items(), key=lambda kv: kv[1])
        ]

        h_enc_list = []

        for enc_key in encounter_order:
            node_idx_tuples = encounter_to_nodes_idx.get(enc_key, [])
            pooled_nodes = []

            for node_idx, _ in node_idx_tuples:
                pooled_nodes.append(x[node_idx])

            if pooled_nodes:
                node_stack = torch.stack(pooled_nodes, dim=0)

                h_enc = self.encoder.encounter_att_pool(node_stack)

                h_enc_list.append(h_enc.cpu().numpy())

        return h_enc_list

    def _extract_patient_embedding(self, x, meta_id):
        z_pool = self.encoder.encounter_pooling(
            torch.tensor([meta_id]), x, self.dataset
        )

        return z_pool[0].cpu().numpy()



def compute_cluster_purity(embeddings, labels):
    unique_labels = np.unique(labels)
    K = len(unique_labels)

    if K < 2:
        return 0.0

    kmeans = KMeans(n_clusters=K, random_state=42, n_init=10)
    cluster_assignments = kmeans.fit_predict(embeddings)

    purity = 0
    for cluster_id in range(K):
        cluster_mask = (cluster_assignments == cluster_id)
        if cluster_mask.sum() == 0:
            continue

        cluster_labels = labels[cluster_mask]
        most_common = Counter(cluster_labels).most_common(1)[0][1]
        purity += most_common

    purity /= len(labels)

    return purity


def compute_mutual_information(embeddings, labels):
    unique_labels = np.unique(labels)
    K = len(unique_labels)

    if K < 2:
        return 0.0

    kmeans = KMeans(n_clusters=K, random_state=42, n_init=10)
    cluster_assignments = kmeans.fit_predict(embeddings)

    mi = mutual_info_score(labels, cluster_assignments)

    return mi


def compute_silhouette(embeddings, labels):
    unique_labels = np.unique(labels)
    if len(unique_labels) < 2:
        return 0.0

    return silhouette_score(embeddings, labels, metric='euclidean')


def analyze_code_retention(h_enc_per_patient, z_pool_per_patient,
                           codes_per_patient, dataset):
    all_codes = set()
    for codes in codes_per_patient.values():
        all_codes.update(codes)

    code_counts = Counter()
    for codes in codes_per_patient.values():
        code_counts.update(codes)

    top_codes = [code for code, count in code_counts.most_common(20)]

    results = {}

    for code in top_codes:
        with_code = [idx for idx, codes in codes_per_patient.items()
                     if code in codes]
        without_code = [idx for idx, codes in codes_per_patient.items()
                        if code not in codes]

        if len(with_code) < 5 or len(without_code) < 5:
            continue

        h_enc_with = []
        for idx in with_code:
            h_list = h_enc_per_patient[idx]
            if h_list:
                h_enc_with.append(np.mean(h_list, axis=0))

        h_enc_without = []
        for idx in without_code:
            h_list = h_enc_per_patient[idx]
            if h_list:
                h_enc_without.append(np.mean(h_list, axis=0))

        if h_enc_with and h_enc_without:
            h_enc_with = np.array(h_enc_with)
            h_enc_without = np.array(h_enc_without)

            h_enc_separation = np.linalg.norm(
                h_enc_with.mean(axis=0) - h_enc_without.mean(axis=0)
            )
        else:
            h_enc_separation = 0.0

        z_pool_with = np.array([z_pool_per_patient[idx] for idx in with_code])
        z_pool_without = np.array([z_pool_per_patient[idx] for idx in without_code])

        z_pool_separation = np.linalg.norm(
            z_pool_with.mean(axis=0) - z_pool_without.mean(axis=0)
        )

        retention = z_pool_separation / (h_enc_separation + 1e-8)

        results[code] = {
            'h_enc_sep': h_enc_separation,
            'z_pool_sep': z_pool_separation,
            'retention': retention,
            'n_with': len(with_code),
            'n_without': len(without_code)
        }

    return results



def plot_embeddings_comparison(h_enc_per_patient, z_pool_per_patient,
                               chapter_per_patient, save_path=None):
    h_enc_avg = []
    chapters_h = []

    for patient_idx in sorted(h_enc_per_patient.keys()):
        h_list = h_enc_per_patient[patient_idx]
        if h_list:
            h_enc_avg.append(np.mean(h_list, axis=0))
            chapters_h.append(chapter_per_patient[patient_idx])

    h_enc_avg = np.array(h_enc_avg)

    z_pool_list = []
    chapters_z = []

    for patient_idx in sorted(z_pool_per_patient.keys()):
        z_pool_list.append(z_pool_per_patient[patient_idx])
        chapters_z.append(chapter_per_patient[patient_idx])

    z_pool_list = np.array(z_pool_list)

    print("\nRunning t-SNE on h_enc...")
    tsne_h = TSNE(n_components=2, random_state=42, perplexity=30)
    h_enc_2d = tsne_h.fit_transform(h_enc_avg)

    print("Running t-SNE on z_pool...")
    tsne_z = TSNE(n_components=2, random_state=42, perplexity=30)
    z_pool_2d = tsne_z.fit_transform(z_pool_list)

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    unique_chapters = sorted(set(chapters_h))
    chapter_to_color = {ch: i for i, ch in enumerate(unique_chapters)}

    colors_h = [chapter_to_color[ch] for ch in chapters_h]
    colors_z = [chapter_to_color[ch] for ch in chapters_z]

    scatter1 = axes[0].scatter(
        h_enc_2d[:, 0], h_enc_2d[:, 1],
        c=colors_h, cmap='tab10', s=30, alpha=0.6,
        edgecolors='black', linewidth=0.5
    )
    axes[0].set_title('h_enc (Encounter-Level, averaged)\nBEFORE GRU',
                      fontsize=14, fontweight='bold')
    axes[0].set_xlabel('t-SNE 1')
    axes[0].set_ylabel('t-SNE 2')
    axes[0].grid(True, alpha=0.3)

    scatter2 = axes[1].scatter(
        z_pool_2d[:, 0], z_pool_2d[:, 1],
        c=colors_z, cmap='tab10', s=30, alpha=0.6,
        edgecolors='black', linewidth=0.5
    )
    axes[1].set_title('z_pool (Patient-Level)\nAFTER GRU',
                      fontsize=14, fontweight='bold')
    axes[1].set_xlabel('t-SNE 1')
    axes[1].set_ylabel('t-SNE 2')
    axes[1].grid(True, alpha=0.3)

    legend_elements = [plt.Line2D([0], [0], marker='o', color='w',
                                  markerfacecolor=plt.cm.tab10(chapter_to_color[ch]),
                                  markersize=10, label=f'Chapter {ch}')
                       for ch in unique_chapters[:10]]

    fig.legend(handles=legend_elements, loc='upper center',
               bbox_to_anchor=(0.5, 0.05), ncol=5, fontsize=10)

    plt.tight_layout(rect=[0, 0.05, 1, 1])

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.savefig(save_path.replace('.png', '.pdf'), bbox_inches='tight')
        print(f"\n✓ Saved plot to {save_path}")

    plt.show()


def plot_code_retention(retention_results, save_path=None):
    codes = list(retention_results.keys())
    h_enc_sep = [retention_results[c]['h_enc_sep'] for c in codes]
    z_pool_sep = [retention_results[c]['z_pool_sep'] for c in codes]
    retention = [retention_results[c]['retention'] for c in codes]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    x = np.arange(len(codes))
    width = 0.35

    axes[0].bar(x - width / 2, h_enc_sep, width, label='h_enc (before GRU)',
                color='steelblue', alpha=0.8)
    axes[0].bar(x + width / 2, z_pool_sep, width, label='z_pool (after GRU)',
                color='coral', alpha=0.8)

    axes[0].set_xlabel('Code', fontsize=12)
    axes[0].set_ylabel('Separation (L2 distance)', fontsize=12)
    axes[0].set_title('Code Separation: h_enc vs z_pool',
                      fontsize=14, fontweight='bold')
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(codes, rotation=45, ha='right')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3, axis='y')

    colors = ['green' if r > 0.8 else 'orange' if r > 0.5 else 'red'
              for r in retention]

    axes[1].bar(x, retention, color=colors, alpha=0.7)
    axes[1].axhline(y=1.0, color='black', linestyle='--', linewidth=2,
                    label='Perfect retention')
    axes[1].axhline(y=0.5, color='red', linestyle=':', linewidth=1,
                    label='50% retention')

    axes[1].set_xlabel('Code', fontsize=12)
    axes[1].set_ylabel('Retention Ratio (z_pool / h_enc)', fontsize=12)
    axes[1].set_title('Information Retention After GRU',
                      fontsize=14, fontweight='bold')
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(codes, rotation=45, ha='right')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3, axis='y')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.savefig(save_path.replace('.png', '.pdf'), bbox_inches='tight')
        print(f"\n✓ Saved plot to {save_path}")

    plt.show()


def plot_metrics_comparison(metrics_h, metrics_z, save_path=None):
    metrics_names = ['Purity', 'Silhouette', 'Mutual Info']

    h_values = [metrics_h['purity'], metrics_h['silhouette'],
                metrics_h['mutual_info']]
    z_values = [metrics_z['purity'], metrics_z['silhouette'],
                metrics_z['mutual_info']]

    x = np.arange(len(metrics_names))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 6))

    bars1 = ax.bar(x - width / 2, h_values, width, label='h_enc (before GRU)',
                   color='steelblue', alpha=0.8)
    bars2 = ax.bar(x + width / 2, z_values, width, label='z_pool (after GRU)',
                   color='coral', alpha=0.8)

    ax.set_xlabel('Metric', fontsize=12)
    ax.set_ylabel('Score', fontsize=12)
    ax.set_title('Embedding Quality: Before vs After GRU',
                 fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(metrics_names)
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')

    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2., height,
                    f'{height:.3f}',
                    ha='center', va='bottom', fontsize=9)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.savefig(save_path.replace('.png', '.pdf'), bbox_inches='tight')
        print(f"\n✓ Saved plot to {save_path}")

    plt.show()



def run_bottleneck_analysis(
    max_patients=200,
    model_name="Main Model",
    retention_bin_edges=(0.5, 0.8, 1.0),
    save_tex=True,
):
    print("\n" + "=" * 70)
    print("BOTTLENECK ANALYSIS: h_enc → GRU → z_pool")
    print("=" * 70 + "\n")

    from src.configurations.configurator import Configurator
    from src.utils.generation_utils import analyze_dataset

    configurator = Configurator()
    config = configurator.get_config(
        "/Users/mibahn/PycharmProjects/graph-learning/src/configurations/sup_graph_gat_config.yaml",
        "sup_graph_gat_config.yaml"
    )
    main_context = configurator.get_main_context(None)

    data_path = main_context['data_file_path']

    print(f"✓ Using dataset: {data_path}\n")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}\n")

    print("Analyzing dataset metadata...")
    data_meta = analyze_dataset(os.path.join(data_path, "raw"))
    largest_encounter_size = data_meta["largest_encounter_size"]

    print(f"✓ Metadata extracted:")
    print(f"  - Largest encounter size: {largest_encounter_size}")
    print(f"  - Largest trajectory length: {data_meta['largest_trajectory_length']}\n")

    print("Loading dataset...")
    dataset = HeteroJSONDataset(
        root=data_path,
        label_codes=main_context['icd_codes'],
        context_drop=main_context['context_drop'],
        super_node=False,
        embedding_type=main_context['embedding_type'],
        encounter_dicts=data_meta["patient_encounter_dict"],
        use_svd_embeddings=True,
        init_feature_dim=64
    )

    print(f"✓ Loaded {len(dataset)} patients\n")

    print("Loading trained model...")

    CHECKPOINT_PATH = os.path.join(project_root, "src/checkpoints", "best_model.pt")
    MODEL_CONFIG_PATH = os.path.join(project_root, "src/checkpoints",
                                     "best_model_config.json")

    with open(MODEL_CONFIG_PATH) as f:
        model_cfg = json.load(f)

    print("✓ Loaded model config")
    from src.nn_models.GVAE_paris_experi_logit_adjusted import VariationalGCNEncoder, ConditionalVGAE
    encoder = VariationalGCNEncoder(
        model_cfg['in_channels'],
        model_cfg['latent_dim'],
        model_cfg['context_dim'],
        num_labels=model_cfg['classes']
    ).to(device)

    model = ConditionalVGAE(
        encoder,
        model_cfg['in_channels'],
        model_cfg['latent_dim'],
        model_cfg['classes'],
        largest_encounter_size=model_cfg['largest_encounter_size'], dataset = dataset
    ).to(device)


    model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=device))
    model.eval()

    print(f"✓ Trained model loaded (latent dim: {model_cfg['latent_dim']})\n")

    data_list = [dataset[i] for i in range(len(dataset))]

    extractor = BottleneckExtractor(model, dataset, device)
    extractor.extract_embeddings(data_list, max_patients=max_patients)

    print("\n" + "=" * 70)
    print("COMPUTING METRICS")
    print("=" * 70 + "\n")

    h_enc_avg_list = []
    z_pool_list = []
    chapters_list = []

    for patient_idx in sorted(extractor.h_enc_per_patient.keys()):
        h_list = extractor.h_enc_per_patient[patient_idx]
        if h_list:
            h_enc_avg_list.append(np.mean(h_list, axis=0))
            z_pool_list.append(extractor.z_pool_per_patient[patient_idx])
            chapters_list.append(extractor.chapter_per_patient[patient_idx])

    h_enc_avg = np.array(h_enc_avg_list)
    z_pool_array = np.array(z_pool_list)
    chapters_array = np.array(chapters_list)

    print("Computing h_enc metrics...")
    metrics_h = {
        'purity': compute_cluster_purity(h_enc_avg, chapters_array),
        'silhouette': compute_silhouette(h_enc_avg, chapters_array),
        'mutual_info': compute_mutual_information(h_enc_avg, chapters_array)
    }

    print("Computing z_pool metrics...")
    metrics_z = {
        'purity': compute_cluster_purity(z_pool_array, chapters_array),
        'silhouette': compute_silhouette(z_pool_array, chapters_array),
        'mutual_info': compute_mutual_information(z_pool_array, chapters_array)
    }

    print("Analyzing code retention...")
    retention_results = analyze_code_retention(
        extractor.h_enc_per_patient,
        extractor.z_pool_per_patient,
        extractor.codes_per_patient,
        dataset
    )

    retention_distribution_summary = summarize_retention_distribution(
        retention_results,
        bin_edges=retention_bin_edges,
        model_name=model_name,
        purity=metrics_z['purity']
    )

    print("\n" + "=" * 70)
    print("RESULTS")
    print("=" * 70 + "\n")

    print("Cohort Separation Metrics:")
    print("-" * 70)
    print(f"{'Metric':<20} {'h_enc (before)':<20} {'z_pool (after)':<20} {'Change':<15}")
    print("-" * 70)

    for metric_name in ['purity', 'silhouette', 'mutual_info']:
        h_val = metrics_h[metric_name]
        z_val = metrics_z[metric_name]
        change = ((z_val - h_val) / (h_val + 1e-8)) * 100

        print(f"{metric_name:<20} {h_val:<20.4f} {z_val:<20.4f} {change:>+6.1f}%")

    print("-" * 70)

    print("\n\nCode Information Retention:")
    print("-" * 70)
    print(f"{'Code':<10} {'h_enc sep':<15} {'z_pool sep':<15} {'Retention':<15}")
    print("-" * 70)

    for code in sorted(retention_results.keys(),
                       key=lambda c: retention_results[c]['retention'])[:10]:
        r = retention_results[code]
        print(f"{code:<10} {r['h_enc_sep']:<15.4f} {r['z_pool_sep']:<15.4f} "
              f"{r['retention']:<15.2%}")

    print("-" * 70)

    print_retention_distribution_table(retention_distribution_summary)

    print("\n" + "=" * 70)
    print("CREATING VISUALIZATIONS")
    print("=" * 70 + "\n")

    os.makedirs('plots', exist_ok=True)

    plot_embeddings_comparison(
        extractor.h_enc_per_patient,
        extractor.z_pool_per_patient,
        extractor.chapter_per_patient,
        save_path='plots/bottleneck_tsne_comparison.png'
    )

    plot_code_retention(
        retention_results,
        save_path='plots/bottleneck_code_retention.png'
    )

    plot_metrics_comparison(
        metrics_h, metrics_z,
        save_path='plots/bottleneck_metrics.png'
    )

    import pandas as pd

    metric_changes = {}
    for metric_name in ['purity', 'silhouette', 'mutual_info']:
        h_val = metrics_h[metric_name]
        z_val = metrics_z[metric_name]
        change_pct = ((z_val - h_val) / (h_val + 1e-8)) * 100
        metric_changes[metric_name] = {
            'h_enc': float(h_val),
            'z_pool': float(z_val),
            'change_percent': float(change_pct),
        }

    summary = {
        'model_name': model_name,
        'metrics_h': {k: float(v) for k, v in metrics_h.items()},
        'metrics_z': {k: float(v) for k, v in metrics_z.items()},
        'metric_changes': metric_changes,
        'num_patients': int(len(extractor.h_enc_per_patient)),
        'num_retention_codes': int(len(retention_results)),
        'retention_distribution_summary': retention_distribution_summary,
    }

    with open('plots/bottleneck_metrics_summary.json', 'w') as f:
        json.dump(summary, f, indent=2)

    retention_rows = []
    for code, r in retention_results.items():
        retention_rows.append({
            'code': code,
            'h_enc_sep': float(r['h_enc_sep']),
            'z_pool_sep': float(r['z_pool_sep']),
            'retention': float(r['retention']),
            'n_with': int(r['n_with']),
            'n_without': int(r['n_without']),
        })

    pd.DataFrame(retention_rows).to_csv('plots/bottleneck_retention.csv', index=False)

    import pandas as pd

    retention_distribution_row = format_retention_distribution_row(
        retention_distribution_summary
    )
    pd.DataFrame([retention_distribution_row]).to_csv(
        'plots/bottleneck_retention_distribution_summary.csv',
        index=False
    )

    if save_tex:
        latex_table = build_retention_distribution_latex(
            retention_distribution_summary,
            caption=(
                "Retention distribution over diagnostic codes for the analyzed model. "
                "Median and percentage of codes in fixed retention bins are reported."
            ),
            label="tab:bottleneck_retention_distribution"
        )
        with open('plots/bottleneck_retention_distribution.tex', 'w') as f:
            f.write(latex_table)

    print("\n" + "=" * 70)
    print("ANALYSIS COMPLETE")
    print("=" * 70)
    print("\n✓ Plots saved to plots/")
    print("✓ Check console for detailed metrics\n")

    return {
        'model_name': model_name,
        'metrics_h': metrics_h,
        'metrics_z': metrics_z,
        'retention': retention_results,
        'retention_distribution_summary': retention_distribution_summary,
        'extractor': extractor
    }


def run_bottleneck_analysis_interface(
    model,
    dataset,
    device,
    max_patients=None,
    model_name="Main Model",
    retention_bin_edges=(0.5, 0.8, 1.0),
    save_tex=True,
):
    import numpy as np
    import os

    print("\n" + "=" * 70)
    print("BOTTLENECK ANALYSIS: h_enc → z_pool")
    print("=" * 70 + "\n")

    data_list = [dataset[i] for i in range(len(dataset))]

    extractor = BottleneckExtractor(model, dataset, device)
    extractor.extract_embeddings(data_list, max_patients=max_patients)

    h_enc_avg_list = []
    z_pool_list = []
    chapters_list = []

    for patient_idx in sorted(extractor.h_enc_per_patient.keys()):
        h_list = extractor.h_enc_per_patient[patient_idx]
        if h_list:
            h_enc_avg_list.append(np.mean(h_list, axis=0))
            z_pool_list.append(extractor.z_pool_per_patient[patient_idx])
            chapters_list.append(extractor.chapter_per_patient[patient_idx])

    h_enc_avg = np.array(h_enc_avg_list)
    z_pool_array = np.array(z_pool_list)
    chapters_array = np.array(chapters_list)

    print("Computing metrics...")
    metrics_h = {
        'purity': compute_cluster_purity(h_enc_avg, chapters_array),
        'silhouette': compute_silhouette(h_enc_avg, chapters_array),
        'mutual_info': compute_mutual_information(h_enc_avg, chapters_array)
    }

    metrics_z = {
        'purity': compute_cluster_purity(z_pool_array, chapters_array),
        'silhouette': compute_silhouette(z_pool_array, chapters_array),
        'mutual_info': compute_mutual_information(z_pool_array, chapters_array)
    }

    retention_results = analyze_code_retention(
        extractor.h_enc_per_patient,
        extractor.z_pool_per_patient,
        extractor.codes_per_patient,
        dataset
    )

    retention_distribution_summary = summarize_retention_distribution(
        retention_results,
        bin_edges=retention_bin_edges,
        model_name=model_name,
        purity=metrics_z['purity']
    )

    print("\n" + "=" * 70)
    print("RESULTS")
    print("=" * 70 + "\n")
    print(f"{'Metric':<20} {'h_enc':<15} {'z_pool':<15} {'Change':<15}")
    print("-" * 70)
    for metric in ['purity', 'silhouette', 'mutual_info']:
        h_val = metrics_h[metric]
        z_val = metrics_z[metric]
        change = ((z_val - h_val) / (h_val + 1e-8)) * 100
        print(f"{metric:<20} {h_val:<15.4f} {z_val:<15.4f} {change:>+6.1f}%")

    print_retention_distribution_table(retention_distribution_summary)

    os.makedirs('plots', exist_ok=True)
    plot_embeddings_comparison(
        extractor.h_enc_per_patient,
        extractor.z_pool_per_patient,
        extractor.chapter_per_patient,
        save_path='plots/bottleneck_tsne_comparison.png'
    )
    plot_code_retention(retention_results, save_path='plots/bottleneck_code_retention.png')
    plot_metrics_comparison(metrics_h, metrics_z, save_path='plots/bottleneck_metrics.png')

    import pandas as pd
    import json

    metric_changes = {}
    for metric_name in ['purity', 'silhouette', 'mutual_info']:
        h_val = metrics_h[metric_name]
        z_val = metrics_z[metric_name]
        change_pct = ((z_val - h_val) / (h_val + 1e-8)) * 100
        metric_changes[metric_name] = {
            'h_enc': float(h_val),
            'z_pool': float(z_val),
            'change_percent': float(change_pct),
        }

    summary = {
        'model_name': model_name,
        'metrics_h': {k: float(v) for k, v in metrics_h.items()},
        'metrics_z': {k: float(v) for k, v in metrics_z.items()},
        'metric_changes': metric_changes,
        'num_patients': int(len(extractor.h_enc_per_patient)),
        'num_retention_codes': int(len(retention_results)),
        'retention_distribution_summary': retention_distribution_summary,
    }

    with open('plots/bottleneck_metrics_summary.json', 'w') as f:
        json.dump(summary, f, indent=2)

    retention_rows = []
    for code, r in retention_results.items():
        retention_rows.append({
            'code': code,
            'h_enc_sep': float(r['h_enc_sep']),
            'z_pool_sep': float(r['z_pool_sep']),
            'retention': float(r['retention']),
            'n_with': int(r['n_with']),
            'n_without': int(r['n_without']),
        })

    pd.DataFrame(retention_rows).to_csv('plots/bottleneck_retention.csv', index=False)

    retention_distribution_row = format_retention_distribution_row(
        retention_distribution_summary
    )
    pd.DataFrame([retention_distribution_row]).to_csv(
        'plots/bottleneck_retention_distribution_summary.csv',
        index=False
    )

    if save_tex:
        latex_table = build_retention_distribution_latex(
            retention_distribution_summary,
            caption=(
                "Retention distribution over diagnostic codes for the analyzed model. "
                "Median and percentage of codes in fixed retention bins are reported."
            ),
            label="tab:bottleneck_retention_distribution"
        )
        with open('plots/bottleneck_retention_distribution.tex', 'w') as f:
            f.write(latex_table)

    print("\n✓ Plots saved to plots/")

    return {
        'model_name': model_name,
        'metrics_h': metrics_h,
        'metrics_z': metrics_z,
        'retention': retention_results,
        'retention_distribution_summary': retention_distribution_summary,
        'extractor': extractor
    }


def plot_retention_vs_mi_scatter(retention_results, mi_scores, code_frequencies, save_path=None):
    codes = []
    retentions = []
    mis = []
    freqs = []

    for code in retention_results.keys():
        if code in mi_scores:
            codes.append(code)
            retentions.append(retention_results[code]['retention'])
            mis.append(mi_scores[code])
            freqs.append(code_frequencies.get(code, 0))

    retentions = np.array(retentions)
    mis = np.array(mis)
    freqs = np.array(freqs)

    quintiles = np.quantile(freqs, [0.2, 0.4, 0.6, 0.8])
    bins = np.digitize(freqs, quintiles)

    fig, ax = plt.subplots(figsize=(10, 7))

    cmap = plt.cm.viridis(np.linspace(0, 0.9, 5))
    for b in range(5):
        mask = bins == b
        if not mask.any():
            continue
        ax.scatter(retentions[mask], mis[mask],
                   color=cmap[b], s=80, alpha=0.7,
                   edgecolors='black', linewidth=0.5,
                   label=f'Q{b + 1} (n={mask.sum()})')

    from scipy.stats import pearsonr
    r, p = pearsonr(retentions, mis)

    z = np.polyfit(retentions, mis, 1)
    p_fit = np.poly1d(z)
    x_line = np.linspace(retentions.min(), retentions.max(), 100)
    ax.plot(x_line, p_fit(x_line), 'r--', linewidth=2,
            label=f'r={r:.3f}, p={p:.4f}')

    ax.set_xlabel('Retention (z_pool / h_enc)', fontsize=13, fontweight='bold')
    ax.set_ylabel('Mutual Information I(c; z_pool)', fontsize=13, fontweight='bold')
    ax.set_title('Code Retention vs MI\nStructured codes survive GRU pooling',
                 fontsize=14, fontweight='bold')
    ax.legend(fontsize=10, loc='upper left')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.savefig(save_path.replace('.png', '.pdf'), bbox_inches='tight')
        print(f"\n✓ Saved retention×MI scatter to {save_path}")

    plt.close()

    return {'correlation': r, 'p_value': p, 'n_codes': len(codes)}


def plot_retention_by_frequency_boxplot(retention_results, code_frequencies, save_path=None):
    codes = []
    retentions = []
    freqs = []

    for code, r in retention_results.items():
        if code in code_frequencies:
            codes.append(code)
            retentions.append(r['retention'])
            freqs.append(code_frequencies[code])

    retentions = np.array(retentions)
    freqs = np.array(freqs)

    quintiles = np.quantile(freqs, [0.2, 0.4, 0.6, 0.8])
    bins = np.digitize(freqs, quintiles)

    data_per_quintile = []
    labels = []
    stats = []

    for b in range(5):
        mask = bins == b
        if mask.sum() > 0:
            q_retentions = retentions[mask]
            q_freqs = freqs[mask]
            data_per_quintile.append(q_retentions)
            labels.append(f'Q{b + 1}\n(n={mask.sum()})')

            stats.append({
                'quintile': b + 1,
                'n_codes': int(mask.sum()),
                'mean_retention': float(q_retentions.mean()),
                'median_retention': float(np.median(q_retentions)),
                'std_retention': float(q_retentions.std()),
                'freq_min': int(q_freqs.min()),
                'freq_max': int(q_freqs.max()),
            })

    fig, ax = plt.subplots(figsize=(10, 7))

    bp = ax.boxplot(data_per_quintile, labels=labels, patch_artist=True,
                    showmeans=True, meanline=True,
                    boxprops=dict(facecolor='steelblue', alpha=0.7),
                    medianprops=dict(color='red', linewidth=2),
                    meanprops=dict(color='green', linewidth=2, linestyle='--'))

    ax.axhline(y=1.0, color='black', linestyle='--', linewidth=1.5,
               label='Perfect retention', alpha=0.5)
    ax.axhline(y=0.5, color='red', linestyle=':', linewidth=1,
               label='50% retention', alpha=0.5)

    ax.set_xlabel('Frequency Quintile', fontsize=13, fontweight='bold')
    ax.set_ylabel('Retention (z_pool / h_enc)', fontsize=13, fontweight='bold')
    ax.set_title('Code Retention by Frequency\nFrequent codes survive GRU pooling better',
                 fontsize=14, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3, axis='y')

    for i, q_data in enumerate(data_per_quintile):
        mean_val = q_data.mean()
        ax.text(i + 1, mean_val + 0.05, f'μ={mean_val:.2f}',
                ha='center', fontsize=9, fontweight='bold',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.7))

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.savefig(save_path.replace('.png', '.pdf'), bbox_inches='tight')
        print(f"\n✓ Saved retention boxplot to {save_path}")

    plt.close()

    return stats

def summarize_retention_distribution(
    retention_results,
    bin_edges=(0.5, 0.8, 1.0),
    model_name="Model",
    purity=None,
):
    if not retention_results:
        return {
            'model': model_name,
            'purity': purity,
            'n_codes': 0,
            'median_retention': None,
            'mean_retention': None,
            'bin_edges': list(bin_edges),
            'bin_counts': {
                '<0.5': 0,
                '0.5-0.8': 0,
                '0.8-1.0': 0,
                '>1.0': 0,
            },
            'bin_percentages': {
                '<0.5': 0.0,
                '0.5-0.8': 0.0,
                '0.8-1.0': 0.0,
                '>1.0': 0.0,
            },
        }

    retentions = np.array([
        v['retention'] for v in retention_results.values()
        if np.isfinite(v['retention'])
    ], dtype=float)

    if len(retentions) == 0:
        return {
            'model': model_name,
            'purity': purity,
            'n_codes': 0,
            'median_retention': None,
            'mean_retention': None,
            'bin_edges': list(bin_edges),
            'bin_counts': {
                '<0.5': 0,
                '0.5-0.8': 0,
                '0.8-1.0': 0,
                '>1.0': 0,
            },
            'bin_percentages': {
                '<0.5': 0.0,
                '0.5-0.8': 0.0,
                '0.8-1.0': 0.0,
                '>1.0': 0.0,
            },
        }

    b1, b2, b3 = bin_edges

    bin_counts = {
        f'<{b1}': int((retentions < b1).sum()),
        f'{b1}-{b2}': int(((retentions >= b1) & (retentions < b2)).sum()),
        f'{b2}-{b3}': int(((retentions >= b2) & (retentions <= b3)).sum()),
        f'>{b3}': int((retentions > b3).sum()),
    }

    n = len(retentions)
    bin_percentages = {
        k: (v / n) * 100.0 for k, v in bin_counts.items()
    }

    summary = {
        'model': model_name,
        'purity': None if purity is None else float(purity),
        'n_codes': int(n),
        'median_retention': float(np.median(retentions)),
        'mean_retention': float(np.mean(retentions)),
        'std_retention': float(np.std(retentions)),
        'min_retention': float(np.min(retentions)),
        'max_retention': float(np.max(retentions)),
        'bin_edges': list(bin_edges),
        'bin_counts': bin_counts,
        'bin_percentages': bin_percentages,
    }

    return summary


def format_retention_distribution_row(summary):
    b1, b2, b3 = summary['bin_edges']

    return {
        'model': summary['model'],
        'purity': summary['purity'],
        'n_codes': summary['n_codes'],
        'median_retention': summary['median_retention'],
        'mean_retention': summary['mean_retention'],
        'std_retention': summary['std_retention'],
        'min_retention': summary['min_retention'],
        'max_retention': summary['max_retention'],
        f'count_<{b1}': summary['bin_counts'][f'<{b1}'],
        f'count_{b1}-{b2}': summary['bin_counts'][f'{b1}-{b2}'],
        f'count_{b2}-{b3}': summary['bin_counts'][f'{b2}-{b3}'],
        f'count_>{b3}': summary['bin_counts'][f'>{b3}'],
        f'pct_<{b1}': summary['bin_percentages'][f'<{b1}'],
        f'pct_{b1}-{b2}': summary['bin_percentages'][f'{b1}-{b2}'],
        f'pct_{b2}-{b3}': summary['bin_percentages'][f'{b2}-{b3}'],
        f'pct_>{b3}': summary['bin_percentages'][f'>{b3}'],
    }


def print_retention_distribution_table(summary):
    b1, b2, b3 = summary['bin_edges']

    print("\nRetention as Binning - Frequentist Distribution")
    print("-" * 110)
    print(
        f"{'Model':<20} {'Purity':<10} {'Median':<10} "
        f"{f'<{b1}':<10} {f'{b1}-{b2}':<10} {f'{b2}-{b3}':<10} {f'>{b3}':<10} {'n_codes':<10}"
    )
    print("-" * 110)

    purity_str = f"{summary['purity']:.3f}" if summary['purity'] is not None else "n/a"
    median_str = f"{summary['median_retention']:.3f}" if summary['median_retention'] is not None else "n/a"

    print(
        f"{summary['model']:<20} "
        f"{purity_str:<10} "
        f"{median_str:<10} "
        f"{summary['bin_percentages'][f'<{b1}']:<9.1f}% "
        f"{summary['bin_percentages'][f'{b1}-{b2}']:<9.1f}% "
        f"{summary['bin_percentages'][f'{b2}-{b3}']:<9.1f}% "
        f"{summary['bin_percentages'][f'>{b3}']:<9.1f}% "
        f"{summary['n_codes']:<10}"
    )
    print("-" * 110)


def build_retention_distribution_latex(summary, caption=None, label=None):
    b1, b2, b3 = summary['bin_edges']

    purity_str = f"{summary['purity']:.2f}" if summary['purity'] is not None else "--"
    median_str = f"{summary['median_retention']:.2f}" if summary['median_retention'] is not None else "--"

    latex = []
    latex.append("\\begin{table}[ht]")
    latex.append("\\centering")
    latex.append("\\begin{tabular}{lcccccc}")
    latex.append("\\hline")
    latex.append(
        f"Model & Purity & Median & $<{b1}$ & ${b1}-{b2}$ & ${b2}-{b3}$ & $>{b3}$ \\\\"
    )
    latex.append("\\hline")
    latex.append(
        f"{summary['model']} & "
        f"{purity_str} & "
        f"{median_str} & "
        f"{summary['bin_percentages'][f'<{b1}']:.1f}\\% & "
        f"{summary['bin_percentages'][f'{b1}-{b2}']:.1f}\\% & "
        f"{summary['bin_percentages'][f'{b2}-{b3}']:.1f}\\% & "
        f"{summary['bin_percentages'][f'>{b3}']:.1f}\\% \\\\"
    )
    latex.append("\\hline")
    latex.append("\\end{tabular}")

    if caption is None:
        caption = (
            "Retention distribution over codes using fixed interpretable bins. "
            "Retention is defined as the ratio between post-pooling and pre-pooling code separation."
        )
    latex.append(f"\\caption{{{caption}}}")

    if label is None:
        label = "tab:retention_distribution"
    latex.append(f"\\label{{{label}}}")
    latex.append("\\end{table}")

    return "\n".join(latex)

def append_retention_distribution_to_csv(summary, csv_path):
    import pandas as pd
    row = format_retention_distribution_row(summary)
    df_new = pd.DataFrame([row])

    if os.path.exists(csv_path):
        df_old = pd.read_csv(csv_path)
        df_all = pd.concat([df_old, df_new], ignore_index=True)
    else:
        df_all = df_new

    df_all.to_csv(csv_path, index=False)


if __name__ == "__main__":
    import shutil
    processed_dir = "/Users/mibahn/PycharmProjects/gg/data/paris/processed"
    if os.path.exists(processed_dir):
        shutil.rmtree(processed_dir)
        print(f"✓ Deleted old processed dir: {processed_dir}\n")

    MAX_PATIENTS = None
    MODEL_NAME = "Main Model"
    RETENTION_BIN_EDGES = (0.5, 0.8, 1.0)
    SAVE_TEX = True

    results = run_bottleneck_analysis(
        max_patients=MAX_PATIENTS,
        model_name=MODEL_NAME,
        retention_bin_edges=RETENTION_BIN_EDGES,
        save_tex=SAVE_TEX,
    )

    print("\n🎉 Done! Check plots/ folder for visualizations.")
