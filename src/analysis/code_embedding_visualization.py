import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.manifold import TSNE
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import cosine_similarity
import umap
import pandas as pd
from collections import defaultdict
import json


def get_icd10_chapter(code):
    if not code or len(code) == 0:
        return "Unknown"

    if code.startswith("OPS"):
        parts = code.split("_")
        if len(parts) >= 2 and parts[1].isdigit():
            chapter = f"OPS_{parts[1].zfill(2)}"
            return chapter
        return "OPS_XX"

    first_char = code[0]
    if first_char.isalpha():
        return first_char.upper()

    return "Other"


def extract_code_embeddings(model, dataset):
    if not hasattr(model, 'code_memory'):
        raise ValueError("Model does not have code_memory (not a retrieval model)")

    print("Extracting code embeddings from CodeMemoryBank...")

    with torch.no_grad():
        embeddings = model.code_memory().cpu().numpy()

    print(f"✓ Embeddings shape: {embeddings.shape}")

    id_to_label = dataset.id_to_labels_map
    num_codes = len(id_to_label)
    code_names = [id_to_label.get(i, f"Code_{i}") for i in range(num_codes)]

    print("Computing code frequencies...")
    code_freq = defaultdict(int)
    for meta in dataset.meta.values():
        encounters = meta.get("y_hat_batch_all_encs", {})
        for enc_name, label_vector in encounters.items():
            active_codes = torch.where(label_vector > 0)[0]
            for code_idx in active_codes:
                code_freq[code_idx.item()] += 1

    code_metadata = {
        'names': code_names,
        'frequencies': [code_freq.get(i, 0) for i in range(num_codes)],
        'chapters': [get_icd10_chapter(code_names[i]) for i in range(num_codes)],
    }

    print(f"✓ Extracted {num_codes} code embeddings")
    print(f"  Frequency range: [{min(code_metadata['frequencies'])}, {max(code_metadata['frequencies'])}]")
    print(f"  Chapters: {set(code_metadata['chapters'])}")

    return embeddings, code_names, code_metadata


def compute_similarity_matrix(embeddings):
    print("Computing similarity matrix...")
    sim_matrix = cosine_similarity(embeddings)
    print(f"✓ Similarity matrix: {sim_matrix.shape}")
    return sim_matrix


def plot_tsne_projection(embeddings, code_metadata, output_dir, color_by='chapter'):
    print(f"Computing TSNE projection (color by {color_by})...")

    tsne = TSNE(n_components=2, random_state=42, perplexity=30)
    coords = tsne.fit_transform(embeddings)

    fig, ax = plt.subplots(figsize=(12, 10))

    if color_by == 'chapter':
        chapters = code_metadata['chapters']
        frequencies = np.array(code_metadata['frequencies'])

        log_freq = np.log1p(frequencies)
        min_size, max_size = 20, 300
        sizes = min_size + (max_size - min_size) * (log_freq - log_freq.min()) / (
                    log_freq.max() - log_freq.min() + 1e-8)

        chapter_freq = {}
        for ch, freq in zip(chapters, frequencies):
            chapter_freq[ch] = chapter_freq.get(ch, 0) + freq

        unique_chapters = sorted(set(chapters))
        colors = plt.cm.tab20(np.linspace(0, 1, len(unique_chapters)))
        chapter_to_color = {ch: colors[i] for i, ch in enumerate(unique_chapters)}

        for chapter in unique_chapters:
            mask = np.array([ch == chapter for ch in chapters])

            if chapter.startswith("OPS"):
                marker = 's'
            else:
                marker = 'o'

            total_freq = chapter_freq[chapter]
            label = f"{chapter} (n={total_freq})"

            ax.scatter(coords[mask, 0], coords[mask, 1],
                       c=[chapter_to_color[chapter]],
                       label=label, alpha=0.6, s=sizes[mask], marker=marker)

        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', ncol=2, markerscale=0.5)
        ax.set_title("Code Embeddings (TSNE) - Colored by Chapter\n(Circles=ICD-10, Squares=OPS, Size=Frequency)")

    elif color_by == 'frequency':
        frequencies = np.array(code_metadata['frequencies'])
        log_freq = np.log1p(frequencies)

        min_size, max_size = 20, 300
        sizes = min_size + (max_size - min_size) * (log_freq - log_freq.min()) / (
                    log_freq.max() - log_freq.min() + 1e-8)

        scatter = ax.scatter(coords[:, 0], coords[:, 1],
                             c=log_freq, cmap='viridis', alpha=0.6, s=sizes)
        plt.colorbar(scatter, ax=ax, label='log(frequency + 1)')
        ax.set_title("Code Embeddings (TSNE) - Colored by Frequency (Size=Frequency)")

    ax.set_xlabel("TSNE-1")
    ax.set_ylabel("TSNE-2")

    plt.tight_layout()
    save_path_png = output_dir / f"tsne_{color_by}.png"
    save_path_pdf = output_dir / f"tsne_{color_by}.pdf"
    plt.savefig(save_path_png, dpi=300, bbox_inches='tight')
    plt.savefig(save_path_pdf, format='pdf', bbox_inches='tight')
    plt.close()

    print(f"✓ Saved TSNE plot: {save_path_png} + PDF")
    return coords


def plot_umap_projection(embeddings, code_metadata, output_dir, color_by='chapter'):
    print(f"Computing UMAP projection (color by {color_by})...")

    reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=42)
    coords = reducer.fit_transform(embeddings)

    fig, ax = plt.subplots(figsize=(12, 10))

    if color_by == 'chapter':
        chapters = code_metadata['chapters']
        frequencies = np.array(code_metadata['frequencies'])

        log_freq = np.log1p(frequencies)
        min_size, max_size = 20, 300
        sizes = min_size + (max_size - min_size) * (log_freq - log_freq.min()) / (
                    log_freq.max() - log_freq.min() + 1e-8)

        chapter_freq = {}
        for ch, freq in zip(chapters, frequencies):
            chapter_freq[ch] = chapter_freq.get(ch, 0) + freq

        unique_chapters = sorted(set(chapters))
        colors = plt.cm.tab20(np.linspace(0, 1, len(unique_chapters)))
        chapter_to_color = {ch: colors[i] for i, ch in enumerate(unique_chapters)}

        for chapter in unique_chapters:
            mask = np.array([ch == chapter for ch in chapters])

            if chapter.startswith("OPS"):
                marker = 's'
            else:
                marker = 'o'

            total_freq = int(chapter_freq[chapter])
            label = f"{chapter} (n={total_freq})"

            ax.scatter(coords[mask, 0], coords[mask, 1],
                       c=[chapter_to_color[chapter]],
                       label=label, alpha=0.6, s=sizes[mask], marker=marker)

        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', ncol=2, markerscale=0.5)
        ax.set_title("Code Embeddings (UMAP) - Colored by Chapter\n(Circles=ICD-10, Squares=OPS, Size=Frequency)")

    elif color_by == 'frequency':
        frequencies = np.array(code_metadata['frequencies'])
        log_freq = np.log1p(frequencies)

        min_size, max_size = 20, 300
        sizes = min_size + (max_size - min_size) * (log_freq - log_freq.min()) / (
                    log_freq.max() - log_freq.min() + 1e-8)

        scatter = ax.scatter(coords[:, 0], coords[:, 1],
                             c=log_freq, cmap='viridis', alpha=0.6, s=sizes)
        plt.colorbar(scatter, ax=ax, label='log(frequency + 1)')
        ax.set_title("Code Embeddings (UMAP) - Colored by Frequency (Size=Frequency)")

    ax.set_xlabel("UMAP-1")
    ax.set_ylabel("UMAP-2")

    plt.tight_layout()
    save_path_png = output_dir / f"umap_{color_by}.png"
    save_path_pdf = output_dir / f"umap_{color_by}.pdf"
    plt.savefig(save_path_png, dpi=300, bbox_inches='tight')
    plt.savefig(save_path_pdf, format='pdf', bbox_inches='tight')
    plt.close()

    print(f"✓ Saved UMAP plot: {save_path_png} + PDF")
    return coords

def plot_similarity_heatmap(sim_matrix, code_names, output_dir, top_k=100):
    print(f"Plotting similarity heatmap (top {top_k} codes)...")

    sim_subset = sim_matrix[:top_k, :top_k]
    names_subset = code_names[:top_k]

    fig, ax = plt.subplots(figsize=(14, 12))

    sns.heatmap(sim_subset, cmap='coolwarm', center=0,
                xticklabels=names_subset, yticklabels=names_subset,
                cbar_kws={'label': 'Cosine Similarity'}, ax=ax)

    ax.set_title(f"Code Embedding Similarity (Top-{top_k} Codes)")
    plt.xticks(rotation=90, ha='right', fontsize=6)
    plt.yticks(rotation=0, fontsize=6)

    plt.tight_layout()
    save_path_png = output_dir / f"similarity_heatmap_top{top_k}.png"
    save_path_pdf = output_dir / f"similarity_heatmap_top{top_k}.pdf"
    plt.savefig(save_path_png, dpi=300, bbox_inches='tight')
    plt.savefig(save_path_pdf, format='pdf', bbox_inches='tight')
    plt.close()

    print(f"✓ Saved heatmap: {save_path_png} + PDF")


def analyze_code_neighborhoods(embeddings, code_names, code_metadata, output_dir, k=10):
    print(f"Analyzing code neighborhoods (k={k})...")

    sim_matrix = cosine_similarity(embeddings)

    neighborhoods = {}
    for i, code in enumerate(code_names):
        similarities = sim_matrix[i]
        top_indices = np.argsort(similarities)[::-1][1:k + 1]

        neighbors = [
            {
                'code': code_names[idx],
                'similarity': float(similarities[idx]),
                'frequency': code_metadata['frequencies'][idx],
                'chapter': code_metadata['chapters'][idx]
            }
            for idx in top_indices
        ]

        neighborhoods[code] = {
            'frequency': code_metadata['frequencies'][i],
            'chapter': code_metadata['chapters'][i],
            'neighbors': neighbors
        }

    save_path = output_dir / "code_neighborhoods.json"
    with open(save_path, 'w') as f:
        json.dump(neighborhoods, f, indent=2)

    print(f"✓ Saved neighborhoods: {save_path}")

    print("\n" + "=" * 70)
    print("EXAMPLE NEIGHBORHOODS (Top-5 Frequent Codes)")
    print("=" * 70)

    freq_sorted = sorted(enumerate(code_metadata['frequencies']),
                         key=lambda x: x[1], reverse=True)

    for i, (code_idx, freq) in enumerate(freq_sorted[:5]):
        code = code_names[code_idx]
        print(f"\n{i + 1}. {code} (freq={freq}, chapter={code_metadata['chapters'][code_idx]})")
        print("   Nearest neighbors:")
        for j, neighbor in enumerate(neighborhoods[code]['neighbors'][:5]):
            print(f"     {j + 1}. {neighbor['code']:15s} sim={neighbor['similarity']:.3f}  "
                  f"freq={neighbor['frequency']:4d}  ch={neighbor['chapter']}")

    print("\n" + "=" * 70)

    return neighborhoods


def perform_clustering(embeddings, code_metadata, output_dir, n_clusters=20):
    print(f"Performing K-means clustering (k={n_clusters})...")

    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    cluster_labels = kmeans.fit_predict(embeddings)

    cluster_info = []
    for cluster_id in range(n_clusters):
        mask = cluster_labels == cluster_id
        cluster_codes = [code_metadata['names'][i] for i, m in enumerate(mask) if m]
        cluster_freqs = [code_metadata['frequencies'][i] for i, m in enumerate(mask) if m]
        cluster_chapters = [code_metadata['chapters'][i] for i, m in enumerate(mask) if m]

        chapter_counts = defaultdict(int)
        for ch in cluster_chapters:
            chapter_counts[ch] += 1
        dominant_chapter = max(chapter_counts.items(), key=lambda x: x[1])[0]

        cluster_info.append({
            'cluster_id': cluster_id,
            'size': int(mask.sum()),
            'dominant_chapter': dominant_chapter,
            'mean_frequency': float(np.mean(cluster_freqs)),
            'example_codes': cluster_codes[:10]
        })

    save_path = output_dir / "cluster_analysis.json"
    with open(save_path, 'w') as f:
        json.dump(cluster_info, f, indent=2)

    print(f"✓ Saved cluster analysis: {save_path}")

    print("\n" + "=" * 70)
    print("CLUSTER SUMMARY")
    print("=" * 70)
    df = pd.DataFrame(cluster_info)
    print(df[['cluster_id', 'size', 'dominant_chapter', 'mean_frequency']])
    print("=" * 70)

    return cluster_labels, cluster_info


def run_code_embedding_analysis(model, dataset, device, output_dir='code_embedding_viz'):
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True, parents=True)

    print("\n" + "=" * 70)
    print("CODE EMBEDDING VISUALIZATION ANALYSIS")
    print("=" * 70 + "\n")

    embeddings, code_names, code_metadata = extract_code_embeddings(model, dataset)

    sim_matrix = compute_similarity_matrix(embeddings)

    tsne_coords_chapter = plot_tsne_projection(embeddings, code_metadata, output_dir,
                                               color_by='chapter')
    tsne_coords_freq = plot_tsne_projection(embeddings, code_metadata, output_dir,
                                            color_by='frequency')

    umap_coords_chapter = plot_umap_projection(embeddings, code_metadata, output_dir,
                                               color_by='chapter')
    umap_coords_freq = plot_umap_projection(embeddings, code_metadata, output_dir,
                                            color_by='frequency')

    plot_similarity_heatmap(sim_matrix, code_names, output_dir, top_k=100)

    neighborhoods = analyze_code_neighborhoods(embeddings, code_names, code_metadata,
                                               output_dir, k=10)

    cluster_labels, cluster_info = perform_clustering(embeddings, code_metadata,
                                                      output_dir, n_clusters=20)

    print("\n" + "=" * 70)
    print("ANALYSIS COMPLETE")
    print("=" * 70)
    print(f"\nResults saved to: {output_dir}/")
    print("\nGenerated files:")
    print("  - tsne_chapter.png")
    print("  - tsne_frequency.png")
    print("  - umap_chapter.png")
    print("  - umap_frequency.png")
    print("  - similarity_heatmap_top100.png")
    print("  - code_neighborhoods.json")
    print("  - cluster_analysis.json")
    print("=" * 70 + "\n")

    summary = {
        'num_codes': int(len(code_names)),
        'embedding_dim': int(embeddings.shape[1]),
        'similarity_matrix_shape': [int(sim_matrix.shape[0]), int(sim_matrix.shape[1])],
        'num_clusters': int(len(cluster_info)),
        'generated_files': [
            'tsne_chapter.png', 'tsne_chapter.pdf',
            'tsne_frequency.png', 'tsne_frequency.pdf',
            'umap_chapter.png', 'umap_chapter.pdf',
            'umap_frequency.png', 'umap_frequency.pdf',
            'similarity_heatmap_top100.png', 'similarity_heatmap_top100.pdf',
            'code_neighborhoods.json',
            'cluster_analysis.json',
        ],
    }

    summary_path = output_dir / "code_embedding_summary.json"
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)

    print(f"✓ Saved summary: {summary_path}")

    return {
        'embeddings': embeddings,
        'code_names': code_names,
        'code_metadata': code_metadata,
        'similarity_matrix': sim_matrix,
        'tsne_coords': tsne_coords_chapter,
        'umap_coords': umap_coords_chapter,
        'neighborhoods': neighborhoods,
        'cluster_labels': cluster_labels,
        'cluster_info': cluster_info,
        'output_dir': str(output_dir)
    }



def run_code_embedding_viz_interface(model, dataset, device, max_patients=None,
                                     output_dir='code_embedding_viz'):
    return run_code_embedding_analysis(model, dataset, device, output_dir=output_dir)



if __name__ == "__main__":
    import sys

    sys.path.append('..')

    from src.configurations.configurator import Configurator
    from src.utils.pyg_loader import HeteroJSONDataset
    from src.utils.generation_utils import analyze_dataset
    from src.nn_models.GVAE_paris_experi import VariationalGCNEncoder
    from src.nn_models.GVAE_paris_experi_retrieval import build_retrieval_model
    import json

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    checkpoint_dir = "checkpoints/loss_experi_sup_graph_gat_read"

    configurator = Configurator()
    config = configurator.get_config(
        "/Users/mibahn/PycharmProjects/graph-learning/src/configurations/sup_graph_gat_config.yaml",
        "sup_graph_gat_config.yaml"
    )
    main_context = configurator.get_main_context(None)

    import os
    data_meta = analyze_dataset(os.path.join(main_context['data_file_path'], "raw"))
    dataset = HeteroJSONDataset(
        root=main_context['data_file_path'],
        label_codes=main_context['icd_codes'],
        context_drop=main_context['context_drop'],
        super_node=False,
        embedding_type=main_context['embedding_type'],
        encounter_dicts=data_meta["patient_encounter_dict"],
        use_svd_embeddings=True,
        init_feature_dim=64
    )

    with open(f"{checkpoint_dir}/best_model_config.json") as f:
        model_cfg = json.load(f)

    encoder = VariationalGCNEncoder(
        model_cfg['in_channels'], model_cfg['latent_dim'],
        model_cfg['context_dim'], num_labels=model_cfg['classes']
    ).to(device)

    model = build_retrieval_model(
        encoder=encoder, in_channels=model_cfg['in_channels'],
        latent_dim=model_cfg['latent_dim'], classes=model_cfg['classes'],
        largest_encounter_size=model_cfg['largest_encounter_size'],
        id_to_label=dataset.id_to_labels_map,
        embedding_dim=768, temperature=0.07, retrieval_weight=100.0
    ).to(device)

    model.load_state_dict(torch.load(f"{checkpoint_dir}/best_model.pt", map_location=device))
    model.eval()

    results = run_code_embedding_analysis(model, dataset, device)
