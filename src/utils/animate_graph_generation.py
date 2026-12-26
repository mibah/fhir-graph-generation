import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import networkx as nx
import os
import torch


def create_generation_animation_for_patient(
    model,
    data_list,
    context,
    dataset,
    patient_idx=0,
    save_dir="plots"
):

    os.makedirs(save_dir, exist_ok=True)

    if patient_idx >= len(data_list):
        patient_idx = 0

    print(f"\n{'='*80}")
    print(f"GENERATING SEQUENCE FOR PATIENT {patient_idx}")
    print(f"{'='*80}\n")

    from src.utils.generation_utils import generate_graph_sequence_with_adjacency

    data = data_list[patient_idx]
    generated_seq = generate_graph_sequence_with_adjacency(
        model, data, context, random_sample=False, dataset=dataset
    )

    encounter_graphs = generated_seq[0] if isinstance(generated_seq[0], list) else generated_seq

    print(f"\nGot {len(encounter_graphs)} encounters")

    print("\nCollecting hazard values...")
    hazard_values = collect_hazard_during_generation(
        model, data, context, dataset, len(encounter_graphs), encounter_graphs
    )

    save_path = os.path.join(save_dir, f"patient_{patient_idx}_generation.gif")

    return animate_encounter_sequence(
        encounter_graphs, data, dataset, save_path, hazard_values
    )


def collect_hazard_during_generation(model, data, context, dataset, num_encounters_expected, encounter_graphs):

    model.eval()
    device = next(model.parameters()).device
    data = data.to(device)

    hazard_values = [0.0]

    with torch.no_grad():
        mu_q_pool, logstd_q_pool, _, _ = model.encoder(
            data.x, data.edge_index, data, data.batch, context, dataset
        )
        z_pool = model.reparametrize(mu_q_pool, logstd_q_pool)

        h_hazard = model.init_hazard_mlp(z_pool[0])
        h_struct = model.init_structure_mlp(z_pool[0])

        encounter_idx = 0

        while encounter_idx < num_encounters_expected + 5:
            p_end = model.compute_hazard(h_hazard, encounter_idx + 1)
            hazard_values.append(p_end.item())

            if encounter_idx >= num_encounters_expected:
                break

            if encounter_idx == 0:
                label_emb = torch.zeros(model.encoder.latent_dim, device=h_struct.device)
            else:
                if encounter_idx - 1 < len(encounter_graphs):
                    _, prev_node_types = encounter_graphs[encounter_idx - 1]
                    prev_label_vector = prev_node_types.float().to(device)
                    label_emb = model.label_embedding(prev_label_vector)
                else:
                    label_emb = torch.zeros(model.encoder.latent_dim, device=h_struct.device)

            x_node = model.decoder_step_token + label_emb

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

            encounter_idx += 1

    return hazard_values


def animate_encounter_sequence(encounter_graphs, data, dataset, save_path, hazard_values=None):

    meta_struct = get_graph_encounter_meta_data(data, dataset)
    type_to_color = meta_struct["type_to_color"]
    id_to_labels_map = meta_struct["id_to_labels_map"]
    id_to_labels_map_with_types = meta_struct["id_to_labels_map_with_types"]

    print(f"Animating {len(encounter_graphs)} encounters...")

    frames = []
    history = {'encounter_idx': [], 'num_nodes': [], 'num_edges': [], 'hazard': []}

    for frame_idx in range(len(encounter_graphs) + 1):
        G_cumulative = nx.Graph()
        node_offset = 0

        for enc_idx in range(frame_idx):
            edges, node_types = encounter_graphs[enc_idx]

            non_zeroes_indexes = torch.nonzero(node_types)
            num_nodes = len(non_zeroes_indexes)

            G_cumulative.add_node(node_offset, node_type='Encounter')

            for nnz_cnt, nnz_entry in enumerate(non_zeroes_indexes, start=1):
                present_label_indicator = nnz_entry.item()
                remapped_label = id_to_labels_map.get(present_label_indicator, "Unknown")
                node_type_label = id_to_labels_map_with_types.get(remapped_label, "Unknown")
                G_cumulative.add_node(node_offset + nnz_cnt, node_type=node_type_label)

            for succ_idx in range(1, num_nodes + 1):
                G_cumulative.add_edge(node_offset, node_offset + succ_idx)

            node_offset += num_nodes + 1

        frames.append({
            'G': G_cumulative.copy(),
            'encounter_idx': frame_idx,
            'num_nodes': G_cumulative.number_of_nodes(),
            'num_edges': G_cumulative.number_of_edges(),
            'hazard': hazard_values[frame_idx] if hazard_values and frame_idx < len(hazard_values) else 0.0
        })

        history['encounter_idx'].append(frame_idx)
        history['num_nodes'].append(G_cumulative.number_of_nodes())
        history['num_edges'].append(G_cumulative.number_of_edges())
        history['hazard'].append(hazard_values[frame_idx] if hazard_values and frame_idx < len(hazard_values) else 0.0)

    if frames:
        final_G = frames[-1]['G']
        pos = nx.spring_layout(final_G, seed=42, k=0.5, iterations=50)
    else:
        pos = {}

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    def update(frame_idx):
        axes[0].clear()
        axes[1].clear()

        if frame_idx >= len(frames):
            frame_idx = len(frames) - 1
        if frame_idx < 0:
            frame_idx = 0

        frame = frames[frame_idx]
        G = frame['G']

        if G.number_of_nodes() > 0:
            colors = []
            for n in G.nodes():
                node_type = G.nodes[n].get('node_type', '')
                if node_type == 'Encounter':
                    colors.append('red')
                else:
                    colors.append(type_to_color.get(node_type, 'gray'))

            current_pos = {n: pos[n] for n in G.nodes() if n in pos}

            nx.draw_networkx_edges(G, current_pos, ax=axes[0], edge_color='gray', width=2, alpha=0.6)
            nx.draw_networkx_nodes(G, current_pos, ax=axes[0], node_color=colors, node_size=400, alpha=0.9)

            enc_nodes = [n for n in G.nodes() if G.nodes[n].get('node_type') == 'Encounter']
            enc_labels = {n: f"E{i}" for i, n in enumerate(enc_nodes)}
            nx.draw_networkx_labels(G, current_pos, enc_labels, ax=axes[0],
                                   font_size=10, font_weight='bold', font_color='white')

        axes[0].set_title(f'Generated Trajectory (Encounter {frame["encounter_idx"]}/{len(encounter_graphs)})',
                         fontsize=14, fontweight='bold')
        axes[0].axis('off')

        unique_types = set(G.nodes[n].get('node_type', '') for n in G.nodes())
        legend_elements = []
        for node_type in sorted(unique_types):
            color = 'red' if node_type == 'Encounter' else type_to_color.get(node_type, 'gray')
            legend_elements.append(
                plt.Line2D([0], [0], marker='o', color='w',
                          markerfacecolor=color, markersize=10, label=node_type)
            )
        if legend_elements:
            axes[0].legend(handles=legend_elements, loc='upper right', fontsize=9)

        current_frame = frame_idx + 1
        axes[1].plot(history['encounter_idx'][:current_frame],
                    history['num_nodes'][:current_frame],
                    'b-o', label='Nodes', linewidth=2, markersize=6)
        axes[1].plot(history['encounter_idx'][:current_frame],
                    history['num_edges'][:current_frame],
                    'g-s', label='Edges', linewidth=2, markersize=6)

        ax2 = axes[1].twinx()
        if hazard_values:
            ax2.plot(history['encounter_idx'][:current_frame],
                    history['hazard'][:current_frame],
                    'r-^', label='P(END)', linewidth=2, markersize=6, alpha=0.7)
            ax2.axhline(y=0.5, color='red', linestyle='--', alpha=0.3, label='Threshold')
            ax2.set_ylabel('P(END)', fontsize=12, fontweight='bold', color='red')
            ax2.set_ylim(0, 1.0)
            ax2.tick_params(axis='y', labelcolor='red')

        axes[1].set_xlabel('Encounter', fontsize=12, fontweight='bold')
        axes[1].set_ylabel('Count', fontsize=12, fontweight='bold', color='blue')
        axes[1].set_title('Metrics (P(END) sampled stochastically)', fontsize=14, fontweight='bold')
        axes[1].set_xlim(0, max(10, len(encounter_graphs)))
        axes[1].set_ylim(0, max(history['num_nodes']) * 1.1 if history['num_nodes'] else 10)
        axes[1].grid(True, alpha=0.3)
        axes[1].tick_params(axis='y', labelcolor='blue')

        lines1, labels1 = axes[1].get_legend_handles_labels()
        if hazard_values:
            lines2, labels2 = ax2.get_legend_handles_labels()
            axes[1].legend(lines1 + lines2, labels1 + labels2, loc='upper left', fontsize=10)
        else:
            axes[1].legend(loc='upper left', fontsize=10)

        info_text = f'Encounter: {frame["encounter_idx"]}/{len(encounter_graphs)}\nNodes: {frame["num_nodes"]}\nEdges: {frame["num_edges"]}'
        if hazard_values and frame["encounter_idx"] < len(hazard_values):
            info_text += f'\nP(END): {frame["hazard"]:.3f}'

        box_color = 'lightyellow'
        if hazard_values and frame["encounter_idx"] < len(hazard_values):
            box_color = 'lightcoral' if frame["hazard"] > 0.5 else 'lightyellow'

        axes[1].text(0.98, 0.02, info_text, transform=axes[1].transAxes,
                    fontsize=10, va='bottom', ha='right',
                    bbox=dict(boxstyle='round', facecolor=box_color, alpha=0.8))

    anim = FuncAnimation(fig, update, frames=len(frames) + 5, interval=500, repeat=True)

    plt.tight_layout()

    print(f"Saving to {save_path}...")
    anim.save(save_path, writer='pillow', fps=2, dpi=100)

    static_path = save_path.replace('.gif', '_final.png')
    update(len(frames) - 1)
    plt.savefig(static_path, dpi=150, bbox_inches='tight')

    plt.close()

    print(f"Done! Saved:\n  {save_path}\n  {static_path}")

    return anim, frames


def get_graph_encounter_meta_data(data, dataset):
    if "meta_id" in data:
        graph_idx = data.meta_id
        meta = dataset.meta
        graph_meta_data = meta[int(graph_idx.item())]

        id_to_labels_map = dataset.id_to_labels_map
        id_to_labels_map_with_types = dataset.id_to_labels_map_with_types
        node_type_mapping = dataset.node_type_mapping

        unique_types = list(set(node_type_mapping.keys()))
        cmap = plt.cm.get_cmap("tab20", len(unique_types))
        type_to_color = {t: cmap(i) for i, t in enumerate(unique_types)}

        return {
            "type_to_color": type_to_color,
            "id_to_labels_map": id_to_labels_map,
            "id_to_labels_map_with_types": id_to_labels_map_with_types
        }

    return {}
