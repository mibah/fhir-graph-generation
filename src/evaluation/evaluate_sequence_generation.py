import sys
import os
import json
import copy
import warnings
from collections import Counter, defaultdict
from itertools import combinations

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

from tqdm import tqdm
from torch_geometric.utils import subgraph

warnings.filterwarnings("ignore")

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, '../..'))
sys.path.append(project_root)

from src.utils.pyg_loader import HeteroJSONDataset



IGNORE_LABELS = {"None", "Encounter", "End"}


def sigmoid_np(x):
    return 1.0 / (1.0 + np.exp(-x))


def safe_mean(values):
    vals = [v for v in values if v is not None and not np.isnan(v)]
    return float(np.mean(vals)) if len(vals) > 0 else np.nan


def save_json(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def save_png_pdf(fig, png_path):
    fig.savefig(png_path, dpi=150, bbox_inches="tight")
    fig.savefig(png_path.replace(".png", ".pdf"), bbox_inches="tight")
    print(f"✓ Saved plot: {png_path}")



def get_ordered_encounter_keys(meta):
    return [k for k, _ in sorted(meta["encounter_time_dict"].items(), key=lambda kv: kv[1])]


def get_label_maps(meta, dataset=None):
    id_to_labels_map = meta.get("id_to_labels_map", None)

    if id_to_labels_map is None and dataset is not None:
        id_to_labels_map = getattr(dataset, "id_to_labels_map", None)

    if id_to_labels_map is None:
        raise ValueError(
            "id_to_labels_map is missing. "
            "Run dataset.construct_all_codes_y(...) before sequence evaluation, "
            "or ensure dataset.id_to_labels_map is populated."
        )

    id_to_labels_map_norm = {}
    for k, v in id_to_labels_map.items():
        id_to_labels_map_norm[int(k)] = v

    labels_to_id_map_norm = {v: k for k, v in id_to_labels_map_norm.items()}
    return id_to_labels_map_norm, labels_to_id_map_norm

def label_vector_to_codes(label_vec, id_to_labels_map):
    idx = torch.nonzero(label_vec > 0, as_tuple=False).squeeze(-1).tolist()
    codes = []
    for i in idx:
        code = id_to_labels_map.get(int(i), None)
        if code is not None and code not in IGNORE_LABELS:
            codes.append(code)
    return sorted(set(codes))


def get_patient_true_sequence(meta, dataset=None):
    encounter_keys = get_ordered_encounter_keys(meta)
    id_to_labels_map, _ = get_label_maps(meta, dataset=dataset)

    label_dict = meta["y_hat_batch_all_encs"]
    label_vectors = [label_dict[k].clone().float() for k in encounter_keys]
    code_sets = [label_vector_to_codes(label_dict[k], id_to_labels_map) for k in encounter_keys]

    return encounter_keys, label_vectors, code_sets


def get_primary_chapter(codes):
    counter = Counter()
    for c in codes:
        if isinstance(c, str) and len(c) > 0:
            counter[c[0]] += 1
    return counter.most_common(1)[0][0] if counter else "Unknown"


def chapters_from_codes(codes):
    return sorted(set(c[0] for c in codes if isinstance(c, str) and len(c) > 0))



def build_prefix_meta(meta, prefix_n_encounters):
    encounter_keys = get_ordered_encounter_keys(meta)
    kept_keys = encounter_keys[:prefix_n_encounters]

    old_to_new = {}
    kept_old_nodes = []
    new_encounter_to_nodes_idx = {}
    new_node_code_list = []

    for enc_key in kept_keys:
        tuples_old = meta["encounter_to_nodes_idx"].get(enc_key, [])
        new_tuples = []

        for item in tuples_old:
            old_idx = item[0] if isinstance(item, (tuple, list)) else item
            rest = item[1:] if isinstance(item, (tuple, list)) else []

            if old_idx not in old_to_new:
                old_to_new[old_idx] = len(kept_old_nodes)
                kept_old_nodes.append(old_idx)
                new_node_code_list.append(meta["node_code_list"][old_idx])

            new_idx = old_to_new[old_idx]
            if len(rest) > 0:
                new_tuples.append((new_idx, *rest))
            else:
                new_tuples.append((new_idx,))

        new_encounter_to_nodes_idx[enc_key] = new_tuples

    try:
        old_end_idx = meta["node_code_list"].index("End")
        if old_end_idx not in old_to_new:
            old_to_new[old_end_idx] = len(kept_old_nodes)
            kept_old_nodes.append(old_end_idx)
            new_node_code_list.append("End")
    except ValueError:
        pass

    new_meta = copy.deepcopy(meta)
    new_meta["encounter_to_nodes_idx"] = new_encounter_to_nodes_idx
    new_meta["encounter_time_dict"] = {k: meta["encounter_time_dict"][k] for k in kept_keys}
    new_meta["node_code_list"] = new_node_code_list
    new_meta["_kept_old_nodes"] = kept_old_nodes

    return new_meta


def build_prefix_data(data, prefix_meta):
    kept_old_nodes = prefix_meta["_kept_old_nodes"]
    node_idx = torch.tensor(kept_old_nodes, dtype=torch.long)

    x_new = data.x[node_idx]
    edge_index_new, _ = subgraph(
        subset=node_idx,
        edge_index=data.edge_index,
        relabel_nodes=True
    )

    data_prefix = copy.copy(data)
    data_prefix.x = x_new
    data_prefix.edge_index = edge_index_new

    if hasattr(data, "y") and data.y is not None:
        data_prefix.y = data.y[node_idx]

    if hasattr(data, "y_hat") and data.y_hat is not None:
        data_prefix.y_hat = data.y_hat[node_idx]

    if hasattr(data, "y_hat_latest") and data.y_hat_latest is not None:
        data_prefix.y_hat_latest = data.y_hat_latest[node_idx]

    if hasattr(data, "meta_id"):
        data_prefix.meta_id = data.meta_id

    return data_prefix



def encode_node_embeddings(model, data_prefix, device):
    encoder = model.encoder
    data_prefix = data_prefix.to(device)
    x = data_prefix.x
    edge_index = data_prefix.edge_index

    if getattr(encoder, "successor_type_embedding", None) is not None and hasattr(data_prefix, "y_hat"):
        indices = data_prefix.y_hat.squeeze(-1)
        indices = indices.clamp(min=0, max=encoder.successor_type_embedding.num_embeddings - 1)
        x = encoder.successor_type_embedding(indices)

    x = encoder.gat1(x, edge_index).relu()
    x = encoder.bn1(x)
    x = encoder.gat2(x, edge_index).relu()
    x = encoder.bn2(x)

    return x


def compute_prefix_patient_embedding(model, dataset, patient_idx, data_prefix, prefix_meta, device):
    encoder = model.encoder

    with torch.no_grad():
        data_prefix = data_prefix.to(device)
        x_emb = encode_node_embeddings(model, data_prefix, device)

        encounter_to_nodes_idx = prefix_meta["encounter_to_nodes_idx"]
        encounter_time_dict = prefix_meta["encounter_time_dict"]
        encounter_order = [k for k, _ in sorted(encounter_time_dict.items(), key=lambda kv: kv[1])]

        encounter_embeds = []
        enc_idx_over_time = 0

        for enc_key in encounter_order:
            node_idx_tuples = encounter_to_nodes_idx.get(enc_key, [])
            pooled_nodes = []

            for item in node_idx_tuples:
                node_idx = item[0] if isinstance(item, (tuple, list)) else item
                pooled_nodes.append(x_emb[node_idx])

            if len(pooled_nodes) > 0:
                node_stack = torch.stack(pooled_nodes, dim=0)
                mv = encoder.encounter_att_pool(node_stack)

                mv_input = mv.unsqueeze(0).unsqueeze(0)
                enc_idx_wrapped = enc_idx_over_time % encoder.encounter_embedding.num_embeddings
                xv = encoder.encounter_embedding(torch.tensor([enc_idx_wrapped], device=device))
                h0 = xv.unsqueeze(0)

                _, hv = encoder.encounter_gru_encoder(mv_input, h0)
                encounter_embeds.append(hv.squeeze(0).squeeze(0))
                enc_idx_over_time += 1

        if hasattr(data_prefix, "y") and data_prefix.y is not None and hasattr(encoder, "NODE_TYPE_END"):
            end_mask = (data_prefix.y == encoder.NODE_TYPE_END)
            if end_mask.any():
                end_idx = torch.nonzero(end_mask, as_tuple=False)[0].item()
                h_end = x_emb[end_idx]

                mv_input = h_end.unsqueeze(0).unsqueeze(0)
                enc_idx_wrapped = enc_idx_over_time % encoder.encounter_embedding.num_embeddings
                xv = encoder.encounter_embedding(torch.tensor([enc_idx_wrapped], device=device))
                h0 = xv.unsqueeze(0)

                _, hv = encoder.encounter_gru_encoder(mv_input, h0)
                encounter_embeds.append(hv.squeeze(0).squeeze(0))

        if len(encounter_embeds) == 0:
            raise RuntimeError(f"No encounter embeddings for patient_idx={patient_idx}")

        encounter_seq = torch.stack(encounter_embeds).unsqueeze(0)
        _, h_last = encoder.encounter_gru_encoder(encounter_seq)
        x_pooled = h_last.squeeze(0).squeeze(0).unsqueeze(0)

        if hasattr(encoder, "global_bn"):
            x_pooled = encoder.global_bn(x_pooled)

        mu_pooled = encoder.readout_mu_encoder(x_pooled)
        logstd_pooled = encoder.readout_logstd_encoder(x_pooled)
        logstd_pooled = torch.clamp(logstd_pooled, min=-5, max=2)

        z_pool = model.reparametrize(mu_pooled, logstd_pooled)[0]

    return z_pool



def require_decoder_api(model):
    required = [
        "init_structure_mlp",
        "label_embedding",
        "structure_gru",
        "structure_gru_norm",
        "decoder_step_token",
    ]
    missing = [name for name in required if not hasattr(model, name)]
    if len(missing) > 0:
        raise AttributeError(
            f"Model is missing decoder API required for sequence generation evaluation: {missing}"
        )

    if not (
        hasattr(model, "query_generator")
        or hasattr(model, "label_mlp")
        or hasattr(model, "feature_decoder")
    ):
        raise AttributeError(
            "Model has neither retrieval head nor dense successor head "
            "(expected query_generator, label_mlp, or feature_decoder)."
        )
def predict_successor_probs(model, h_struct, z_patient, retrieval_topk=15):
    if hasattr(model, "query_generator") and hasattr(model, "code_memory"):
        first_layer = model.query_generator.mlp[0]
        expected_input_dim = first_layer.in_features
        h_struct_dim = h_struct.shape[-1]

        if expected_input_dim == h_struct_dim:
            query_input = h_struct
        else:
            query_input = torch.cat([h_struct, z_patient], dim=-1)

        query = model.query_generator(query_input)
        code_embeddings = model.code_memory()
        similarities = (query @ code_embeddings.t()).squeeze()

        k = min(retrieval_topk, similarities.numel())
        topk_scores, topk_indices = similarities.topk(k)

        probs = torch.zeros_like(similarities)
        probs[topk_indices] = torch.sigmoid(topk_scores)

        return probs, "retrieval"

    if hasattr(model, "label_mlp"):
        first_layer = model.label_mlp[0]
        expected_input_dim = first_layer.in_features
        h_struct_dim = h_struct.shape[-1]
        z_dim = z_patient.shape[-1]

        if expected_input_dim == h_struct_dim:
            successor_input = h_struct
        elif expected_input_dim == h_struct_dim + z_dim:
            successor_input = torch.cat([h_struct, z_patient], dim=-1)
        else:
            raise ValueError(
                f"Cannot match label_mlp input dim. "
                f"Expected {expected_input_dim}, got h_struct={h_struct_dim}, z={z_dim}."
            )

        pred_logits = model.label_mlp(successor_input)
        probs = torch.sigmoid(pred_logits).squeeze()
        return probs, "dense_label_mlp"

    if hasattr(model, "feature_decoder"):
        pred_logits = model.feature_decoder(h_struct)
        probs = torch.sigmoid(pred_logits).squeeze()
        return probs, "feature_decoder"

    raise AttributeError("No valid successor prediction head found.")

def predict_stop_probability(model, h_struct, h_hazard=None, step_idx=None):
    if (
        h_hazard is not None
        and hasattr(model, "compute_hazard")
    ):
        p_stop = model.compute_hazard(h_hazard, step_idx + 1)
        return p_stop, "hazard"

    if hasattr(model, "node_type_mlp"):
        node_type_logits = model.node_type_mlp(h_struct)
        node_type_probs = torch.softmax(node_type_logits, dim=-1)
        p_stop = node_type_probs[1]
        return p_stop, "node_type"

    p_stop = torch.tensor(0.0, device=h_struct.device)
    return p_stop, "none"

def topk_codes_from_probs(probs, id_to_labels_map, k):
    probs = probs.detach().cpu()
    idx = torch.topk(probs, k=min(k, probs.numel())).indices.tolist()
    codes = []
    for i in idx:
        c = id_to_labels_map.get(int(i), None)
        if c is not None and c not in IGNORE_LABELS:
            codes.append(c)
    return sorted(set(codes))

def sample_binary_from_probs(probs, mode="sampling", threshold=0.5, topk=10):
    probs = probs.detach().clone()

    if mode == "greedy_threshold":
        out = (probs >= threshold).float()

    elif mode == "topk":
        out = torch.zeros_like(probs)
        k = min(topk, probs.numel())
        idx = torch.topk(probs, k=k).indices
        out[idx] = 1.0

    elif mode == "sampling":
        out = torch.bernoulli(probs)

    else:
        raise ValueError(f"Unknown generation_mode: {mode}")

    return out


def predict_next_probs_from_prefix(model, z_pool_prefix, prefix_label_vectors, retrieval_topk=15):
    device = z_pool_prefix.device

    h_struct = model.init_structure_mlp(z_pool_prefix)

    use_hazard = (
        hasattr(model, "init_hazard_mlp")
        and hasattr(model, "compute_hazard")
        and hasattr(model, "hazard_gru")
        and hasattr(model, "hazard_gru_norm")
    )

    if use_hazard:
        h_hazard = model.init_hazard_mlp(z_pool_prefix)
    else:
        h_hazard = None

    num_prefix = len(prefix_label_vectors)

    next_probs = None
    next_p_end = None

    for step_idx in range(num_prefix + 1):
        p_end, stop_head_mode = predict_stop_probability(
            model=model,
            h_struct=h_struct,
            h_hazard=h_hazard,
            step_idx=step_idx,
        )

        if step_idx == 0:
            label_emb = torch.zeros(model.encoder.latent_dim, device=device)
        else:
            prev_label_vec = prefix_label_vectors[step_idx - 1].to(device).float()
            label_emb = model.label_embedding(prev_label_vec)

        z_patient = z_pool_prefix.squeeze()
        x_node = model.decoder_step_token + label_emb + z_patient

        h_struct_new, _ = model.structure_gru(
            x_node.unsqueeze(0).unsqueeze(0),
            h_struct.unsqueeze(0).unsqueeze(0)
        )
        h_struct = model.structure_gru_norm(h_struct_new).squeeze(0).squeeze(0)

        if hasattr(model, "skip_connections") and model.skip_connections:
            if step_idx % getattr(model, "skip_interval", 1) == 0 and step_idx > 0:
                h_struct = h_struct + getattr(model, "skip_weight", 1.0) * z_patient

        if use_hazard:
            h_hazard_new, _ = model.hazard_gru(
                x_node.unsqueeze(0).unsqueeze(0),
                h_hazard.unsqueeze(0).unsqueeze(0)
            )
            h_hazard = model.hazard_gru_norm(h_hazard_new).squeeze(0).squeeze(0)

        probs, mode = predict_successor_probs(
            model=model,
            h_struct=h_struct,
            z_patient=z_patient,
            retrieval_topk=retrieval_topk,
        )

        if step_idx == num_prefix:
            next_probs = probs
            next_p_end = float(p_end.detach().cpu())

    return next_probs, next_p_end
def generate_future_sequence(
    model,
    z_pool_prefix,
    prefix_label_vectors,
    max_future_steps,
    generation_mode="sampling",
    threshold=0.5,
    topk=10,
    stop_mode="sampling",
    retrieval_topk=15,
):
    device = z_pool_prefix.device

    h_struct = model.init_structure_mlp(z_pool_prefix)

    use_hazard = (
        hasattr(model, "init_hazard_mlp")
        and hasattr(model, "compute_hazard")
        and hasattr(model, "hazard_gru")
        and hasattr(model, "hazard_gru_norm")
    )

    if use_hazard:
        h_hazard = model.init_hazard_mlp(z_pool_prefix)
    else:
        h_hazard = None

    for step_idx in range(len(prefix_label_vectors)):
        p_end, stop_head_mode = predict_stop_probability(
            model=model,
            h_struct=h_struct,
            h_hazard=h_hazard,
            step_idx=step_idx,
        )

        if step_idx == 0:
            label_emb = torch.zeros(model.encoder.latent_dim, device=device)
        else:
            prev_label_vec = prefix_label_vectors[step_idx - 1].to(device).float()
            label_emb = model.label_embedding(prev_label_vec)

        z_patient = z_pool_prefix.squeeze()
        x_node = model.decoder_step_token + label_emb + z_patient

        h_struct_new, _ = model.structure_gru(
            x_node.unsqueeze(0).unsqueeze(0),
            h_struct.unsqueeze(0).unsqueeze(0)
        )
        h_struct = model.structure_gru_norm(h_struct_new).squeeze(0).squeeze(0)

        if hasattr(model, "skip_connections") and model.skip_connections:
            if step_idx % getattr(model, "skip_interval", 1) == 0 and step_idx > 0:
                h_struct = h_struct + getattr(model, "skip_weight", 1.0) * z_patient

        if use_hazard:
            h_hazard_new, _ = model.hazard_gru(
                x_node.unsqueeze(0).unsqueeze(0),
                h_hazard.unsqueeze(0).unsqueeze(0)
            )
            h_hazard = model.hazard_gru_norm(h_hazard_new).squeeze(0).squeeze(0)

    if len(prefix_label_vectors) > 0:
        prev_label_vec = prefix_label_vectors[-1].to(device).float()
    else:
        prev_label_vec = None

    generated_label_vectors = []
    generated_probs = []
    generated_p_end = []

    for gen_step in range(max_future_steps):
        p_end, stop_head_mode = predict_stop_probability(
            model=model,
            h_struct=h_struct,
            h_hazard=h_hazard,
            step_idx=len(prefix_label_vectors) + gen_step,
        )

        p_end_val = float(p_end.detach().cpu())
        generated_p_end.append(p_end_val)

        if stop_mode == "greedy":
            stop_now = p_end_val >= 0.5
        elif stop_mode == "sampling":
            stop_now = (torch.rand(1, device=device).item() < p_end_val)
        else:
            raise ValueError(f"Unknown stop_mode: {stop_mode}")

        if stop_now and gen_step > 0:
            break

        if prev_label_vec is None:
            label_emb = torch.zeros(model.encoder.latent_dim, device=device)
        else:
            label_emb = model.label_embedding(prev_label_vec)

        z_patient = z_pool_prefix.squeeze()
        x_node = model.decoder_step_token + label_emb + z_patient

        h_struct_new, _ = model.structure_gru(
            x_node.unsqueeze(0).unsqueeze(0),
            h_struct.unsqueeze(0).unsqueeze(0)
        )
        h_struct = model.structure_gru_norm(h_struct_new).squeeze(0).squeeze(0)

        if hasattr(model, "skip_connections") and model.skip_connections:
            if gen_step % getattr(model, "skip_interval", 1) == 0 and gen_step > 0:
                h_struct = h_struct + getattr(model, "skip_weight", 1.0) * z_patient

        if use_hazard:
            h_hazard_new, _ = model.hazard_gru(
                x_node.unsqueeze(0).unsqueeze(0),
                h_hazard.unsqueeze(0).unsqueeze(0)
            )
            h_hazard = model.hazard_gru_norm(h_hazard_new).squeeze(0).squeeze(0)

        probs, pred_mode = predict_successor_probs(
            model=model,
            h_struct=h_struct,
            z_patient=z_patient,
            retrieval_topk=max(15, topk),
        )

        sampled_vec = sample_binary_from_probs(
            probs,
            mode=generation_mode,
            threshold=threshold,
            topk=topk,
        )

        if sampled_vec.sum().item() == 0:
            idx = torch.argmax(probs)
            sampled_vec[idx] = 1.0

        generated_label_vectors.append(sampled_vec.detach().cpu())
        generated_probs.append(probs.detach().cpu())
        prev_label_vec = sampled_vec.detach().float().to(device)

    return {
        "generated_label_vectors": generated_label_vectors,
        "generated_probs": generated_probs,
        "generated_p_end": generated_p_end,
    }


def build_generation_tasks(dataset, max_patients=None, prefix_strategy="half", min_future_len=1):
    tasks = []

    n_patients = len(dataset) if max_patients is None else min(len(dataset), max_patients)

    for patient_idx in range(n_patients):
        data = dataset[patient_idx]
        meta = dataset.meta[data.meta_id.item()]
        encounter_keys, label_vectors, code_sets = get_patient_true_sequence(meta, dataset=dataset)

        n_enc = len(encounter_keys)
        if n_enc < 2:
            continue

        if prefix_strategy == "last":
            prefix_n = n_enc - 1
        elif prefix_strategy == "half":
            prefix_n = max(1, n_enc // 2)
        elif prefix_strategy == "70pct":
            prefix_n = max(1, int(np.floor(0.7 * n_enc)))
            if prefix_n >= n_enc:
                prefix_n = n_enc - 1
        else:
            raise ValueError(f"Unknown prefix_strategy: {prefix_strategy}")

        future_len = n_enc - prefix_n
        if future_len < min_future_len:
            continue

        tasks.append({
            "patient_idx": patient_idx,
            "meta_id": int(data.meta_id.item()),
            "prefix_n": prefix_n,
            "future_len": future_len,
            "encounter_keys": encounter_keys,
            "label_vectors": label_vectors,
            "code_sets": code_sets,
        })

    return tasks




def recall_at_k(true_codes, pred_codes):
    true_set = set(true_codes)
    if len(true_set) == 0:
        return np.nan
    return len(true_set.intersection(pred_codes)) / len(true_set)


def precision_at_k(true_codes, pred_codes):
    pred_set = set(pred_codes)
    if len(pred_set) == 0:
        return np.nan
    return len(set(true_codes).intersection(pred_set)) / len(pred_set)


def jaccard(true_codes, pred_codes):
    a = set(true_codes)
    b = set(pred_codes)
    union = a.union(b)
    if len(union) == 0:
        return np.nan
    return len(a.intersection(b)) / len(union)


def recurrent_and_novel(true_codes, history_codes):
    hist = set(history_codes)
    recurrent = sorted(set(c for c in true_codes if c in hist))
    novel = sorted(set(c for c in true_codes if c not in hist))
    return recurrent, novel


def chapter_overlap(true_codes, pred_codes):
    a = set(chapters_from_codes(true_codes))
    b = set(chapters_from_codes(pred_codes))
    if len(a) == 0:
        return np.nan
    return len(a.intersection(b)) / len(a)


def primary_chapter_acc(true_codes, pred_codes):
    if len(true_codes) == 0 or len(pred_codes) == 0:
        return np.nan
    return float(get_primary_chapter(true_codes) == get_primary_chapter(pred_codes))


def cooccurrence_plausibility(codes, pair_counter):
    codes = sorted(set(codes))
    pairs = list(combinations(codes, 2))
    if len(pairs) == 0:
        return np.nan

    seen = 0
    for a, b in pairs:
        key = (a, b) if (a, b) in pair_counter else (b, a)
        if pair_counter.get(key, 0) > 0:
            seen += 1
    return seen / len(pairs)


def sequence_union_jaccard(true_seq_codes, gen_seq_codes):
    true_union = sorted(set(c for step in true_seq_codes for c in step))
    gen_union = sorted(set(c for step in gen_seq_codes for c in step))
    return jaccard(true_union, gen_union)


def mean_step_jaccard(true_seq_codes, gen_seq_codes):
    n = min(len(true_seq_codes), len(gen_seq_codes))
    if n == 0:
        return np.nan
    vals = [jaccard(true_seq_codes[t], gen_seq_codes[t]) for t in range(n)]
    return safe_mean(vals)


def recurrence_rate(sequence_codes):
    seen = set()
    total = 0
    recurrent = 0
    for step_codes in sequence_codes:
        for c in step_codes:
            total += 1
            if c in seen:
                recurrent += 1
        seen.update(step_codes)
    return recurrent / total if total > 0 else np.nan


def build_chapter_transition_counter(sequence_codes):
    transitions = Counter()
    seq_chapters = [chapters_from_codes(step) for step in sequence_codes]
    for i in range(len(seq_chapters) - 1):
        src = seq_chapters[i]
        dst = seq_chapters[i + 1]
        for a in src:
            for b in dst:
                transitions[(a, b)] += 1
    return transitions


def chapter_transition_l1(true_seq_codes, gen_seq_codes):
    true_ctr = build_chapter_transition_counter(true_seq_codes)
    gen_ctr = build_chapter_transition_counter(gen_seq_codes)

    keys = sorted(set(true_ctr.keys()).union(gen_ctr.keys()))
    if len(keys) == 0:
        return np.nan

    true_total = sum(true_ctr.values())
    gen_total = sum(gen_ctr.values())
    if true_total == 0 or gen_total == 0:
        return np.nan

    dist = 0.0
    for k in keys:
        pt = true_ctr.get(k, 0) / true_total
        pg = gen_ctr.get(k, 0) / gen_total
        dist += abs(pt - pg)

    return dist



def build_reference_pair_counter(dataset, tasks):
    pair_counter = Counter()
    for task in tasks:
        for codes in task["code_sets"]:
            codes = sorted(set(c for c in codes if c not in IGNORE_LABELS))
            for a, b in combinations(codes, 2):
                pair_counter[(a, b)] += 1
    return pair_counter



def evaluate_sequence_generation_interface(
    model,
    dataset,
    device,
    max_patients=None,
    output_dir="sequence_generation_results",
    model_name="Model",
    prefix_strategy="70pct",
    generation_mode="sampling",
    stop_mode="sampling",
    threshold=0.5,
    generation_topk=10,
    next_topk_values=(5, 10),
    random_state=42,
):
    require_decoder_api(model)

    print("\n" + "=" * 70)
    print("SEQUENCE GENERATION EVALUATION")
    print("=" * 70 + "\n")
    print(f"Model: {model_name}")
    print(f"Prefix strategy: {prefix_strategy}")
    print(f"Generation mode: {generation_mode}")
    print(f"Stop mode: {stop_mode}")
    print(f"Generation top-k: {generation_topk}")
    print(f"Next-step top-k values: {next_topk_values}\n")

    torch.manual_seed(random_state)
    np.random.seed(random_state)

    os.makedirs(output_dir, exist_ok=True)

    tasks = build_generation_tasks(
        dataset,
        max_patients=max_patients,
        prefix_strategy=prefix_strategy,
        min_future_len=1,
    )
    print(f"✓ Tasks: {len(tasks)}")

    pair_counter = build_reference_pair_counter(dataset, tasks)

    per_case_rows = []
    generated_sequences_json = []

    for task in tqdm(tasks, desc="Generating sequences"):
        patient_idx = task["patient_idx"]
        prefix_n = task["prefix_n"]
        future_len = task["future_len"]

        data = dataset[patient_idx]
        meta = dataset.meta[data.meta_id.item()]
        id_to_labels_map, labels_to_id_map = get_label_maps(meta, dataset=dataset)

        prefix_meta = build_prefix_meta(meta, prefix_n)
        data_prefix = build_prefix_data(data, prefix_meta)

        z_pool_prefix = compute_prefix_patient_embedding(
            model=model,
            dataset=dataset,
            patient_idx=patient_idx,
            data_prefix=data_prefix,
            prefix_meta=prefix_meta,
            device=device,
        )

        prefix_label_vectors = task["label_vectors"][:prefix_n]
        true_future_label_vectors = task["label_vectors"][prefix_n:]
        true_future_codes = task["code_sets"][prefix_n:]
        history_codes = sorted(set(c for step in task["code_sets"][:prefix_n] for c in step))

        next_probs, next_p_end = predict_next_probs_from_prefix(
            model=model,
            z_pool_prefix=z_pool_prefix,
            prefix_label_vectors=prefix_label_vectors,
            retrieval_topk=max(15, max(next_topk_values)),
        )

        next_pred_codes = {
            k: topk_codes_from_probs(next_probs, id_to_labels_map, k)
            for k in next_topk_values
        }
        true_next_codes = true_future_codes[0]

        recurrent_true, novel_true = recurrent_and_novel(true_next_codes, history_codes)

        gen = generate_future_sequence(
            model=model,
            z_pool_prefix=z_pool_prefix,
            prefix_label_vectors=prefix_label_vectors,
            max_future_steps=max(1, future_len),
            generation_mode=generation_mode,
            threshold=threshold,
            topk=generation_topk,
            stop_mode=stop_mode,
        )

        generated_code_sequence = [
            label_vector_to_codes(vec, id_to_labels_map)
            for vec in gen["generated_label_vectors"]
        ]

        row = {
            "patient_idx": patient_idx,
            "meta_id": int(task["meta_id"]),
            "prefix_n": int(prefix_n),
            "true_future_len": int(future_len),
            "generated_len": int(len(generated_code_sequence)),
            "length_abs_error": int(abs(len(generated_code_sequence) - future_len)),
            "exact_length_match": float(len(generated_code_sequence) == future_len),
            "true_next_codes": "|".join(true_next_codes),
            "history_codes": "|".join(history_codes),
        }

        for k in next_topk_values:
            preds = next_pred_codes[k]
            row[f"pred_next_top{k}"] = "|".join(preds)
            row[f"recall@{k}"] = recall_at_k(true_next_codes, preds)
            row[f"precision@{k}"] = precision_at_k(true_next_codes, preds)
            row[f"jaccard@{k}"] = jaccard(true_next_codes, preds)
            row[f"recurrent_recall@{k}"] = recall_at_k(recurrent_true, preds) if len(recurrent_true) > 0 else np.nan
            row[f"novel_recall@{k}"] = recall_at_k(novel_true, preds) if len(novel_true) > 0 else np.nan
            row[f"primary_chapter_acc@{k}"] = primary_chapter_acc(true_next_codes, preds)
            row[f"chapter_overlap@{k}"] = chapter_overlap(true_next_codes, preds)
            row[f"cooccurrence_plausibility@{k}"] = cooccurrence_plausibility(preds, pair_counter)

        row["next_p_end"] = float(next_p_end)
        row["union_jaccard"] = sequence_union_jaccard(true_future_codes, generated_code_sequence)
        row["mean_step_jaccard"] = mean_step_jaccard(true_future_codes, generated_code_sequence)
        row["chapter_transition_l1"] = chapter_transition_l1(true_future_codes, generated_code_sequence)
        row["true_recurrence_rate"] = recurrence_rate(true_future_codes)
        row["generated_recurrence_rate"] = recurrence_rate(generated_code_sequence)
        row["generated_sequence"] = " || ".join(["|".join(step) for step in generated_code_sequence])
        row["true_future_sequence"] = " || ".join(["|".join(step) for step in true_future_codes])

        per_case_rows.append(row)

        generated_sequences_json.append({
            "patient_idx": int(patient_idx),
            "meta_id": int(task["meta_id"]),
            "prefix_n": int(prefix_n),
            "true_future_len": int(future_len),
            "generated_len": int(len(generated_code_sequence)),
            "true_future_codes": true_future_codes,
            "generated_codes": generated_code_sequence,
            "generated_p_end": [float(x) for x in gen["generated_p_end"]],
        })

    df = pd.DataFrame(per_case_rows)

    overall = {
        "model": model_name,
        "n_tasks": int(len(df)),
        "prefix_strategy": prefix_strategy,
        "generation_mode": generation_mode,
        "stop_mode": stop_mode,
        "generation_topk": int(generation_topk),
    }

    for k in next_topk_values:
        overall[f"recall@{k}"] = float(df[f"recall@{k}"].mean())
        overall[f"precision@{k}"] = float(df[f"precision@{k}"].mean())
        overall[f"jaccard@{k}"] = float(df[f"jaccard@{k}"].mean())
        overall[f"recurrent_recall@{k}"] = float(df[f"recurrent_recall@{k}"].mean())
        overall[f"novel_recall@{k}"] = float(df[f"novel_recall@{k}"].mean())
        overall[f"primary_chapter_acc@{k}"] = float(df[f"primary_chapter_acc@{k}"].mean())
        overall[f"chapter_overlap@{k}"] = float(df[f"chapter_overlap@{k}"].mean())
        overall[f"cooccurrence_plausibility@{k}"] = float(df[f"cooccurrence_plausibility@{k}"].mean())

    overall["union_jaccard"] = float(df["union_jaccard"].mean())
    overall["mean_step_jaccard"] = float(df["mean_step_jaccard"].mean())
    overall["length_mae"] = float(df["length_abs_error"].mean())
    overall["exact_length_match"] = float(df["exact_length_match"].mean())
    overall["chapter_transition_l1"] = float(df["chapter_transition_l1"].mean())
    overall["true_recurrence_rate"] = float(df["true_recurrence_rate"].mean())
    overall["generated_recurrence_rate"] = float(df["generated_recurrence_rate"].mean())

    print("\n" + "=" * 70)
    print("RESULTS")
    print("=" * 70 + "\n")

    print("Next-Encounter Prediction:")
    print("-" * 90)
    print(f"{'Metric':<35} {'Value':<15}")
    print("-" * 90)
    for key in [
        "recall@5", "precision@5", "jaccard@5",
        "recall@10", "precision@10", "jaccard@10",
    ]:
        if key in overall:
            print(f"{key:<35} {overall[key]:<15.4f}")
    print("-" * 90)

    print("\nClinical Plausibility / Structure:")
    print("-" * 90)
    print(f"{'Metric':<35} {'Value':<15}")
    print("-" * 90)
    for key in [
        "recurrent_recall@10",
        "novel_recall@10",
        "primary_chapter_acc@10",
        "chapter_overlap@10",
        "cooccurrence_plausibility@10",
    ]:
        if key in overall:
            print(f"{key:<35} {overall[key]:<15.4f}")
    print("-" * 90)

    print("\nSequence-Level Quality:")
    print("-" * 90)
    print(f"{'Metric':<35} {'Value':<15}")
    print("-" * 90)
    for key in [
        "union_jaccard",
        "mean_step_jaccard",
        "length_mae",
        "exact_length_match",
        "chapter_transition_l1",
        "true_recurrence_rate",
        "generated_recurrence_rate",
    ]:
        if key in overall:
            print(f"{key:<35} {overall[key]:<15.4f}")
    print("-" * 90)

    pd.DataFrame([overall]).to_csv(os.path.join(output_dir, "overall_metrics.csv"), index=False)
    df.to_csv(os.path.join(output_dir, "per_case_metrics.csv"), index=False)
    save_json(overall, os.path.join(output_dir, "summary.json"))
    save_json(generated_sequences_json, os.path.join(output_dir, "generated_sequences.json"))

    plot_next_encounter_metrics(overall, output_dir)
    plot_clinical_metrics(overall, output_dir)
    plot_sequence_metrics(overall, output_dir)

    print(f"\n✓ Saved outputs to: {output_dir}\n")

    return {
        "overall": overall,
        "per_case": df,
        "generated_sequences": generated_sequences_json,
    }



def plot_next_encounter_metrics(overall, output_dir):
    keys = ["recall@5", "precision@5", "jaccard@5", "recall@10", "precision@10", "jaccard@10"]
    keys = [k for k in keys if k in overall]
    vals = [overall[k] for k in keys]

    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(keys))
    bars = ax.bar(x, vals, alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(keys, rotation=35, ha="right")
    ax.set_ylabel("Score")
    ax.set_title("Next-Encounter Prediction", fontsize=14, fontweight="bold")
    ax.grid(True, alpha=0.3, axis="y")

    for b in bars:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h, f"{h:.3f}", ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    save_png_pdf(fig, os.path.join(output_dir, "next_encounter_metrics.png"))
    plt.close(fig)


def plot_clinical_metrics(overall, output_dir):
    keys = [
        "recurrent_recall@10",
        "novel_recall@10",
        "primary_chapter_acc@10",
        "chapter_overlap@10",
        "cooccurrence_plausibility@10",
    ]
    keys = [k for k in keys if k in overall]
    vals = [overall[k] for k in keys]

    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(keys))
    bars = ax.bar(x, vals, alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(keys, rotation=35, ha="right")
    ax.set_ylabel("Score")
    ax.set_title("Clinical Plausibility / Structure", fontsize=14, fontweight="bold")
    ax.grid(True, alpha=0.3, axis="y")

    for b in bars:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h, f"{h:.3f}", ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    save_png_pdf(fig, os.path.join(output_dir, "clinical_metrics.png"))
    plt.close(fig)


def plot_sequence_metrics(overall, output_dir):
    keys = [
        "union_jaccard",
        "mean_step_jaccard",
        "length_mae",
        "exact_length_match",
        "chapter_transition_l1",
    ]
    keys = [k for k in keys if k in overall]
    vals = [overall[k] for k in keys]

    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(keys))
    bars = ax.bar(x, vals, alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(keys, rotation=35, ha="right")
    ax.set_ylabel("Score")
    ax.set_title("Sequence-Level Quality", fontsize=14, fontweight="bold")
    ax.grid(True, alpha=0.3, axis="y")

    for b in bars:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h, f"{h:.3f}", ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    save_png_pdf(fig, os.path.join(output_dir, "sequence_metrics.png"))
    plt.close(fig)



def run_sequence_generation_standalone(
    checkpoint_dir="src/checkpoints",
    config_yaml="/Users/mibahn/PycharmProjects/graph-learning/src/configurations/sup_graph_gat_config.yaml",
    config_name="sup_graph_gat_config.yaml",
    model_type="vanilla",
    max_patients=None,
    output_dir="sequence_generation_results",
    model_name=None,
):
    from src.configurations.configurator import Configurator
    from src.utils.generation_utils import analyze_dataset
    from src.utils.pyg_loader import HeteroJSONDataset
    from src.nn_models.GVAE_paris_experi import VariationalGCNEncoder, ConditionalVGAE

    print("\n" + "=" * 70)
    print("STANDALONE SEQUENCE GENERATION EVALUATION")
    print("=" * 70 + "\n")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}\n")

    configurator = Configurator()
    _ = configurator.get_config(config_yaml, config_name)
    main_context = configurator.get_main_context(None)

    data_path = main_context["data_file_path"]

    print("Analyzing dataset metadata...")
    data_meta = analyze_dataset(os.path.join(data_path, "raw"))
    print("Loading dataset...")
    dataset = HeteroJSONDataset(
        root=data_path,
        label_codes=main_context["icd_codes"],
        context_drop=main_context["context_drop"],
        super_node=False,
        embedding_type=main_context["embedding_type"],
        encounter_dicts=data_meta["patient_encounter_dict"],
        use_svd_embeddings=True,
        init_feature_dim=64,
    )
    print(f"✓ Loaded {len(dataset)} patients\n")

    checkpoint_path = os.path.join(project_root, checkpoint_dir, "best_model.pt")
    model_cfg_path = os.path.join(project_root, checkpoint_dir, "best_model_config.json")

    with open(model_cfg_path) as f:
        model_cfg = json.load(f)

    encoder = VariationalGCNEncoder(
        model_cfg["in_channels"],
        model_cfg["latent_dim"],
        model_cfg["context_dim"],
        num_labels=model_cfg["classes"],
    ).to(device)

    model = ConditionalVGAE(
        encoder,
        model_cfg["in_channels"],
        model_cfg["latent_dim"],
        model_cfg["classes"],
        largest_encounter_size=model_cfg["largest_encounter_size"],
    ).to(device)

    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.eval()

    if model_name is None:
        model_name = model_type

    return evaluate_sequence_generation_interface(
        model=model,
        dataset=dataset,
        device=device,
        max_patients=max_patients,
        output_dir=output_dir,
        model_name=model_name,
        prefix_strategy="70pct",
        generation_mode="sampling",
        stop_mode="sampling",
        threshold=0.5,
        generation_topk=10,
        next_topk_values=(5, 10),
        random_state=42,
    )



if __name__ == "__main__":
    results = run_sequence_generation_standalone(
        checkpoint_dir="src/checkpoints",
        model_type="vanilla",
        max_patients=None,
        output_dir="sequence_generation_results",
        model_name="vanilla",
    )
    print("\n🎉 Done! Check sequence_generation_results/ for outputs.")
