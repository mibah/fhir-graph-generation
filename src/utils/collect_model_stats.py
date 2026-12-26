import os
import json
import numpy as np
from collections import Counter, defaultdict
import torch



def _count_encounters_generated(gen_seq):
    if gen_seq is None or len(gen_seq) == 0:
        return 0
    patient_sequence = gen_seq[0] if isinstance(gen_seq[0], list) else gen_seq
    return len(patient_sequence)


def _unwrap_generated(generated_graphs):
    if len(generated_graphs) == 0:
        return generated_graphs
    first_patient = generated_graphs[0]
    if isinstance(first_patient, list) and len(first_patient) > 0:
        first_enc = first_patient[0]
        if isinstance(first_enc, list) and len(first_enc) > 0:
            if isinstance(first_enc[0], (tuple, list)):
                return [p[0] if (isinstance(p, list) and len(p) > 0) else p
                        for p in generated_graphs]
    return generated_graphs


def _collect_visit_lengths(data_list, generated_graphs_seq, dataset, max_visits):
    real_lengths = []
    for data in data_list:
        meta_id = data.meta_id.item()
        n = len(dataset.meta[meta_id]["encounter_time_dict"])
        if 0 < n <= max_visits:
            real_lengths.append(n)

    gen_lengths = []
    for gen_seq in generated_graphs_seq:
        n = _count_encounters_generated(gen_seq)
        if 0 < n <= max_visits:
            gen_lengths.append(n)

    return real_lengths, gen_lengths


def _collect_code_counts(data_list, generated_graphs_seq, dataset, node_type_filter):
    id_to_labels_map            = dataset.id_to_labels_map
    id_to_labels_map_with_types = dataset.id_to_labels_map_with_types

    real_counter = Counter()
    for data in data_list:
        meta_id    = data.meta_id.item()
        encounters = dataset.meta[meta_id]["y_hat_batch_all_encs"]
        for enc_name, label_vector in encounters.items():
            code_indices = torch.nonzero(label_vector).squeeze(-1).tolist()
            if isinstance(code_indices, int):
                code_indices = [code_indices]
            for idx in code_indices:
                if idx in id_to_labels_map:
                    label = id_to_labels_map[idx]
                    if id_to_labels_map_with_types.get(label) == node_type_filter:
                        real_counter[label] += 1

    gen_graphs  = _unwrap_generated(generated_graphs_seq)
    gen_counter = Counter()
    for gen_seq in gen_graphs:
        encounter_graphs = gen_seq[0] if isinstance(gen_seq[0], list) else gen_seq
        for edges, node_types in encounter_graphs:
            active = torch.nonzero(node_types).squeeze()
            if active.numel() == 0:
                continue
            if active.dim() == 0:
                active = active.unsqueeze(0)
            for idx in active:
                label_idx = idx.item()
                if label_idx in id_to_labels_map:
                    label = id_to_labels_map[label_idx]
                    if id_to_labels_map_with_types.get(label) == node_type_filter:
                        gen_counter[label] += 1

    return real_counter, gen_counter


def _collect_global_code_features(data_list, generated_graphs_seq, dataset):
    id_to_labels_map = dataset.id_to_labels_map

    real_occ   = Counter()
    real_recur = defaultdict(list)

    for data in data_list:
        meta_id    = data.meta_id.item()
        encounters = dataset.meta[meta_id]["y_hat_batch_all_encs"]
        patient_positions = defaultdict(list)

        for enc_idx, (enc_name, label_vector) in enumerate(encounters.items()):
            code_indices = torch.nonzero(label_vector).squeeze(-1).tolist()
            if isinstance(code_indices, int):
                code_indices = [code_indices]
            for idx in code_indices:
                label = id_to_labels_map.get(idx)
                if label is None:
                    continue
                real_occ[label] += 1
                patient_positions[label].append(enc_idx)

        for label, positions in patient_positions.items():
            real_recur[label].append(len(positions) - 1)

    real_dict = {}
    for label, total in real_occ.items():
        recurrences     = np.array(real_recur[label])
        recurrence_rate = float((recurrences > 0).mean()) if len(recurrences) > 0 else 0.0
        mean_recurrence = float(recurrences.mean())        if len(recurrences) > 0 else 0.0
        real_dict[label] = {
            "total_occurrences": int(total),
            "recurrence_rate":   recurrence_rate,
            "mean_recurrence":   mean_recurrence,
        }

    gen_graphs = _unwrap_generated(generated_graphs_seq)
    gen_occ    = Counter()
    gen_recur  = defaultdict(list)

    for gen_seq in gen_graphs:
        encounter_list    = gen_seq[0] if isinstance(gen_seq[0], list) else gen_seq
        patient_positions = defaultdict(list)

        for enc_idx, encounter_data in enumerate(encounter_list):
            if not isinstance(encounter_data, (tuple, list)) or len(encounter_data) < 2:
                continue
            node_types = encounter_data[1]
            if not isinstance(node_types, torch.Tensor):
                try:
                    node_types = torch.tensor(node_types)
                except Exception:
                    continue
            if node_types.dim() == 0:
                active = [node_types.item()]
            elif node_types.dim() == 1:
                nz     = torch.nonzero(node_types)
                active = nz.squeeze(-1).tolist() if len(nz) > 0 else []
                if isinstance(active, int):
                    active = [active]
            else:
                continue

            for idx in active:
                label = id_to_labels_map.get(idx)
                if label is None:
                    continue
                gen_occ[label] += 1
                patient_positions[label].append(enc_idx)

        for label, positions in patient_positions.items():
            gen_recur[label].append(len(positions) - 1)

    gen_dict = {}
    for label, total in gen_occ.items():
        recurrences     = np.array(gen_recur[label])
        recurrence_rate = float((recurrences > 0).mean()) if len(recurrences) > 0 else 0.0
        mean_recurrence = float(recurrences.mean())        if len(recurrences) > 0 else 0.0
        gen_dict[label] = {
            "total_occurrences": int(total),
            "recurrence_rate":   recurrence_rate,
            "mean_recurrence":   mean_recurrence,
        }

    real_labels = set(real_dict.keys())
    gen_labels  = set(gen_dict.keys())
    both        = real_labels & gen_labels
    jaccard     = len(both) / max(len(real_labels | gen_labels), 1)

    return {
        "real": real_dict,
        "gen":  gen_dict,
        "vocab_overlap": {
            "only_real": sorted(real_labels - gen_labels),
            "only_gen":  sorted(gen_labels  - real_labels),
            "both":      sorted(both),
            "jaccard":   float(jaccard),
            "n_real":    len(real_labels),
            "n_gen":     len(gen_labels),
            "n_both":    len(both),
        },
    }


def _kl_divergence(p_counts, q_counts, all_labels, eps=1e-10):
    total_p = sum(p_counts.get(l, 0) for l in all_labels)
    total_q = sum(q_counts.get(l, 0) for l in all_labels)
    if total_p == 0 or total_q == 0:
        return float("nan")
    kl = 0.0
    for l in all_labels:
        p = p_counts.get(l, 0) / total_p + eps
        q = q_counts.get(l, 0) / total_q + eps
        kl += p * np.log(p / q)
    return float(kl)


def _wasserstein1d(real_lengths, gen_lengths):
    try:
        from scipy.stats import wasserstein_distance
        return float(wasserstein_distance(real_lengths, gen_lengths))
    except ImportError:
        a  = np.sort(real_lengths).astype(float)
        b  = np.sort(gen_lengths).astype(float)
        n  = max(len(a), len(b))
        ai = np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(a)), a)
        bi = np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(b)), b)
        return float(np.mean(np.abs(ai - bi)))



def collect_and_save_model_stats(
    model_name,
    data_list,
    generated_graphs_seq_all,
    dataset,
    output_dir="eval_results",
    max_visits=50,
    top_n=20,
):

    save_dir = os.path.join(output_dir, model_name)
    os.makedirs(save_dir, exist_ok=True)
    print(f"\n[collect_model_stats] model='{model_name}'  ->  {save_dir}")

    real_lengths, gen_lengths = _collect_visit_lengths(
        data_list, generated_graphs_seq_all, dataset, max_visits
    )

    all_gen_raw = [_count_encounters_generated(g) for g in generated_graphs_seq_all]
    fail_rate   = float(sum(1 for l in all_gen_raw if l == 0) / max(1, len(all_gen_raw)))

    bins      = list(range(1, max_visits + 2))
    hist_r, _ = np.histogram(real_lengths, bins=bins)
    hist_g, _ = np.histogram(gen_lengths,  bins=bins)
    eps = 1e-10
    p   = hist_r / (hist_r.sum() + eps)
    q   = hist_g / (hist_g.sum() + eps)
    kl_length = float(np.sum(p * np.log((p + eps) / (q + eps))))

    visit_payload = {
        "real": real_lengths,
        "gen":  gen_lengths,
        "metrics": {
            "kl_length":   kl_length,
            "wasserstein": _wasserstein1d(real_lengths, gen_lengths),
            "fail_rate":   fail_rate,
            "mean_real":   float(np.mean(real_lengths))   if real_lengths else float("nan"),
            "mean_gen":    float(np.mean(gen_lengths))    if gen_lengths  else float("nan"),
            "median_real": float(np.median(real_lengths)) if real_lengths else float("nan"),
            "median_gen":  float(np.median(gen_lengths))  if gen_lengths  else float("nan"),
        },
    }
    with open(os.path.join(save_dir, "visit_lengths.json"), "w") as f:
        json.dump(visit_payload, f, indent=2)
    print(f"  visit_lengths.json       KL={kl_length:.4f}  "
          f"W={visit_payload['metrics']['wasserstein']:.4f}  "
          f"fail={fail_rate:.3f}")

    real_cond, gen_cond = _collect_code_counts(
        data_list, generated_graphs_seq_all, dataset, "Condition"
    )
    all_cond = list(set(real_cond) | set(gen_cond))
    top_cond = [l for l, _ in real_cond.most_common(top_n)]

    cond_payload = {
        "real": dict(real_cond),
        "gen":  dict(gen_cond),
        "metrics": {
            "kl_all":   _kl_divergence(real_cond, gen_cond, all_cond),
            "kl_top":   _kl_divergence(real_cond, gen_cond, top_cond),
            "top_real": top_cond,
        },
    }
    with open(os.path.join(save_dir, "condition_counts.json"), "w") as f:
        json.dump(cond_payload, f, indent=2)
    print(f"  condition_counts.json    KL_all={cond_payload['metrics']['kl_all']:.4f}  "
          f"KL_top{top_n}={cond_payload['metrics']['kl_top']:.4f}")

    real_proc, gen_proc = _collect_code_counts(
        data_list, generated_graphs_seq_all, dataset, "Procedure"
    )
    all_proc = list(set(real_proc) | set(gen_proc))
    top_proc = [l for l, _ in real_proc.most_common(top_n)]

    proc_payload = {
        "real": dict(real_proc),
        "gen":  dict(gen_proc),
        "metrics": {
            "kl_all":   _kl_divergence(real_proc, gen_proc, all_proc),
            "kl_top":   _kl_divergence(real_proc, gen_proc, top_proc),
            "top_real": top_proc,
        },
    }
    with open(os.path.join(save_dir, "procedure_counts.json"), "w") as f:
        json.dump(proc_payload, f, indent=2)
    print(f"  procedure_counts.json    KL_all={proc_payload['metrics']['kl_all']:.4f}  "
          f"KL_top{top_n}={proc_payload['metrics']['kl_top']:.4f}")

    print("  collecting global code features (may take a moment) ...")
    global_dist = _collect_global_code_features(
        data_list, generated_graphs_seq_all, dataset
    )
    with open(os.path.join(save_dir, "global_code_dist.json"), "w") as f:
        json.dump(global_dist, f, indent=2)

    ov = global_dist["vocab_overlap"]
    print(f"  global_code_dist.json    jaccard={ov['jaccard']:.4f}  "
          f"both={ov['n_both']}  only_real={len(ov['only_real'])}  "
          f"only_gen={len(ov['only_gen'])}")

    summary = {
        "model_name":                    model_name,
        "kl_length":                     visit_payload["metrics"]["kl_length"],
        "wasserstein":                   visit_payload["metrics"]["wasserstein"],
        "fail_rate":                     visit_payload["metrics"]["fail_rate"],
        "mean_length_real":              visit_payload["metrics"]["mean_real"],
        "mean_length_gen":               visit_payload["metrics"]["mean_gen"],
        "median_length_real":            visit_payload["metrics"]["median_real"],
        "median_length_gen":             visit_payload["metrics"]["median_gen"],
        "kl_condition_all":              cond_payload["metrics"]["kl_all"],
        "kl_condition_top{}".format(top_n): cond_payload["metrics"]["kl_top"],
        "kl_procedure_all":              proc_payload["metrics"]["kl_all"],
        "kl_procedure_top{}".format(top_n): proc_payload["metrics"]["kl_top"],
        "vocab_jaccard":                 ov["jaccard"],
        "n_codes_real":                  ov["n_real"],
        "n_codes_gen":                   ov["n_gen"],
        "n_codes_both":                  ov["n_both"],
    }
    with open(os.path.join(save_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"  summary.json             written")

    return summary
