import os
import json
import numpy as np
import torch
from tqdm import tqdm
from collections import Counter

import matplotlib.pyplot as plt
from sklearn.feature_selection import mutual_info_classif



def extract_z_pool_embeddings(model, dataset, device='cpu', max_patients=None):
    model.eval()

    z_pool_all = []
    patient_codes_all = []
    patient_ids_all = []

    n = len(dataset) if max_patients is None else min(max_patients, len(dataset))

    print("\n" + "=" * 70)
    print(f"EXTRACTING z_pool FOR {n} PATIENTS")
    print("=" * 70 + "\n")

    with torch.no_grad():
        for idx in tqdm(range(n), desc="Extracting z_pool"):
            data = dataset[idx].to(device)

            x = data.x
            edge_index = data.edge_index
            x = model.encoder.gat1(x, edge_index).relu()
            x = model.encoder.bn1(x)
            x = model.encoder.gat2(x, edge_index).relu()
            x = model.encoder.bn2(x)

            pooled = model.encoder.encounter_pooling(
                torch.tensor([data.meta_id.item()]), x, dataset
            )
            if isinstance(pooled, tuple):
                mu_q_pool = pooled[0]
            else:
                mu_q_pool = pooled
            z_pool_all.append(mu_q_pool[0].cpu().numpy())

            meta = dataset.meta[data.meta_id.item()]
            codes = set(meta["node_code_list"])
            codes.discard("None")
            patient_codes_all.append(codes)
            patient_ids_all.append(data.meta_id.item())

    z_pool_array = np.stack(z_pool_all, axis=0)
    print(f"\n✓ z_pool matrix: {z_pool_array.shape}")
    return z_pool_array, patient_codes_all, patient_ids_all



def compute_mi_zpool_ksg(z_pool_array, patient_codes_list,
                         min_positive=10, n_neighbors=3,
                         random_state=42):
    print("\n" + "=" * 70)
    print(f"COMPUTING I(c; z_pool) — KSG estimator (k={n_neighbors})")
    print("=" * 70 + "\n")

    code_counts = Counter()
    for codes in patient_codes_list:
        code_counts.update(codes)

    eligible_codes = [c for c, n in code_counts.items() if n >= min_positive
                      and (len(patient_codes_list) - n) >= min_positive]
    print(f"Total observed codes: {len(code_counts)}")
    print(f"Eligible codes (>= {min_positive} pos & neg): {len(eligible_codes)}")

    N = len(patient_codes_list)
    mi_results = {}

    for code in tqdm(eligible_codes, desc="MI per code"):
        y = np.array([1 if code in codes else 0
                      for codes in patient_codes_list], dtype=np.int64)

        mi_per_dim_nats = mutual_info_classif(
            z_pool_array, y,
            discrete_features=False,
            n_neighbors=n_neighbors,
            random_state=random_state,
        )
        mi_bits = float(np.max(mi_per_dim_nats) / np.log(2))

        n_pos = int(y.sum())
        mi_results[code] = {
            'mi_bits':   mi_bits,
            'n_pos':     n_pos,
            'n_neg':     N - n_pos,
            'base_rate': n_pos / N,
        }

    print(f"\n✓ MI computed for {len(mi_results)} codes")
    if mi_results:
        vals = [r['mi_bits'] for r in mi_results.values()]
        print(f"  MI range: [{min(vals):.4f}, {max(vals):.4f}] bits")
        print(f"  MI mean:  {np.mean(vals):.4f} bits")
    return mi_results



def plot_mi_distribution(mi_results, save_path=None):
    vals = np.array([r['mi_bits'] for r in mi_results.values()])

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(vals, bins=40, color='steelblue', alpha=0.8, edgecolor='black')
    ax.axvline(0.045, color='red', linestyle='--', linewidth=2,
               label='Learnability threshold (0.045 bits)')
    ax.set_xlabel('I(c; z_pool)  [bits]', fontsize=12)
    ax.set_ylabel('Number of codes', fontsize=12)
    ax.set_title('Distribution of I(c; z_pool) across vocabulary',
                 fontsize=13, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.savefig(save_path.replace('.png', '.pdf'), bbox_inches='tight')
        print(f"✓ Saved: {save_path}")
    plt.close()


def plot_mi_vs_frequency(mi_results, save_path=None):
    rates = np.array([r['base_rate'] for r in mi_results.values()])
    vals  = np.array([r['mi_bits']  for r in mi_results.values()])

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(rates, vals, s=30, alpha=0.6, color='coral', edgecolor='black')
    ax.axhline(0.045, color='red', linestyle='--', linewidth=1.5,
               label='Learnability threshold')
    ax.set_xscale('log')
    ax.set_xlabel('Code base rate (log)', fontsize=12)
    ax.set_ylabel('I(c; z_pool)  [bits]', fontsize=12)
    ax.set_title('MI vs code frequency', fontsize=13, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.savefig(save_path.replace('.png', '.pdf'), bbox_inches='tight')
        print(f"✓ Saved: {save_path}")
    plt.close()



def run_mi_zpool_analysis_interface(model, dataset, device,
                                    max_patients=None,
                                    output_dir='mi_zpool_results',
                                    n_neighbors=3,
                                    min_positive=10):
    os.makedirs(output_dir, exist_ok=True)

    z_pool_array, patient_codes_list, patient_ids = extract_z_pool_embeddings(
        model, dataset, device=device, max_patients=max_patients
    )

    mi_results = compute_mi_zpool_ksg(
        z_pool_array, patient_codes_list,
        min_positive=min_positive,
        n_neighbors=n_neighbors,
    )

    results_path = os.path.join(output_dir, 'mi_zpool_per_code.json')
    with open(results_path, 'w') as f:
        json.dump(mi_results, f, indent=2)
    print(f"\n✓ Saved per-code MI to {results_path}")

    mi_vals = [r['mi_bits'] for r in mi_results.values()]
    top_10 = [
        {
            'code': c,
            'mi_bits': float(r['mi_bits']),
            'n_pos': int(r['n_pos']),
            'n_neg': int(r['n_neg']),
            'base_rate': float(r['base_rate']),
        }
        for c, r in sorted(mi_results.items(), key=lambda kv: -kv[1]['mi_bits'])[:10]
    ]
    bottom_10 = [
        {
            'code': c,
            'mi_bits': float(r['mi_bits']),
            'n_pos': int(r['n_pos']),
            'n_neg': int(r['n_neg']),
            'base_rate': float(r['base_rate']),
        }
        for c, r in sorted(mi_results.items(), key=lambda kv: kv[1]['mi_bits'])[:10]
    ]

    summary = {
        'n_codes': int(len(mi_results)),
        'mi_min_bits': float(min(mi_vals)) if mi_vals else None,
        'mi_max_bits': float(max(mi_vals)) if mi_vals else None,
        'mi_mean_bits': float(np.mean(mi_vals)) if mi_vals else None,
        'n_neighbors': int(n_neighbors),
        'min_positive': int(min_positive),
        'top_10': top_10,
        'bottom_10': bottom_10,
    }

    summary_path = os.path.join(output_dir, 'mi_zpool_summary.json')
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"✓ Saved MI summary to {summary_path}")

    plot_mi_distribution(mi_results,
                         save_path=os.path.join(output_dir, 'mi_distribution.png'))
    plot_mi_vs_frequency(mi_results,
                         save_path=os.path.join(output_dir, 'mi_vs_frequency.png'))

    print("\nTop 10 codes by I(c; z_pool):")
    print("-" * 60)
    for c, r in sorted(mi_results.items(),
                       key=lambda kv: -kv[1]['mi_bits'])[:10]:
        print(f"  {c:<12} {r['mi_bits']:.4f} bits  "
              f"(n_pos={r['n_pos']}, base={r['base_rate']:.3f})")

    print("\nBottom 10 codes by I(c; z_pool):")
    print("-" * 60)
    for c, r in sorted(mi_results.items(),
                       key=lambda kv: kv[1]['mi_bits'])[:10]:
        print(f"  {c:<12} {r['mi_bits']:.4f} bits  "
              f"(n_pos={r['n_pos']}, base={r['base_rate']:.3f})")

    return {
        'mi_results':   mi_results,
        'z_pool_array': z_pool_array,
        'patient_ids':  patient_ids,
        'output_dir':   output_dir,
    }
