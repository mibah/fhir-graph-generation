import os
import json
import numpy as np
from collections import defaultdict
from tqdm import tqdm

import matplotlib.pyplot as plt
from scipy.stats import pearsonr, spearmanr



def compute_structural_features(dataset, max_patients=None):
    print("\n" + "=" * 70)
    print("COMPUTING STRUCTURAL FEATURES")
    print("=" * 70 + "\n")

    n = len(dataset) if max_patients is None else min(max_patients, len(dataset))

    enc_count_per_code   = defaultdict(list)
    enc_size_per_code    = defaultdict(list)
    patients_with_code   = defaultdict(int)
    total_patients       = 0

    for idx in tqdm(range(n), desc="Scanning patients"):
        meta_id = dataset[idx].meta_id.item()
        meta    = dataset.meta[meta_id]
        encounter_to_nodes = meta.get("encounter_to_nodes_idx", {})

        per_encounter_codes = []
        for enc_key, node_tuples in encounter_to_nodes.items():
            codes_in_enc = set()
            for node_idx, _ in node_tuples:
                code = meta["node_code_list"][node_idx]
                if code and code != "None":
                    codes_in_enc.add(code)
            per_encounter_codes.append(codes_in_enc)

        patient_code_to_enc_count = defaultdict(int)
        patient_code_to_sizes     = defaultdict(list)
        for codes_in_enc in per_encounter_codes:
            enc_size = len(codes_in_enc)
            for c in codes_in_enc:
                patient_code_to_enc_count[c] += 1
                patient_code_to_sizes[c].append(enc_size)

        for c, n_enc in patient_code_to_enc_count.items():
            patients_with_code[c] += 1
            enc_count_per_code[c].append(n_enc)
            enc_size_per_code[c].extend(patient_code_to_sizes[c])

        total_patients += 1

    features = {}
    for code in patients_with_code:
        n_pos = patients_with_code[code]
        enc_counts = np.asarray(enc_count_per_code[code], dtype=float)
        enc_sizes  = np.asarray(enc_size_per_code[code],  dtype=float)

        recurrence_rate = float((enc_counts >= 2).mean())
        mean_recurrence = float(enc_counts.mean())
        mean_enc_size   = float(enc_sizes.mean())
        var_enc_size    = float(enc_sizes.var())

        features[code] = {
            'base_rate':       n_pos / total_patients,
            'n_pos':           n_pos,
            'recurrence_rate': recurrence_rate,
            'mean_recurrence': mean_recurrence,
            'mean_enc_size':   mean_enc_size,
            'var_enc_size':    var_enc_size,
        }

    print(f"\n✓ Structural features for {len(features)} codes "
          f"(over {total_patients} patients)")
    return features



def partial_correlation(x, y, z):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    z = np.asarray(z, dtype=float)

    Z = np.column_stack([np.ones_like(z), z])

    def residualize(v):
        beta, *_ = np.linalg.lstsq(Z, v, rcond=None)
        return v - Z @ beta

    rx = residualize(x)
    ry = residualize(y)
    if rx.std() < 1e-12 or ry.std() < 1e-12:
        return float('nan'), float('nan')
    r, p = pearsonr(rx, ry)
    return float(r), float(p)


def quintile_bin_stats(base_rates, mi, features):
    qs = np.quantile(base_rates, [0.2, 0.4, 0.6, 0.8])
    bins = np.digitize(base_rates, qs)

    out = []
    for b in range(5):
        mask = bins == b
        if mask.sum() == 0:
            continue
        entry = {
            'bin':           int(b),
            'n_codes':       int(mask.sum()),
            'base_rate_min': float(base_rates[mask].min()),
            'base_rate_max': float(base_rates[mask].max()),
            'mi_mean':       float(mi[mask].mean()),
            'mi_std':        float(mi[mask].std()),
        }
        for fname, fvals in features.items():
            entry[f'{fname}_mean'] = float(fvals[mask].mean())
        out.append(entry)
    return out



def plot_mi_vs_frequency_binned(base_rates, mi_vals, save_path=None):
    qs = np.quantile(base_rates, [0.2, 0.4, 0.6, 0.8])
    bins = np.digitize(base_rates, qs)

    fig, ax = plt.subplots(figsize=(8, 5))
    cmap = plt.cm.viridis(np.linspace(0, 0.9, 5))
    for b in range(5):
        mask = bins == b
        if not mask.any():
            continue
        ax.scatter(base_rates[mask], mi_vals[mask],
                   color=cmap[b], s=30, alpha=0.6,
                   label=f'Q{b+1} (n={mask.sum()})')
        ax.scatter(base_rates[mask].mean(), mi_vals[mask].mean(),
                   color=cmap[b], s=200, marker='X', edgecolor='black',
                   linewidth=1.5)

    ax.axhline(0.045, color='red', linestyle='--', linewidth=1,
               label='Learnability threshold')
    ax.set_xscale('log')
    ax.set_xlabel('Code base rate (log)', fontsize=12)
    ax.set_ylabel('I(c; z_pool)  [bits]', fontsize=12)
    ax.set_title('MI vs frequency, with quintile means (X markers)',
                 fontsize=13, fontweight='bold')
    ax.legend(fontsize=8, loc='upper left')
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.savefig(save_path.replace('.png', '.pdf'), bbox_inches='tight')
        print(f"✓ Saved: {save_path}")
    plt.close()


def plot_partial_correlations(corr_dict, save_path=None):
    feats = list(corr_dict['pearson'].keys())
    r_marg = [corr_dict['pearson'][f]            for f in feats]
    r_part = [corr_dict['partial_given_freq'][f] for f in feats]

    x = np.arange(len(feats))
    width = 0.35

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(x - width/2, r_marg, width, label='Pearson r (marginal)',
           color='steelblue', alpha=0.8)
    ax.bar(x + width/2, r_part, width, label='Partial r | log(base_rate)',
           color='coral', alpha=0.8)
    ax.axhline(0, color='black', linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(feats, rotation=30, ha='right')
    ax.set_ylabel('Correlation with I(c; z_pool)', fontsize=12)
    ax.set_title('Structural features vs MI: marginal vs frequency-controlled',
                 fontsize=13, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.savefig(save_path.replace('.png', '.pdf'), bbox_inches='tight')
        print(f"✓ Saved: {save_path}")
    plt.close()


def plot_residual_scatter(mi_resid, rec_resid, save_path=None):
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(rec_resid, mi_resid, s=30, alpha=0.6,
               color='darkgreen', edgecolor='black')
    if len(mi_resid) > 2 and rec_resid.std() > 0:
        slope, intercept = np.polyfit(rec_resid, mi_resid, 1)
        xs = np.linspace(rec_resid.min(), rec_resid.max(), 100)
        ax.plot(xs, slope*xs + intercept, color='red', linewidth=2,
                label=f'fit: slope={slope:.3f}')
        ax.legend()
    ax.axhline(0, color='black', linewidth=0.5)
    ax.axvline(0, color='black', linewidth=0.5)
    ax.set_xlabel('Recurrence residual (after removing log freq)', fontsize=11)
    ax.set_ylabel('MI residual (after removing log freq)', fontsize=11)
    ax.set_title('Does recurrence still predict MI once frequency is controlled?',
                 fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.savefig(save_path.replace('.png', '.pdf'), bbox_inches='tight')
        print(f"✓ Saved: {save_path}")
    plt.close()



def run_mi_frequency_control_interface(model, dataset, device,
                                       max_patients=None,
                                       mi_results_path=None,
                                       output_dir='mi_freq_control_results'):
    os.makedirs(output_dir, exist_ok=True)

    if mi_results_path is None:
        mi_results_path = 'mi_zpool_results/mi_zpool_per_code.json'

    print(f"\nLoading MI results from {mi_results_path}")
    with open(mi_results_path) as f:
        mi_results = json.load(f)
    print(f"✓ Loaded MI for {len(mi_results)} codes")

    if not getattr(dataset, 'meta', None):
        meta_path = os.path.join(dataset.processed_dir, "meta.pt")
        import torch
        dataset.meta = torch.load(meta_path)

    struct_features = compute_structural_features(dataset, max_patients=max_patients)

    common = sorted(set(mi_results.keys()) & set(struct_features.keys()))
    print(f"\nCodes in both MI and feature sets: {len(common)}")
    if len(common) < 20:
        print("⚠ WARNING: very few overlapping codes — results unreliable")

    mi_vec        = np.array([mi_results[c]['mi_bits']             for c in common])
    base_rate     = np.array([struct_features[c]['base_rate']      for c in common])
    log_base      = np.log(base_rate + 1e-12)
    recurrence    = np.array([struct_features[c]['recurrence_rate'] for c in common])
    mean_recur    = np.array([struct_features[c]['mean_recurrence'] for c in common])
    mean_size     = np.array([struct_features[c]['mean_enc_size']   for c in common])
    var_size      = np.array([struct_features[c]['var_enc_size']    for c in common])

    feature_arrays = {
        'log_base_rate':     log_base,
        'recurrence_rate':   recurrence,
        'mean_recurrence':   mean_recur,
        'mean_enc_size':     mean_size,
        'var_enc_size':      var_size,
    }

    pearson_marg = {}
    pearson_p = {}
    partial_freq = {}
    partial_freq_p = {}

    for fname, fvals in feature_arrays.items():
        r_m, p_m = pearsonr(mi_vec, fvals)
        pearson_marg[fname] = float(r_m)
        pearson_p[fname] = float(p_m)

        if fname == 'log_base_rate':
            partial_freq[fname] = float('nan')
            partial_freq_p[fname] = float('nan')
        else:
            r_p, p_p = partial_correlation(fvals, mi_vec, log_base)
            partial_freq[fname] = float(r_p)
            partial_freq_p[fname] = float(p_p)

    binned = quintile_bin_stats(
        base_rate, mi_vec,
        {'recurrence': recurrence,
         'mean_recurrence': mean_recur,
         'mean_enc_size': mean_size,
         'var_enc_size': var_size},
    )

    out = {
        'n_codes':                 len(common),
        'pearson':                 pearson_marg,
        'pearson_p':               pearson_p,
        'partial_given_freq':      partial_freq,
        'partial_given_freq_p':    partial_freq_p,
        'binned_stats':            binned,
    }
    json_path = os.path.join(output_dir, 'mi_freq_controlled.json')
    with open(json_path, 'w') as f:
        json.dump(out, f, indent=2)
    print(f"\n✓ Saved correlations to {json_path}")

    plot_mi_vs_frequency_binned(
        base_rate, mi_vec,
        save_path=os.path.join(output_dir, 'mi_vs_frequency_binned.png'),
    )
    plot_partial_correlations(
        out, save_path=os.path.join(output_dir, 'partial_correlations.png'),
    )

    Z = np.column_stack([np.ones_like(log_base), log_base])
    def resid(v):
        beta, *_ = np.linalg.lstsq(Z, v, rcond=None)
        return v - Z @ beta
    plot_residual_scatter(
        resid(mi_vec), resid(recurrence),
        save_path=os.path.join(output_dir, 'structural_residual_scatter.png'),
    )

    print("\n" + "=" * 90)
    print("FREQUENCY-CONTROLLED CORRELATION RESULTS")
    print("=" * 90)
    print(f"\n{'Feature':<22} {'Pearson r':<12} {'Pearson p':<12} {'Partial r | freq':<18} {'Partial p':<12}")
    print("-" * 90)
    for f in feature_arrays:
        r_m = pearson_marg[f]
        p_m = pearson_p[f]
        r_p = partial_freq[f]
        p_p = partial_freq_p[f]

        r_p_str = f"{r_p:+.3f}" if not np.isnan(r_p) else "--"
        p_p_str = f"{p_p:.3e}" if not np.isnan(p_p) else "--"

        print(f"{f:<22} {r_m:+.3f}       {p_m:.3e}    {r_p_str:<18} {p_p_str:<12}")
    print("-" * 90)

    print("\nQuintile means (by base rate):")
    print(f"{'Bin':<5} {'n':<6} {'base_range':<18} {'mean MI':<12} {'mean recurrence':<15}")
    for b in binned:
        rng = f"{b['base_rate_min']:.3f}-{b['base_rate_max']:.3f}"
        print(f"Q{b['bin']+1:<4} {b['n_codes']:<6} {rng:<18} "
              f"{b['mi_mean']:<12.4f} {b['recurrence_mean']:<15.4f}")
    print()

    return out
