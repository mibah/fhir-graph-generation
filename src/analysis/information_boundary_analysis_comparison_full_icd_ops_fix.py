import os
import json
import pickle
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict
from tqdm import tqdm
import warnings

warnings.filterwarnings('ignore')

PARIS_BASE = "/Users/mibahn/PycharmProjects/gg/data/paris"
MELANOMA_RAW_FOLDER = "raw_full_latest"
METASTATIC_RAW_FOLDER = "raw_clipped_c79_750_ok"
HOSPITAL_STATS_PATH = "/Users/mibahn/PycharmProjects/gg/data/hospital_stats.pkl"

SAVE_DIR = "../plots/information_boundary_comparison_hospital"
os.makedirs(SAVE_DIR, exist_ok=True)

DARK_BG = "#0e1117"
GRID_COL = "#1e2330"
TEXT_COL = "#d0d8f0"
ACC_BLUE = "#4a9eff"
ACC_GOLD = "#f0c040"
ACC_RED = "#ff5a5a"
ACC_GREEN = "#40d080"
ACC_PURP = "#c080ff"

COLOR_MELANOMA = ACC_BLUE
COLOR_METASTATIC = ACC_GOLD
COLOR_HOSPITAL = ACC_PURP

LIGHT_BG = "#ffffff"
LIGHT_GRID = "#e0e0e0"
LIGHT_TEXT = "#000000"


def apply_dark(ax):
    ax.set_facecolor(DARK_BG)
    ax.tick_params(colors=TEXT_COL, labelsize=9)
    ax.xaxis.label.set_color(TEXT_COL)
    ax.yaxis.label.set_color(TEXT_COL)
    ax.title.set_color(TEXT_COL)
    for sp in ax.spines.values():
        sp.set_color(GRID_COL)
    ax.grid(color=GRID_COL, linewidth=0.6, alpha=0.7)


def apply_light(ax):
    ax.set_facecolor(LIGHT_BG)
    ax.tick_params(colors=LIGHT_TEXT, labelsize=9)
    ax.xaxis.label.set_color(LIGHT_TEXT)
    ax.yaxis.label.set_color(LIGHT_TEXT)
    ax.title.set_color(LIGHT_TEXT)
    for sp in ax.spines.values():
        sp.set_color(LIGHT_GRID)
    ax.grid(color=LIGHT_GRID, linewidth=0.6, alpha=0.7)



def load_hospital_stats(path):
    print(f"\n{'=' * 70}")
    print(f"Loading Hospital-Wide Stats")
    print(f"{'=' * 70}")
    print(f"Path: {path}")

    if not os.path.exists(path):
        raise FileNotFoundError(f"Hospital stats not found: {path}")

    with open(path, 'rb') as f:
        stats = pickle.load(f)

    print(f"  Result: {stats['n_encounters']:,} encounters | "
          f"{stats['n_codes']:,} unique codes | "
          f"{stats['tail_pct']:.1f}% tail codes")

    return stats


def load_dataset_from_jsons(json_folder_path, name, prefix_len=3):
    print(f"\n{'=' * 70}")
    print(f"Loading {name}")
    print(f"{'=' * 70}")

    json_path = os.path.join(PARIS_BASE, json_folder_path)
    print(f"Path: {json_path}")

    if not os.path.exists(json_path):
        raise FileNotFoundError(f"Folder not found: {json_path}")

    json_files = sorted([f for f in os.listdir(json_path) if f.endswith('.json')])
    print(f"  Found {len(json_files)} JSON files")

    all_encounters = []
    all_codes_set = set()

    CONDITION_TYPES  = {"Condition", "condition", "Diagnosis", "diagnosis"}
    PROCEDURE_TYPES  = {"Procedure", "procedure"}

    CONDITION_KEYS   = ["code", "icd", "icd10", "icd_code"]
    PROCEDURE_KEYS   = ["code", "ops", "ops_code"]

    for json_file in tqdm(json_files, desc="  Reading graphs"):
        with open(os.path.join(json_path, json_file), 'r') as f:
            graph = json.load(f)

        encounter_ids = set()
        for node in graph.get("nodes", []):
            key = node.get("key", "")
            if key.startswith("Encounter:"):
                encounter_ids.add(key.split(":", 1)[1])

        node_to_enc = {}
        for edge in graph.get("edges", []):
            src, tgt = edge.get("source", ""), edge.get("target", "")
            if ":" not in src or ":" not in tgt:
                continue
            s_type, s_id = src.split(":", 1)
            t_type, t_id = tgt.split(":", 1)

            if s_type == "Encounter" and s_id in encounter_ids:
                node_to_enc[t_id] = s_id
            elif t_type == "Encounter" and t_id in encounter_ids:
                node_to_enc[s_id] = t_id

        enc_codes = defaultdict(set)
        for node in graph.get("nodes", []):
            key = node.get("key", "")
            if ":" not in key:
                continue
            ntype, nid = key.split(":", 1)

            if ntype in CONDITION_TYPES:
                attr_keys = CONDITION_KEYS
            elif ntype in PROCEDURE_TYPES:
                attr_keys = PROCEDURE_KEYS
            else:
                continue

            attrs = node.get("attributes", {}) or {}
            code = None

            for k in attr_keys:
                if k in attrs and attrs[k]:
                    code = str(attrs[k]).strip().upper()
                    break

            if not code:
                continue

            if code:
                if ntype in PROCEDURE_TYPES:
                    code_short = code
                else:
                    C43_TOP5 = {'C43.4', 'C43.5', 'C43.6', 'C43.7', 'C43.9'}
                    clean = code.replace(".", "").strip().upper()
                    if clean.startswith("C43") and len(clean) >= 4:
                        four_digit = f"C43.{clean[3]}"
                        if four_digit in C43_TOP5:
                            code_short = four_digit
                        else:
                            code_short = clean[:3]
                    else:
                        code_short = clean[:3]
                enc_id = node_to_enc.get(nid)
                if enc_id:
                    all_codes_set.add(code_short)
                    enc_codes[enc_id].add(code_short)
                else:
                    print(f"    [orphan code] {code_short}  (nid={nid}, ntype={ntype})")

        for enc_id in encounter_ids:
            all_encounters.append(enc_codes[enc_id])

    code_to_idx = {code: idx for idx, code in enumerate(sorted(all_codes_set))}
    n_encounters = len(all_encounters)
    n_codes = len(code_to_idx)

    label_matrix = np.zeros((n_encounters, n_codes), dtype=np.float32)

    for enc_idx, codes in enumerate(all_encounters):
        for code in codes:
            if code in code_to_idx:
                label_matrix[enc_idx, code_to_idx[code]] = 1.0

    code_counts = label_matrix.sum(axis=0)

    print(f"  Result: {n_encounters} encounters | {n_codes} unique codes | "
          f"{(code_counts > 0).sum()} with ≥1 occurrence")

    return label_matrix, code_counts, len(json_files)



def compute_entropy_distribution(code_counts, N_encounters):
    entropies = []
    frequencies = []

    for cnt in code_counts:
        if cnt == 0:
            continue
        p_k = cnt / N_encounters
        if p_k == 0 or p_k == 1:
            H = 0.0
        else:
            H = -(p_k * np.log2(p_k) + (1 - p_k) * np.log2(1 - p_k))

        entropies.append(H)
        frequencies.append(cnt)

    return np.array(entropies), np.array(frequencies)


def analyze_tail_codes(code_counts, threshold=5):
    total = (code_counts > 0).sum()
    tail = ((code_counts > 0) & (code_counts <= threshold)).sum()
    return tail, total, (tail / total * 100) if total > 0 else 0



def plot_entropy_distributions(stats_mel, stats_met, stats_hosp, save_dir):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), facecolor=DARK_BG)

    ax = axes[0]
    apply_dark(ax)

    bins = np.linspace(0, 1, 50)
    ax.hist(stats_mel['entropies'], bins=bins, alpha=0.5,
            color=COLOR_MELANOMA, label='Melanoma', density=True)
    ax.hist(stats_met['entropies'], bins=bins, alpha=0.5,
            color=COLOR_METASTATIC, label='Metastatic', density=True)
    ax.hist(stats_hosp['entropies'], bins=bins, alpha=0.4,
            color=COLOR_HOSPITAL, label='Full Hospital', density=True)

    ax.axvline(0.05, color=ACC_RED, linestyle='--', linewidth=1.5,
               label='H=0.05 threshold')

    ax.set_xlabel('Binary Entropy H(p_k) [bits]', fontsize=11)
    ax.set_ylabel('Density', fontsize=11)
    ax.set_title('Code Entropy Distribution', fontsize=12, fontweight='bold')
    ax.legend(fontsize=9, framealpha=0.9, facecolor=DARK_BG, edgecolor=GRID_COL)

    ax = axes[1]
    apply_dark(ax)

    for stats, color, label in [(stats_mel, COLOR_MELANOMA, f'Melanoma ({stats_mel["n_codes"]} codes)'),
                                (stats_met, COLOR_METASTATIC, f'Metastatic ({stats_met["n_codes"]} codes)'),
                                (stats_hosp, COLOR_HOSPITAL, f'Hospital ({stats_hosp["n_codes"]} codes)')]:
        H_sorted = np.sort(stats['entropies'])
        y = np.arange(1, len(H_sorted) + 1) / len(H_sorted)
        ax.plot(H_sorted, y, color=color, linewidth=2, label=label)

    ax.axvline(0.05, color=ACC_RED, linestyle='--', linewidth=1.5, alpha=0.7)

    ax.set_xlabel('Binary Entropy H(p_k) [bits]', fontsize=11)
    ax.set_ylabel('Cumulative Fraction of Codes', fontsize=11)
    ax.set_title('Cumulative Entropy Distribution', fontsize=12, fontweight='bold')
    ax.legend(fontsize=9, framealpha=0.9, facecolor=DARK_BG, edgecolor=GRID_COL)
    ax.set_xlim(0, 1)

    plt.tight_layout()
    path = os.path.join(save_dir, "entropy_distribution_comparison.pdf")
    plt.savefig(path, dpi=220, bbox_inches="tight", facecolor=DARK_BG)
    plt.close()
    print(f"Saved: {path}")


def plot_frequency_vs_entropy(stats_mel, stats_met, stats_hosp, save_dir):
    fig, ax = plt.subplots(1, 1, figsize=(10, 6), facecolor=DARK_BG)
    apply_dark(ax)

    ax.scatter(stats_hosp['frequencies'], stats_hosp['entropies'],
               s=8, alpha=0.3, color=COLOR_HOSPITAL, label='Full Hospital', linewidths=0)

    ax.scatter(stats_mel['frequencies'], stats_mel['entropies'],
               s=20, alpha=0.6, color=COLOR_MELANOMA, label='Melanoma')
    ax.scatter(stats_met['frequencies'], stats_met['entropies'],
               s=20, alpha=0.6, color=COLOR_METASTATIC, label='Metastatic')

    ax.axhline(0.05, color=ACC_RED, linestyle='--', linewidth=1.5,
               label='H=0.05 (near-trivial)')
    ax.axhline(0.5, color=ACC_GREEN, linestyle='--', linewidth=1.5,
               label='H=0.50 (informative)')

    ax.set_xscale('log')
    ax.set_xlabel('Code Frequency (log scale)', fontsize=11)
    ax.set_ylabel('Binary Entropy H(p_k) [bits]', fontsize=11)
    ax.set_title('Code Frequency vs Information Content', fontsize=12, fontweight='bold')
    ax.legend(fontsize=9, framealpha=0.9, facecolor=DARK_BG, edgecolor=GRID_COL)
    ax.set_ylim(-0.05, 1.05)

    plt.tight_layout()
    path = os.path.join(save_dir, "frequency_vs_entropy_comparison.pdf")
    plt.savefig(path, dpi=220, bbox_inches="tight", facecolor=DARK_BG)
    plt.close()
    print(f"Saved: {path}")


def plot_tail_comparison(stats_mel, stats_met, stats_hosp, save_dir):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), facecolor=DARK_BG)

    ax = axes[0]
    apply_dark(ax)

    datasets = ['Melanoma', 'Metastatic', 'Full\nHospital']
    tail_pcts = [stats_mel['tail_pct'], stats_met['tail_pct'], stats_hosp['tail_pct']]
    colors = [COLOR_MELANOMA, COLOR_METASTATIC, COLOR_HOSPITAL]

    bars = ax.bar(datasets, tail_pcts, color=colors, alpha=0.8, edgecolor=TEXT_COL, linewidth=1.5)

    for bar, pct in zip(bars, tail_pcts):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2., height + 1,
                f'{pct:.1f}%', ha='center', va='bottom',
                color=TEXT_COL, fontsize=11, fontweight='bold')

    ax.set_ylabel('Tail Codes % (N ≤ 5)', fontsize=11)
    ax.set_title('Tail Code Prevalence', fontsize=12, fontweight='bold')
    ax.set_ylim(0, 35)

    ax = axes[1]
    apply_dark(ax)

    def count_entropy_ranges(entropies):
        return {
            'H < 0.05': (entropies < 0.05).sum(),
            '0.05 ≤ H < 0.5': ((entropies >= 0.05) & (entropies < 0.5)).sum(),
            'H ≥ 0.5': (entropies >= 0.5).sum()
        }

    ranges_mel = count_entropy_ranges(stats_mel['entropies'])
    ranges_met = count_entropy_ranges(stats_met['entropies'])
    ranges_hosp = count_entropy_ranges(stats_hosp['entropies'])

    x = np.arange(len(ranges_mel))
    width = 0.25

    ax.bar(x - width, list(ranges_mel.values()), width,
           label='Melanoma', color=COLOR_MELANOMA, alpha=0.8)
    ax.bar(x, list(ranges_met.values()), width,
           label='Metastatic', color=COLOR_METASTATIC, alpha=0.8)
    ax.bar(x + width, list(ranges_hosp.values()), width,
           label='Full Hospital', color=COLOR_HOSPITAL, alpha=0.8)

    ax.set_ylabel('Number of Codes', fontsize=11)
    ax.set_title('Code Distribution by Entropy Range', fontsize=12, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(list(ranges_mel.keys()), rotation=0, fontsize=9)
    ax.legend(fontsize=9, framealpha=0.9, facecolor=DARK_BG, edgecolor=GRID_COL)

    plt.tight_layout()
    path = os.path.join(save_dir, "tail_and_entropy_comparison.pdf")
    plt.savefig(path, dpi=220, bbox_inches="tight", facecolor=DARK_BG)
    plt.close()
    print(f"Saved: {path}")


def plot_entropy_threshold_comparison(stats_mel, stats_met, stats_hosp, save_dir):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.patch.set_facecolor(DARK_BG)

    ax = axes[0]
    apply_dark(ax)

    valid = stats_hosp['code_counts'] > 0
    Nk_valid = stats_hosp['code_counts'][valid]
    H_valid = []
    for k in range(len(stats_hosp['code_counts'])):
        if stats_hosp['code_counts'][k] > 0:
            idx = np.where(stats_hosp['frequencies'] == stats_hosp['code_counts'][k])[0]
            H_valid.append(stats_hosp['entropies'][idx[0]] if len(idx) > 0 else 0)
    H_valid = np.array(H_valid)
    ax.scatter(np.log10(Nk_valid + 1), H_valid,
               s=6, alpha=0.25, color=COLOR_HOSPITAL, linewidths=0, label="Full Hospital")

    for stats, color, label in [(stats_mel, COLOR_MELANOMA, "Melanoma"),
                                (stats_met, COLOR_METASTATIC, "Metastatic")]:
        valid = stats['code_counts'] > 0
        Nk_valid = stats['code_counts'][valid]
        H_valid = []
        for k in range(len(stats['code_counts'])):
            if stats['code_counts'][k] > 0:
                idx = np.where(stats['frequencies'] == stats['code_counts'][k])[0]
                H_valid.append(stats['entropies'][idx[0]] if len(idx) > 0 else 0)
        H_valid = np.array(H_valid)

        ax.scatter(np.log10(Nk_valid + 1), H_valid,
                   s=15, alpha=0.6, color=color, linewidths=0, label=label)

    H_thresholds_plot = [0.05, 0.10, 0.50]
    colors_thr = [ACC_RED, ACC_GOLD, ACC_GREEN]
    for H_thr, col in zip(H_thresholds_plot, colors_thr):
        ax.axhline(H_thr, color=col, lw=1.5, linestyle="--",
                   label=rf"$H_\min = {H_thr}$ bits", alpha=0.9)

    ax.set_xlabel(r"$\log_{10}(N_k + 1)$", fontsize=11)
    ax.set_ylabel(r"$H(p_k)$  [bits]", fontsize=11)
    ax.set_title(r"Entropy $H(p_k)$ vs. Code Frequency", fontsize=12, fontweight="bold")
    ax.legend(fontsize=8, framealpha=0.3, labelcolor=TEXT_COL, ncol=2)

    ax = axes[1]
    apply_dark(ax)

    H_thr_range = np.linspace(0.001, 0.8, 200)

    for stats, color, label in [(stats_mel, COLOR_MELANOMA, "Melanoma"),
                                (stats_met, COLOR_METASTATIC, "Metastatic"),
                                (stats_hosp, COLOR_HOSPITAL, "Full Hospital")]:
        n_retained = [(stats['entropies'] >= h).sum() for h in H_thr_range]
        lw = 2.0 if stats == stats_hosp else 2.5
        alpha = 0.7 if stats == stats_hosp else 1.0
        ax.plot(H_thr_range, n_retained, color=color, lw=lw, alpha=alpha, label=label)

    for H_thr, col in zip(H_thresholds_plot, colors_thr):
        ax.axvline(H_thr, color=col, lw=1.5, linestyle="--", alpha=0.7)

    ax.set_xlabel(r"Entropy threshold $H_\min$ [bits]", fontsize=11)
    ax.set_ylabel("Number of codes retained", fontsize=11)
    ax.set_title("Vocabulary Size vs. Entropy Threshold", fontsize=12, fontweight="bold")
    ax.legend(fontsize=9, framealpha=0.3, labelcolor=TEXT_COL)

    plt.tight_layout()
    path = os.path.join(save_dir, "entropy_threshold_comparison.pdf")
    plt.savefig(path, dpi=220, bbox_inches="tight", facecolor=DARK_BG)
    plt.close()
    print(f"Saved: {path}")


def plot_entropy_threshold_split_light(stats_mel, stats_met, stats_hosp, save_dir):

    fig, ax = plt.subplots(1, 1, figsize=(8, 6))
    fig.patch.set_facecolor(LIGHT_BG)
    apply_light(ax)

    valid = stats_hosp['code_counts'] > 0
    Nk_valid = stats_hosp['code_counts'][valid]
    H_valid = []
    for k in range(len(stats_hosp['code_counts'])):
        if stats_hosp['code_counts'][k] > 0:
            idx = np.where(stats_hosp['frequencies'] == stats_hosp['code_counts'][k])[0]
            H_valid.append(stats_hosp['entropies'][idx[0]] if len(idx) > 0 else 0)
    H_valid = np.array(H_valid)
    ax.scatter(np.log10(Nk_valid + 1), H_valid,
               s=8, alpha=0.3, color=COLOR_HOSPITAL, linewidths=0, label="Full Hospital")

    for stats, color, label in [(stats_mel, COLOR_MELANOMA, "Melanoma"),
                                (stats_met, COLOR_METASTATIC, "Metastatic")]:
        valid = stats['code_counts'] > 0
        Nk_valid = stats['code_counts'][valid]
        H_valid = []
        for k in range(len(stats['code_counts'])):
            if stats['code_counts'][k] > 0:
                idx = np.where(stats['frequencies'] == stats['code_counts'][k])[0]
                H_valid.append(stats['entropies'][idx[0]] if len(idx) > 0 else 0)
        H_valid = np.array(H_valid)

        ax.scatter(np.log10(Nk_valid + 1), H_valid,
                   s=20, alpha=0.7, color=color, linewidths=0, label=label)

    H_thresholds_plot = [0.05, 0.10, 0.50]
    colors_thr = [ACC_RED, ACC_GOLD, ACC_GREEN]
    for H_thr, col in zip(H_thresholds_plot, colors_thr):
        ax.axhline(H_thr, color=col, lw=1.5, linestyle="--",
                   label=rf"$H_{{\min}} = {H_thr}$ bits", alpha=0.9)

    ax.set_xlabel(r"$\log_{10}(N_k + 1)$", fontsize=11)
    ax.set_ylabel(r"$H(p_k)$  [bits]", fontsize=11)
    ax.set_title(r"Entropy $H(p_k)$ vs. Code Frequency", fontsize=12, fontweight="bold")
    ax.legend(fontsize=8, framealpha=0.9, facecolor=LIGHT_BG, edgecolor=LIGHT_GRID, ncol=2)

    plt.tight_layout()
    path = os.path.join(save_dir, "entropy_threshold_left_light.pdf")
    plt.savefig(path, dpi=220, bbox_inches="tight", facecolor=LIGHT_BG)
    plt.close()
    print(f"Saved: {path}")

    fig, ax = plt.subplots(1, 1, figsize=(8, 6))
    fig.patch.set_facecolor(LIGHT_BG)
    apply_light(ax)

    H_thr_range = np.linspace(0.001, 0.8, 200)

    for stats, color, label in [(stats_mel, COLOR_MELANOMA, "Melanoma"),
                                (stats_met, COLOR_METASTATIC, "Metastatic"),
                                (stats_hosp, COLOR_HOSPITAL, "Full Hospital")]:
        n_retained = [(stats['entropies'] >= h).sum() for h in H_thr_range]
        lw = 2.0 if stats == stats_hosp else 2.5
        alpha = 0.7 if stats == stats_hosp else 1.0
        ax.plot(H_thr_range, n_retained, color=color, lw=lw, alpha=alpha, label=label)

    for H_thr, col in zip(H_thresholds_plot, colors_thr):
        ax.axvline(H_thr, color=col, lw=1.5, linestyle="--",
                   label=rf"$H_{{\min}} = {H_thr}$ bits", alpha=0.7)

    ax.set_xlabel(r"Entropy threshold $H_{\min}$ [bits]", fontsize=11)
    ax.set_ylabel("Number of codes retained", fontsize=11)
    ax.set_title("Vocabulary Size vs. Entropy Threshold", fontsize=12, fontweight="bold")
    ax.legend(fontsize=9, framealpha=0.9, facecolor=LIGHT_BG, edgecolor=LIGHT_GRID)

    plt.tight_layout()
    path = os.path.join(save_dir, "entropy_threshold_right_light.pdf")
    plt.savefig(path, dpi=220, bbox_inches="tight", facecolor=LIGHT_BG)
    plt.close()
    print(f"Saved: {path}")



def print_summary_stats(stats_mel, stats_met, stats_hosp):
    print("\n" + "=" * 75)
    print("  SUMMARY STATISTICS")
    print("=" * 75)

    for name, stats in [("Melanoma Full", stats_mel),
                        ("Metastatic Subcohort", stats_met),
                        ("Full Hospital", stats_hosp)]:
        print(f"\n  {name}:")
        if stats.get('n_patients'):
            print(f"    Patients         : {stats['n_patients']:,}")
        print(f"    Encounters       : {stats['n_encounters']:,}")
        print(f"    Unique codes     : {stats['n_codes']:,}")
        print(f"    Tail codes (≤5)  : {stats['tail_count']} ({stats['tail_pct']:.1f}%)")
        print(f"    Mean entropy     : {stats['entropies'].mean():.4f} bits")
        print(f"    Median entropy   : {np.median(stats['entropies']):.4f} bits")
        print(f"    Codes H < 0.05   : {(stats['entropies'] < 0.05).sum()} "
              f"({(stats['entropies'] < 0.05).sum() / len(stats['entropies']) * 100:.1f}%)")
        print(f"    Codes H ≥ 0.5    : {(stats['entropies'] >= 0.5).sum()} "
              f"({(stats['entropies'] >= 0.5).sum() / len(stats['entropies']) * 100:.1f}%)")

    print("=" * 75 + "\n")


def print_latex_table(stats_mel, stats_met, stats_hosp):
    print("\n" + "=" * 75)
    print("  LATEX TABLE: Three-Way Dataset Comparison")
    print("=" * 75)

    print(r"\begin{table}[h]")
    print(r"\centering")
    print(r"\small")
    print(r"\caption{Information boundary comparison across three scales: specialized")
    print(r"         melanoma cohorts vs hospital-wide baseline.}")
    print(r"\label{tab:info_boundary_comparison_hospital}")
    print(r"\begin{tabular}{lrrrrr}")
    print(r"\toprule")
    print(r"Dataset & Encounters & Codes & Tail\%$^*$ & H$<$0.05 & H$\geq$0.5 \\")
    print(r"\midrule")

    for name, stats in [("Melanoma", stats_mel),
                        ("Metastatic", stats_met),
                        ("Full Hospital", stats_hosp)]:
        print(f"  {name} & {stats['n_encounters']:,} & "
              f"{stats['n_codes']:,} & "
              f"{stats['tail_pct']:.1f} & "
              f"{(stats['entropies'] < 0.05).sum()} & "
              f"{(stats['entropies'] >= 0.5).sum()} \\\\")

    print(r"\bottomrule")
    print(r"\end{tabular}")
    print(r"\begin{tablenotesize}")
    print(r"$^*$Codes with N $\leq$ 5 encounters")
    print(r"\end{tablenotesize}")
    print(r"\end{table}")
    print("=" * 75 + "\n")



def main():
    print("\n" + "=" * 75)
    print("  INFORMATION BOUNDARY COMPARISON")
    print("  Melanoma vs Metastatic vs Full Hospital")
    print("=" * 75)

    stats_hospital = load_hospital_stats(HOSPITAL_STATS_PATH)

    label_matrix_mel, code_counts_mel, n_patients_mel = load_dataset_from_jsons(
        MELANOMA_RAW_FOLDER, "Melanoma Full Cohort"
    )
    label_matrix_met, code_counts_met, n_patients_met = load_dataset_from_jsons(
        METASTATIC_RAW_FOLDER, "Metastatic Subcohort"
    )

    print("\nAnalyzing Melanoma Full...")
    entropies_mel, frequencies_mel = compute_entropy_distribution(
        code_counts_mel, label_matrix_mel.shape[0]
    )
    tail_count_mel, total_mel, tail_pct_mel = analyze_tail_codes(code_counts_mel)

    stats_melanoma = {
        'n_patients': n_patients_mel,
        'n_encounters': label_matrix_mel.shape[0],
        'n_codes': (code_counts_mel > 0).sum(),
        'tail_count': tail_count_mel,
        'tail_pct': tail_pct_mel,
        'entropies': entropies_mel,
        'frequencies': frequencies_mel,
        'code_counts': code_counts_mel
    }

    print("Analyzing Metastatic Subcohort...")
    entropies_met, frequencies_met = compute_entropy_distribution(
        code_counts_met, label_matrix_met.shape[0]
    )
    tail_count_met, total_met, tail_pct_met = analyze_tail_codes(code_counts_met)

    stats_metastatic = {
        'n_patients': n_patients_met,
        'n_encounters': label_matrix_met.shape[0],
        'n_codes': (code_counts_met > 0).sum(),
        'tail_count': tail_count_met,
        'tail_pct': tail_pct_met,
        'entropies': entropies_met,
        'frequencies': frequencies_met,
        'code_counts': code_counts_met
    }

    print_summary_stats(stats_melanoma, stats_metastatic, stats_hospital)
    print_latex_table(stats_melanoma, stats_metastatic, stats_hospital)

    print("\n" + "=" * 75)
    print("  DIAGNOSTIC: Raw codes vs script-truncated codes (Melanoma)")
    print("=" * 75)

    from collections import Counter as _Counter
    C43_TOP5 = {'C43.4', 'C43.5', 'C43.6', 'C43.7', 'C43.9'}

    raw_codes_counter = _Counter()
    truncated_codes = set()

    _json_path = os.path.join(PARIS_BASE, MELANOMA_RAW_FOLDER)
    for _fname in sorted(os.listdir(_json_path)):
        if not _fname.endswith('.json'):
            continue
        with open(os.path.join(_json_path, _fname)) as _fh:
            _g = json.load(_fh)
        for _node in _g.get("nodes", []):
            _key = _node.get("key", "")
            if ":" not in _key:
                continue
            _ntype = _key.split(":", 1)[0]
            if _ntype not in ("Condition", "condition", "Diagnosis", "diagnosis",
                              "Procedure", "procedure"):
                continue
            _code = _node.get("attributes", {}).get("code", "")
            if not _code:
                continue
            raw_codes_counter[_code] += 1
            _c = str(_code).strip().upper()
            if _ntype in ("Procedure", "procedure"):
                truncated_codes.add(_c)
            else:
                _clean = _c.replace(".", "")
                if _clean.startswith("C43") and len(_clean) >= 4:
                    _four = f"C43.{_clean[3]}"
                    truncated_codes.add(_four if _four in C43_TOP5 else _clean[:3])
                else:
                    truncated_codes.add(_clean[:3])

    print(f"  Raw unique codes (no truncation) : {len(raw_codes_counter)}")
    print(f"  After truncation (this script)   : {len(truncated_codes)}")
    print(f"  Loader reported                  : 948  <- expected target")
    print(f"  Difference script vs loader      : {len(truncated_codes) - 948:+d}")

    _ops_raw   = [c for c in raw_codes_counter if c.startswith("OPS_")]
    _icd_dot   = [c for c in raw_codes_counter if "." in c and not c.startswith("OPS_")]
    _icd_nodot = [c for c in raw_codes_counter if "." not in c and not c.startswith("OPS_")]
    print(f"\n  Code format breakdown (raw):")
    print(f"    OPS_ prefixed (already converted) : {len(_ops_raw)}")
    print(f"    ICD with dot (e.g. C43.5)         : {len(_icd_dot)}")
    print(f"    ICD without dot (e.g. C431)       : {len(_icd_nodot)}")

    print(f"\n  Sample raw codes (first 20 by frequency):")
    for _code, _cnt in raw_codes_counter.most_common(20):
        print(f"    {_code:25s}  count={_cnt}")
    _script_vocab = set()
    _C43_TOP5 = {'C43.4', 'C43.5', 'C43.6', 'C43.7', 'C43.9'}
    for _fname2 in sorted(os.listdir(_json_path)):
        if not _fname2.endswith('.json'):
            continue
        with open(os.path.join(_json_path, _fname2)) as _fh2:
            _g2 = json.load(_fh2)
        for _node2 in _g2.get("nodes", []):
            _key2 = _node2.get("key","")
            if ":" not in _key2:
                continue
            _ntype2, _nid2 = _key2.split(":",1)
            if _ntype2 not in ("Condition","condition","Diagnosis","diagnosis","Procedure","procedure"):
                continue
            _attrs2 = _node2.get("attributes",{}) or {}
            _code2 = _attrs2.get("code","")
            if not _code2:
                continue
            _c2 = str(_code2).strip().upper()
            if _ntype2 in ("Procedure","procedure"):
                _cs2 = _c2
            else:
                _cl2 = _c2.replace(".","")
                if _cl2.startswith("C43") and len(_cl2) >= 4:
                    _f2 = f"C43.{_cl2[3]}"
                    _cs2 = _f2 if _f2 in _C43_TOP5 else _cl2[:3]
                else:
                    _cs2 = _cl2[:3]
            _script_vocab.add(_cs2)

    _raw_vocab = set(raw_codes_counter.keys())
    _extra = sorted(_script_vocab - _raw_vocab)
    _missing = sorted(_raw_vocab - _script_vocab)
    print(f"  Script vocab (rebuilt, no enc filter): {len(_script_vocab)}")
    print(f"  Extra in script vs raw  ({len(_extra)}): {_extra}")
    print(f"  Missing in script vs raw ({len(_missing)}): {_missing[:20]}")
    print("=" * 75 + "\n")

    print("\nGenerating comparison plots with hospital baseline...")
    plot_entropy_distributions(stats_melanoma, stats_metastatic, stats_hospital, SAVE_DIR)
    plot_frequency_vs_entropy(stats_melanoma, stats_metastatic, stats_hospital, SAVE_DIR)
    plot_tail_comparison(stats_melanoma, stats_metastatic, stats_hospital, SAVE_DIR)
    plot_entropy_threshold_comparison(stats_melanoma, stats_metastatic, stats_hospital, SAVE_DIR)

    print("\nGenerating split light-theme plots...")
    plot_entropy_threshold_split_light(stats_melanoma, stats_metastatic, stats_hospital, SAVE_DIR)

    print(f"\n✓ Complete. Plots saved to: {SAVE_DIR}")
    print("=" * 75 + "\n")


if __name__ == "__main__":
    main()
