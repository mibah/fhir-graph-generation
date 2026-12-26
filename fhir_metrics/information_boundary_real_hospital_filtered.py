import sys
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
from tqdm import tqdm
from collections import Counter
from scipy.sparse import lil_matrix, csr_matrix
import pickle
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

from sqlalchemy import text

try:
    import utils.fhir_connector
    engine = utils.fhir_connector.get_engine()
    print("✓ Connected to FHIR database")
except ImportError:
    print("ERROR: Could not import utils.fhir_connector")
    sys.exit(1)
except Exception as e:
    print(f"ERROR: Database connection failed: {e}")
    sys.exit(1)

SAVE_DIR = "./plots/real_hospital_data_filtered"
CACHE_DIR = "./cache"
TIME_WINDOW_YEARS = 5
FREQ_BUCKETS = [1, 5, 10, 20, 50, 100, 200, 500, int(1e9)]
USE_CACHE = True

EXCLUDE_PREFIXES = [
    'GB',
    '0',
    '1-',
    '3-',
    '5-',
    '6-',
    '8-',
    '9-',
]

EXCLUDE_EXACT = [
    'PVK',
    'Schmerz - Se',
]

DARK_BG   = "#0e1117"
GRID_COL  = "#1e2330"
TEXT_COL  = "#d0d8f0"
ACC_BLUE  = "#4a9eff"
ACC_GOLD  = "#f0c040"
ACC_RED   = "#ff5a5a"
ACC_GREEN = "#40d080"
ACC_PURP  = "#c080ff"

def apply_dark(ax):
    ax.set_facecolor(DARK_BG)
    ax.tick_params(colors=TEXT_COL, labelsize=9)
    ax.xaxis.label.set_color(TEXT_COL)
    ax.yaxis.label.set_color(TEXT_COL)
    ax.title.set_color(TEXT_COL)
    for sp in ax.spines.values():
        sp.set_color(GRID_COL)
    ax.grid(color=GRID_COL, linewidth=0.6, alpha=0.7)



def is_diagnostic_code(code):
    if pd.isna(code) or not isinstance(code, str):
        return False
    
    code = code.strip()
    
    if code in EXCLUDE_EXACT:
        return False
    
    for prefix in EXCLUDE_PREFIXES:
        if code.startswith(prefix):
            return False
    
    if len(code) > 0 and code[0].isalpha() and code[0] in 'ABCDEFGHIJKLMNOPQRSTUVWXYZ':
        return True
    
    return False


def filter_diagnostic_codes(df):
    print(f"\n{'='*75}")
    print(f"FILTERING NON-DIAGNOSTIC CODES")
    print(f"{'='*75}")
    print(f"  Original codes: {df['code'].nunique():,}")
    print(f"  Original rows: {len(df):,}")
    
    mask = df['code'].apply(is_diagnostic_code)
    df_filtered = df[mask].copy()
    
    print(f"\n  After filtering:")
    print(f"  Diagnostic codes: {df_filtered['code'].nunique():,}")
    print(f"  Diagnostic rows: {len(df_filtered):,}")
    print(f"  Removed: {len(df) - len(df_filtered):,} rows ({(1 - len(df_filtered)/len(df))*100:.1f}%)")
    
    removed_codes = set(df['code'].unique()) - set(df_filtered['code'].unique())
    removed_sorted = sorted(removed_codes, key=lambda c: df[df['code'] == c].shape[0], reverse=True)
    
    print(f"\n  Top 10 removed codes:")
    for i, code in enumerate(removed_sorted[:10], 1):
        count = df[df['code'] == code].shape[0]
        print(f"    {i:2d}. {code:15s}  N={count:,}")
    
    print(f"{'='*75}\n")
    
    return df_filtered





def load_encounter_codes_from_db(engine, time_window_years=5):
    os.makedirs(CACHE_DIR, exist_ok=True)
    cache_file_pkl = os.path.join(CACHE_DIR, f"encounter_codes_FILTERED_{time_window_years}y.pkl")
    
    if USE_CACHE and os.path.exists(cache_file_pkl):
        print(f"\n{'='*75}")
        print(f"LOADING FILTERED DATA FROM CACHE")
        print(f"{'='*75}")
        with open(cache_file_pkl, 'rb') as f:
            df = pickle.load(f)
        cache_age = datetime.now() - datetime.fromtimestamp(os.path.getmtime(cache_file_pkl))
        print(f"  Cache age: {cache_age.days} days")
        print(f"  Diagnostic codes: {df['code'].nunique():,}")
        print(f"  Rows: {len(df):,}")
        return df
    
    raw_cache = os.path.join(CACHE_DIR, f"encounter_codes_{time_window_years}y.pkl")
    
    if os.path.exists(raw_cache):
        print(f"\n{'='*75}")
        print(f"LOADING RAW DATA FROM CACHE")
        print(f"{'='*75}")
        with open(raw_cache, 'rb') as f:
            df_raw = pickle.load(f)
        print(f"  ✓ Loaded raw data from cache")
    else:
        query_str = f"""
        SELECT 
          e._id AS encounter_id,
          fhirql_code(ccc.code) AS code,
          fmx_read_code(ccc.system) AS code_system,
          LOWER(ep.start) AS encounter_start
        FROM encounter e
        JOIN encounter_period ep ON ep._resource = e._id
        JOIN encounter_type_coding etc ON etc._resource = e._id
        JOIN condition_encounter ce ON ce._reference_id = e._id AND ce._reference_type = 'Encounter'
        JOIN condition c ON c._id = ce._resource
        JOIN condition_code_coding ccc ON ccc._resource = c._id
        WHERE fhirql_code(ccc.code) IS NOT NULL
          AND LOWER(ep.start) >= (NOW() - INTERVAL '{time_window_years} years')
          AND (
            LOWER(fmx_code(etc.code)) NOT LIKE '%vorstationaer%'
            AND LOWER(fmx_code(etc.code)) NOT LIKE '%nachstationaer%'
          )
        ORDER BY e._id;
        """
        
        print(f"\n{'='*75}")
        print(f"QUERYING DATABASE...")
        print(f"{'='*75}")
        
        with engine.connect() as connection:
            df_raw = pd.read_sql_query(text(query_str), connection)
        
        print(f"  ✓ Query complete: {len(df_raw):,} rows")
    
    df_filtered = filter_diagnostic_codes(df_raw)
    
    print(f"  💾 Saving filtered cache...")
    with open(cache_file_pkl, 'wb') as f:
        pickle.dump(df_filtered, f)
    print(f"  ✓ Cached to: {cache_file_pkl}")
    
    return df_filtered




def build_encounter_code_matrix(df):
    print(f"\n{'='*75}")
    print(f"BUILDING ENCOUNTER × CODE MATRIX")
    print(f"{'='*75}")
    
    unique_encounters = df['encounter_id'].unique()
    unique_codes = df['code'].unique()
    
    encounter_to_idx = {enc: i for i, enc in enumerate(unique_encounters)}
    code_to_idx = {code: i for i, code in enumerate(unique_codes)}
    
    N_encounters = len(unique_encounters)
    N_codes = len(unique_codes)
    
    print(f"  Matrix shape: {N_encounters:,} encounters × {N_codes:,} codes")
    print(f"  Estimated dense size: {N_encounters * N_codes * 4 / 1e9:.1f} GB")
    print(f"  → Keeping SPARSE to avoid memory issues")
    print(f"  Building sparse matrix...")
    
    matrix = lil_matrix((N_encounters, N_codes), dtype=np.float32)
    
    for _, row in tqdm(df.iterrows(), total=len(df), desc="  Processing rows"):
        enc_idx = encounter_to_idx[row['encounter_id']]
        code_idx = code_to_idx[row['code']]
        matrix[enc_idx, code_idx] = 1.0
    
    print(f"  Converting to CSR format...")
    label_matrix = matrix.tocsr()
    code_counts = np.array(label_matrix.sum(axis=0)).flatten()
    
    print(f"  ✓ Matrix built successfully")
    print(f"    Non-zero entries: {label_matrix.nnz:,}")
    print(f"    Sparsity: {(1 - label_matrix.nnz / (N_encounters * N_codes)) * 100:.2f}%")
    
    return label_matrix, code_to_idx, encounter_to_idx, code_counts


def estimate_bayes_error(label_matrix, code_counts):
    N = label_matrix.shape[0]
    bayes = {}
    
    for k, cnt in enumerate(code_counts):
        p_k = float(cnt / N) if N > 0 else 0.0
        lb = min(p_k, 1 - p_k)
        
        if 0 < p_k < 1:
            H = -p_k * np.log2(p_k) - (1 - p_k) * np.log2(1 - p_k)
        else:
            H = 0.0
        
        bayes[k] = {
            "lower_bound": lb,
            "entropy": float(H),
            "p_k": p_k,
        }
    
    return bayes


def compute_baseline_metrics(label_matrix):
    N = label_matrix.shape[0]
    C = label_matrix.shape[1]
    pos = np.array(label_matrix.sum(axis=0)).flatten()
    neg = N - pos
    
    metrics = {}
    for k in range(C):
        p, n, br = pos[k], neg[k], pos[k] / N
        
        prec_ap = float(p / N)
        rec_ap = 1.0 if p > 0 else 0.0
        f1_ap = 2 * prec_ap * rec_ap / (prec_ap + rec_ap + 1e-9)
        
        if br >= 0.5:
            tp, fp, fn = p, n, 0
        else:
            tp, fp, fn = 0, 0, p
        prec_br = float(tp / (tp + fp + 1e-9))
        rec_br = float(tp / (tp + fn + 1e-9))
        f1_br = 2 * prec_br * rec_br / (prec_br + rec_br + 1e-9)
        
        metrics[k] = {
            "always_pos": {"precision": prec_ap, "recall": rec_ap, "f1": float(f1_ap)},
            "base_rate": {"precision": prec_br, "recall": rec_br, "f1": float(f1_br)},
            "N_pos": int(p),
            "N_neg": int(n),
            "base_rate_val": float(br),
        }
    
    return metrics


def print_summary(code_counts, bayes, code_to_idx, n_encounters):
    codes = list(bayes.keys())
    Nk = np.array([code_counts[k] for k in codes])
    H_vals = np.array([bayes[k]["entropy"] for k in codes])
    lb_vals = np.array([bayes[k]["lower_bound"] for k in codes])
    mask = Nk > 0
    
    idx_to_code = {v: k for k, v in code_to_idx.items()}
    
    print("\n" + "="*75)
    print("  INFORMATION BOUNDARY SUMMARY (FILTERED DIAGNOSTIC CODES)")
    print("="*75)
    print(f"  Total encounters: {n_encounters:,}")
    print(f"  Total codes: {len(codes):,}")
    print(f"  Codes with N=0: {(Nk == 0).sum():,}")
    print(f"  Codes with N ≤ 5: {(Nk <= 5).sum():,}")
    print(f"  Codes with N ≤ 20: {(Nk <= 20).sum():,}")
    print(f"  Codes with N > 100: {(Nk > 100).sum():,}")
    print()
    print(f"  Mean Bayes lower bound: {lb_vals[mask].mean():.4f}")
    print(f"  Mean entropy H(p_k): {H_vals[mask].mean():.4f} bits")
    print(f"  Codes with H < 0.05 bits: {(H_vals[mask] < 0.05).sum():,} "
          f"({(H_vals[mask] < 0.05).sum() / mask.sum() * 100:.1f}%) "
          f"← near-trivial")
    print(f"  Codes with H > 0.5 bits: {(H_vals[mask] > 0.5).sum():,} "
          f"({(H_vals[mask] > 0.5).sum() / mask.sum() * 100:.1f}%) "
          f"← genuinely uncertain")
    
    print("\n  Top 10 most frequent codes:")
    top_10_idx = np.argsort(Nk)[::-1][:10]
    for rank, idx in enumerate(top_10_idx, 1):
        code_name = idx_to_code.get(idx, f"code_{idx}")
        print(f"    {rank:2d}. {code_name:12s}  N={Nk[idx]:6.0f}  "
              f"p={Nk[idx]/n_encounters:.4f}  H={H_vals[idx]:.3f} bits")
    
    print("\n  10 rarest codes (N > 0):")
    nonzero_mask = Nk > 0
    nonzero_idx = np.where(nonzero_mask)[0]
    bottom_10_idx = nonzero_idx[np.argsort(Nk[nonzero_mask])[:10]]
    for rank, idx in enumerate(bottom_10_idx, 1):
        code_name = idx_to_code.get(idx, f"code_{idx}")
        print(f"    {rank:2d}. {code_name:12s}  N={Nk[idx]:6.0f}  "
              f"p={Nk[idx]/n_encounters:.6f}  H={H_vals[idx]:.3f} bits")
    
    print("="*75 + "\n")


def print_latex_table(code_counts, bm, bayes):
    edges = FREQ_BUCKETS
    codes = list(bm.keys())
    Nk = np.array([code_counts[k] for k in codes])
    
    rows = []
    for lo, hi in zip([0] + edges[:-1], edges):
        sel = [k for k, n in zip(codes, Nk) if lo < n <= hi]
        if not sel:
            continue
        lbl = f"$[{int(lo)+1},{int(hi)}]$" if hi < 1e9 else f"$>{int(lo)}$"
        n_c = len(sel)
        mp = np.mean([bayes[k]["p_k"] for k in sel])
        mH = np.mean([bayes[k]["entropy"] for k in sel])
        mlb = np.mean([bayes[k]["lower_bound"] for k in sel])
        apf1 = np.mean([bm[k]["always_pos"]["f1"] for k in sel])
        brf1 = np.mean([bm[k]["base_rate"]["f1"] for k in sel])
        rows.append((lbl, n_c, mp, mH, mlb, apf1, brf1))
    
    print("\n" + "="*75)
    print("  LATEX TABLE: Information Boundary (Filtered Diagnostic Codes)")
    print("="*75)
    print(r"\begin{table}[h]")
    print(r"\centering")
    print(r"\caption{Information boundary: filtered diagnostic ICD codes only.}")
    print(r"\label{tab:info_boundary_filtered}")
    print(r"\begin{tabular}{lrrrrrr}")
    print(r"\toprule")
    print(r"Bucket & \#codes & $\bar{p}_k$ & $H(p_k)$ & "
          r"$\varepsilon^{\mathrm{Bayes}}$ & F1$^+$ & F1$^{\mathrm{br}}$ \\")
    print(r"\midrule")
    for lbl, n_c, mp, mH, mlb, apf1, brf1 in rows:
        print(f"  {lbl} & {n_c} & {mp:.4f} & {mH:.3f} & "
              f"{mlb:.4f} & {apf1:.3f} & {brf1:.3f} \\\\")
    print(r"\bottomrule")
    print(r"\end{tabular}")
    print(r"\end{table}")
    print("="*75 + "\n")


def plot_entropy_distribution(code_counts, bayes, save_dir):
    codes = list(bayes.keys())
    H_vals = np.array([bayes[k]["entropy"] for k in codes])
    Nk = np.array([code_counts[k] for k in codes])
    H_valid = H_vals[Nk > 0]
    
    fig, ax = plt.subplots(figsize=(10, 6))
    fig.patch.set_facecolor(DARK_BG)
    apply_dark(ax)
    
    bins = np.linspace(0, 1, 51)
    ax.hist(H_valid, bins=bins, color=ACC_BLUE, alpha=0.85, edgecolor=DARK_BG)
    ax.axvline(0.05, color=ACC_RED, lw=2, linestyle="--",
               label=r"Trivial threshold $H=0.05$ bits")
    ax.axvline(0.50, color=ACC_GOLD, lw=2, linestyle=":",
               label=r"Informative threshold $H=0.5$ bits")
    
    n_trivial = (H_valid < 0.05).sum()
    n_total = len(H_valid)
    
    ax.set_title(f"Filtered Diagnostic Codes: Entropy Distribution\n"
                 f"{n_trivial:,} / {n_total:,} codes near-trivial "
                 f"({n_trivial/n_total*100:.1f}%)",
                 fontsize=12, fontweight="bold")
    ax.set_xlabel(r"$H(p_k)$ [bits]", fontsize=11)
    ax.set_ylabel("Number of codes", fontsize=11)
    ax.legend(fontsize=9, framealpha=0.3, labelcolor=TEXT_COL)
    
    plt.tight_layout()
    os.makedirs(save_dir, exist_ok=True)
    path = os.path.join(save_dir, "entropy_distribution.png")
    plt.savefig(path, dpi=220, bbox_inches="tight", facecolor=DARK_BG)
    plt.close()
    print(f"  ✓ Saved: {path}")


def plot_recall_vs_logN(code_counts, bayes, save_dir):
    codes = [k for k in range(len(code_counts)) if code_counts[k] > 0]
    Nk = np.array([code_counts[k] for k in codes])
    p_k = np.array([bayes[k]["p_k"] for k in codes])
    H = np.array([bayes[k]["entropy"] for k in codes])
    logNk = np.log10(Nk)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    fig.patch.set_facecolor(DARK_BG)
    apply_dark(ax)
    
    norm = Normalize(vmin=0, vmax=1)
    ax.scatter(logNk, p_k, c=H, cmap="plasma", norm=norm,
               s=22, alpha=0.8, linewidths=0, zorder=3)
    
    s = np.argsort(logNk)
    if len(s) >= 3:
        w = max(1, len(s) // 15)
        roll = np.convolve(p_k[s], np.ones(w) / w, mode='valid')
        rx = logNk[s][w // 2: w // 2 + len(roll)]
        ax.plot(rx, roll, color=ACC_BLUE, lw=2.5,
                label=r"Rolling mean $p_k$", zorder=4)
    
    ax.fill_between(np.sort(logNk), 0, p_k[np.argsort(logNk)],
                     alpha=0.12, color=ACC_RED,
                     label="Bayes lower-bound region")
    
    cbar = plt.colorbar(ScalarMappable(norm=norm, cmap="plasma"), ax=ax)
    cbar.set_label(r"$H(p_k)$ [bits]", color=TEXT_COL, fontsize=10)
    cbar.ax.yaxis.set_tick_params(color=TEXT_COL, labelsize=8)
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color=TEXT_COL)
    
    ax.set_xlabel(r"$\log_{10}(N_k)$ — code frequency", fontsize=11)
    ax.set_ylabel(r"$p_k$ (base rate)", fontsize=11)
    ax.set_title("Information Boundary: Filtered Diagnostic Codes",
                 fontsize=12, fontweight="bold")
    ax.legend(fontsize=9, framealpha=0.3, labelcolor=TEXT_COL, loc="upper left")
    ax.set_xlim(left=0)
    ax.set_ylim(-0.02, 1.02)
    
    path = os.path.join(save_dir, "recall_vs_logN.png")
    plt.savefig(path, dpi=220, bbox_inches="tight", facecolor=DARK_BG)
    plt.close()
    print(f"  ✓ Saved: {path}")


def plot_bayes_error(code_counts, bayes, save_dir):
    codes = [k for k in range(len(code_counts)) if code_counts[k] > 0]
    Nk = np.array([code_counts[k] for k in codes])
    lb = np.array([bayes[k]["lower_bound"] for k in codes])
    H = np.array([bayes[k]["entropy"] for k in codes])
    logNk = np.log10(Nk)
    
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.patch.set_facecolor(DARK_BG)
    
    norm = Normalize(vmin=logNk.min(), vmax=logNk.max())
    
    ax = axes[0]
    apply_dark(ax)
    ax.scatter(logNk, lb, c=logNk, cmap="viridis", norm=norm,
               s=18, alpha=0.75, linewidths=0, zorder=3)
    ax.set_xlabel(r"$\log_{10}(N_k)$", fontsize=11)
    ax.set_ylabel(r"Bayes error $\min(p_k, 1-p_k)$", fontsize=10)
    ax.set_title("Bayes Error Lower Bound", fontsize=12, fontweight="bold")
    
    ax = axes[1]
    apply_dark(ax)
    ax.scatter(logNk, H, c=logNk, cmap="viridis", norm=norm,
               s=18, alpha=0.75, linewidths=0, zorder=3)
    ax.axhline(1.0, color=ACC_GOLD, lw=1.5, linestyle="--",
               label=r"Max entropy $H=1$ bit")
    ax.axhline(0.05, color=ACC_RED, lw=1.5, linestyle=":",
               label=r"Trivial $H=0.05$ bits")
    ax.set_xlabel(r"$\log_{10}(N_k)$", fontsize=11)
    ax.set_ylabel(r"$H(p_k)$ [bits]", fontsize=10)
    ax.set_title("Information Content", fontsize=12, fontweight="bold")
    ax.legend(fontsize=9, framealpha=0.3, labelcolor=TEXT_COL)
    
    plt.tight_layout(pad=2)
    path = os.path.join(save_dir, "bayes_error_estimate.png")
    plt.savefig(path, dpi=220, bbox_inches="tight", facecolor=DARK_BG)
    plt.close()
    print(f"  ✓ Saved: {path}")


def plot_bucketed_baseline(code_counts, bm, save_dir):
    edges = FREQ_BUCKETS
    codes = list(bm.keys())
    Nk = np.array([code_counts[k] for k in codes])
    
    lbls, ap_f1s, br_f1s, ns = [], [], [], []
    for lo, hi in zip([0] + edges[:-1], edges):
        sel = [k for k, n in zip(codes, Nk) if lo < n <= hi]
        if not sel:
            continue
        lbl = f"[{int(lo)+1},{int(hi)}]" if hi < 1e9 else f">{int(lo)}"
        lbls.append(lbl)
        ns.append(len(sel))
        ap_f1s.append(np.mean([bm[k]["always_pos"]["f1"] for k in sel]))
        br_f1s.append(np.mean([bm[k]["base_rate"]["f1"] for k in sel]))
    
    x = np.arange(len(lbls))
    w = 0.32
    
    fig, ax = plt.subplots(figsize=(11, 5))
    fig.patch.set_facecolor(DARK_BG)
    apply_dark(ax)
    
    ax.bar(x - w/2, ap_f1s, width=w, color=ACC_BLUE, alpha=0.85,
           label="Always-positive F1")
    ax.bar(x + w/2, br_f1s, width=w, color=ACC_GOLD, alpha=0.85,
           label="Base-rate threshold F1", hatch="//", edgecolor=DARK_BG)
    
    for xi, n in zip(x, ns):
        ax.text(xi, 0.02, f"n={n}", ha="center", va="bottom",
                fontsize=7, color="#888", rotation=90)
    
    ax.set_xticks(x)
    ax.set_xticklabels(lbls, rotation=30, ha="right", fontsize=9)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel(r"Code frequency bucket $N_k$", fontsize=11)
    ax.set_ylabel("Mean F1", fontsize=11)
    ax.set_title("Baseline F1 per Frequency Bucket (Filtered Diagnostic Codes)",
                 fontsize=11, fontweight="bold")
    ax.legend(fontsize=9, framealpha=0.3, labelcolor=TEXT_COL)
    
    plt.tight_layout()
    path = os.path.join(save_dir, "bucketed_metrics.png")
    plt.savefig(path, dpi=220, bbox_inches="tight", facecolor=DARK_BG)
    plt.close()
    print(f"  ✓ Saved: {path}")



def main():
    print("\n" + "="*75)
    print("  INFORMATION BOUNDARY ANALYSIS - FILTERED DIAGNOSTIC CODES")
    print("="*75)
    print(f"  Config:")
    print(f"    - Time window: Last {TIME_WINDOW_YEARS} years")
    print(f"    - Filter: Diagnostic ICD codes ONLY")
    print(f"    - Excludes: Administrative, billing, procedure codes")
    print(f"    - Output: {SAVE_DIR}/")
    print("="*75)
    
    df = load_encounter_codes_from_db(engine, TIME_WINDOW_YEARS)
    
    os.makedirs(SAVE_DIR, exist_ok=True)
    df.to_csv(os.path.join(SAVE_DIR, "filtered_encounter_codes.csv"), index=False)
    
    label_matrix, code_to_idx, encounter_to_idx, code_counts = build_encounter_code_matrix(df)
    
    idx_to_code = {v: k for k, v in code_to_idx.items()}
    freq_df = pd.DataFrame({
        'code': [idx_to_code[i] for i in range(len(code_counts))],
        'count': code_counts,
        'base_rate': code_counts / label_matrix.shape[0]
    }).sort_values('count', ascending=False)
    freq_df.to_csv(os.path.join(SAVE_DIR, "code_frequencies_filtered.csv"), index=False)
    
    print(f"\n{'='*75}")
    print(f"COMPUTING INFORMATION METRICS (FILTERED DATA)")
    print(f"{'='*75}")
    bayes = estimate_bayes_error(label_matrix, code_counts)
    bm = compute_baseline_metrics(label_matrix)
    
    print_summary(code_counts, bayes, code_to_idx, label_matrix.shape[0])
    print_latex_table(code_counts, bm, bayes)
    
    print(f"\n{'='*75}")
    print(f"GENERATING PLOTS (FILTERED DATA)")
    print(f"{'='*75}")
    plot_entropy_distribution(code_counts, bayes, SAVE_DIR)
    plot_recall_vs_logN(code_counts, bayes, SAVE_DIR)
    plot_bayes_error(code_counts, bayes, SAVE_DIR)
    plot_bucketed_baseline(code_counts, bm, SAVE_DIR)


    stats_hospital = {
        'n_patients': None,
        'n_encounters': label_matrix.shape[0],
        'n_codes': (code_counts > 0).sum(),
        'tail_count': ((code_counts > 0) & (code_counts <= 5)).sum(),
        'tail_pct': ((code_counts > 0) & (code_counts <= 5)).sum() / (code_counts > 0).sum() * 100,
        'entropies': np.array([bayes[k]["entropy"] for k in range(len(code_counts)) if code_counts[k] > 0]),
        'frequencies': np.array([code_counts[k] for k in range(len(code_counts)) if code_counts[k] > 0]),
        'code_counts': code_counts
    }

    import pickle
    with open(os.path.join(SAVE_DIR, "hospital_stats.pkl"), 'wb') as f:
        pickle.dump(stats_hospital, f)
    print(f"  ✓ Exported stats to: {SAVE_DIR}/hospital_stats.pkl")

    print(f"\n{'='*75}")
    print(f"FILTERED ANALYSIS COMPLETE")
    print(f"{'='*75}")
    print(f"  All results saved to: {SAVE_DIR}/")
    print(f"  Compare with unfiltered: ./plots/real_hospital_data/")
    print("="*75 + "\n")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⚠️  Interrupted")
        sys.exit(0)
    except Exception as e:
        print(f"\n\n✗ ERROR: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

