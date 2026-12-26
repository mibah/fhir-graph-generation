import sys, os, torch
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

project_root = os.path.dirname(os.path.abspath(__file__))
sys.path.append(project_root)

from src.configurations.configurator import Configurator
from src.utils.pyg_loader import HeteroJSONDataset
from src.utils.generation_utils import analyze_dataset

CONFIG_YAML  = "/Users/mibahn/PycharmProjects/graph-learning/src/configurations/sup_graph_gat_config.yaml"
CONFIG_NAME  = "sup_graph_gat_config.yaml"
SAVE_DIR     = "../plots/information_boundary"
FREQ_BUCKETS = [1, 5, 10, 20, 50, 100, 200, 500, int(1e9)]
TOP_COOC     = 40

DARK_BG   = "#0e1117"
GRID_COL  = "#1e2330"
TEXT_COL  = "#d0d8f0"
ACC_BLUE  = "#4a9eff"
ACC_GOLD  = "#f0c040"
ACC_RED   = "#ff5a5a"
ACC_GREEN = "#40d080"


def apply_dark(ax):
    ax.set_facecolor(DARK_BG)
    ax.tick_params(colors=TEXT_COL, labelsize=9)
    ax.xaxis.label.set_color(TEXT_COL)
    ax.yaxis.label.set_color(TEXT_COL)
    ax.title.set_color(TEXT_COL)
    for sp in ax.spines.values():
        sp.set_color(GRID_COL)
    ax.grid(color=GRID_COL, linewidth=0.6, alpha=0.7)



def collect_label_matrix(dataset):
    all_raw = []
    meta_keys = list(dataset.meta.keys())
    print(f"Collecting label matrix over {len(dataset)} patients ...")
    print(f"  meta keys sample (first 5): {meta_keys[:5]}")

    for idx in tqdm(range(len(dataset))):
        if idx in dataset.meta:
            meta = dataset.meta[idx]
        else:
            data    = dataset[idx]
            meta_id = data.meta_id.item() if hasattr(data.meta_id, "item") else int(data.meta_id)
            if meta_id in dataset.meta:
                meta = dataset.meta[meta_id]
            else:
                print(f"  WARNING: no meta for idx={idx}, meta_id={meta_id}, skipping")
                continue

        label_vecs = meta.get("y_hat_batch_all_encs", {})
        for enc_name, lv in label_vecs.items():
            if isinstance(lv, torch.Tensor):
                lv = lv.cpu().numpy()
            all_raw.append(np.asarray(lv, dtype=np.float32))

    if not all_raw:
        sample_meta = list(dataset.meta.values())[0] if dataset.meta else {}
        raise RuntimeError(
            "No label vectors found in dataset.meta.\n"
            f"  meta has {len(dataset.meta)} entries\n"
            f"  sample meta keys: {list(sample_meta.keys())}\n"
            "  Make sure 'y_hat_batch_all_encs' is populated."
        )

    num_codes_data = max(lv.shape[0] for lv in all_raw)
    num_codes_attr = getattr(dataset, "total_labels", 0)
    num_codes = max(num_codes_data, num_codes_attr)
    print(f"  num_codes: dataset.total_labels={num_codes_attr}, "
          f"detected from data={num_codes_data}, using={num_codes}")

    rows = []
    for lv in all_raw:
        if lv.shape[0] != num_codes:
            vec = np.zeros(num_codes, dtype=np.float32)
            vec[:min(lv.shape[0], num_codes)] = lv[:min(lv.shape[0], num_codes)]
            lv = vec
        rows.append(lv)

    label_matrix = np.array(rows, dtype=np.float32)
    code_counts  = label_matrix.sum(axis=0)
    print(f"  -> {label_matrix.shape[0]} encounters  |  "
          f"{label_matrix.shape[1]} codes  |  "
          f"{(code_counts > 0).sum()} codes with >= 1 occurrence")
    return label_matrix, code_counts



def compute_baseline_metrics(label_matrix):
    N, C = label_matrix.shape
    pos  = label_matrix.sum(axis=0)
    neg  = N - pos

    metrics = {}
    for k in range(C):
        p, n, br = pos[k], neg[k], pos[k] / N

        prec_ap = float(p / N)
        rec_ap  = 1.0 if p > 0 else 0.0
        f1_ap   = 2 * prec_ap * rec_ap / (prec_ap + rec_ap + 1e-9)

        if br >= 0.5:
            tp, fp, fn = p, n, 0
        else:
            tp, fp, fn = 0, 0, p
        prec_br = float(tp / (tp + fp + 1e-9))
        rec_br  = float(tp / (tp + fn + 1e-9))
        f1_br   = 2 * prec_br * rec_br / (prec_br + rec_br + 1e-9)

        metrics[k] = {
            "always_pos": {"precision": prec_ap, "recall": rec_ap, "f1": float(f1_ap)},
            "base_rate":  {"precision": prec_br, "recall": rec_br, "f1": float(f1_br),
                           "base_rate": float(br)},
            "N_pos": int(p),
            "N_neg": int(n),
            "base_rate_val": float(br),
        }
    return metrics



def estimate_bayes_error(label_matrix, code_counts):
    N = label_matrix.shape[0]
    bayes = {}

    for k, cnt in enumerate(code_counts):
        p_k = float(cnt / N) if N > 0 else 0.0
        lb  = min(p_k, 1 - p_k)

        if 0 < p_k < 1:
            H = -p_k * np.log2(p_k) - (1 - p_k) * np.log2(1 - p_k)
        else:
            H = 0.0

        bayes[k] = {
            "lower_bound": lb,
            "entropy":     float(H),
            "p_k":         p_k,
        }
    return bayes



def compute_cooccurrence(label_matrix, top_n=TOP_COOC):
    counts  = label_matrix.sum(axis=0)
    top_idx = np.argsort(counts)[::-1][:top_n]
    sub     = label_matrix[:, top_idx]
    cooc    = sub.T @ sub
    diag    = np.diag(cooc).clip(1)
    norm    = cooc / diag[:, None]
    return norm, top_idx, counts[top_idx]



def plot_recall_vs_logN_data(code_counts, bm, bayes, save_dir):
    fig, ax = plt.subplots(figsize=(10, 6))
    fig.patch.set_facecolor(DARK_BG)
    apply_dark(ax)

    codes = [k for k in range(len(code_counts)) if code_counts[k] > 0]
    Nk    = np.array([code_counts[k]   for k in codes])
    p_k   = np.array([bayes[k]["p_k"]  for k in codes])
    H     = np.array([bayes[k]["entropy"] for k in codes])
    logNk = np.log10(Nk)

    norm = Normalize(vmin=0, vmax=1)
    ax.scatter(logNk, p_k, c=H, cmap="plasma", norm=norm,
               s=22, alpha=0.8, linewidths=0, zorder=3,
               label="p_k per code  (coloured by H)")

    s = np.argsort(logNk)
    if len(s) >= 3:
        w    = max(1, len(s) // 15)
        roll = np.convolve(p_k[s], np.ones(w) / w, mode='valid')
        rx   = logNk[s][w // 2: w // 2 + len(roll)]
        ax.plot(rx, roll, color=ACC_BLUE, lw=2.5, label="Rolling mean p_k", zorder=4)

    ax.fill_between(np.sort(logNk), 0, p_k[np.argsort(logNk)],
                    alpha=0.12, color=ACC_RED,
                    label="Bayes lower-bound region  (positive miss rate)")

    if len(logNk) > 0:
        bins = np.arange(0, logNk.max() + 0.5, 0.5)
        if len(bins) > 1:
            bi = np.digitize(logNk, bins)
            for b in sorted(np.unique(bi)):
                if p_k[bi == b].mean() < 0.01:
                    bx = bins[b - 1] if b > 0 else 0
                    ax.axvline(bx, color=ACC_RED, lw=2, linestyle="--",
                               label=f"Information boundary  (N ~ {10**bx:.0f})")
                    break

    cbar = plt.colorbar(ScalarMappable(norm=norm, cmap="plasma"), ax=ax)
    cbar.set_label("H(p_k)  [bits]", color=TEXT_COL, fontsize=10)
    cbar.ax.yaxis.set_tick_params(color=TEXT_COL, labelsize=8)
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color=TEXT_COL)

    ax.set_xlabel("log10(N_k)  —  code frequency", fontsize=11)
    ax.set_ylabel("p_k  (base rate)", fontsize=11)
    ax.set_title("Information Boundary: Base Rate & Bayes Error vs. Code Frequency",
                 fontsize=12, fontweight="bold")
    ax.legend(fontsize=9, framealpha=0.3, labelcolor=TEXT_COL, loc="upper left")
    ax.set_xlim(left=0)
    ax.set_ylim(-0.02, 1.02)

    os.makedirs(save_dir, exist_ok=True)
    path = os.path.join(save_dir, "recall_vs_logN.png")
    plt.savefig(path, dpi=220, bbox_inches="tight", facecolor=DARK_BG)
    plt.close()
    print(f"Saved: {path}")


def plot_bayes_error(code_counts, bayes, label_matrix, save_dir):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.patch.set_facecolor(DARK_BG)

    codes = [k for k in range(len(code_counts)) if code_counts[k] > 0]
    Nk    = np.array([code_counts[k]          for k in codes])
    lb    = np.array([bayes[k]["lower_bound"]  for k in codes])
    H     = np.array([bayes[k]["entropy"]      for k in codes])
    logNk = np.log10(Nk)

    norm = Normalize(vmin=logNk.min(), vmax=logNk.max())

    ax = axes[0]
    apply_dark(ax)
    ax.scatter(logNk, lb, c=logNk, cmap="viridis", norm=norm,
               s=18, alpha=0.75, linewidths=0, zorder=3)

    N_enc   = label_matrix.shape[0]
    p_range = np.linspace(1e-5, 0.5, 400)
    n_range = np.log10(p_range * N_enc)
    ax.plot(n_range, p_range, color=ACC_GOLD, lw=2, linestyle="--",
            label="Theoretical min(p, 1-p)", zorder=4)

    ax.set_xlabel("log10(N_k)", fontsize=11)
    ax.set_ylabel("Bayes error lower bound  min(p_k, 1-p_k)", fontsize=10)
    ax.set_title("Bayes Error Lower Bound per Code", fontsize=12, fontweight="bold")
    ax.legend(fontsize=9, framealpha=0.3, labelcolor=TEXT_COL)
    cbar = plt.colorbar(ScalarMappable(norm=norm, cmap="viridis"), ax=ax)
    cbar.set_label("log10(N_k)", color=TEXT_COL, fontsize=9)
    cbar.ax.yaxis.set_tick_params(color=TEXT_COL, labelsize=8)
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color=TEXT_COL)

    ax = axes[1]
    apply_dark(ax)
    ax.scatter(logNk, H, c=logNk, cmap="viridis", norm=norm,
               s=18, alpha=0.75, linewidths=0, zorder=3)
    ax.axhline(1.0, color=ACC_GOLD, lw=1.5, linestyle="--",
               label="Max entropy H=1 (fully uncertain)")
    ax.set_xlabel("log10(N_k)", fontsize=11)
    ax.set_ylabel("H(p_k)  [bits]", fontsize=10)
    ax.set_title("Information Content per Code", fontsize=12, fontweight="bold")
    ax.legend(fontsize=9, framealpha=0.3, labelcolor=TEXT_COL)
    cbar2 = plt.colorbar(ScalarMappable(norm=norm, cmap="viridis"), ax=ax)
    cbar2.set_label("log10(N_k)", color=TEXT_COL, fontsize=9)
    cbar2.ax.yaxis.set_tick_params(color=TEXT_COL, labelsize=8)
    plt.setp(cbar2.ax.yaxis.get_ticklabels(), color=TEXT_COL)

    plt.tight_layout(pad=2)
    path = os.path.join(save_dir, "bayes_error_estimate.png")
    plt.savefig(path, dpi=220, bbox_inches="tight", facecolor=DARK_BG)
    plt.close()
    print(f"Saved: {path}")


def plot_bucketed_baseline(code_counts, bm, save_dir):
    edges  = FREQ_BUCKETS
    codes  = list(bm.keys())
    Nk     = np.array([code_counts[k] for k in codes])

    lbls, ap_f1s, br_f1s, ns = [], [], [], []
    for lo, hi in zip([0] + edges[:-1], edges):
        sel = [k for k, n in zip(codes, Nk) if lo < n <= hi]
        if not sel:
            continue
        lbl = f"[{int(lo)+1},{int(hi)}]" if hi < 1e9 else f">{int(lo)}"
        lbls.append(lbl)
        ns.append(len(sel))
        ap_f1s.append(np.mean([bm[k]["always_pos"]["f1"] for k in sel]))
        br_f1s.append(np.mean([bm[k]["base_rate"]["f1"]  for k in sel]))

    x = np.arange(len(lbls))
    w = 0.32

    fig, ax = plt.subplots(figsize=(11, 5))
    fig.patch.set_facecolor(DARK_BG)
    apply_dark(ax)

    ax.bar(x - w/2, ap_f1s, width=w, color=ACC_BLUE, alpha=0.85,
           label="Always-positive baseline F1")
    ax.bar(x + w/2, br_f1s, width=w, color=ACC_GOLD, alpha=0.85,
           label="Base-rate threshold F1", hatch="//", edgecolor=DARK_BG)

    for xi, n in zip(x, ns):
        ax.text(xi, 0.02, f"n={n}", ha="center", va="bottom",
                fontsize=7, color="#888", rotation=90)

    ax.set_xticks(x)
    ax.set_xticklabels(lbls, rotation=30, ha="right", fontsize=9)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Code frequency bucket  N_k", fontsize=11)
    ax.set_ylabel("Mean F1", fontsize=11)
    ax.set_title("Naive Baseline F1 per Frequency Bucket\n"
                 "(Upper bound any model faces without external features)",
                 fontsize=11, fontweight="bold")
    ax.legend(fontsize=9, framealpha=0.3, labelcolor=TEXT_COL)

    plt.tight_layout()
    path = os.path.join(save_dir, "bucketed_metrics.png")
    plt.savefig(path, dpi=220, bbox_inches="tight", facecolor=DARK_BG)
    plt.close()
    print(f"Saved: {path}")


def plot_cooccurrence(label_matrix, top_idx, dataset, save_dir):
    cooc, _, _ = compute_cooccurrence(label_matrix, top_n=len(top_idx))
    id_to_label = getattr(dataset, 'id_to_labels_map', None) or {}
    tick_labels = [str(id_to_label.get(int(i), int(i)))[:10] for i in top_idx]

    fig, ax = plt.subplots(figsize=(13, 11))
    fig.patch.set_facecolor(DARK_BG)
    ax.set_facecolor(DARK_BG)

    im   = ax.imshow(cooc, cmap="YlOrRd", vmin=0, vmax=1, aspect="auto")
    cbar = plt.colorbar(im, ax=ax, shrink=0.85)
    cbar.set_label("P(j | i)", color=TEXT_COL, fontsize=10)
    cbar.ax.yaxis.set_tick_params(color=TEXT_COL, labelsize=8)
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color=TEXT_COL)

    ax.set_xticks(range(len(tick_labels)))
    ax.set_yticks(range(len(tick_labels)))
    ax.set_xticklabels(tick_labels, rotation=90, fontsize=7, color=TEXT_COL)
    ax.set_yticklabels(tick_labels, fontsize=7, color=TEXT_COL)
    ax.set_title(f"Code Co-occurrence  P(j|i)  (top {len(top_idx)} codes)",
                 fontsize=12, fontweight="bold", color=TEXT_COL)

    plt.tight_layout()
    path = os.path.join(save_dir, "co_occurrence_heatmap.png")
    plt.savefig(path, dpi=180, bbox_inches="tight", facecolor=DARK_BG)
    plt.close()
    print(f"Saved: {path}")



def print_latex_table(code_counts, bm, bayes):
    edges = FREQ_BUCKETS
    codes = list(bm.keys())
    Nk    = np.array([code_counts[k] for k in codes])

    rows = []
    for lo, hi in zip([0] + edges[:-1], edges):
        sel = [k for k, n in zip(codes, Nk) if lo < n <= hi]
        if not sel:
            continue
        lbl   = f"$[{int(lo)+1},{int(hi)}]$" if hi < 1e9 else f"$>{int(lo)}$"
        n_c   = len(sel)
        mp    = np.mean([bayes[k]["p_k"]           for k in sel])
        mH    = np.mean([bayes[k]["entropy"]        for k in sel])
        mlb   = np.mean([bayes[k]["lower_bound"]    for k in sel])
        apf1  = np.mean([bm[k]["always_pos"]["f1"]  for k in sel])
        brf1  = np.mean([bm[k]["base_rate"]["f1"]   for k in sel])
        rows.append((lbl, n_c, mp, mH, mlb, apf1, brf1))

    print("\n" + "="*75)
    print("  LATEX TABLE")
    print("="*75)
    print(r"\begin{table}[h]")
    print(r"\centering")
    print(r"\caption{Information boundary analysis per code-frequency bucket. "
          r"$\bar{p}_k$: mean base rate; $H(p_k)$: binary entropy; "
          r"$\varepsilon^{\mathrm{Bayes}}$: lower bound; "
          r"F1$^+$: always-positive baseline; F1$^{\mathrm{br}}$: base-rate baseline.}")
    print(r"\label{tab:info_boundary}")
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


def print_summary(code_counts, bm, bayes):
    codes  = list(bm.keys())
    Nk     = np.array([code_counts[k] for k in codes])
    p_vals = np.array([bayes[k]["p_k"]        for k in codes])
    H_vals = np.array([bayes[k]["entropy"]     for k in codes])
    lb_vals= np.array([bayes[k]["lower_bound"] for k in codes])
    mask   = Nk > 0

    print("\n" + "="*65)
    print("  INFORMATION BOUNDARY SUMMARY")
    print("="*65)
    print(f"  Total codes              : {len(codes)}")
    print(f"  Codes with N=0           : {(Nk == 0).sum()}")
    print(f"  Codes with N <= 5        : {(Nk <= 5).sum()}")
    print(f"  Codes with N <= 20       : {(Nk <= 20).sum()}")
    print(f"  Codes with N > 100       : {(Nk > 100).sum()}")
    print()
    print(f"  Mean Bayes lower bound   : {lb_vals[mask].mean():.4f}")
    print(f"  Mean entropy H(p_k)      : {H_vals[mask].mean():.4f}  bits")
    print(f"  Codes with H < 0.05 bits : {(H_vals[mask] < 0.05).sum()}"
          f"  <- near-trivial (almost always absent)")
    print(f"  Codes with H > 0.5  bits : {(H_vals[mask] > 0.5).sum()}"
          f"  <- genuinely uncertain")
    print()
    print(f"  Always-positive mean F1  : "
          f"{np.mean([bm[k]['always_pos']['f1'] for k in codes if Nk[k]>0]):.4f}")
    print(f"  Base-rate mean F1        : "
          f"{np.mean([bm[k]['base_rate']['f1']  for k in codes if Nk[k]>0]):.4f}")
    print("="*65 + "\n")



def main():
    configurator = Configurator()
    config       = configurator.get_config(CONFIG_YAML, CONFIG_NAME)
    main_context = configurator.get_main_context(params=None)

    data_meta = analyze_dataset(
        os.path.join(main_context['data_file_path'], "raw")
    )
    dataset = HeteroJSONDataset(
        root            = main_context['data_file_path'],
        label_codes     = main_context['icd_codes'],
        context_drop    = main_context['context_drop'],
        super_node      = False,
        embedding_type  = main_context['embedding_type'],
        encounter_dicts = data_meta["patient_encounter_dict"]
    )
    if not getattr(dataset, 'meta', None):
        dataset.meta = torch.load(
            os.path.join(dataset.processed_dir, "meta.pt")
        )
    print(f"Dataset: {len(dataset)} patients  |  {dataset.total_labels} codes")

    label_matrix, code_counts = collect_label_matrix(dataset)

    print("Computing baseline metrics ...")
    bm    = compute_baseline_metrics(label_matrix)
    print("Estimating Bayes error ...")
    bayes = estimate_bayes_error(label_matrix, code_counts)

    os.makedirs(SAVE_DIR, exist_ok=True)
    print("\nGenerating plots ...")
    plot_recall_vs_logN_data(code_counts, bm, bayes, SAVE_DIR)
    plot_bayes_error(code_counts, bayes, label_matrix, SAVE_DIR)
    plot_bucketed_baseline(code_counts, bm, SAVE_DIR)

    cooc, top_idx, _ = compute_cooccurrence(label_matrix, top_n=TOP_COOC)
    plot_cooccurrence(label_matrix, top_idx, dataset, SAVE_DIR)

    print_summary(code_counts, bm, bayes)
    print_latex_table(code_counts, bm, bayes)

    print("Done. Files in:", SAVE_DIR)


if __name__ == "__main__":
    main()
