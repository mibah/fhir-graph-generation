import os, sys
_here         = os.path.dirname(os.path.abspath(__file__))
_project_root = os.path.abspath(os.path.join(_here, "..", ".."))
sys.path.insert(0, _project_root)

CHECKPOINT_DIR    = os.path.join(_project_root, "src", "checkpoints",
                                  "skip_experi_sup_graph_gat_read")
CHECKPOINT_PATH   = os.path.join(CHECKPOINT_DIR, "best_model.pt")
MODEL_CONFIG_PATH = os.path.join(CHECKPOINT_DIR, "best_model_config.json")
MODEL_TYPE        = "skip"

CONFIG_YAML   = os.path.join(_project_root, "src", "configurations",
                              "sup_graph_gat_config.yaml")
CONFIG_NAME   = "sup_graph_gat_config.yaml"
FORCE_FRESH   = False

OUTPUT_DIR    = os.path.join(_project_root, "learnability_analysis_results")
DEVICE        = "cpu"

MIN_POS       = 5
CLF_EPOCHS    = 50
HIGH_THRESH   = 0.70
LOW_THRESH    = 0.55
N_BOOTSTRAP   = 2000

import warnings; warnings.filterwarnings("ignore")
import json
import numpy  as np
import pandas as pd
import torch
import torch.nn as nn
from collections  import defaultdict, Counter
from scipy.stats  import mannwhitneyu, spearmanr
from sklearn.metrics import roc_auc_score
from torch_geometric.loader import DataLoader
from tqdm import tqdm



def load_dataset():
    from src.configurations.configurator import Configurator
    from src.utils.pyg_loader            import HeteroJSONDataset
    from src.utils.generation_utils      import analyze_dataset
    import shutil

    configurator = Configurator()
    configurator.get_config(CONFIG_YAML, CONFIG_NAME)
    ctx       = configurator.get_main_context(None)
    data_path = ctx["data_file_path"]

    if FORCE_FRESH:
        p = os.path.join(data_path, "processed")
        if os.path.exists(p):
            shutil.rmtree(p)

    data_meta = analyze_dataset(os.path.join(data_path, "raw"))
    dataset   = HeteroJSONDataset(
        root               = data_path,
        label_codes        = ctx["icd_codes"],
        context_drop       = ctx["context_drop"],
        super_node         = False,
        embedding_type     = ctx["embedding_type"],
        encounter_dicts    = data_meta["patient_encounter_dict"],
        use_svd_embeddings = True,
        init_feature_dim   = 64,
    )
    if not getattr(dataset, "meta", None):
        dataset.meta = torch.load(
            os.path.join(dataset.processed_dir, "meta.pt")
        )
    print(f"  {len(dataset)} patients")
    return dataset



@torch.no_grad()
def extract_z_pool(model, dataset):
    model.eval()
    loader   = DataLoader(dataset, batch_size=15, shuffle=False)
    Z, codes = [], []
    for data in tqdm(loader, desc="  z_pool"):
        data = data.to(DEVICE)
        mu, _, _, _ = model.encoder(
            data.x, data.edge_index, data, data.batch,
            context=None, dataset=dataset
        )
        for i, gid in enumerate(data.meta_id):
            Z.append(mu[i].cpu())
            pid = gid.item()
            cs  = set()
            for lv in dataset.meta[pid]["y_hat_batch_all_encs"].values():
                idxs = torch.nonzero(lv).squeeze(-1).tolist()
                if isinstance(idxs, int): idxs = [idxs]
                cs.update(idxs)
            codes.append(cs)
    return torch.stack(Z), codes



class _MLP(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d, d * 2), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(d * 2, 1)
        )
    def forward(self, x): return self.net(x)


def _auc_for_code(Z, targets):
    n_pos = int(targets.sum())
    n_neg = len(targets) - n_pos
    if n_pos < MIN_POS: return None

    pos_idx = torch.where(targets == 1)[0]
    neg_idx = torch.where(targets == 0)[0]
    te_pos = pos_idx[::5]
    te_neg = neg_idx[::5]
    tr_pos = pos_idx[[i for i in range(len(pos_idx)) if i % 5 != 0]]
    tr_neg = neg_idx[[i for i in range(len(neg_idx)) if i % 5 != 0]]
    tr = torch.cat([tr_pos, tr_neg])
    te = torch.cat([te_pos, te_neg])

    clf  = _MLP(Z.shape[1])
    pw   = torch.tensor([n_neg / max(n_pos, 1)])
    crit = nn.BCEWithLogitsLoss(pos_weight=pw)
    opt  = torch.optim.Adam(clf.parameters(), lr=1e-3, weight_decay=1e-4)

    for _ in range(CLF_EPOCHS):
        clf.train()
        loss = crit(clf(Z[tr]).squeeze(), targets[tr].float())
        opt.zero_grad(); loss.backward(); opt.step()

    clf.eval()
    with torch.no_grad():
        probs = torch.sigmoid(clf(Z[te]).squeeze()).numpy()
    try:
        return float(roc_auc_score(targets[te].numpy(), probs))
    except Exception:
        return None


def compute_all_aucs(Z, codes_list):
    counts      = Counter(ci for cs in codes_list for ci in cs)
    all_code_ids = [ci for ci, n in counts.items() if n >= MIN_POS]
    results = []
    for ci in tqdm(all_code_ids, desc="  AUC"):
        targets = torch.tensor([1 if ci in cs else 0
                                 for cs in codes_list], dtype=torch.float32)
        auc = _auc_for_code(Z, targets)
        if auc is not None:
            results.append(dict(code_idx=int(ci), auc=auc,
                                n_pos=int(targets.sum())))
    df = pd.DataFrame(results)
    print(f"  AUC for {len(df)} codes | "
          f"≥{HIGH_THRESH}: {(df['auc'] >= HIGH_THRESH).sum()}")
    return df



def extract_features(dataset):
    meta = dataset.meta
    N    = len(meta)

    acc = defaultdict(lambda: dict(
        patient_ids    = set(),
        traj_lengths   = [],
        recurrences    = [],
        first_pos      = [],
        all_rel_pos    = [],
        enc_sizes      = [],
    ))

    for pid, m in tqdm(meta.items(), desc="  features"):
        enc_items = list(m["y_hat_batch_all_encs"].items())
        T         = len(enc_items)
        code_cnt  = defaultdict(int)
        code_positions = defaultdict(list)

        for enc_idx, (_, lv) in enumerate(enc_items):
            idxs = torch.nonzero(lv).squeeze(-1).tolist()
            if isinstance(idxs, int): idxs = [idxs]
            enc_size = len(idxs)
            for ci in idxs:
                acc[ci]["enc_sizes"].append(enc_size)
                code_cnt[ci]     += 1
                code_positions[ci].append(enc_idx / max(T - 1, 1))

        for ci, cnt in code_cnt.items():
            acc[ci]["patient_ids"].add(pid)
            acc[ci]["traj_lengths"].append(T)
            acc[ci]["recurrences"].append(cnt)
            acc[ci]["first_pos"].append(code_positions[ci][0])
            acc[ci]["all_rel_pos"].extend(code_positions[ci])

    rows = []
    for ci, d in acc.items():
        n = len(d["patient_ids"])
        if n < MIN_POS: continue

        rec      = np.array(d["recurrences"])
        rel_pos  = np.array(d["all_rel_pos"])

        hist, _  = np.histogram(rel_pos, bins=10, range=(0, 1))
        hist     = (hist + 1e-9) / (hist.sum() + 1e-9 * len(hist))
        pos_ent  = float(-np.sum(hist * np.log2(hist + 1e-12)))

        rows.append(dict(
            code_idx             = int(ci),
            base_rate            = n / N,
            mean_traj_length     = float(np.mean(d["traj_lengths"])),
            median_traj_length   = float(np.median(d["traj_lengths"])),
            recurrence_rate      = float(np.mean(rec > 1)),
            mean_recurrence      = float(np.mean(rec)),
            mean_first_appearance= float(np.mean(d["first_pos"])),
            position_entropy     = pos_ent,
            enc_size_mean        = float(np.mean(d["enc_sizes"])),
            enc_size_var         = float(np.var(d["enc_sizes"])),
        ))

    return pd.DataFrame(rows)



def cohens_d(a, b):
    s = np.sqrt((np.std(a, ddof=1)**2 + np.std(b, ddof=1)**2) / 2)
    return (np.mean(a) - np.mean(b)) / s if s > 1e-12 else 0.0

def bootstrap_ci(a, b, n=N_BOOTSTRAP, seed=42):
    rng   = np.random.default_rng(seed)
    diffs = np.array([
        rng.choice(a, len(a), replace=True).mean() -
        rng.choice(b, len(b), replace=True).mean()
        for _ in range(n)
    ])
    return float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))

def fmt_p(p):
    if p < 0.001: return "<0.001"
    return f"{p:.3f}"

def stars(p):
    if p < 0.001: return "***"
    if p < 0.01:  return "**"
    if p < 0.05:  return "*"
    return "ns"



FEATURES = [
    ("base_rate",              "Base Rate",                      "FREQUENCY"),
    ("mean_traj_length",       "Mean Trajectory Length",         "TRAJECTORY CONTEXT"),
    ("median_traj_length",     "Median Trajectory Length",       "TRAJECTORY CONTEXT"),
    ("recurrence_rate",        "Recurrence Rate",                "RECURRENCE"),
    ("mean_recurrence",        "Mean Recurrence (enc./patient)", "RECURRENCE"),
    ("mean_first_appearance",  "Mean First Appearance",          "TEMPORAL"),
    ("position_entropy",       "Position Entropy",               "TEMPORAL"),
    ("enc_size_mean",          "Mean Encounter Size",            "CONTEXT"),
    ("enc_size_var",           "Encounter Size Variance",        "CONTEXT"),
]


def build_table(df):
    high = df[df["auc"] >= HIGH_THRESH]
    low  = df[df["auc"] <= LOW_THRESH]

    rows = []
    last_sec = None
    for col, label, section in FEATURES:
        if col not in df.columns: continue
        a  = high[col].dropna().values
        b  = low[col].dropna().values
        if len(a) < 3 or len(b) < 3: continue

        _, p   = mannwhitneyu(a, b, alternative="two-sided")
        d      = cohens_d(a, b)
        lo, hi = bootstrap_ci(a, b)

        rows.append(dict(
            section  = section,
            Feature  = label,
            High     = f"{np.mean(a):.2f} ({np.std(a):.2f})",
            Low      = f"{np.mean(b):.2f} ({np.std(b):.2f})",
            Delta_CI = f"{np.mean(a)-np.mean(b):+.2f} [{lo:+.2f},{hi:+.2f}]",
            p        = fmt_p(p),
            Stars    = stars(p),
            d        = f"{d:+.2f}",
        ))

    return pd.DataFrame(rows), len(high), len(low)


def print_table(tbl, n_high, n_low, n_total):
    w = 90
    print(f"\n{'─'*w}")
    print(f"  n={n_total} codes  |  "
          f"High-AUC (≥{HIGH_THRESH}): {n_high}  |  "
          f"Low-AUC (≤{LOW_THRESH}): {n_low}")
    print(f"\n  {'Feature':<34} {'High':>16} {'Low':>16} "
          f"{'Δ [95% CI]':>22} {'p':>7} {'':>4} {'d':>6}")
    print(f"{'─'*w}")
    last_sec = None
    for _, r in tbl.iterrows():
        if r["section"] != last_sec:
            print(f"\n  [{r['section']}]")
            last_sec = r["section"]
        print(f"  {r['Feature']:<34} {r['High']:>16} {r['Low']:>16} "
              f"{r['Delta_CI']:>22} {r['p']:>7} {r['Stars']:>4} {r['d']:>6}")
    print(f"{'─'*w}")



def to_latex(tbl, n_high, n_low, n_total):
    lines = [
        r"\begin{table}[!t]",
        r"\caption{Raw Data Features of Well-Learned vs.\ Poorly-Learned Clinical Codes}",
        r"\label{tab:learnability_raw_features}",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{lrrllc r}",
        r"\toprule",
        (r"\textbf{Feature} & \textbf{High-AUC} & \textbf{Low-AUC} "
         r"& \textbf{$\Delta$ [95\,\% CI]} & \textbf{$p$} & "
         r"& \textbf{Cohen's $d$} \\"),
        (r" & \small Mean (SD), $n=" + str(n_high) + r"$"
         r" & \small Mean (SD), $n=" + str(n_low) + r"$ & & & & \\"),
        r"\midrule",
    ]
    last_sec = None
    for _, r in tbl.iterrows():
        if r["section"] != last_sec:
            lines.append(
                r"\multicolumn{7}{l}{\small\textit{" + r["section"] + r"}} \\"
            )
            last_sec = r["section"]
        lines.append(
            f"\\quad {r['Feature']} & {r['High']} & {r['Low']} & "
            f"{r['Delta_CI']} & {r['p']} & {r['Stars']} & {r['d']} \\\\"
        )
    lines += [
        r"\bottomrule",
        (r"\multicolumn{7}{p{0.95\textwidth}}{\small "
         r"High-AUC: AUC $\geq " + str(HIGH_THRESH) + r"$; "
         r"Low-AUC: AUC $\leq " + str(LOW_THRESH) + r"$. "
         r"All features computed from raw patient trajectories before encoding. "
         r"$\Delta$ = mean(High) $-$ mean(Low) with bootstrap 95\,\% CI "
         r"(" + str(N_BOOTSTRAP) + r" iterations). "
         r"Mann--Whitney $U$ test, two-sided. "
         r"*** $p<0.001$, ** $p<0.01$, * $p<0.05$.}"),
        r"\end{tabular}",
        r"\end{table}",
    ]
    return "\n".join(lines)




def auc_stability(Z, codes_list, n_seeds=5):
    counts       = Counter(ci for cs in codes_list for ci in cs)
    all_code_ids = [ci for ci, n in counts.items() if n >= MIN_POS]

    code_runs = defaultdict(list)

    for seed in range(n_seeds):
        torch.manual_seed(seed)
        np.random.seed(seed)
        for ci in tqdm(all_code_ids,
                       desc=f"  stability seed {seed+1}/{n_seeds}"):
            targets = torch.tensor(
                [1 if ci in cs else 0 for cs in codes_list],
                dtype=torch.float32
            )
            auc = _auc_for_code(Z, targets)
            if auc is not None:
                code_runs[ci].append(auc)

    rows = []
    for ci, aucs in code_runs.items():
        if len(aucs) == n_seeds:
            rows.append(dict(
                code_idx = int(ci),
                auc_mean = float(np.mean(aucs)),
                auc_std  = float(np.std(aucs)),
                auc_min  = float(np.min(aucs)),
                auc_max  = float(np.max(aucs)),
            ))
    return pd.DataFrame(rows)


def auc_consistency(Z, codes_list, n_bootstrap=50, seed=42):
    rng          = np.random.default_rng(seed)
    N            = len(codes_list)
    counts       = Counter(ci for cs in codes_list for ci in cs)
    all_code_ids = [ci for ci, n in counts.items() if n >= MIN_POS]

    boot_aucs = []

    for b in tqdm(range(n_bootstrap), desc="  bootstrap consistency"):
        idx      = rng.choice(N, size=int(0.8 * N), replace=False)
        sub_codes = [codes_list[i] for i in idx]
        Z_sub    = Z[idx]

        run = {}
        for ci in all_code_ids:
            targets = torch.tensor(
                [1 if ci in cs else 0 for cs in sub_codes],
                dtype=torch.float32
            )
            auc = _auc_for_code(Z_sub, targets)
            if auc is not None:
                run[ci] = auc
        boot_aucs.append(run)

    stable_codes = [ci for ci in all_code_ids
                    if all(ci in run for run in boot_aucs)]

    vectors = np.array([[run[ci] for ci in stable_codes]
                         for run in boot_aucs])
    corrs = []
    for i in range(len(vectors)):
        for j in range(i + 1, len(vectors)):
            r, _ = spearmanr(vectors[i], vectors[j])
            corrs.append(r)
    mean_rank_corr = float(np.mean(corrs))

    q75 = np.percentile(vectors, 75, axis=1)
    in_top = {ci: 0 for ci in stable_codes}
    for it_idx, run in enumerate(boot_aucs):
        thresh = q75[it_idx]
        for ci in stable_codes:
            if run.get(ci, 0) >= thresh:
                in_top[ci] += 1
    top_frac = {ci: in_top[ci] / n_bootstrap for ci in stable_codes}

    stability_df = pd.DataFrame([
        dict(code_idx=ci,
             mean_auc=float(np.mean([run[ci] for run in boot_aucs])),
             top_quartile_frac=top_frac[ci])
        for ci in stable_codes
    ])

    return mean_rank_corr, stability_df, len(stable_codes)


def print_stability(stab_df, mean_rank_corr):
    print(f"\n{'─'*60}")
    print(f"  AUC STABILITY (multi-seed)")
    print(f"  Mean AUC std across seeds: {stab_df['auc_std'].mean():.4f}")
    print(f"  Codes with std > 0.05:     {(stab_df['auc_std'] > 0.05).sum()}")
    print(f"  Codes with std > 0.10:     {(stab_df['auc_std'] > 0.10).sum()}")
    print(f"\n  AUC CONSISTENCY (bootstrap on patients)")
    print(f"  Mean Spearman rank corr:   {mean_rank_corr:.4f}")
    print(f"  (1.0 = identical ranking every time, 0 = random)")
    print(f"{'─'*60}")


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print("\n" + "="*65)
    print("LEARNABILITY ANALYSIS – RAW DATA FEATURES")
    print("="*65)

    print("\n[1] Dataset …")
    dataset = load_dataset()

    print("\n[2] z_pool …")
    from run_PAPER_analyses import build_model
    with open(MODEL_CONFIG_PATH) as f:
        model_cfg = json.load(f)
    device = torch.device(DEVICE)
    model  = build_model(MODEL_TYPE, model_cfg, device, dataset)
    model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=device))
    model.eval()
    Z, codes_list = extract_z_pool(model, dataset)

    print("\n[3] AUC per code …")
    auc_df = compute_all_aucs(Z, codes_list)
    auc_df.to_csv(os.path.join(OUTPUT_DIR, "all_code_aucs.csv"), index=False)

    print("\n[3b] AUC stability (5 seeds) …")
    stab_df = auc_stability(Z, codes_list, n_seeds=5)
    stab_df.to_csv(os.path.join(OUTPUT_DIR, "auc_stability.csv"), index=False)

    print("\n[3c] AUC consistency (50 bootstrap iterations) …")
    mean_rank_corr, cons_df, n_stable = auc_consistency(Z, codes_list, n_bootstrap=50)
    cons_df.to_csv(os.path.join(OUTPUT_DIR, "auc_consistency.csv"), index=False)

    print_stability(stab_df, mean_rank_corr)

    print("\n[4] Raw data features …")
    feat_df = extract_features(dataset)

    df = feat_df.merge(auc_df, on="code_idx", how="inner")
    df.to_csv(os.path.join(OUTPUT_DIR, "merged.csv"), index=False)
    print(f"\n  {len(df)} codes  |  "
          f"AUC: {df['auc'].min():.2f}–{df['auc'].max():.2f}  "
          f"median {df['auc'].median():.2f}")

    print("\n[5] Comparison: high-AUC vs low-AUC …")
    tbl, n_high, n_low = build_table(df)
    print_table(tbl, n_high, n_low, len(df))

    tbl.to_csv(os.path.join(OUTPUT_DIR, "learnability_table.csv"), index=False)
    with open(os.path.join(OUTPUT_DIR, "learnability_table.tex"), "w") as f:
        f.write(to_latex(tbl, n_high, n_low, len(df)))

    print(f"\nSaved to {OUTPUT_DIR}/")
    print("="*65 + "\n")


if __name__ == "__main__":
    main()
