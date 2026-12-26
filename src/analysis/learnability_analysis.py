import os, sys
_here         = os.path.dirname(os.path.abspath(__file__))
_project_root = os.path.abspath(os.path.join(_here, "..", ".."))
sys.path.insert(0, _project_root)

CONFIG_YAML   = os.path.join(_project_root, "src", "configurations",
                              "sup_graph_gat_config.yaml")
CONFIG_NAME   = "sup_graph_gat_config.yaml"
CHECKPOINT_DIR    = os.path.join(_project_root, "src", "checkpoints", "skip_experi_sup_graph_gat_read")
CHECKPOINT_PATH   = os.path.join(CHECKPOINT_DIR, "best_model.pt")
MODEL_CONFIG_PATH = os.path.join(CHECKPOINT_DIR, "best_model_config.json")
MODEL_TYPE        = "skip"
OUTPUT_DIR    = os.path.join(_project_root, "learnability_analysis_results")
DEVICE        = "cpu"
FORCE_FRESH   = False

MIN_POS       = 10
CLF_EPOCHS    = 50
HIGH_THRESH   = 0.70
LOW_THRESH    = 0.55
TAIL_THRESH   = 0.05
N_BOOTSTRAP   = 2000
N_PERMUTE     = 5000

import warnings; warnings.filterwarnings("ignore")
import numpy  as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from collections  import defaultdict
from scipy.stats  import mannwhitneyu, spearmanr, fisher_exact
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
            print(f"  deleted cache: {p}")

    data_meta = analyze_dataset(os.path.join(data_path, "raw"))
    dataset   = HeteroJSONDataset(
        root             = data_path,
        label_codes      = ctx["icd_codes"],
        context_drop     = ctx["context_drop"],
        super_node       = False,
        embedding_type   = ctx["embedding_type"],
        encounter_dicts  = data_meta["patient_encounter_dict"],
        use_svd_embeddings = True,
        init_feature_dim = 64,
    )
    if not getattr(dataset, "meta", None):
        dataset.meta = torch.load(
            os.path.join(dataset.processed_dir, "meta.pt")
        )
    print(f"  dataset: {len(dataset)} patients, {len(dataset.meta)} meta entries")
    return dataset



@torch.no_grad()
def extract_z_pool(model, dataset):
    model.eval()
    loader     = DataLoader(dataset, batch_size=15, shuffle=False)
    Z, codes   = [], []

    for data in tqdm(loader, desc="  extracting z_pool"):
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
    n_neg = int(len(targets)) - n_pos
    if n_pos < MIN_POS:
        return None

    pos_idx = torch.where(targets == 1)[0]
    neg_idx = torch.where(targets == 0)[0]
    te_pos  = pos_idx[::5];  tr_pos = pos_idx[[i for i in range(len(pos_idx)) if i%5!=0]]
    te_neg  = neg_idx[::5];  tr_neg = neg_idx[[i for i in range(len(neg_idx)) if i%5!=0]]
    tr_idx  = torch.cat([tr_pos, tr_neg])
    te_idx  = torch.cat([te_pos, te_neg])

    Z_tr = Z[tr_idx]; y_tr = targets[tr_idx].float()
    Z_te = Z[te_idx]; y_te = targets[te_idx].float()

    clf = _MLP(Z.shape[1])
    pw  = torch.tensor([n_neg / max(n_pos, 1)])
    opt = torch.optim.Adam(clf.parameters(), lr=1e-3, weight_decay=1e-4)
    crit = nn.BCEWithLogitsLoss(pos_weight=pw)

    best_auc, best_state = 0.0, None
    for _ in range(CLF_EPOCHS):
        clf.train()
        loss = crit(clf(Z_tr).squeeze(), y_tr)
        opt.zero_grad(); loss.backward(); opt.step()

    clf.eval()
    with torch.no_grad():
        probs = torch.sigmoid(clf(Z_te).squeeze()).numpy()
    try:
        auc = roc_auc_score(y_te.numpy(), probs)
    except Exception:
        return None
    return float(auc)


def compute_all_aucs(dataset, Z, codes_list):
    from collections import Counter
    all_counts = Counter()
    for cs in codes_list:
        for ci in cs:
            all_counts[ci] += 1
    all_code_ids = [ci for ci, n in all_counts.items() if n >= MIN_POS]

    id_to_name = dataset.id_to_labels_map or {}

    results = []
    for ci in tqdm(all_code_ids, desc="  AUC per code"):
        targets = torch.tensor(
            [1 if ci in cs else 0 for cs in codes_list], dtype=torch.float32
        )
        auc = _auc_for_code(Z, targets)
        if auc is None:
            continue
        name = id_to_name.get(ci, str(ci))
        results.append(dict(code_idx=int(ci), code=name,
                            auc=auc, n_pos=int(targets.sum())))

    df = pd.DataFrame(results)
    print(f"  AUC computed for {len(df)} codes  "
          f"| ≥{HIGH_THRESH}: {(df['auc'] >= HIGH_THRESH).sum()}")
    return df



def extract_features(dataset):
    meta = dataset.meta
    N    = len(meta)

    acc = defaultdict(lambda: dict(
        patient_ids = set(),
        enc_sizes   = [],
        recurrences = [],
    ))

    for pid, m in tqdm(meta.items(), desc="  structural features"):
        enc_items = list(m["y_hat_batch_all_encs"].items())
        code_cnt  = defaultdict(int)
        for _, (_, lv) in enumerate(enc_items):
            idxs = torch.nonzero(lv).squeeze(-1).tolist()
            if isinstance(idxs, int): idxs = [idxs]
            enc_size = len(idxs)
            for ci in idxs:
                acc[ci]["enc_sizes"].append(enc_size)
                code_cnt[ci] += 1
        for ci, cnt in code_cnt.items():
            acc[ci]["patient_ids"].add(pid)
            acc[ci]["recurrences"].append(cnt)

    rows = []
    for ci, d in acc.items():
        n = len(d["patient_ids"])
        if n < MIN_POS: continue
        rec = np.array(d["recurrences"])
        rows.append(dict(
            code_idx        = int(ci),
            base_rate       = n / N,
            recurrence_rate = float(np.mean(rec > 1)),
            mean_recurrence = float(np.mean(rec)),
            enc_size_var    = float(np.var(d["enc_sizes"])),
        ))
    return pd.DataFrame(rows)



def spearman_analysis(df):
    r, p = spearmanr(df["base_rate"], df["auc"])
    print(f"\n  A. Spearman r(base_rate, AUC) = {r:+.3f}  p = {p:.4f}")
    return r, p


def fisher_permutation_test(df, tail_cutoff):
    is_tail    = (df["base_rate"] <= tail_cutoff).astype(int).values
    is_high    = (df["auc"] >= HIGH_THRESH).astype(int).values

    tt = int(((is_tail == 1) & (is_high == 1)).sum())
    th = int(((is_tail == 1) & (is_high == 0)).sum())
    ht = int(((is_tail == 0) & (is_high == 1)).sum())
    hh = int(((is_tail == 0) & (is_high == 0)).sum())
    table = [[tt, th], [ht, hh]]
    _, fisher_p = fisher_exact(table)

    obs_frac = tt / max(tt + ht, 1)
    expected = is_tail.mean()

    rng   = np.random.default_rng(42)
    perms = np.array([
        rng.permutation(is_tail)[is_high == 1].mean()
        for _ in range(N_PERMUTE)
    ])
    perm_p = float(np.mean(np.abs(perms - expected) >= abs(obs_frac - expected)))

    print(f"\n  B. Tail codes in high-AUC: {tt}/{tt+ht} ({100*obs_frac:.0f}%)  "
          f"[expected by chance: {100*expected:.0f}%]")
    print(f"     Fisher exact p = {fisher_p:.4f}  |  "
          f"Permutation p = {perm_p:.4f}")
    return dict(obs_frac=obs_frac, expected=expected,
                fisher_p=fisher_p, perm_p=perm_p,
                contingency=table)


def bootstrap_ci(a, b, n=N_BOOTSTRAP, seed=42):
    rng  = np.random.default_rng(seed)
    diffs = np.array([
        rng.choice(a, len(a), replace=True).mean() -
        rng.choice(b, len(b), replace=True).mean()
        for _ in range(n)
    ])
    return float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


def within_tail_analysis(df, tail_cutoff):
    tail     = df[df["base_rate"] <= tail_cutoff]
    hi_tail  = tail[tail["auc"] >= HIGH_THRESH]
    lo_tail  = tail[tail["auc"] <= LOW_THRESH]

    print(f"\n  C. Within-tail analysis")
    print(f"     Tail codes: {len(tail)}  |  "
          f"high-AUC tail: {len(hi_tail)}  |  low-AUC tail: {len(lo_tail)}")

    FEATS = [
        ("base_rate",        "Base Rate"),
        ("recurrence_rate",  "Recurrence Rate"),
        ("mean_recurrence",  "Mean Recurrence (enc./patient)"),
        ("enc_size_var",     "Encounter Size Variance"),
    ]

    rows = []
    for col, label in FEATS:
        a = hi_tail[col].dropna().values
        b = lo_tail[col].dropna().values
        if len(a) < 3 or len(b) < 3:
            continue
        _, p   = mannwhitneyu(a, b, alternative="two-sided")
        lo, hi = bootstrap_ci(a, b)
        rows.append(dict(
            Feature   = label,
            Hi_tail   = f"{np.mean(a):.3f}",
            Lo_tail   = f"{np.mean(b):.3f}",
            Diff_CI   = f"{np.mean(a)-np.mean(b):+.3f} [{lo:+.3f}, {hi:+.3f}]",
            MWU_p     = p,
            Stars     = _stars(p),
        ))
        print(f"     {label:<32}  hi={np.mean(a):.3f}  lo={np.mean(b):.3f}  "
              f"Δ={np.mean(a)-np.mean(b):+.3f} 95%CI[{lo:+.3f},{hi:+.3f}]  "
              f"p={p:.4f} {_stars(p)}")

    return pd.DataFrame(rows), len(hi_tail), len(lo_tail)



def _stars(p):
    if p < 0.001: return "***"
    if p < 0.01:  return "**"
    if p < 0.05:  return "*"
    return "ns"


def build_desc_table(df):
    high = df[df["auc"] >= HIGH_THRESH]
    rest = df[df["auc"] <  HIGH_THRESH]

    FEATS = [
        ("base_rate",        "Base Rate"),
        ("recurrence_rate",  "Recurrence Rate"),
        ("mean_recurrence",  "Mean Recurrence (enc./patient)"),
        ("enc_size_var",     "Encounter Size Variance"),
    ]

    rows = []
    for col, label in FEATS:
        a = high[col].dropna().values
        b = rest[col].dropna().values
        if len(a) < 3 or len(b) < 3: continue
        _, p = mannwhitneyu(a, b, alternative="two-sided")
        rows.append(dict(
            Feature  = label,
            All      = f"{df[col].mean():.3f} ({df[col].std():.3f})",
            High_AUC = f"{np.mean(a):.3f} ({np.std(a):.3f})",
            Rest     = f"{np.mean(b):.3f} ({np.std(b):.3f})",
            Stars    = _stars(p),
        ))
    return pd.DataFrame(rows)



def to_latex_desc(tbl, n_all, n_high, n_rest, fisher_res, tail_cutoff):
    obs_pct  = f"{100*fisher_res['obs_frac']:.0f}"
    exp_pct  = f"{100*fisher_res['expected']:.0f}"
    perm_p   = fisher_res['perm_p']

    lines = [
        r"\begin{table}[!t]",
        r"\caption{Structural Profile of Well-Learned Clinical Codes}",
        r"\label{tab:learnability_profile}",
        r"\setlength{\tabcolsep}{5pt}",
        r"\begin{tabular}{lrrrc}",
        r"\toprule",
        (r"\textbf{Feature} & \textbf{All} & \textbf{High-AUC}"
         r" & \textbf{Rest} & \\"),
        (r" & \small($n=" + str(n_all) + r"$)"
         r" & \small($n=" + str(n_high) + r"$)"
         r" & \small($n=" + str(n_rest) + r"$) & \\"),
        r"\midrule",
    ]
    for _, r in tbl.iterrows():
        lines.append(
            f"{r['Feature']} & {r['All']} & {r['High_AUC']} "
            f"& {r['Rest']} & {r['Stars']} \\\\"
        )
    lines += [
        r"\midrule",
        (r"\multicolumn{5}{l}{\small Tail codes (base rate $\leq "
         + f"{tail_cutoff:.3f}" + r"$) among high-AUC: "
         + obs_pct + r"\% (expected by chance: " + exp_pct
         + r"\%, permutation $p=" + f"{perm_p:.3f}" + r"$)} \\"),
        r"\bottomrule",
        (r"\multicolumn{5}{p{260pt}}{\small "
         r"High-AUC: AUC $\geq " + str(HIGH_THRESH) + r"$. "
         r"Stars: Mann--Whitney $U$ (high-AUC vs.\ rest), two-sided. "
         r"Recurrence Rate = fraction of patients where the code appears "
         r"in $>1$ encounter; Mean Recurrence = mean encounters per patient. "
         r"*** $p<0.001$, ** $p<0.01$, * $p<0.05$.}"),
        r"\end{tabular}",
        r"\end{table}",
    ]
    return "\n".join(lines)


def to_latex_tail(tbl, n_hi, n_lo, tail_cutoff):
    lines = [
        r"\begin{table}[!t]",
        r"\caption{Within Tail Codes: High-AUC vs.\ Low-AUC}",
        r"\label{tab:tail_learnability}",
        r"\setlength{\tabcolsep}{5pt}",
        r"\begin{tabular}{lrrlc}",
        r"\toprule",
        (r"\textbf{Feature} & \textbf{High-AUC tail} & \textbf{Low-AUC tail}"
         r" & \textbf{$\Delta$ [95\% CI]} & \\"),
        (r" & \small($n=" + str(n_hi) + r"$) & \small($n=" + str(n_lo) + r"$) & & \\"),
        r"\midrule",
    ]
    for _, r in tbl.iterrows():
        lines.append(
            f"{r['Feature']} & {r['Hi_tail']} & {r['Lo_tail']} "
            f"& {r['Diff_CI']} & {r['Stars']} \\\\"
        )
    lines += [
        r"\bottomrule",
        (r"\multicolumn{5}{p{260pt}}{\small "
         r"Restricted to tail codes (base rate $\leq "
         + f"{tail_cutoff:.3f}" + r"$, bottom "
         + f"base rate $\\leq {tail_cutoff}$). "
         r"$\Delta$ = mean(high) $-$ mean(low) with bootstrap 95\% CI "
         r"(" + str(N_BOOTSTRAP) + r" iterations). "
         r"Mann--Whitney $U$ test, two-sided. "
         r"*** $p<0.001$, ** $p<0.01$, * $p<0.05$.}"),
        r"\end{tabular}",
        r"\end{table}",
    ]
    return "\n".join(lines)




def freq_stratified_auc(df, n_bins=5):
    from scipy.stats import chi2_contingency
    df = df.copy()
    df["freq_bin"] = pd.qcut(df["base_rate"], q=n_bins,
                              labels=[f"Q{i+1}" for i in range(n_bins)])
    rows = []
    contingency = []
    for label, grp in df.groupby("freq_bin", observed=True):
        au = grp["auc"]
        n_high = int((au >= HIGH_THRESH).sum())
        n_rest = int((au <  HIGH_THRESH).sum())
        contingency.append([n_high, n_rest])
        rows.append(dict(
            Freq_bin      = str(label),
            N             = len(grp),
            Base_rate     = f"{grp['base_rate'].min():.4f}–{grp['base_rate'].max():.4f}",
            Mean_AUC      = f"{au.mean():.3f}",
            Median_AUC    = f"{au.median():.3f}",
            Frac_high_AUC = f"{(au >= HIGH_THRESH).mean():.2f}",
        ))

    chi2, p, dof, _ = chi2_contingency(contingency)
    return pd.DataFrame(rows), chi2, p, dof


def print_freq_table(tbl, chi2, p, dof):
    from scipy.stats import chi2_contingency
    print(f"\n{'─'*72}")
    print(f"  AUC by frequency quintile  (Q1=rarest, Q5=most frequent)")
    print(f"  Chi-square test (frac high-AUC across bins): "
          f"χ²({dof})={chi2:.2f}  p={p:.4f}  {_stars(p)}")
    print(f"  {'Bin':<6} {'N':>5} {'Base rate':>16} {'Mean AUC':>10} "
          f"{'Median':>8} {'Frac≥'+str(HIGH_THRESH):>8}")
    print(f"{'─'*72}")
    for _, r in tbl.iterrows():
        print(f"  {r['Freq_bin']:<6} {r['N']:>5} {r['Base_rate']:>16} "
              f"{r['Mean_AUC']:>10} {r['Median_AUC']:>8} {r['Frac_high_AUC']:>8}")
    print(f"{'─'*72}")


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print("\n" + "="*65)
    print("LEARNABILITY ANALYSIS")
    print("="*65)

    print("\n[1] Loading dataset …")
    dataset = load_dataset()

    print("\n[2] Extracting z_pool …")
    import json
    from run_PAPER_analyses import build_model
    with open(MODEL_CONFIG_PATH) as f:
        model_cfg = json.load(f)
    device = torch.device(DEVICE)
    model  = build_model(MODEL_TYPE, model_cfg, device, dataset)
    model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=device))
    model.eval()
    Z, codes_list = extract_z_pool(model, dataset)

    print("\n[3] Computing AUC for all codes …")
    auc_df = compute_all_aucs(dataset, Z, codes_list)
    auc_df.to_csv(os.path.join(OUTPUT_DIR, "all_code_aucs.csv"), index=False)

    print("\n[4] Extracting structural features …")
    feat_df = extract_features(dataset)

    df = feat_df.merge(auc_df[["code_idx", "auc", "n_pos"]],
                       on="code_idx", how="inner")
    df.to_csv(os.path.join(OUTPUT_DIR, "all_codes_merged.csv"), index=False)
    print(f"\n  Merged: {len(df)} codes")
    print(f"  AUC distribution: "
          f"min={df['auc'].min():.2f} "
          f"median={df['auc'].median():.2f} "
          f"max={df['auc'].max():.2f}")

    tail_cutoff = TAIL_THRESH

    print("\n[5] Analysis …")
    r_base, p_base = spearman_analysis(df)
    fisher_res     = fisher_permutation_test(df, tail_cutoff)
    tail_tbl, n_hi_tail, n_lo_tail = within_tail_analysis(df, tail_cutoff)

    freq_tbl, chi2, chi2_p, dof = freq_stratified_auc(df)
    print_freq_table(freq_tbl, chi2, chi2_p, dof)
    freq_tbl.to_csv(os.path.join(OUTPUT_DIR, "freq_stratified_auc.csv"), index=False)

    print("\n[6] Building tables …")
    desc_tbl = build_desc_table(df)
    n_high   = int((df["auc"] >= HIGH_THRESH).sum())
    n_rest   = int((df["auc"] <  HIGH_THRESH).sum())

    print(f"\n{'─'*70}")
    print(f"  All codes: {len(df)}  |  High-AUC (≥{HIGH_THRESH}): {n_high}  "
          f"|  Rest: {n_rest}")
    tail_in_high = int((df[df["auc"] >= HIGH_THRESH]["base_rate"] <= tail_cutoff).sum())
    print(f"  Tail codes in high-AUC: {tail_in_high}/{n_high} "
          f"({100*fisher_res['obs_frac']:.0f}%)  "
          f"[chance: {100*fisher_res['expected']:.0f}%  "
          f"perm-p={fisher_res['perm_p']:.3f}]")
    print(f"  Spearman r(base_rate, AUC) = {r_base:+.3f}  p={p_base:.4f}")
    print(f"\n  {'Feature':<32} {'All':>16} {'High-AUC':>16} {'Rest':>16} {'':>4}")
    print(f"{'─'*70}")
    for _, r in desc_tbl.iterrows():
        print(f"  {r['Feature']:<32} {r['All']:>16} {r['High_AUC']:>16} "
              f"{r['Rest']:>16} {r['Stars']:>4}")
    print(f"{'─'*70}")

    desc_tbl.to_csv(os.path.join(OUTPUT_DIR, "desc_table.csv"), index=False)
    tail_tbl.to_csv(os.path.join(OUTPUT_DIR, "tail_table.csv"), index=False)

    with open(os.path.join(OUTPUT_DIR, "desc_table.tex"), "w") as f:
        f.write(to_latex_desc(desc_tbl, len(df), n_high, n_rest,
                               fisher_res, tail_cutoff))

    with open(os.path.join(OUTPUT_DIR, "tail_table.tex"), "w") as f:
        f.write(to_latex_tail(tail_tbl, n_hi_tail, n_lo_tail, tail_cutoff))

    summary = dict(
        n_codes        = len(df),
        n_high_auc     = n_high,
        n_rest         = n_rest,
        tail_cutoff    = float(tail_cutoff),
        tail_in_high_pct = float(100 * fisher_res["obs_frac"]),
        tail_expected_pct = float(100 * fisher_res["expected"]),
        fisher_p       = float(fisher_res["fisher_p"]),
        perm_p         = float(fisher_res["perm_p"]),
        spearman_r_base_rate = float(r_base),
        spearman_p_base_rate = float(p_base),
    )
    import json
    with open(os.path.join(OUTPUT_DIR, "analysis_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nAll outputs saved to {OUTPUT_DIR}/")
    print("="*65 + "\n")


if __name__ == "__main__":
    main()
