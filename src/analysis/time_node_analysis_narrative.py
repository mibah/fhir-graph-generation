import os
import json
import csv
import numpy as np

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "eval_results")
_SKIP_DIRS  = {"figures", "tables"}



def _load_json(path):
    with open(path) as f:
        return json.load(f)


def _freq_corr(payload, top_n=20):
    top_labels = payload["metrics"]["top_real"][:top_n]
    real_v = np.array([payload["real"].get(l, 0) for l in top_labels], dtype=float)
    gen_v  = np.array([payload["gen"].get(l, 0)  for l in top_labels], dtype=float)
    if real_v.std() < 1e-9 or gen_v.std() < 1e-9:
        return float("nan")
    return float(np.corrcoef(real_v, gen_v)[0, 1])


def _kl_global(data, m):
    gd      = data[m]["global"]
    real_d  = gd["real"]
    gen_d   = gd["gen"]
    all_l   = list(set(real_d) | set(gen_d))
    total_r = sum(real_d[l]["total_occurrences"] for l in real_d) or 1
    total_g = sum(gen_d[l]["total_occurrences"]  for l in gen_d)  or 1
    eps     = 1e-10
    return float(sum(
        (real_d.get(l, {}).get("total_occurrences", 0) / total_r + eps) *
        np.log(
            (real_d.get(l, {}).get("total_occurrences", 0) / total_r + eps) /
            (gen_d.get(l,  {}).get("total_occurrences", 0) / total_g + eps)
        )
        for l in all_l
    ))


def _print_table(title, headers, rows, col_width=13):
    sep = "-" * (col_width * len(headers) + len(headers) + 1)
    fmt = ("| {:<" + str(col_width - 2) + "} ") + \
          ("| {:>" + str(col_width - 2) + "} ") * (len(headers) - 1) + "|"
    print(f"\n{title}")
    print(sep)
    print(fmt.format(*headers))
    print(sep)
    for r in rows:
        print(fmt.format(*r))
    print(sep)



def load_all():
    models = []
    for entry in sorted(os.listdir(RESULTS_DIR)):
        if entry in _SKIP_DIRS:
            continue
        full = os.path.join(RESULTS_DIR, entry)
        if not os.path.isdir(full):
            continue
        if not os.path.isfile(os.path.join(full, "summary.json")):
            continue
        models.append(entry)

    if not models:
        raise RuntimeError(f"No model folders found in {RESULTS_DIR}.")
    print(f"[table_narrative] Found {len(models)} model(s): {models}")

    data = {}
    for m in models:
        d = os.path.join(RESULTS_DIR, m)
        data[m] = {
            "summary":    _load_json(os.path.join(d, "summary.json")),
            "visits":     _load_json(os.path.join(d, "visit_lengths.json")),
            "conditions": _load_json(os.path.join(d, "condition_counts.json")),
            "procedures": _load_json(os.path.join(d, "procedure_counts.json")),
            "global":     _load_json(os.path.join(d, "global_code_dist.json")),
        }
    return data, models



def table_code(data, models, tbl_dir):
    os.makedirs(tbl_dir, exist_ok=True)

    rows = []
    for m in models:
        s = data[m]["summary"]
        rows.append({
            "Model":    m.replace("_", " "),
            "r_diag":   _freq_corr(data[m]["conditions"]),
            "r_proc":   _freq_corr(data[m]["procedures"]),
            "KL_diag":  s.get("kl_condition_all", float("nan")),
            "KL_proc":  s.get("kl_procedure_all", float("nan")),
            "KL_all":   _kl_global(data, m),
        })

    num_cols = ["r_diag", "r_proc", "KL_diag", "KL_proc", "KL_all"]

    best = {}
    for c in ("r_diag", "r_proc"):
        vals = [r[c] for r in rows if not np.isnan(r[c])]
        best[c] = max(vals) if vals else None
    for c in ("KL_diag", "KL_proc", "KL_all"):
        vals = [r[c] for r in rows if not np.isnan(r[c])]
        best[c] = min(vals) if vals else None

    _print_table(
        "TABLE A – Code distribution fidelity  (Levels 1 + 2)",
        ["Model", "r (Diag)↑", "r (Proc)↑", "KL (Diag)↓", "KL (Proc)↓", "KL (All)↓"],
        [[r["Model"]] + [f"{r[c]:.4f}" if not np.isnan(r[c]) else "--"
                         for c in num_cols]
         for r in rows],
    )

    csv_path = os.path.join(tbl_dir, "table_narrative_code.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        for r in rows:
            writer.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v)
                             for k, v in r.items()})
    print(f"  saved  table_narrative_code.csv")

    col_headers = {
        "r_diag":  r"$r$ (diag.) $\uparrow$",
        "r_proc":  r"$r$ (proc.) $\uparrow$",
        "KL_diag": r"KL (diag.) $\downarrow$",
        "KL_proc": r"KL (proc.) $\downarrow$",
        "KL_all":  r"KL (all) $\downarrow$",
    }

    col_fmt = "l" + "r" * len(num_cols)
    lines = [
        r"\begin{table}[!t]",
        r"\caption{Code-distribution fidelity. "
        r"$r$~(diag./proc.): Pearson correlation of top-20 code frequencies "
        r"between real and generated data — measures structural similarity "
        r"independent of absolute counts. "
        r"KL~(diag./proc.): KL divergence over the full per-type vocabulary — "
        r"quantifies absolute distributional error. "
        r"KL~(all): KL divergence over all codes combined. "
        r"Bold = best per column.}",
        r"\label{tab:narrative_code}",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{" + col_fmt + r"}",
        r"\toprule",
        " & ".join(
            [r"\textbf{Model}"] +
            [r"\textbf{" + col_headers[c] + r"}" for c in num_cols]
        ) + r" \\",
        r"\midrule",
    ]
    for r in rows:
        cells = [r["Model"]]
        for c in num_cols:
            v = r[c]
            if np.isnan(v):
                cells.append("--")
            elif best[c] is not None and abs(v - best[c]) < 1e-9:
                cells.append(r"\textbf{" + f"{v:.4f}" + r"}")
            else:
                cells.append(f"{v:.4f}")
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]

    tex_path = os.path.join(tbl_dir, "table_narrative_code.tex")
    with open(tex_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"  saved  table_narrative_code.tex")



def table_length(data, models, tbl_dir):
    os.makedirs(tbl_dir, exist_ok=True)

    rows = []
    for m in models:
        v   = data[m]["visits"]
        met = v["metrics"]
        rows.append({
            "Model":     m.replace("_", " "),
            "W_len":     met["wasserstein"],
            "KL_len":    met["kl_length"],
            "Mean_real": met["mean_real"],
            "Mean_gen":  met["mean_gen"],
        })

    num_cols = ["W_len", "KL_len", "Mean_real", "Mean_gen"]

    best = {}
    for c in ("W_len", "KL_len"):
        vals = [r[c] for r in rows if not np.isnan(r[c])]
        best[c] = min(vals) if vals else None
    best["Mean_real"] = None
    best["Mean_gen"]  = None

    _print_table(
        "TABLE B – Trajectory-length fidelity  (Level 3)",
        ["Model", "W_len↓", "KL_len↓", "Mean_real", "Mean_gen"],
        [[r["Model"]] + [f"{r[c]:.4f}" if not np.isnan(r[c]) else "--"
                         for c in num_cols]
         for r in rows],
    )

    csv_path = os.path.join(tbl_dir, "table_narrative_length.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        for r in rows:
            writer.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v)
                             for k, v in r.items()})
    print(f"  saved  table_narrative_length.csv")

    col_headers = {
        "W_len":     r"$W_\ell \downarrow$",
        "KL_len":    r"KL$_\ell \downarrow$",
        "Mean_real": r"$\bar{T}_\mathrm{real}$",
        "Mean_gen":  r"$\bar{T}_\mathrm{gen}$",
    }

    col_fmt = "l" + "r" * len(num_cols)
    lines = [
        r"\begin{table}[!t]",
        r"\caption{Trajectory-length fidelity. "
        r"$W_\ell$: Wasserstein distance between real and generated "
        r"length distributions — directly interpretable as the average "
        r"difference in encounter count. "
        r"KL$_\ell$: KL divergence on length distributions. "
        r"$\bar{T}_\mathrm{real}$ / $\bar{T}_\mathrm{gen}$: mean trajectory "
        r"length in real and generated data respectively. "
        r"Bold = best per column.}",
        r"\label{tab:narrative_length}",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{" + col_fmt + r"}",
        r"\toprule",
        " & ".join(
            [r"\textbf{Model}"] +
            [r"\textbf{" + col_headers[c] + r"}" for c in num_cols]
        ) + r" \\",
        r"\midrule",
    ]
    for r in rows:
        cells = [r["Model"]]
        for c in num_cols:
            v = r[c]
            if np.isnan(v):
                cells.append("--")
            elif best[c] is not None and abs(v - best[c]) < 1e-9:
                cells.append(r"\textbf{" + f"{v:.4f}" + r"}")
            else:
                cells.append(f"{v:.4f}")
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]

    tex_path = os.path.join(tbl_dir, "table_narrative_length.tex")
    with open(tex_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"  saved  table_narrative_length.tex")



if __name__ == "__main__":
    tbl_dir = os.path.join(RESULTS_DIR, "tables")
    data, models = load_all()

    print("\n[table_narrative] Generating focused tables ...")
    table_code(data, models, tbl_dir)
    table_length(data, models, tbl_dir)
    print(f"\n[table_narrative] Done. Written to {tbl_dir}")
