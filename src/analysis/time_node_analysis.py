import os
import json
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "eval_results")

TOP_N_BAR  = 20
TOP_N_DIFF = 40

MAX_VISITS = 50

_SKIP_DIRS = {"figures", "tables"}



def _load_json(path):
    with open(path) as f:
        return json.load(f)


def _save(fig, out_dir, stem):
    os.makedirs(out_dir, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out_dir, f"{stem}.{ext}"),
                    dpi=300, bbox_inches="tight")
    print(f"  saved  {stem}.pdf / .png")


_PALETTE = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"]

def _colors(models):
    return {m: _PALETTE[i % len(_PALETTE)] for i, m in enumerate(models)}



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
        raise RuntimeError(
            f"No model folders found in {RESULTS_DIR}. "
            "Run collect_and_save_model_stats() for each model first."
        )
    print(f"[analysis] Found {len(models)} model(s): {models}")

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



def fig_visit_length_multipanel(data, models, fig_dir):
    n     = len(models)
    ncols = min(n, 2)
    nrows = (n + ncols - 1) // ncols
    col   = _colors(models)

    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(7 * ncols, 4 * nrows),
                             sharey=False)
    axes = np.array(axes).flatten()

    bins = np.arange(1, MAX_VISITS + 2)
    xs   = np.arange(1, MAX_VISITS + 1)

    for ax, m in zip(axes, models):
        v   = data[m]["visits"]
        met = v["metrics"]

        hr, _ = np.histogram(v["real"], bins=bins)
        hg, _ = np.histogram(v["gen"],  bins=bins)

        ax.plot(xs, hr, color="#1f77b4", linewidth=1.8, label="Real", zorder=3)
        ax.plot(xs, hg, color=col[m],   linewidth=1.8, linestyle="--",
                label=m.replace("_", " "), zorder=3)

        ax.set_title(m.replace("_", " "), fontsize=11, fontweight="bold", pad=6)
        ax.set_xlabel("Number of encounters", fontsize=9)
        ax.set_ylabel("Count", fontsize=9)
        ax.set_xlim(1, MAX_VISITS)
        ax.grid(True, alpha=0.25, linestyle="--")
        ax.legend(fontsize=8, loc="upper right")

        txt = (f"KL={met['kl_length']:.3f}\n"
               f"W={met['wasserstein']:.2f}\n"
               f"fail={met['fail_rate']:.2f}")
        ax.text(0.98, 0.62, txt, transform=ax.transAxes,
                fontsize=7.5, va="top", ha="right",
                bbox=dict(boxstyle="round,pad=0.3",
                          facecolor="white", alpha=0.75,
                          edgecolor="#cccccc"))

    for ax in axes[n:]:
        ax.set_visible(False)

    fig.suptitle(
        "Patient trajectory-length distributions: real vs generated",
        fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    _save(fig, fig_dir, "fig_visit_length_multipanel")
    plt.close(fig)



def _representative_bar(data, models, fig_dir, dtype):
    key  = f"kl_{dtype[:-1]}_all"
    best = min(models,
               key=lambda m: data[m]["summary"].get(key, float("inf")))

    payload    = data[best][dtype]
    top_labels = payload["metrics"]["top_real"][:TOP_N_BAR]
    real_v     = [payload["real"].get(l, 0) for l in top_labels]
    gen_v      = [payload["gen"].get(l, 0)  for l in top_labels]

    x     = np.arange(len(top_labels))
    width = 0.38
    fig, ax = plt.subplots(figsize=(max(10, len(top_labels) * 0.6), 5))

    ax.bar(x - width / 2, real_v, width,
           label="Real", color="#1f77b4",
           alpha=0.85, edgecolor="black", linewidth=0.5)
    ax.bar(x + width / 2, gen_v, width,
           label=f"Generated ({best.replace('_', ' ')})",
           color="#ff7f0e",
           alpha=0.85, edgecolor="black", linewidth=0.5)

    ax.set_xticks(x)
    ax.set_xticklabels(top_labels, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("Count", fontsize=10)
    word = "Comorbidities" if dtype == "conditions" else "Procedures"
    ax.set_title(
        f"Top-{TOP_N_BAR} {word}: real vs generated "
        f"(representative: {best.replace('_', ' ')})",
        fontsize=11, fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.25, linestyle="--", axis="y")
    fig.tight_layout()

    _save(fig, fig_dir, f"fig_{dtype[:-1]}_representative")
    plt.close(fig)


def fig_comorbidity_representative(data, models, fig_dir):
    _representative_bar(data, models, fig_dir, "conditions")

def fig_procedure_representative(data, models, fig_dir):
    _representative_bar(data, models, fig_dir, "procedures")



def fig_difference_plot(data, models, fig_dir):
    col = _colors(models)

    fig, axes = plt.subplots(2, 1, figsize=(max(12, TOP_N_DIFF * 0.45), 10))

    for ax, dtype in zip(axes, ("conditions", "procedures")):
        ref = models[0]
        ref_real = data[ref][dtype]["real"]
        ranked = sorted(ref_real.keys(),
                        key=lambda l: ref_real[l], reverse=True)[:TOP_N_DIFF]

        x = np.arange(len(ranked))

        for m in models:
            p      = data[m][dtype]
            total_r = sum(p["real"].values()) or 1
            total_g = sum(p["gen"].values())  or 1
            p_real = np.array([p["real"].get(l, 0) / total_r for l in ranked],
                               dtype=float)
            p_gen  = np.array([p["gen"].get(l, 0)  / total_g for l in ranked],
                               dtype=float)
            delta  = np.log10((p_gen + 1e-9) / (p_real + 1e-9))
            ax.plot(x, delta, marker="o", markersize=3.5, linewidth=1.5,
                    color=col[m], label=m.replace("_", " "), alpha=0.85)

        ax.axhline(0, color="black", linewidth=1.0, linestyle="--")
        yabs = max(abs(ax.get_ylim()[0]), abs(ax.get_ylim()[1]), 0.5)
        ax.axhspan( 0,  yabs, alpha=0.03, color="red",  label="over-generated")
        ax.axhspan(-yabs, 0,  alpha=0.03, color="blue", label="under-generated")

        ax.set_xticks(x)
        ax.set_xticklabels(ranked, rotation=45, ha="right", fontsize=7)
        ax.set_ylabel(
            r"$\log_{10}\,\frac{p_{\mathrm{gen}}(c)}{p_{\mathrm{real}}(c)}$",
            fontsize=10)
        word = "Conditions" if dtype == "conditions" else "Procedures"
        ax.set_title(f"{word} – over/under-generation per code rank",
                     fontsize=11, fontweight="bold")
        ax.legend(fontsize=8, loc="lower right",
                  ncol=max(1, (len(models) + 2) // 3))
        ax.grid(True, alpha=0.2, linestyle="--")

    fig.suptitle(
        "Code-level generation error across model variants\n"
        r"($>0$ = over-generated, $<0$ = under-generated)",
        fontsize=13, fontweight="bold")
    fig.tight_layout()
    _save(fig, fig_dir, "fig_difference_plot")
    plt.close(fig)



def fig_recurrence_scatter(data, models, fig_dir):
    n     = len(models)
    ncols = min(n, 2)
    nrows = (n + ncols - 1) // ncols

    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(6 * ncols, 5 * nrows))
    axes = np.array(axes).flatten()

    for ax, m in zip(axes, models):
        g    = data[m]["global"]
        both = g["vocab_overlap"]["both"]

        if len(both) < 3:
            ax.set_title(f"{m} – not enough shared codes")
            continue

        rx   = np.array([g["real"][l]["recurrence_rate"] for l in both])
        ry   = np.array([g["gen"][l]["recurrence_rate"]  for l in both])
        freq = np.array([g["real"][l]["total_occurrences"] for l in both],
                        dtype=float)

        sc = ax.scatter(rx, ry,
                        c=np.log1p(freq), cmap="viridis",
                        s=35, alpha=0.65, edgecolors="none")
        plt.colorbar(sc, ax=ax, label="log(real freq+1)", pad=0.02)

        lim = max(rx.max(), ry.max()) * 1.05
        ax.plot([0, lim], [0, lim], "r--", linewidth=1.2, alpha=0.6)

        r = float(np.corrcoef(rx, ry)[0, 1])
        ax.text(0.04, 0.93, f"r = {r:.3f}", transform=ax.transAxes,
                fontsize=9, va="top",
                bbox=dict(boxstyle="round,pad=0.3",
                          facecolor="white", alpha=0.75,
                          edgecolor="#cccccc"))

        ax.set_title(m.replace("_", " "), fontsize=11, fontweight="bold")
        ax.set_xlabel("Real recurrence rate",      fontsize=9)
        ax.set_ylabel("Generated recurrence rate", fontsize=9)
        ax.set_xlim(0, lim)
        ax.set_ylim(0, lim)
        ax.grid(True, alpha=0.2, linestyle="--")

    for ax in axes[n:]:
        ax.set_visible(False)

    fig.suptitle("Recurrence-rate preservation per model",
                 fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    _save(fig, fig_dir, "fig_recurrence_scatter")
    plt.close(fig)



def _print_table(title, headers, rows, col_width=14):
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


def _topkey(s, prefix):
    for k in s:
        if k.startswith(prefix):
            return k
    return None


def _tail_coverage(data, m):
    s = data[m]["summary"]
    n_real = s.get("n_codes_real", 0)
    n_both = s.get("n_codes_both", 0)
    return n_both / n_real if n_real > 0 else float("nan")


def _top20_overlap(data, m):
    p     = data[m]["conditions"]
    top_r = set(p["metrics"]["top_real"][:20])
    gen_d = p["gen"]
    top_g = set(sorted(gen_d, key=lambda l: gen_d[l], reverse=True)[:20])
    return len(top_r & top_g) / max(len(top_r), 1)


def _freq_corr(payload, top_n=20):
    top_labels = payload["metrics"]["top_real"][:top_n]
    real_v = np.array([payload["real"].get(l, 0) for l in top_labels],
                      dtype=float)
    gen_v  = np.array([payload["gen"].get(l, 0)  for l in top_labels],
                      dtype=float)
    if real_v.std() < 1e-9 or gen_v.std() < 1e-9:
        return float("nan")
    return float(np.corrcoef(real_v, gen_v)[0, 1])


def table_distribution_metrics(data, models, tbl_dir):
    os.makedirs(tbl_dir, exist_ok=True)

    rows1 = []
    for m in models:
        s = data[m]["summary"]
        rows1.append({
            "Model":    m.replace("_", " "),
            "KL_len":   s.get("kl_length",       float("nan")),
            "W_len":    s.get("wasserstein",      float("nan")),
            "Fail":     s.get("fail_rate",        float("nan")),
            "KL_C_all": s.get("kl_condition_all", float("nan")),
            "KL_C_top": s.get(_topkey(s, "kl_condition_top"), float("nan")),
            "KL_P_all": s.get("kl_procedure_all", float("nan")),
            "KL_P_top": s.get(_topkey(s, "kl_procedure_top"), float("nan")),
            "Jaccard":  s.get("vocab_jaccard",    float("nan")),
        })

    rows2 = []
    for m in models:
        s      = data[m]["summary"]
        kl_c   = s.get("kl_condition_all", float("nan"))
        kl_p   = s.get("kl_procedure_all", float("nan"))
        gd     = data[m]["global"]
        real_d = gd["real"]
        gen_d  = gd["gen"]
        all_labels = list(set(real_d) | set(gen_d))
        total_r = sum(real_d[l]["total_occurrences"] for l in real_d) or 1
        total_g = sum(gen_d[l]["total_occurrences"]  for l in gen_d)  or 1
        eps     = 1e-10
        kl_global = float(sum(
            (real_d.get(l, {}).get("total_occurrences", 0) / total_r + eps) *
            np.log(
                (real_d.get(l, {}).get("total_occurrences", 0) / total_r + eps) /
                (gen_d.get(l,  {}).get("total_occurrences", 0) / total_g + eps)
            )
            for l in all_labels
        ))
        rows2.append({
            "Model":         m.replace("_", " "),
            "KL_all":        kl_global,
            "KL_diag":       kl_c,
            "r_diag":        _freq_corr(data[m]["conditions"]),
            "KL_proc":       kl_p,
            "r_proc":        _freq_corr(data[m]["procedures"]),
            "Top20_overlap": _top20_overlap(data, m),
            "Tail_coverage": _tail_coverage(data, m),
        })

    num_cols1 = [c for c in rows1[0] if c != "Model"]
    num_cols2 = [c for c in rows2[0] if c != "Model"]

    def _best(rows, cols):
        b = {}
        for c in cols:
            vals = [r[c] for r in rows if not np.isnan(r[c])]
            b[c] = min(vals) if vals else None
        return b

    best1 = _best(rows1, num_cols1)
    best2 = _best(rows2, num_cols2)
    for c in ("Top20_overlap", "Tail_coverage", "r_diag", "r_proc"):
        vals = [r[c] for r in rows2 if not np.isnan(r[c])]
        best2[c] = max(vals) if vals else None

    _print_table(
        "TABLE 1 – Trajectory length & vocabulary metrics",
        ["Model", "KL_len", "W_len", "Fail",
         "KL_C_all", "KL_C_top", "KL_P_all", "KL_P_top", "Jaccard"],
        [[r["Model"]] + [f"{r[c]:.4f}" if not np.isnan(r[c]) else "--"
                         for c in num_cols1]
         for r in rows1],
    )

    _print_table(
        "TABLE 2 – Code distribution metrics",
        ["Model", "KL (All)", "KL (Diag)", "r (Diag)",
         "KL (Proc)", "r (Proc)", "Top-20 overlap", "Tail coverage"],
        [[r["Model"]] + [f"{r[c]:.4f}" if not np.isnan(r[c]) else "--"
                         for c in num_cols2]
         for r in rows2],
    )

    for fname, rows, cols in (
        ("table_distribution_metrics.csv",  rows1, num_cols1),
        ("table_code_distribution.csv",     rows2, num_cols2),
    ):
        with open(os.path.join(tbl_dir, fname), "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            for r in rows:
                writer.writerow(
                    {k: (f"{v:.4f}" if isinstance(v, float) else v)
                     for k, v in r.items()})
        print(f"  saved  {fname}")

    col_headers1 = {
        "KL_len":   r"KL$_\ell$",
        "W_len":    r"W$_\ell$",
        "Fail":     r"Fail",
        "KL_C_all": r"KL$_C^{all}$",
        "KL_C_top": r"KL$_C^{top}$",
        "KL_P_all": r"KL$_P^{all}$",
        "KL_P_top": r"KL$_P^{top}$",
        "Jaccard":  r"Jaccard",
    }

    def _latex_table(label, caption, col_headers, rows, num_cols, best):
        col_fmt = "l" + "r" * len(num_cols)
        lines = [
            r"\begin{table}[!t]",
            r"\caption{" + caption + r"}",
            r"\label{" + label + r"}",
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
        return "\n".join(lines) + "\n"

    col_headers2 = {
        "KL_all":        r"KL (all)",
        "KL_diag":       r"KL (diag.)",
        "r_diag":        r"$r$ (diag.) $\uparrow$",
        "KL_proc":       r"KL (proc.)",
        "r_proc":        r"$r$ (proc.) $\uparrow$",
        "Top20_overlap": r"Top-20 $\cap$",
        "Tail_coverage": r"Tail cov.",
    }

    tex1 = _latex_table(
        "tab:distribution_metrics",
        r"Trajectory-length and vocabulary fidelity metrics. "
        r"KL$_\ell$ / W$_\ell$: length KL / Wasserstein. "
        r"Fail: non-termination rate. "
        r"KL$_C$ / KL$_P$: condition / procedure KL. Jaccard: vocab overlap. "
        r"Bold = best per column.",
        col_headers1, rows1, num_cols1, best1,
    )
    tex2 = _latex_table(
        "tab:code_distribution",
        r"Code-distribution fidelity across model variants. "
        r"KL (all): KL divergence over all codes combined. "
        r"KL (diag.) / KL (proc.): per-type KL. "
        r"Top-20 $\cap$: fraction of real top-20 codes in generated top-20. "
        r"Tail cov.: fraction of real codes reproduced in generated data. "
        r"Bold = best per column.",
        col_headers2, rows2, num_cols2, best2,
    )

    for fname, content in (
        ("table_distribution_metrics.tex", tex1),
        ("table_code_distribution.tex",    tex2),
    ):
        with open(os.path.join(tbl_dir, fname), "w") as f:
            f.write(content)
        print(f"  saved  {fname}")



def fig_global_distribution_histograms(data, models, fig_dir, top_n=40):
    n     = len(models)
    ncols = min(n, 2)
    nrows = (n + ncols - 1) // ncols
    col   = _colors(models)

    ref_real   = data[models[0]]["global"]["real"]
    top_labels = sorted(ref_real,
                        key=lambda l: ref_real[l]["total_occurrences"],
                        reverse=True)[:top_n]

    x     = np.arange(len(top_labels))
    width = 0.38

    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(max(12, top_n * 0.45), 4 * nrows),
                             sharey=False)
    axes = np.array(axes).flatten()

    for ax, m in zip(axes, models):
        real_d = data[m]["global"]["real"]
        gen_d  = data[m]["global"]["gen"]

        real_v = np.array([real_d.get(l, {}).get("total_occurrences", 0)
                           for l in top_labels], dtype=float)
        gen_v  = np.array([gen_d.get(l,  {}).get("total_occurrences", 0)
                           for l in top_labels], dtype=float)

        ax.bar(x - width / 2, real_v, width,
               color="#1f77b4", alpha=0.8, label="Real", edgecolor="none")
        ax.bar(x + width / 2, gen_v,  width,
               color=col[m],   alpha=0.8, label=m.replace("_", " "),
               edgecolor="none")

        ax.set_xticks(x)
        ax.set_xticklabels(top_labels, rotation=60, ha="right", fontsize=6)
        ax.set_ylabel("Total occurrences", fontsize=9)
        ax.set_title(m.replace("_", " "), fontsize=11, fontweight="bold", pad=6)
        ax.legend(fontsize=8, loc="upper right")
        ax.grid(True, alpha=0.2, linestyle="--", axis="y")

    for ax in axes[n:]:
        ax.set_visible(False)

    fig.suptitle(
        f"Global code-frequency distribution — top-{top_n} codes "
        "(all node types, ranked by real frequency)",
        fontsize=12, fontweight="bold", y=1.01)
    fig.tight_layout()
    _save(fig, fig_dir, "fig_global_distribution_histograms")
    plt.close(fig)



def fig_nodetype_histograms(data, models, fig_dir, top_n=30):
    col    = _colors(models)
    dtypes = [("conditions", "Conditions"), ("procedures", "Procedures")]

    n_models = len(models)
    fig, axes = plt.subplots(
        2, n_models,
        figsize=(5 * n_models, 9),
        sharey="row",
    )
    axes = np.array(axes).reshape(2, n_models)

    for row_idx, (dtype, label) in enumerate(dtypes):
        ref_payload = data[models[0]][dtype]
        top_labels  = ref_payload["metrics"]["top_real"][:top_n]
        x           = np.arange(len(top_labels))
        width       = 0.38

        for col_idx, m in enumerate(models):
            ax      = axes[row_idx, col_idx]
            payload = data[m][dtype]
            real_v  = np.array([payload["real"].get(l, 0) for l in top_labels],
                                dtype=float)
            gen_v   = np.array([payload["gen"].get(l, 0)  for l in top_labels],
                                dtype=float)

            ax.bar(x - width / 2, real_v, width,
                   color="#1f77b4", alpha=0.8, label="Real",
                   edgecolor="none")
            ax.bar(x + width / 2, gen_v, width,
                   color=col[m], alpha=0.8, label=m.replace("_", " "),
                   edgecolor="none")

            ax.set_xticks(x)
            ax.set_xticklabels(top_labels, rotation=60, ha="right", fontsize=6)
            ax.grid(True, alpha=0.2, linestyle="--", axis="y")

            if col_idx == 0:
                ax.set_ylabel(f"{label}\nCount", fontsize=9)
            if row_idx == 0:
                ax.set_title(m.replace("_", " "),
                             fontsize=10, fontweight="bold", pad=5)
            if col_idx == n_models - 1:
                ax.legend(fontsize=7, loc="upper right")

    fig.suptitle(
        f"Top-{top_n} code frequency: real vs generated per node type and model",
        fontsize=12, fontweight="bold", y=1.01)
    fig.tight_layout()
    _save(fig, fig_dir, "fig_nodetype_histograms")
    plt.close(fig)



def table_hazard(data, models, tbl_dir):
    os.makedirs(tbl_dir, exist_ok=True)

    rows = []
    for m in models:
        v = data[m]["visits"]
        met = v["metrics"]
        rows.append({
            "Model":       m.replace("_", " "),
            "KL_len":      met["kl_length"],
            "Wasserstein": met["wasserstein"],
            "Fail":        met["fail_rate"],
            "Mean_real":   met["mean_real"],
            "Mean_gen":    met["mean_gen"],
            "Median_real": met["median_real"],
            "Median_gen":  met["median_gen"],
        })

    num_cols = [c for c in rows[0] if c != "Model"]

    best = {}
    for c in ("KL_len", "Wasserstein", "Fail"):
        vals = [r[c] for r in rows if not np.isnan(r[c])]
        best[c] = min(vals) if vals else None
    for c in ("Mean_real", "Mean_gen", "Median_real", "Median_gen"):
        best[c] = None

    _print_table(
        "TABLE 3 – Hazard / trajectory-length quality",
        ["Model", "KL_len", "Wasserstein", "Fail",
         "Mean_real", "Mean_gen", "Median_real", "Median_gen"],
        [[r["Model"]] + [f"{r[c]:.4f}" if not np.isnan(r[c]) else "--"
                         for c in num_cols]
         for r in rows],
        col_width=13,
    )

    col_headers = {
        "KL_len":      r"KL$_\ell$",
        "Wasserstein": r"Wasserstein",
        "Fail":        r"Fail",
        "Mean_real":   r"$\bar{T}_\mathrm{real}$",
        "Mean_gen":    r"$\bar{T}_\mathrm{gen}$",
        "Median_real": r"$\tilde{T}_\mathrm{real}$",
        "Median_gen":  r"$\tilde{T}_\mathrm{gen}$",
    }

    col_fmt = "l" + "r" * len(num_cols)
    lines = [
        r"\begin{table}[!t]",
        r"\caption{Hazard and trajectory-length fidelity. "
        r"KL$_\ell$: KL divergence between real and generated length distributions. "
        r"Wasserstein: earth-mover distance on lengths. "
        r"Fail: fraction of non-terminating sequences. "
        r"$\bar{T}$ / $\tilde{T}$: mean / median trajectory length. "
        r"Bold = best per column.}",
        r"\label{tab:hazard}",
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

    tex_path = os.path.join(tbl_dir, "table_hazard.tex")
    with open(tex_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("  saved  table_hazard.tex")

    csv_path = os.path.join(tbl_dir, "table_hazard.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        for r in rows:
            writer.writerow(
                {k: (f"{v:.4f}" if isinstance(v, float) else v)
                 for k, v in r.items()})
    print("  saved  table_hazard.csv")



if __name__ == "__main__":
    fig_dir = os.path.join(RESULTS_DIR, "figures")
    tbl_dir = os.path.join(RESULTS_DIR, "tables")

    data, models = load_all()

    print("\n[analysis] Generating figures ...")
    fig_visit_length_multipanel(data, models, fig_dir)
    fig_global_distribution_histograms(data, models, fig_dir)
    fig_nodetype_histograms(data, models, fig_dir)
    fig_comorbidity_representative(data, models, fig_dir)
    fig_procedure_representative(data, models, fig_dir)
    fig_difference_plot(data, models, fig_dir)
    fig_recurrence_scatter(data, models, fig_dir)

    print("\n[analysis] Generating tables ...")
    table_distribution_metrics(data, models, tbl_dir)
    table_hazard(data, models, tbl_dir)

    print(f"\n[analysis] Done.  All results written to {RESULTS_DIR}")
