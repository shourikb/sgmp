import argparse, glob, json, os, re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SURF, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]

plt.rcParams.update({
    "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
    "font.size": 9, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlecolor": INK,
    "legend.frameon": False,
})


def jl(p):
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else []


def save(fig, out, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


def short(n):
    return (n.replace("layer", "L").replace(".conv", ".c").replace(".downsample.0", ".ds"))


def fig_allocations(runs, out, fp32):
    rows = jl(os.path.join(runs, "sgmp", "allocations.jsonl"))
    if not rows:
        return
    budgets = [u for u in sorted({r["u"] for r in rows}, reverse=True)
               if len({tuple(r["bitmap"].values()) for r in rows if r["u"] == u}) > 1]
    order = [("sgmp_greedy", "SGMP (greedy)"), ("sgmp_dp", "SGMP (exact DP)"),
             ("uniform", "Uniform"), ("wmse_greedy", "Weight-MSE heuristic"), ("random", "Random (×10)")]
    fig, axes = plt.subplots(1, len(budgets), figsize=(3.4 * len(budgets), 2.4), sharey=True)
    axes = [axes] if len(budgets) == 1 else axes
    for ax, u in zip(axes, budgets):
        R = [r for r in rows if r["u"] == u]
        for y, (key, label) in enumerate(order):
            pts = [r for r in R if (r["algo"].startswith("random") if key == "random" else r["algo"] == key)]
            if not pts:
                continue
            col = C[0] if key.startswith("sgmp") else MUTED
            xs = [p["val_top1"] for p in pts]
            ax.scatter(xs, [y] * len(xs), s=36 if key != "random" else 26, color=col if key != "random" else "none",
                       edgecolor=col, linewidth=1.2, zorder=3)
            if key != "random":
                left = xs[0] > 45
                ax.annotate(f"{xs[0]:.1f}%  ({pts[0]['size_mb']:.2f} MB)", (xs[0], y), xytext=(-8 if left else 8, 0),
                            textcoords="offset points", fontsize=7.5, color=INK2, ha="right" if left else "left", va="center")
            else:
                m = sum(xs) / len(xs)
                ax.annotate(f"mean {m:.1f}%", (m, y), xytext=(0, -9), textcoords="offset points",
                            fontsize=7.5, color=INK2, ha="center", va="top")
        if fp32:
            ax.axvline(fp32, color=INK2, lw=1, ls=(0, (3, 2)), zorder=2)
            ax.annotate(f"FP32 {fp32:.1f}%", (fp32, -0.55), xytext=(3, 0), textcoords="offset points",
                        ha="left", va="top", fontsize=7.5, color=INK2)
        ax.set_title(f"Budget = uniform {u:g}-bit size ({R[0]['budget_mb']:.2f} MB)", loc="left")
        ax.set_xlabel("Test top-1 (%), PTQ only, no training")
        ax.set_xlim(0, 100); ax.grid(axis="y", visible=False)
        ax.set_ylim(len(order) - 0.2, -0.6)
    axes[0].set_yticks(range(len(order)), [l for _, l in order])
    save(fig, out, "fig_allocations")

    print("\n| Budget | Allocation | Size (MB) | Test top-1 | Test ECE |\n|---|---|---|---|---|")
    for u in sorted({r["u"] for r in rows}, reverse=True):
        R = [r for r in rows if r["u"] == u]
        for r in R:
            if not r["algo"].startswith("random"):
                print(f"| u={u:g} | {r['algo']} | {r['size_mb']:.2f} | {r['val_top1']:.2f} | {r['val_ece']:.2f} |")
        rv = [r["val_top1"] for r in R if r["algo"].startswith("random")]
        rs = [r["size_mb"] for r in R if r["algo"].startswith("random")]
        if rv:
            print(f"| u={u:g} | random ×{len(rv)} (mean [min, max]) | {min(rs):.2f}–{max(rs):.2f} | "
                  f"{sum(rv)/len(rv):.2f} [{min(rv):.2f}, {max(rv):.2f}] | |")


def fig_sensitivity(runs, out, bits=4, u=4):
    p = os.path.join(runs, "sgmp", "sensitivity.json")
    if not os.path.exists(p):
        return
    s = json.load(open(p))
    names = list(s["omega"])
    om = [s["omega"][n][str(bits)] for n in names]
    oh = [s["omega_holdout"][n][str(bits)] for n in names]
    bm = next((r["bitmap"] for r in jl(os.path.join(runs, "sgmp", "allocations.jsonl"))
               if r["u"] == u and r["algo"] == "sgmp_greedy"), None)
    x = list(range(len(names)))
    fig, axes = plt.subplots(2 if bm else 1, 1, figsize=(7, 3.8 if bm else 2.2), sharex=True,
                             gridspec_kw={"height_ratios": [1.6, 1]} if bm else None)
    ax = axes[0] if bm else axes
    ax.bar(x, om, width=0.6, color=C[0], label="512 calibration images (used by SGMP)", zorder=3)
    ax.scatter(x, oh, s=22, color=C[1], edgecolor=SURF, linewidth=1, zorder=4,
               label="1,000 held-out images (check)")
    rho = s["spearman_calib_vs_holdout"].get(str(bits))
    ax.set_ylabel(f"Ω$_\\ell$({bits}) = Δ CE (nats)")
    ax.set_title(f"Per-layer sensitivity at {bits}-bit weights (Spearman ρ calib vs held-out = {rho:.2f})",
                 loc="left")
    ax.axhline(0, color=AXIS, lw=0.8); ax.legend(loc="upper right", fontsize=7.5, ncol=2)
    ax.set_ylim(top=max(max(om), max(oh)) * 1.35)
    if bm:
        b = [bm[n] for n in names]
        axes[1].bar(x, b, width=0.6, color=C[0], zorder=3)
        for xi, bi in zip(x, b):
            axes[1].annotate(str(bi), (xi, bi), xytext=(0, 2), textcoords="offset points",
                             ha="center", fontsize=7, color=INK2)
        axes[1].set_ylim(0, 9.5); axes[1].set_yticks([3, 4, 6, 8])
        axes[1].set_ylabel("bits"); axes[1].axhline(u, color=INK2, lw=1, ls=(0, (3, 2)))
        axes[1].set_title(f"SGMP bit allocation at the uniform-{u}-bit size (dashed = uniform)", loc="left")
        axes[1].grid(axis="x", visible=False)
        ax2 = axes[1]
    else:
        ax2 = ax
    counts = s["counts"]
    ax2.set_xticks(x, [f"{short(n)}\n{counts[n]/1e6:.2f}M" if counts[n] >= 1e5 else f"{short(n)}\n{counts[n]/1e3:.0f}k"
                       for n in names], rotation=90, fontsize=6.5)
    ax.grid(axis="x", visible=False)
    save(fig, out, "fig_sensitivity")

def fig_ptq(runs, out, fp32):
    rows = jl(os.path.join(runs, "ptq", "ptq.jsonl"))
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(4.2, 2.6))
    for i, (meth, lab) in enumerate([("minmax", "Naive min-max"), ("mse", "MSE-optimal scale")]):
        R = sorted([r for r in rows if r["method"] == meth and r["abits"] == 8 and r["wbits"] < 32],
                   key=lambda r: r["size_mb"])
        ax.plot([r["size_mb"] for r in R], [r["top1"] for r in R], "-o", color=C[i], lw=2, ms=5, label=lab)
        for r in R:
            ax.annotate(f"W{r['wbits']}", (r["size_mb"], r["top1"]), xytext=(4, -9 if i else 4),
                        textcoords="offset points", fontsize=7, color=INK2)
    if fp32:
        ax.axhline(fp32, color=INK2, lw=1, ls=(0, (3, 2)))
        ax.annotate("FP32", (ax.get_xlim()[0], fp32), xytext=(2, 3), textcoords="offset points", fontsize=7.5, color=INK2)
    ax.set_xlabel("Model size (MB)"); ax.set_ylabel("Test top-1 (%)")
    ax.set_title("Uniform PTQ, 8-bit activations", loc="left"); ax.legend(fontsize=7.5)
    save(fig, out, "fig_ptq")
    print("\n| Method | W/A bits | Size (MB) | Test top-1 | Test ECE |\n|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['method']} | W{r['wbits']}A{r['abits']} | {r['size_mb']:.2f} | {r['top1']:.2f} | {r['ece']:.2f} |")

def fig_qat(runs, out):
    rundirs = sorted(glob.glob(os.path.join(runs, "qat", "*", "log.jsonl")))
    if not rundirs:
        return
    fig, ax = plt.subplots(figsize=(4.2, 2.6))
    for i, p in enumerate(rundirs[:4]):
        R = [r for r in jl(p) if r.get("split") == "holdout"]
        name = os.path.basename(os.path.dirname(p))
        ax.plot([r["epoch"] for r in R], [r["top1"] for r in R], "-o", color=C[i], lw=2, ms=4, label=name)
    ax.set_xlabel("QAT epoch (−1 = PTQ initialisation)"); ax.set_ylabel("Held-out top-1 (%)")
    ax.set_title("QAT training curves", loc="left"); ax.legend(fontsize=7.5)
    save(fig, out, "fig_qat")


CORRUPTIONS = ["gaussian_noise", "shot_noise", "impulse_noise", "defocus_blur", "glass_blur",
               "motion_blur", "zoom_blur", "snow", "frost", "fog", "brightness", "contrast",
               "elastic_transform", "pixelate", "jpeg_compression"]


def _ms(xs):
    m = sum(xs) / len(xs)
    sd = (sum((x - m) ** 2 for x in xs) / (len(xs) - 1)) ** 0.5 if len(xs) > 1 else 0.0
    return m, sd


def _group_label(g):
    method, budget, loss = g
    if method == "fp32":
        return "FP32"
    name = f"Uniform {budget:g}-bit" if method == "uniform" else f"SGMP @ {budget:g}-bit size"
    return name + (" (CE only)" if loss == "ce" else "")


FAMILIES = {"Noise": CORRUPTIONS[0:3], "Blur": CORRUPTIONS[3:7], "Weather": CORRUPTIONS[7:11],
            "Digital": CORRUPTIONS[11:15]}


def _imagenet_c_groups(runs):
    """{(method, budget, loss): [ {(corruption, severity): row} per model ]}, complete models only."""
    rows = [r for p in sorted(glob.glob(os.path.join(runs, "imagenet_c", "*.jsonl"))) for r in jl(p)]
    models = {}
    for r in rows:
        models.setdefault(r["model"], {})[(r["corruption"], r["severity"])] = r   # last row wins on duplicates
    groups = {}
    for name, R in models.items():
        if len(R) != 75:
            print(f"imagenet_c: {name} has {len(R)}/75 rows, left out")
            continue
        r0 = next(iter(R.values()))
        groups.setdefault((r0["method"], float(r0["budget"]), r0["loss"]), []).append(R)
    return groups


def _qat_runs(runs):
    """Every finished QAT run under runs/qat (needs args.json and final.json)."""
    out = []
    for p in sorted(glob.glob(os.path.join(runs, "qat", "**", "args.json"), recursive=True)):
        d = os.path.dirname(p)
        if not os.path.exists(os.path.join(d, "final.json")):
            continue
        a, r = json.load(open(p)), json.load(open(os.path.join(d, "final.json")))
        uni = a["wbits"] is not None
        out.append(dict(run=os.path.relpath(d, os.path.join(runs, "qat")), method="uniform" if uni else "sgmp",
                        budget=float(a["wbits"]) if uni else float(re.search(r"_u([\d.]+)\.json$", a["bitmap"]).group(1)),
                        loss="ce" if a["alpha"] == 0 else "kd", seed=a["seed"], top1=r["top1"], ece=r["ece"],
                        size_mb=r["size_mb"]))
    return out


def _ptq_points(runs):
    """{(method, bits): PTQ test top-1}. Matched-size allocations first, uniform MSE PTQ sweep as fallback."""
    pts = {}
    for p in (os.path.join(runs, "sgmp", "allocations.jsonl"), os.path.join(runs, "sgmp_3bit_with2", "allocations.jsonl")):
        for r in jl(p):
            if r["algo"] in ("uniform", "sgmp_greedy"):
                pts[("uniform" if r["algo"] == "uniform" else "sgmp", float(r["u"]))] = r["val_top1"]
    for r in jl(os.path.join(runs, "ptq", "ptq.jsonl")):
        if r["method"] == "mse" and r["abits"] == 8 and r["wbits"] < 32:
            pts.setdefault(("uniform", float(r["wbits"])), r["top1"])
    if ("uniform", 8.0) in pts:
        pts.setdefault(("sgmp", 8.0), pts[("uniform", 8.0)])     # at 8 bits every allocation is all-8-bit
    return pts


def table_qat(runs):
    """Table tab:qat: mean ± std over seeds of test top-1 and ECE after QAT, grouped by budget/method/loss."""
    R, ptq = _qat_runs(runs), _ptq_points(runs)
    if not R:
        return
    groups = {}
    for r in R:
        groups.setdefault((r["budget"], r["loss"], r["method"]), []).append(r)
    print("\n| Budget | Model | Loss | Size (MB) | Seeds | PTQ init | After QAT | ECE | Runs |\n|---|---|---|---|---|---|---|---|---|")
    for g in sorted(groups, key=lambda g: (-g[0], g[1] == "ce", g[2] != "uniform")):
        rs = sorted(groups[g], key=lambda r: r["seed"])
        t, e = _ms([r["top1"] for r in rs]), _ms([r["ece"] for r in rs])
        init = ptq.get((g[2], g[0]))
        print(f"| {g[0]:g} | {g[2]} | {g[1]} | {rs[0]['size_mb']:.2f} | {len(rs)} | "
              f"{'' if init is None else f'{init:.1f}'} | {t[0]:.2f} ± {t[1]:.2f} | {e[0]:.2f} ± {e[1]:.2f} | "
              + ", ".join(f"{r['run']}={r['top1']:.2f}" for r in rs) + " |")


def fig_imagenet_c_families(runs, out):
    """fig:reliability left: relative top-1 by corruption family for FP32 and 4-bit KD QAT (mean ± std over seeds)."""
    groups = _imagenet_c_groups(runs)
    items = [(("fp32", 32.0, "-"), "FP32", INK2), (("uniform", 4.0, "kd"), "Uniform 4-bit", C[1]),
             (("sgmp", 4.0, "kd"), "SGMP 4-bit", C[0])]
    items = [i for i in items if i[0] in groups]
    if len(items) < 2:
        return
    cats = list(FAMILIES) + ["Mean of 15"]
    sel = {**FAMILIES, "Mean of 15": CORRUPTIONS}
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    w = 0.8 / len(items)
    print("\n| Model | " + " | ".join(cats) + " |\n" + "|---" * (len(cats) + 1) + "|")
    for i, (g, lab, col) in enumerate(items):
        vals = [_ms([100 * sum(r["relative"] for (c, s), r in R.items() if c in sel[k]) / (5 * len(sel[k]))
                     for R in groups[g]]) for k in cats]
        xs = [k + (i - (len(items) - 1) / 2) * w for k in range(len(cats))]
        ax.bar(xs, [v[0] for v in vals], width=w, color=col, label=lab, zorder=3,
               yerr=[v[1] for v in vals], error_kw=dict(lw=0.8, capsize=1.5, ecolor=INK))
        print(f"| {lab} | " + " | ".join(f"{m:.1f} ± {s:.1f}" if len(groups[g]) > 1 else f"{m:.1f}" for m, s in vals) + " |")
    ax.set_xticks(range(len(cats)), cats, fontsize=7.5)
    ax.set_ylabel("Corrupted / clean top-1 (%)"); ax.set_ylim(0, 80); ax.grid(axis="x", visible=False)
    ax.legend(fontsize=7, loc="upper left", ncol=1)
    save(fig, out, "fig_imagenet_c_families")


def fig_class_drop(runs, out, data, k=10):
    """fig:reliability right: the k classes with the largest test-accuracy drop from FP32 to 4-bit QAT (seed 0)."""
    paths = {"fp32": "fp32/val_logits.pt", "uniform": "qat/u4_s0/val_logits.pt", "sgmp": "qat/sgmp4_s0/val_logits.pt"}
    paths = {m: os.path.join(runs, p) for m, p in paths.items()}
    if not all(os.path.exists(p) for p in paths.values()):
        print("fig_class_drop: skipped, needs", ", ".join(p for p in paths.values() if not os.path.exists(p)))
        return
    import torch                                   # lazy: the other figures don't need torch
    pred, Y = {}, None
    for m, p in paths.items():
        d = torch.load(p, map_location="cpu", weights_only=True)
        pred[m], Y = d["logits"].argmax(1), d["labels"]
    n = int(Y.max()) + 1
    acc = {m: torch.stack([(P[Y == c] == c).float().mean() * 100 for c in range(n)]) for m, P in pred.items()}
    names = [f"class {c}" for c in range(n)]
    if data and os.path.exists(os.path.join(data, "classes.json")):
        from timm.data import ImageNetInfo
        info, idx = ImageNetInfo(), json.load(open(os.path.join(data, "classes.json")))
        names = [info.index_to_description(i).split(",")[0] for i in idx]
    d_u, d_s = acc["uniform"] - acc["fp32"], acc["sgmp"] - acc["fp32"]
    top = sorted(range(n), key=lambda c: float(d_u[c] + d_s[c]))[:k]

    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    h = 0.38
    ys = range(len(top))
    ax.barh([y - h / 2 for y in ys], [float(d_u[c]) for c in top], height=h, color=C[1], label="Uniform 4-bit", zorder=3)
    ax.barh([y + h / 2 for y in ys], [float(d_s[c]) for c in top], height=h, color=C[0], label="SGMP 4-bit", zorder=3)
    ax.axvline(0, color=INK2, lw=1)
    ax.set_yticks(list(ys), [names[c] for c in top], fontsize=7); ax.invert_yaxis(); ax.grid(axis="y", visible=False)
    ax.set_xlabel("Change in test top-1 vs FP32 (points)")
    ax.legend(fontsize=7, loc="lower left")
    save(fig, out, "fig_class_drop")

    # Text for the paper: concentration of the damage and what the hurt classes turn into.
    for m, dm in (("uniform", d_u), ("sgmp", d_s)):
        lost = int(((pred["fp32"] == Y) & (pred[m] != Y)).sum()); won = int(((pred["fp32"] != Y) & (pred[m] == Y)).sum())
        print(f"class_drop {m}: classes down/same/up = {int((dm < 0).sum())}/{int((dm == 0).sum())}/{int((dm > 0).sum())}; "
              f"images FP32-right->wrong {lost}, wrong->right {won}; mean change {float(dm.mean()):+.2f}")
    print(f"class_drop: Pearson r of per-class change, uniform vs SGMP = "
          f"{float(torch.corrcoef(torch.stack([d_u, d_s]))[0, 1]):.2f}")
    print("\n| Class | FP32 | Uniform | SGMP | Uniform's top confusion | SGMP's top confusion |\n|---|---|---|---|---|---|")
    for c in top:
        conf = []
        for m in ("uniform", "sgmp"):
            wrong = pred[m][(Y == c) & (pred[m] != c)]
            if len(wrong):
                v, cnt = torch.unique(wrong, return_counts=True)
                conf.append(f"{names[int(v[cnt.argmax()])]} ({int(cnt.max())})")
            else:
                conf.append("-")
        print(f"| {names[c]} | {float(acc['fp32'][c]):.0f} | {float(acc['uniform'][c]):.0f} | {float(acc['sgmp'][c]):.0f} | "
              f"{conf[0]} | {conf[1]} |")


def fig_imagenet_c(runs, out):
    """H4: robustness and calibration under corruption. Reads runs/imagenet_c/*.jsonl from imagenet_c.py."""
    groups = _imagenet_c_groups(runs)
    if not groups:
        return
    order = sorted(groups, key=lambda g: (g[0] != "fp32", -g[1], g[2] == "ce", g[0] != "uniform"))

    def per_model(R, key, sel=lambda c, s: True):
        v = [r[key] for (c, s), r in R.items() if sel(c, s)]
        return sum(v) / len(v)

    print("\n| Model | Seeds | Clean top-1 | ImageNet-C top-1 | Relative top-1 (%) | Clean ECE | ImageNet-C ECE |"
          "\n|---|---|---|---|---|---|---|")
    for g in order:
        Ms = groups[g]
        cells = [_ms([next(iter(R.values()))[k] for R in Ms]) for k in ("clean_top1", "clean_ece")]
        c_top1, c_rel, c_ece = (_ms([per_model(R, k) for R in Ms]) for k in ("top1", "relative", "ece"))
        f = lambda t, scale=1: f"{t[0]*scale:.2f} ± {t[1]*scale:.2f}" if len(Ms) > 1 else f"{t[0]*scale:.2f}"
        print(f"| {_group_label(g)} | {len(Ms)} | {f(cells[0])} | {f(c_top1)} | {f(c_rel, 100)} | "
              f"{f(cells[1])} | {f(c_ece)} |")

    # Severity curves: KD models and FP32. Colour = method, line style = budget, as in fig_teaser.
    style = lambda g: dict(color=INK2 if g[0] == "fp32" else C[0] if g[0] == "sgmp" else C[1],
                           ls=(0, (3, 2)) if g[0] == "fp32" else "-" if g[1] <= 4 else (0, (1, 1.5)),
                           marker="" if g[0] == "fp32" else "o" if g[0] == "sgmp" else "s")
    shown = [g for g in order if g[2] != "ce"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.0, 2.6), gridspec_kw={"wspace": 0.3})
    sev = range(1, 6)
    for g in shown:
        for ax, key, scale in ((a1, "relative", 100), (a2, "ece", 1)):
            ys = [_ms([per_model(R, key, lambda c, s, v=v: s == v) for R in groups[g]]) for v in sev]
            ax.errorbar(sev, [y[0] * scale for y in ys], yerr=[y[1] * scale for y in ys], lw=1.8, ms=4.5,
                        mec=SURF, capsize=2, label=_group_label(g), **style(g))
    a1.set_ylabel("Corrupted / clean top-1 (%)"); a2.set_ylabel("ECE (%)")
    a1.set_title("Relative accuracy vs severity", loc="left"); a2.set_title("Calibration vs severity", loc="left")
    for ax in (a1, a2):
        ax.set_xlabel("ImageNet-C severity"); ax.set_xticks(list(sev)); ax.grid(axis="x", visible=False)
    a1.legend(fontsize=7, loc="lower left")
    save(fig, out, "fig_imagenet_c_severity")

    # Per-corruption change in relative top-1 against FP32 (negative = less robust than FP32).
    fp = next((g for g in order if g[0] == "fp32"), None)
    if fp is None:
        return
    fpv = {c: per_model(groups[fp][0], "relative", lambda cc, s, c=c: cc == c) for c in CORRUPTIONS}
    comp = [g for g in shown if g != fp]
    fig, ax = plt.subplots(figsize=(7.0, 3.6))
    h = 0.8 / max(len(comp), 1)
    for i, g in enumerate(comp):
        d = [_ms([(per_model(R, "relative", lambda cc, s, c=c: cc == c) - fpv[c]) * 100 for R in groups[g]])
             for c in CORRUPTIONS]
        ys = [k + (i - (len(comp) - 1) / 2) * h for k in range(len(CORRUPTIONS))]
        st = style(g)
        ax.barh(ys, [x[0] for x in d], height=h, xerr=[x[1] for x in d], color=st["color"],
                alpha=1.0 if g[1] <= 4 else 0.45, error_kw=dict(lw=0.8, capsize=1.5, ecolor=INK2),
                label=_group_label(g), zorder=3)
    ax.axvline(0, color=INK2, lw=1)
    ax.set_yticks(range(len(CORRUPTIONS)), [c.replace("_", " ") for c in CORRUPTIONS], fontsize=7.5)
    ax.invert_yaxis(); ax.grid(axis="y", visible=False)
    ax.set_xlabel("Relative top-1 minus FP32's (points, mean over severities)")
    ax.set_title("Robustness change from quantization, per corruption", loc="left")
    ax.legend(fontsize=7, loc="lower left", bbox_to_anchor=(0, 1.04), ncol=len(comp), frameon=False)
    save(fig, out, "fig_imagenet_c_corruptions")


def fig_teaser(runs, out, fp32, ymin=55, ymax=90):
    """fig:teaser: test top-1 vs bits per weight, PTQ (dashed) and KD QAT (solid, mean ± std over seeds).
    An SGMP model sits at the bit width of the uniform model with the same size."""
    ptq, qat = _ptq_points(runs), {}
    for r in _qat_runs(runs):
        if r["loss"] == "kd":
            qat.setdefault((r["method"], r["budget"]), []).append(r["top1"])
    if not ptq or not qat:
        print("fig_teaser: skipped, needs PTQ allocations and QAT runs")
        return
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    # QAT points of the two methods are ~0.1 apart, invisible at full scale: repeat them in a zoomed inset.
    ins = ax.inset_axes([0.63, 0.09, 0.355, 0.56])
    for m, lab, col, mk in (("uniform", "Uniform", C[1], "s"), ("sgmp", "SGMP (ours)", C[0], "o")):
        P = sorted((b, v) for (mm, b), v in ptq.items() if mm == m)
        ax.plot(*zip(*P), ls=(0, (4, 2)), marker=mk, color=col, mfc=SURF, mec=col, mew=1.3, lw=1.4, ms=5,
                label=f"{lab}, PTQ (no training)", zorder=3)
        for b, v in P:                      # points below the axis: arrow + value at the bottom edge
            if v < ymin:
                ax.annotate(f"{v:.1f}%", (b, ymin), xytext=(9, 4), textcoords="offset points", fontsize=7,
                            color=col, ha="left", va="bottom")
                ax.plot([b], [ymin + 0.6], marker="v", color=col, ms=5, zorder=4, clip_on=False)
        Q = sorted((b, _ms(v)) for (mm, b), v in qat.items() if mm == m)
        ax.errorbar([b for b, _ in Q], [s[0] for _, s in Q], yerr=[s[1] for _, s in Q], color=col, marker=mk,
                    mec=SURF, mew=1, lw=2, ms=6, capsize=2, label=f"{lab}, QAT (10 epochs)", zorder=4)
        ins.errorbar([b for b, _ in Q], [s[0] for _, s in Q], yerr=[s[1] for _, s in Q], color=col, marker=mk,
                     mec=SURF, mew=1, lw=1.6, ms=4.5, capsize=2, zorder=4)
    xs = sorted({b for _, b in ptq} | {b for _, b in qat})
    qx = sorted({b for _, b in qat})
    if fp32:
        ax.axhline(fp32, color=INK2, lw=1, ls=(0, (1, 1.5)), zorder=2, label=f"FP32 ({fp32:.1f}%)")
        ins.axhline(fp32, color=INK2, lw=1, ls=(0, (1, 1.5)), zorder=2)
        ins.annotate("FP32", (qx[0], fp32), xytext=(-2, -3), textcoords="offset points", fontsize=6.5, color=INK2,
                     ha="left", va="top")
        ins.set_ylim(top=fp32 + 0.15)
    ax.set_xticks(xs, [f"{x:g}" for x in xs]); ax.set_xlim(xs[0] - 0.25, xs[-1] + 0.25)
    ax.set_ylim(ymin, ymax); ax.grid(axis="x", visible=False)
    ax.set_xlabel("Bits per weight (size of the matching uniform model)"); ax.set_ylabel("Test top-1 (%)")
    h, l = ax.get_legend_handles_labels()
    order = [l.index(x) for x in sorted(l, key=lambda x: (x.startswith("FP32"), "SGMP" in x, "QAT" in x))]
    ax.legend([h[i] for i in order], [l[i] for i in order], fontsize=7, loc="upper center",
              bbox_to_anchor=(0.5, -0.2), ncol=3, frameon=False)
    ins.set_xticks(qx, [f"{x:g}" for x in qx], fontsize=6.5); ins.tick_params(axis="y", labelsize=6.5)
    ins.set_xlim(qx[0] - 0.3, qx[-1] + 0.3); ins.grid(axis="x", visible=False)
    ins.set_facecolor(SURF); ins.set_title("After QAT, zoomed", fontsize=7, loc="left", pad=3)
    for s in ins.spines.values():
        s.set_visible(True); s.set_color(AXIS)
    save(fig, out, "fig_teaser")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="figs")
    ap.add_argument("--data", default=os.environ.get("DATA"),
                    help="ImageNet-100 root (for classes.json, to name classes in fig_class_drop); default $DATA")
    ap.add_argument("--no_torch", action="store_true", help="skip fig_class_drop, the only part that loads torch")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    f = os.path.join(args.runs, "fp32", "final.json")
    fp32 = json.load(open(f))["top1"] if os.path.exists(f) else None
    fig_teaser(args.runs, args.out, fp32)
    fig_allocations(args.runs, args.out, fp32)
    fig_sensitivity(args.runs, args.out)
    fig_ptq(args.runs, args.out, fp32)
    fig_qat(args.runs, args.out)
    table_qat(args.runs)
    fig_imagenet_c(args.runs, args.out)
    fig_imagenet_c_families(args.runs, args.out)
    if not args.no_torch:
        fig_class_drop(args.runs, args.out, args.data)


if __name__ == "__main__":
    main()
