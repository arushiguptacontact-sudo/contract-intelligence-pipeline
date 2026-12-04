"""Build REPORT.md + PNG charts straight from DuckDB views."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from contractiq.config import ROOT
from contractiq.data.sample import load_selection
from contractiq.store.db import Store

# Reference palette (dataviz skill): categorical slots 1-3 + text inks + sequential blue.
SERIES = ["#257de0", "#f47230", "#00b894", "#6a4ce2"]
MARKERS = ["o", "s", "^", "D"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
SEQ_BLUE = ["#eaf2fc", "#bcd6f6", "#86b5ee", "#4f93e6", "#257de0", "#1a5aa3", "#103a69"]


def _md(df: pd.DataFrame, floatfmt: str = ".3f") -> str:
    def fmt(v):
        if isinstance(v, float):
            return "" if v != v else format(v, floatfmt)
        return str(v)
    head = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "|" + "|".join("---" for _ in df.columns) + "|"
    rows = ["| " + " | ".join(fmt(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join([head, sep, *rows])


def _style(ax, title: str):
    ax.set_title(title, loc="left", color=TEXT, fontsize=12, fontweight="semibold")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=TEXT2, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _cost_vs_f1(cfg: pd.DataFrame, out: Path) -> Path:
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
    parsers = sorted(cfg.parser.unique())
    for i, p in enumerate(parsers):
        sub = cfg[cfg.parser == p]
        for _, r in sub.iterrows():
            filled = r.variant == "original"
            ax.scatter(r.cost_per_doc, r.macro_f1, s=70, marker=MARKERS[i % 4],
                       color=SERIES[i % 4] if filled else "white",
                       edgecolor=SERIES[i % 4], linewidth=2, zorder=3)
            ax.annotate(f"{r.model.split('/')[-1]}{'' if filled else ' (scan)'}",
                        (r.cost_per_doc, r.macro_f1), textcoords="offset points",
                        xytext=(6, 4), fontsize=7.5, color=TEXT2)
        ax.scatter([], [], marker=MARKERS[i % 4], color=SERIES[i % 4], label=p)
    ax.scatter([], [], marker="o", color="white", edgecolor=TEXT2, label="hollow = scanned variant")
    ax.set_xscale("log")
    ax.set_xlabel("total cost per document, USD (log)", color=TEXT2)
    ax.set_ylabel("macro-F1 over 41 fields", color=TEXT2)
    _style(ax, "Quality vs cost per configuration")
    ax.legend(frameon=False, fontsize=8, labelcolor=TEXT)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out


def _heatmap(prf: pd.DataFrame, out: Path) -> Path:
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    piv = prf.pivot_table(index="field", columns="config", values="f1")
    piv = piv.loc[piv.mean(axis=1).sort_values(ascending=False).index]
    cmap = LinearSegmentedColormap.from_list("seq", SEQ_BLUE)
    fig, ax = plt.subplots(figsize=(1.6 + 1.1 * len(piv.columns), 0.26 * len(piv) + 1.5), dpi=150)
    im = ax.imshow(piv.values, aspect="auto", cmap=cmap, vmin=0, vmax=1)
    ax.set_yticks(range(len(piv)), piv.index, fontsize=7.5, color=TEXT)
    ax.set_xticks(range(len(piv.columns)), piv.columns, rotation=35, ha="right", fontsize=7.5,
                  color=TEXT)
    for (i, j), v in pd.DataFrame(piv.values).stack().items():
        ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6,
                color="white" if v > 0.6 else TEXT)
    ax.set_title("Per-field F1 (rows sorted by mean)", loc="left", color=TEXT, fontsize=11)
    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out


def _by_type(df: pd.DataFrame, out: Path) -> Path:
    import matplotlib.pyplot as plt
    piv = df.pivot_table(index="field_type", columns="config", values="f1")
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=150)
    n = len(piv.columns)
    w = 0.8 / max(n, 1)
    for i, c in enumerate(piv.columns):
        ax.bar([x + i * w for x in range(len(piv))], piv[c], width=w - 0.02,
               color=SERIES[i % 4], label=c, edgecolor="white", linewidth=1)
    ax.set_xticks([x + w * (n - 1) / 2 for x in range(len(piv))], piv.index, color=TEXT)
    ax.set_ylim(0, 1)
    ax.set_ylabel("micro-F1", color=TEXT2)
    _style(ax, "F1 by field type")
    ax.legend(frameon=False, fontsize=7.5, ncol=2)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out


def build_report(out: Path = ROOT / "REPORT.md") -> Path:
    st = Store()
    charts = ROOT / "reports"
    charts.mkdir(exist_ok=True)
    sel = load_selection("all")
    cfg = st.df("SELECT * FROM v_config_summary")
    lines = ["# Contract extraction on CUAD — results", ""]

    # 1. documents
    lines += ["## 1. Which documents, and why", "",
              f"{len(sel)} contracts from CUAD v1 ({sel.contract_type.nunique()} contract types), "
              f"split {int((sel.split == 'test').sum())} test / {int((sel.split == 'dev').sum())} dev. "
              f"{int(sel.has_scanned_variant.sum())} also get a synthetic scanned copy "
              "(see `data/degrade.py`).", "",
              _md(sel.groupby(["length_bucket", "messiness"]).size().reset_index(name="docs")), ""]

    if cfg.empty:
        lines += ["_No runs yet: run `contractiq run ...` first._"]
        out.write_text("\n".join(lines))
        return out

    cfg["config"] = cfg.parser + " · " + cfg.model.str.split("/").str[-1] + " · " + cfg.variant
    show = cfg[["parser", "model", "variant", "n_docs", "macro_f1", "micro_precision",
                "micro_recall", "cost_per_doc", "parse_cost_per_doc", "latency_per_doc",
                "first_pass_valid_rate", "repaired_rate", "partial_rate"]]
    lines += ["## 2. Quality vs cost", "", _md(show, ".4f"), "",
              f"![cost vs f1]({_cost_vs_f1(cfg, charts / 'cost_vs_f1.png').relative_to(ROOT)})", ""]

    # 3. per field / type
    prf = st.df("SELECT * FROM v_field_prf")
    prf["config"] = prf.parser + " · " + prf.model.str.split("/").str[-1] + " · " + prf.variant
    bytype = st.df("""SELECT parser, model, variant, field_type,
                         2*sum(tp)/nullif(2*sum(tp)+sum(fp)+sum(fn),0) f1,
                         sum(tp)/nullif(sum(tp)+sum(fp),0) precision,
                         sum(tp)/nullif(sum(tp)+sum(fn),0) recall
                      FROM v_scores GROUP BY ALL ORDER BY ALL""")
    bytype["config"] = bytype.parser + " · " + bytype.model.str.split("/").str[-1] + " · " + bytype.variant
    lines += ["## 3. Field types", "", _md(bytype.drop(columns=["config"])), "",
              f"![by type]({_by_type(bytype, charts / 'f1_by_type.png').relative_to(ROOT)})", "",
              "## 4. Which categories work, which don't", "",
              f"![heatmap]({_heatmap(prf, charts / 'field_heatmap.png').relative_to(ROOT)})", ""]
    best = cfg[cfg.variant == "original"].iloc[0]
    b = prf[(prf.parser == best.parser) & (prf.model == best.model) & (prf.variant == "original")]
    b = b.sort_values("f1", ascending=False)[["field", "field_type", "support", "precision",
                                              "recall", "f1", "evidence_recall", "ungrounded_rate"]]
    lines += [f"Best original config: **{best.parser} + {best.model}**.", "",
              "**Top 8 fields**", "", _md(b.head(8)), "",
              "**Bottom 8 fields**", "", _md(b.dropna(subset=["f1"]).tail(8)), ""]

    # 5. validation
    ev = st.df("""SELECT stage, field, count(*) n FROM validation_events
                  GROUP BY ALL ORDER BY n DESC LIMIT 15""")
    lines += ["## 5. Schema validation", "",
              "Funnel per configuration: first-pass valid → repaired by feedback loop → "
              "partial (field-level salvage). See table in §2.", "",
              "Most frequent validation events:", "", _md(ev), ""]

    # 6. scanned
    scan = cfg.pivot_table(index=["parser", "model"], columns="variant", values="macro_f1")
    if "scanned" in scan.columns and "original" in scan.columns:
        scan["drop"] = scan["original"] - scan["scanned"]
        lines += ["## 6. Clean vs scanned", "", _md(scan.reset_index()), ""]
    out.write_text("\n".join(lines))
    return out
