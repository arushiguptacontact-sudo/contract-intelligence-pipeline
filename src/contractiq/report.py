"""Build REPORT.md + charts from DuckDB.

The report is organised as three experiments, each a like-for-like comparison on one
fixed document set (configurations completed different subsets, so mixing them would
compare different documents):

  E1  model choice            pypdf x every model, docs completed by all models
  E2  parser choice (clean)   pypdf / docling / llamaparse x reference model, all test docs
  E3  scan robustness         every parser x {original, scanned} x reference model,
                              the scanned subset

Macro-F1 comes with 95% document-level bootstrap intervals (eval/stats.py).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from contractiq.config import ROOT
from contractiq.data.sample import load_selection
from contractiq.eval.stats import bootstrap_draws, ci
from contractiq.store.db import Store

REF_MODEL = "deepseek/deepseek-v4.1-flash"
PARSER_ORDER = ["pypdf", "docling", "llamaparse", "multimodal"]

# dataviz reference palette: categorical slots 1-3 (validated all-pairs), text inks,
# sequential blue ramp.
S1, S2, S3 = "#257de0", "#f47230", "#00b894"
TEXT, TEXT2, GRID, MISSING = "#191919", "#666666", "#e6e6e6", "#f2f2f2"
SEQ_BLUE = ["#eaf2fc", "#bcd6f6", "#86b5ee", "#4f93e6", "#257de0", "#1a5aa3", "#103a69"]


# ---------------------------------------------------------------------------- helpers
def _md(df: pd.DataFrame, fmt: dict[str, str] | None = None) -> str:
    fmt = fmt or {}

    def cell(col, v):
        if isinstance(v, float):
            if v != v:
                return "–"
            return format(v, fmt.get(col, ".3f"))
        return str(v)

    head = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "|" + "|".join("---" for _ in df.columns) + "|"
    rows = ["| " + " | ".join(cell(c, v) for c, v in zip(df.columns, r)) + " |"
            for r in df.itertuples(index=False)]
    return "\n".join([head, sep, *rows])


def _short(model: str) -> str:
    return model.split("/")[-1]


def _style(ax, title: str, subtitle: str | None = None):
    ax.set_title(title, loc="left", color=TEXT, fontsize=12, fontweight="bold", pad=18)
    if subtitle:
        ax.text(0, 1.02, subtitle, transform=ax.transAxes, color=TEXT2, fontsize=8.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=TEXT2, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


class _Data:
    def __init__(self, st: Store):
        self.scores = st.df("SELECT * FROM v_scores WHERE split = 'test' AND parser != 'auto'")
        self.runs = st.df("SELECT * FROM v_runs WHERE split = 'test' AND parser != 'auto'")
        self.runs["parse_cost"] = self.runs.parse_api_cost_usd + self.runs.parse_compute_cost_usd
        self.runs["latency"] = self.runs.parse_latency_s + self.runs.extract_latency_s

    def cfg_scores(self, p, m, v):
        s = self.scores
        return s[(s.parser == p) & (s.model == m) & (s.variant == v)]

    def cfg_runs(self, p, m, v, docs=None):
        r = self.runs
        r = r[(r.parser == p) & (r.model == m) & (r.variant == v)]
        return r if docs is None else r[r.doc_id.isin(docs)]

    def common_docs(self, cfgs) -> list[str]:
        sets = [set(self.cfg_runs(*c).doc_id) for c in cfgs]
        return sorted(set.intersection(*sets)) if sets else []

    def evaluate(self, cfgs, docs, seed=0) -> tuple[pd.DataFrame, dict]:
        rows, draws = [], {}
        for c in cfgs:
            pt, d = bootstrap_draws(self.cfg_scores(*c), docs, seed=seed)
            draws[c] = d
            lo, hi = ci(d)
            sc = self.cfg_scores(*c)
            sc = sc[sc.doc_id.isin(docs)]
            tp, fp, fn = sc.tp.sum(), sc.fp.sum(), sc.fn.sum()
            r = self.cfg_runs(*c, docs)
            rows.append({
                "parser": c[0], "model": _short(c[1]), "variant": c[2], "docs": len(docs),
                "macro_f1": pt, "ci_low": lo, "ci_high": hi,
                "precision": tp / (tp + fp) if tp + fp else np.nan,
                "recall": tp / (tp + fn) if tp + fn else np.nan,
                "cost_per_doc": r.total_cost_usd.mean(), "parse_cost_per_doc": r.parse_cost.mean(),
                "latency_s": r.latency.mean(),
                "first_pass_valid": (r.status == "valid_first_pass").mean(),
                "repaired": (r.status == "repaired").mean(),
                "partial": (r.status == "partial").mean(),
                "schema_mode": r.response_mode.mode().iloc[0] if len(r) else "",
            })
        return pd.DataFrame(rows), draws


def _diff(draws, a, b) -> str:
    d = draws[a] - draws[b]
    lo, hi = ci(d)
    return f"{np.mean(d):+.3f} (95% CI {lo:+.3f} to {hi:+.3f})"


# ----------------------------------------------------------------------------- charts
def chart_models(e1: pd.DataFrame, out: Path) -> Path:
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7.5, 4.4), dpi=160)
    for (_, r), color in zip(e1.iterrows(), [S1, S2, S3]):
        ax.errorbar(r.cost_per_doc, r.macro_f1, yerr=[[r.macro_f1 - r.ci_low], [r.ci_high - r.macro_f1]],
                    fmt="o", ms=9, color=color, ecolor=color, elinewidth=2, capsize=0,
                    markeredgecolor="white", markeredgewidth=2, zorder=3, label=r.model)
        ax.annotate(f"{r.model}\nF1 {r.macro_f1:.3f} · ${r.cost_per_doc:.3f}/doc",
                    (r.cost_per_doc, r.macro_f1), xytext=(10, -4), textcoords="offset points",
                    fontsize=8, color=TEXT, va="center")
    ax.set_xscale("log")
    ax.set_xlim(e1.cost_per_doc.min() / 2, e1.cost_per_doc.max() * 4)
    ax.set_ylim(0.6, 0.9)
    ax.set_xlabel("total cost per contract, USD (log scale)", color=TEXT2)
    ax.set_ylabel("macro-F1 (41 fields)", color=TEXT2)
    _style(ax, "Model choice: same accuracy, 12× cost spread",
           f"pypdf parser · {int(e1.docs.iloc[0])} test contracts · bars = 95% bootstrap CI")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out


def chart_scans(e3: pd.DataFrame, out: Path) -> Path:
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=160)
    parsers = [p for p in PARSER_ORDER if p in set(e3.parser)]
    for i, p in enumerate(parsers):
        y = len(parsers) - 1 - i
        o = e3[(e3.parser == p) & (e3.variant == "original")].iloc[0]
        s = e3[(e3.parser == p) & (e3.variant == "scanned")].iloc[0]
        ax.plot([s.macro_f1, o.macro_f1], [y, y], color=GRID, linewidth=3, zorder=1)
        ax.scatter(o.macro_f1, y, s=90, color=S1, edgecolor="white", linewidth=2, zorder=3,
                   label="clean PDF" if i == 0 else None)
        ax.scatter(s.macro_f1, y, s=90, color=S2, marker="s", edgecolor="white", linewidth=2,
                   zorder=3, label="scanned copy" if i == 0 else None)
        note = "no text layer → empty record" if s.macro_f1 < 0.05 else \
            f"Δ {s.macro_f1 - o.macro_f1:+.3f}"
        ax.text(1.02, y, f"{note}\n${s.cost_per_doc:.3f}/doc scanned · {s.latency_s:.0f}s",
                va="center", fontsize=7.8, color=TEXT2, transform=ax.get_yaxis_transform())
    ax.set_yticks(range(len(parsers)), parsers[::-1], color=TEXT, fontsize=9.5)
    ax.set_xlim(-0.03, 1)
    ax.set_ylim(-0.6, len(parsers) - 0.4)
    ax.set_xlabel("macro-F1 (41 fields)", color=TEXT2)
    _style(ax, "Scan robustness: who survives a missing text layer",
           f"same {int(e3.docs.iloc[0])} contracts, clean vs synthetic scan · "
           f"extraction model {_short(REF_MODEL)}")
    ax.grid(axis="y", visible=False)
    fig.legend(*ax.get_legend_handles_labels(), frameon=False, fontsize=8.5, ncol=2,
               loc="lower left", bbox_to_anchor=(0.13, 0.0))
    fig.subplots_adjust(left=0.13, right=0.72, top=0.84, bottom=0.24)
    fig.savefig(out)
    plt.close(fig)
    return out


def chart_field_types(bytype: pd.DataFrame, out: Path) -> Path:
    import matplotlib.pyplot as plt
    order = ["jurisdiction", "entity", "duration", "date", "clause"]
    models = list(dict.fromkeys(bytype.model))
    fig, ax = plt.subplots(figsize=(8, 4.4), dpi=160)
    w = 0.26
    for i, (m, color) in enumerate(zip(models, [S1, S2, S3])):
        vals = [bytype[(bytype.model == m) & (bytype.field_type == t)].f1.iloc[0] for t in order]
        xs = [x + (i - 1) * w for x in range(len(order))]
        ax.bar(xs, vals, width=w - 0.03, color=color, label=m, edgecolor="white", linewidth=1)
    for x, t in enumerate(order):
        sub = bytype[bytype.field_type == t].reset_index(drop=True)
        k = int(sub.f1.values.argmax())
        best_x = x + (models.index(sub.model.iloc[k]) - 1) * w
        ax.text(best_x, sub.f1.iloc[k] + 0.02, f"{sub.f1.iloc[k]:.2f}", ha="center",
                fontsize=7.5, color=TEXT2)
    ax.set_xticks(range(len(order)), order, color=TEXT)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("micro-F1", color=TEXT2)
    _style(ax, "Accuracy by field type", "pypdf parser · E1 documents · number = best model")
    fig.legend(*ax.get_legend_handles_labels(), frameon=False, fontsize=8.5, ncol=3,
               loc="lower left", bbox_to_anchor=(0.1, 0.0))
    fig.subplots_adjust(top=0.84, bottom=0.2)
    fig.savefig(out)
    plt.close(fig)
    return out


def chart_heatmap(piv: pd.DataFrame, support: pd.Series, out: Path) -> Path:
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("seq", SEQ_BLUE)
    cmap.set_bad(MISSING)
    fig, ax = plt.subplots(figsize=(2.6 + 1.25 * len(piv.columns), 0.27 * len(piv) + 1.6), dpi=160)
    im = ax.imshow(np.ma.masked_invalid(piv.values.astype(float)), aspect="auto", cmap=cmap,
                   vmin=0, vmax=1)
    labels = [f"{f}  (n={int(support.get(f, 0))})" for f in piv.index]
    ax.set_yticks(range(len(piv)), labels, fontsize=7.5, color=TEXT)
    ax.set_xticks(range(len(piv.columns)), piv.columns, fontsize=7.8, color=TEXT)
    ax.xaxis.tick_top()
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            v = piv.values[i, j]
            ax.text(j, i, "–" if v != v else f"{v:.2f}", ha="center", va="center", fontsize=6.5,
                    color="white" if v == v and v > 0.6 else TEXT)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("Per-field F1 (rows sorted by mean; n = contracts where the clause exists)",
                 loc="left", color=TEXT, fontsize=10.5, pad=34)
    fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out


def _second_pass_section(st: Store) -> list[str]:
    from contractiq.eval.second_pass import compare
    L = ["## 7. Second pass on the eight weak fields", "",
         "The eight fields were chosen by their test scores, so test can't judge the fix fairly: "
         "a re-run would look better by chance alone. The second-pass prompt was tuned on 50 "
         "contracts not used before (*tune*) and then run once on 80 others (*holdout*). "
         "**Holdout is the result to quote.**", ""]
    rows, hold = [], None
    for split, parser in (("holdout", "auto"), ("test", "pypdf"), ("tune", "auto")):
        try:
            c = compare(st, split, REF_MODEL, parser)
        except (KeyError, ValueError, AttributeError):  # split not run yet
            continue
        s = c.summary
        hold = c if split == "holdout" else hold
        w, a = s["weak_fields_macro_f1"], s["all_fields_macro_f1"]
        rows.append({"split": split, "docs": s["docs"], "weak F1 before": w["before"], "weak F1 after": w["after"],
                     "change (95% CI)": f"{w['diff']:+.3f} ({w['ci_low']:+.3f} to {w['ci_high']:+.3f})",
                     "false positives": "{} → {}".format(*s["weak_false_positives"]),
                     "misses": "{} → {}".format(*s["weak_false_negatives"]),
                     "all-field F1": f"{a['before']:.3f} → {a['after']:.3f}",
                     "added cost/doc": f"${s['second_pass_cost']:.4f}",
                     "added time": f"{s['second_pass_latency_s']:.0f} s"})
    if not rows:
        return []
    L += [_md(pd.DataFrame(rows)), ""]
    if hold is not None:
        L += ["Per field, on holdout:", "", _md(hold.table), ""]
    return L


# ----------------------------------------------------------------------------- report
def build_report(out: Path = ROOT / "REPORT.md") -> Path:
    st = Store()
    D = _Data(st)
    charts = ROOT / "reports"
    charts.mkdir(exist_ok=True)
    rel = lambda p: p.relative_to(ROOT).as_posix()  # noqa: E731
    sel = load_selection("all")
    sel = sel[sel.split.isin(["dev", "test"])]  # tune/holdout belong to the second pass (§7)
    L: list[str] = ["# Benchmark report — contract extraction on CUAD", "",
                    "_Generated by `contractiq report` from `data/contractiq.duckdb`. "
                    "Results are on the **test split** and prompts were tuned on dev only, except §7, "
                    "which has its own tuning and holdout contracts._", ""]

    # ---- experiments
    models = sorted(D.runs[(D.runs.parser == "pypdf") & (D.runs.variant == "original")].model.unique())
    e1c = [("pypdf", m, "original") for m in models]
    d1 = D.common_docs(e1c)
    e1, dr1 = D.evaluate(e1c, d1)
    e1 = e1.sort_values("cost_per_doc")

    e2c = [(p, REF_MODEL, "original") for p in ["pypdf", "docling", "llamaparse"]
           if len(D.cfg_runs(p, REF_MODEL, "original"))]
    d2 = D.common_docs(e2c)
    e2, dr2 = D.evaluate(e2c, d2)

    e3c = [(p, REF_MODEL, v) for p in PARSER_ORDER for v in ("original", "scanned")
           if len(D.cfg_runs(p, REF_MODEL, v))]
    d3 = D.common_docs(e3c)
    e3, dr3 = D.evaluate(e3c, d3, seed=1)

    cols = ["parser", "model", "variant", "docs", "macro_f1", "ci_low", "ci_high", "precision",
            "recall", "cost_per_doc", "parse_cost_per_doc", "latency_s", "first_pass_valid",
            "repaired", "partial", "schema_mode"]
    fmt = {"cost_per_doc": ".4f", "parse_cost_per_doc": ".4f", "latency_s": ".1f",
           "first_pass_valid": ".0%", "repaired": ".0%", "partial": ".0%"}

    # ---- 1. documents
    L += ["## 1. Documents", "",
          f"{len(sel)} CUAD contracts, {sel.contract_type.nunique()} contract types, stratified by "
          f"type × length × text-layer quality: **{int((sel.split == 'test').sum())} test / "
          f"{int((sel.split == 'dev').sum())} dev**. {int(sel.has_scanned_variant.sum())} contracts "
          "(≤30 pages) also get a synthetic scanned copy: rasterised 150 dpi, ±1.2° skew, blur, "
          "speckle, JPEG q45, no text layer.", "",
          _md(sel.groupby(["split", "length_bucket"]).size().unstack(fill_value=0).reset_index()), ""]

    # ---- 2. E1
    L += ["## 2. Experiment 1 — model choice", "",
          f"pypdf parser, {len(d1)} test contracts completed by every model.", "",
          _md(e1[cols], fmt), "",
          f"![model choice]({rel(chart_models(e1, charts / 'e1_models.png'))})", "",
          "Paired bootstrap difference in macro-F1 vs the cheapest model:", ""]
    base = ("pypdf", REF_MODEL, "original")
    for c in e1c:
        if c != base:
            L.append(f"- **{_short(c[1])}** − {_short(REF_MODEL)}: {_diff(dr1, c, base)}")
    L.append("")

    # ---- 3. E2
    L += ["## 3. Experiment 2 — parser choice on born-digital PDFs", "",
          f"Extraction model {_short(REF_MODEL)}, {len(d2)} test contracts.", "",
          _md(e2[cols], fmt), ""]
    for c in e2c:
        if c[0] != "pypdf":
            L.append(f"- **{c[0]}** − pypdf: {_diff(dr2, c, ('pypdf', REF_MODEL, 'original'))}")
    L.append("")

    # ---- 4. E3
    L += ["## 4. Experiment 3 — robustness to scanned documents", "",
          f"Same {len(d3)} contracts, clean original vs synthetic scan; extraction model "
          f"{_short(REF_MODEL)}.", "",
          _md(e3[cols], fmt), "",
          f"![scan robustness]({rel(chart_scans(e3, charts / 'e3_scans.png'))})", "",
          "Paired differences (macro-F1):", ""]
    for p in PARSER_ORDER[1:]:
        o, s = (p, REF_MODEL, "original"), (p, REF_MODEL, "scanned")
        if o in dr3 and s in dr3:
            L.append(f"- {p}: scanned − clean {_diff(dr3, s, o)}")
    mm = ("multimodal", REF_MODEL, "scanned")
    for p in ("docling", "llamaparse"):
        c = (p, REF_MODEL, "scanned")
        if mm in dr3 and c in dr3:
            L.append(f"- multimodal − {p} (on scans): {_diff(dr3, mm, c)}")
    ps = e3[(e3.parser == "pypdf") & (e3.variant == "scanned")]
    if len(ps):
        L += ["", f"**Silent-failure check:** pypdf on scans scores F1 {ps.macro_f1.iloc[0]:.3f}, "
              f"yet {ps.first_pass_valid.iloc[0]:.0%} of those records pass schema validation on the "
              "first attempt. The model correctly returns an all-empty record for empty text; "
              "schema validity alone cannot detect a failed parse. The benchmark runs without the "
              "quality gate to measure this. By default a text-density gate (`parsing/gate.py`) sends such files "
              "to the multimodal parser."]
    L.append("")

    # ---- 5. field types & fields
    sc1 = D.scores[D.scores.doc_id.isin(d1) & (D.scores.parser == "pypdf")
                   & (D.scores.variant == "original")]
    bytype = (sc1.groupby(["model", "field_type"])[["tp", "fp", "fn"]].sum().reset_index())
    bytype["f1"] = 2 * bytype.tp / (2 * bytype.tp + bytype.fp + bytype.fn)
    bytype["precision"] = bytype.tp / (bytype.tp + bytype.fp)
    bytype["recall"] = bytype.tp / (bytype.tp + bytype.fn)
    bytype["model"] = bytype.model.map(_short)
    model_order = [_short(m) for m in e1.sort_values("cost_per_doc").model.map(
        lambda s: next(x for x in models if x.endswith(s)))]
    bytype["model"] = pd.Categorical(bytype.model, model_order, ordered=True)
    bytype = bytype.sort_values(["model", "field_type"])
    L += ["## 5. Accuracy by field type and by category", "",
          _md(bytype.pivot(index="field_type", columns="model", values="f1").reset_index()), "",
          f"![field types]({rel(chart_field_types(bytype, charts / 'field_types.png'))})", ""]

    hm_cfgs = e1c + [c for c in e2c if c[0] != "pypdf"]
    hm_docs = sorted(set(d1) & set(d2))
    cols_hm = {}
    for c in hm_cfgs:
        s = D.cfg_scores(*c)
        g = s[s.doc_id.isin(hm_docs)].groupby("field")[["tp", "fp", "fn"]].sum()
        den = 2 * g.tp + g.fp + g.fn
        cols_hm[f"{c[0]}\n{_short(c[1])}"] = (2 * g.tp / den.where(den > 0))
    piv = pd.DataFrame(cols_hm)
    piv = piv.loc[piv.mean(axis=1).sort_values(ascending=False).index]
    support = (D.scores[D.scores.doc_id.isin(hm_docs) & (D.scores.parser == "pypdf")
                        & (D.scores.model == REF_MODEL) & (D.scores.variant == "original")]
               .groupby("field").gold_present.sum())
    L += [f"![per-field heatmap]({rel(chart_heatmap(piv, support, charts / 'field_heatmap.png'))})",
          ""]

    ref = sc1[sc1.model == REF_MODEL].groupby(["field", "field_type"]).agg(
        support=("gold_present", "sum"), tp=("tp", "sum"), fp=("fp", "sum"), fn=("fn", "sum"),
        ev_pred=("ev_pred", "sum"), ev_hit=("ev_pred_hit", "sum")).reset_index()
    ref["precision"] = ref.tp / (ref.tp + ref.fp)
    ref["recall"] = ref.tp / (ref.tp + ref.fn)
    ref["f1"] = 2 * ref.tp / (2 * ref.tp + ref.fp + ref.fn)
    ref["evidence_precision"] = ref.ev_hit / ref.ev_pred
    ref5 = ref[ref.support >= 5].sort_values("f1", ascending=False)
    show = ["field", "field_type", "support", "precision", "recall", "f1", "evidence_precision"]
    L += [f"Reference model ({_short(REF_MODEL)}, pypdf), fields with ≥5 positive contracts:", "",
          "**Strongest 8**", "", _md(ref5[show].head(8)), "",
          "**Weakest 8**", "", _md(ref5[show].tail(8).iloc[::-1]), ""]

    # ---- 6. validation
    ev = st.df("""SELECT r.model, e.stage, count(*) AS events, count(DISTINCT e.run_id) AS runs
                  FROM validation_events e JOIN v_runs r USING (run_id)
                  WHERE r.split = 'test' AND r.parser != 'auto' GROUP BY ALL ORDER BY model, events DESC""")
    evf = st.df("""SELECT e.field, count(*) AS events FROM validation_events e JOIN v_runs r USING (run_id)
                   WHERE r.split = 'test' AND r.parser != 'auto' AND e.stage = 'pydantic' GROUP BY 1 ORDER BY 2 DESC LIMIT 8""")
    ug = D.scores.ungrounded.sum() / max(D.scores.ev_pred.sum(), 1)
    L += ["## 6. Schema validation", "",
          f"Test runs: **{len(D.runs)}**. First-pass valid "
          f"{(D.runs.status == 'valid_first_pass').mean():.1%}, repaired "
          f"{(D.runs.status == 'repaired').mean():.1%}, partial (field salvage) "
          f"{(D.runs.status == 'partial').mean():.1%}. Ungrounded excerpts: **{ug:.2%}** of "
          f"{int(D.scores.ev_pred.sum()):,} quoted excerpts.", "",
          "Events by model and stage (`mode_fallback` = provider could not honour strict "
          "JSON-schema output; pipeline fell back to JSON mode):", "", _md(ev), "",
          "Fields that most often failed semantic validation:", "", _md(evf), ""]

    # ---- 7. second pass
    L += _second_pass_section(st)

    # ---- 8. spend
    spend = st.df("""SELECT parser, sum(extract_cost_usd) AS extraction_usd,
                            sum(parse_api_cost_usd) AS parse_api_usd, count(*) AS runs
                     FROM runs WHERE error IS NULL GROUP BY 1 ORDER BY 1""")
    L += ["## 8. Spend (all runs, incl. dev and prompt v1)", "", _md(spend, {"extraction_usd": ".2f",
          "parse_api_usd": ".2f"}), "",
          f"Second passes: ${st.df('SELECT coalesce(sum(cost_usd), 0) AS c FROM second_pass').c[0]:.2f}. "
          "OpenRouter costs are the provider-reported `usage.cost`. LlamaParse is billed to "
          "LlamaCloud (credits × $1.50/1k). Docling cost is estimated compute time at Cloud Run "
          "rates (measured on an Apple-silicon laptop CPU).", ""]

    out.write_text("\n".join(L))
    return out
