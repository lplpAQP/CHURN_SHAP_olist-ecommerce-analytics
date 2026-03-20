from __future__ import annotations

import argparse
import json
import math
import os
import sys
import webbrowser
from pathlib import Path
from typing import List

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.io import to_html

DEFAULT_OUTPUT_DIR = Path(r"<your_path>\customer_segmentation")

REQUIRED_FILES = {
    "segment_profile": "segment_profile.csv",
    "segment_sizes": "segment_sizes.csv",
    "metrics": "segmentation_metrics.json",
    "summary": "segmentation_summary.txt",
}

PRIMARY_METRICS = [
    "customer_count",
    "total_spent",
    "avg_order_value",
    "order_count",
    "orders_per_month",
    "recency_days",
    "avg_review_score",
    "product_diversity",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build an executive dashboard for customer segmentation outputs.")
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(DEFAULT_OUTPUT_DIR),
        help="Folder containing segmentation output files.",
    )
    parser.add_argument(
        "--html-name",
        type=str,
        default="segmentation_executive_dashboard.html",
        help="Name of the generated HTML dashboard file.",
    )
    parser.add_argument(
        "--open-browser",
        action="store_true",
        help="Open the generated dashboard in the default browser after build.",
    )
    return parser.parse_args()


def load_inputs(output_dir: Path):
    missing = [name for name, file_name in REQUIRED_FILES.items() if not (output_dir / file_name).exists()]
    if missing:
        pretty = "\n".join(f"- {REQUIRED_FILES[m]}" for m in missing)
        raise FileNotFoundError(
            f"Missing required segmentation output files in {output_dir}:\n{pretty}"
        )

    segment_profile = pd.read_csv(output_dir / REQUIRED_FILES["segment_profile"])
    segment_sizes = pd.read_csv(output_dir / REQUIRED_FILES["segment_sizes"])
    with open(output_dir / REQUIRED_FILES["metrics"], "r", encoding="utf-8") as f:
        metrics = json.load(f)
    with open(output_dir / REQUIRED_FILES["summary"], "r", encoding="utf-8") as f:
        summary_text = f.read()

    return segment_profile, segment_sizes, metrics, summary_text


def safe_num(val, default=0.0):
    try:
        if pd.isna(val):
            return default
        return float(val)
    except Exception:
        return default


def fmt_int(val) -> str:
    try:
        return f"{int(round(float(val))):,}"
    except Exception:
        return "0"


def fmt_num(val, digits=1) -> str:
    try:
        return f"{float(val):,.{digits}f}"
    except Exception:
        return "0"


def fmt_money(val) -> str:
    try:
        return f"R$ {float(val):,.2f}"
    except Exception:
        return "R$ 0.00"


def prepare_tables(segment_profile: pd.DataFrame, segment_sizes: pd.DataFrame) -> pd.DataFrame:
    profile = segment_profile.copy()
    sizes = segment_sizes.copy()

    if "customer_segment" in profile.columns:
        profile["customer_segment"] = profile["customer_segment"].astype(int)
    if "customer_segment" in sizes.columns:
        sizes["customer_segment"] = sizes["customer_segment"].astype(int)

    combined = sizes.merge(profile, on=[c for c in ["customer_segment", "segment_name"] if c in sizes.columns and c in profile.columns], how="left")

    if "customer_count" in combined.columns:
        total = combined["customer_count"].sum()
        combined["segment_share_pct"] = combined["customer_count"] / total * 100 if total else 0
    else:
        combined["segment_share_pct"] = 0

    if "total_spent" in combined.columns and "customer_count" in combined.columns:
        combined["estimated_segment_revenue"] = combined["total_spent"] * combined["customer_count"]
        total_rev = combined["estimated_segment_revenue"].sum()
        combined["estimated_revenue_share_pct"] = combined["estimated_segment_revenue"] / total_rev * 100 if total_rev else 0
    else:
        combined["estimated_segment_revenue"] = 0
        combined["estimated_revenue_share_pct"] = 0

    return combined.sort_values("customer_count", ascending=False).reset_index(drop=True)


def detect_warnings(seg: pd.DataFrame) -> List[str]:
    warnings: List[str] = []
    if seg.empty:
        return warnings

    for _, row in seg.iterrows():
        name = str(row.get("segment_name", f"Segment {row.get('customer_segment', '?')}"))
        recency = safe_num(row.get("recency_days"))
        lifetime = safe_num(row.get("customer_lifetime_days"))
        orders_pm = safe_num(row.get("orders_per_month"))
        order_count = safe_num(row.get("order_count"))

        if "Recent" in name and recency > 120:
            warnings.append(
                f"Segment '{name}' is labeled as recent, but its average recency is {fmt_num(recency, 1)} days."
            )
        if lifetime < 1 and order_count <= 1.1:
            warnings.append(
                f"Segment '{name}' has near-zero customer lifetime ({fmt_num(lifetime, 2)} days), which may indicate many one-order customers or a lifetime feature issue."
            )
        if orders_pm > 1 and lifetime < 45 and order_count <= 2.5:
            warnings.append(
                f"Segment '{name}' shows high orders per month ({fmt_num(orders_pm, 2)}) with short lifetime ({fmt_num(lifetime, 1)} days), so rate-based features may be overstated."
            )

    return warnings[:4]


def executive_narrative(seg: pd.DataFrame, metrics: dict, warnings: List[str]) -> List[str]:
    lines: List[str] = []
    n_rows = metrics.get("n_rows", 0)
    n_clusters = metrics.get("n_clusters", 0)
    silhouette = metrics.get("silhouette_score", metrics.get("silhouette_score_sample", 0))

    lines.append(
        f"The model grouped {fmt_int(n_rows)} Olist customers into {fmt_int(n_clusters)} segments with a silhouette score of {fmt_num(silhouette, 4)}, indicating strong separation across the features used."
    )

    if not seg.empty:
        largest = seg.sort_values("customer_count", ascending=False).iloc[0]
        richest = seg.sort_values("total_spent", ascending=False).iloc[0]
        most_freq = seg.sort_values("orders_per_month", ascending=False).iloc[0]

        lines.append(
            f"The largest segment is '{largest['segment_name']}', representing {fmt_num(largest['segment_share_pct'], 1)}% of customers. This is the dominant customer behavior pattern in the marketplace."
        )
        lines.append(
            f"'{richest['segment_name']}' has the highest average spend at {fmt_money(richest['total_spent'])}, making it the most commercially important segment to protect and retain."
        )
        lines.append(
            f"'{most_freq['segment_name']}' has the highest order frequency at {fmt_num(most_freq['orders_per_month'], 2)} orders per month, making it the best segment for basket expansion and cross-sell strategies."
        )

    if warnings:
        lines.append(
            "A caution flag appears in the engineered features: some segment names or rate-based metrics may not align perfectly with the underlying customer behavior, so the dashboard should be used for executive direction rather than as a final operational truth until the feature logic is validated."
        )

    return lines


def build_kpi_cards(seg: pd.DataFrame, metrics: dict):
    total_customers = metrics.get("n_rows", seg.get("customer_count", pd.Series([0])).sum())
    n_clusters = metrics.get("n_clusters", seg.shape[0])
    silhouette = metrics.get("silhouette_score", metrics.get("silhouette_score_sample", 0))
    largest_share = seg["segment_share_pct"].max() if "segment_share_pct" in seg.columns and not seg.empty else 0
    avg_spend = (seg["estimated_segment_revenue"].sum() / seg["customer_count"].sum()) if not seg.empty else 0

    cards = [
        ("Customers Segmented", fmt_int(total_customers), "Customers included in the clustering output"),
        ("Segments", fmt_int(n_clusters), "Distinct customer groups produced by the model"),
        ("Silhouette Score", fmt_num(silhouette, 4), "Higher values suggest cleaner separation between segments"),
        ("Largest Segment Share", f"{fmt_num(largest_share, 1)}%", "Share of customers in the biggest segment"),
        ("Avg Estimated Customer Spend", fmt_money(avg_spend), "Weighted average spend using segment profiles"),
    ]

    html = "".join(
        f"""
        <div class=\"kpi-card\">
            <div class=\"kpi-label\">{label}</div>
            <div class=\"kpi-value\">{value}</div>
            <div class=\"kpi-note\">{note}</div>
        </div>
        """
        for label, value, note in cards
    )
    return html


def fig_segment_size(seg: pd.DataFrame) -> str:
    fig = px.bar(
        seg,
        x="segment_name",
        y="customer_count",
        color="segment_name",
        text="customer_count",
        title="Customer Count by Segment",
    )
    fig.update_layout(showlegend=False, height=420, margin=dict(l=20, r=20, t=60, b=20))
    fig.update_traces(texttemplate="%{text:,}", textposition="outside")
    return to_html(fig, include_plotlyjs=False, full_html=False)


def fig_segment_share(seg: pd.DataFrame) -> str:
    fig = px.pie(
        seg,
        names="segment_name",
        values="customer_count",
        title="Customer Share by Segment",
        hole=0.45,
    )
    fig.update_layout(height=420, margin=dict(l=20, r=20, t=60, b=20))
    return to_html(fig, include_plotlyjs=False, full_html=False)


def fig_revenue_vs_size(seg: pd.DataFrame) -> str:
    fig = px.scatter(
        seg,
        x="customer_count",
        y="total_spent",
        size="estimated_segment_revenue",
        color="segment_name",
        hover_data={
            "segment_share_pct": ":.1f",
            "estimated_revenue_share_pct": ":.1f",
            "customer_count": ":,",
            "total_spent": ":.2f",
        },
        title="Segment Opportunity Map: Size vs Average Spend",
        labels={"customer_count": "Customers", "total_spent": "Avg Spend per Customer"},
        size_max=70,
    )
    fig.update_layout(height=460, margin=dict(l=20, r=20, t=60, b=20))
    return to_html(fig, include_plotlyjs=False, full_html=False)


def fig_metric_heatmap(seg: pd.DataFrame) -> str:
    heat_cols = [
        c for c in [
            "order_count", "orders_per_month", "recency_days", "total_spent",
            "avg_order_value", "avg_review_score", "product_diversity"
        ] if c in seg.columns
    ]
    z = seg[heat_cols].copy()
    for c in heat_cols:
        std = z[c].std(ddof=0)
        z[c] = 0 if std == 0 else (z[c] - z[c].mean()) / std

    fig = go.Figure(
        data=go.Heatmap(
            z=z.T.values,
            x=seg["segment_name"].tolist(),
            y=heat_cols,
            colorscale="RdBu",
            zmid=0,
            text=seg[heat_cols].T.round(2).values,
            texttemplate="%{text}",
            hovertemplate="Segment: %{x}<br>Metric: %{y}<br>Value: %{text}<extra></extra>",
        )
    )
    fig.update_layout(title="Relative Segment Profile Heatmap", height=480, margin=dict(l=20, r=20, t=60, b=20))
    return to_html(fig, include_plotlyjs=False, full_html=False)


def fig_metric_comparison(seg: pd.DataFrame) -> str:
    plot_cols = [c for c in ["total_spent", "avg_order_value", "orders_per_month", "recency_days"] if c in seg.columns]
    long_df = seg[["segment_name"] + plot_cols].melt(id_vars="segment_name", var_name="metric", value_name="value")
    fig = px.bar(
        long_df,
        x="segment_name",
        y="value",
        color="metric",
        barmode="group",
        title="Executive Comparison of Core Segment Metrics",
    )
    fig.update_layout(height=460, margin=dict(l=20, r=20, t=60, b=20))
    return to_html(fig, include_plotlyjs=False, full_html=False)


def build_segment_table(seg: pd.DataFrame) -> str:
    display = seg.copy()
    keep_cols = [
        "segment_name", "customer_count", "segment_share_pct", "total_spent",
        "avg_order_value", "orders_per_month", "recency_days", "avg_review_score",
        "estimated_revenue_share_pct"
    ]
    keep_cols = [c for c in keep_cols if c in display.columns]
    display = display[keep_cols]

    rename = {
        "segment_name": "Segment",
        "customer_count": "Customers",
        "segment_share_pct": "Customer Share %",
        "total_spent": "Avg Spend",
        "avg_order_value": "Avg Order Value",
        "orders_per_month": "Orders / Month",
        "recency_days": "Recency Days",
        "avg_review_score": "Avg Review Score",
        "estimated_revenue_share_pct": "Estimated Revenue Share %",
    }
    display = display.rename(columns=rename)

    formatters = {
        "Customers": lambda x: fmt_int(x),
        "Customer Share %": lambda x: fmt_num(x, 1),
        "Avg Spend": lambda x: fmt_money(x),
        "Avg Order Value": lambda x: fmt_money(x),
        "Orders / Month": lambda x: fmt_num(x, 2),
        "Recency Days": lambda x: fmt_num(x, 1),
        "Avg Review Score": lambda x: fmt_num(x, 2),
        "Estimated Revenue Share %": lambda x: fmt_num(x, 1),
    }

    for col, func in formatters.items():
        if col in display.columns:
            display[col] = display[col].map(func)

    return display.to_html(index=False, classes="data-table", border=0)


def build_warning_html(warnings: List[str]) -> str:
    if not warnings:
        return "<div class='good-note'>No major naming or feature consistency warnings were detected from the summary outputs.</div>"
    items = "".join(f"<li>{w}</li>" for w in warnings)
    return f"<div class='warning-box'><strong>Potential issue to review:</strong><ul>{items}</ul></div>"


def build_html(seg: pd.DataFrame, metrics: dict, summary_text: str, output_dir: Path) -> str:
    warnings = detect_warnings(seg)
    narratives = executive_narrative(seg, metrics, warnings)

    html = f"""
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="utf-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1" />
    <title>Olist Customer Segmentation Executive Dashboard</title>
    <script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
    <style>
        :root {{
            --bg: #f5f7fb;
            --card: #ffffff;
            --ink: #1e293b;
            --muted: #64748b;
            --line: #dbe2ea;
            --accent: #0f62fe;
            --warn-bg: #fff7ed;
            --warn-line: #fdba74;
            --good-bg: #ecfdf5;
            --good-line: #86efac;
        }}
        * {{ box-sizing: border-box; }}
        body {{ margin: 0; font-family: Arial, Helvetica, sans-serif; background: var(--bg); color: var(--ink); }}
        .wrap {{ max-width: 1460px; margin: 0 auto; padding: 24px; }}
        .hero {{ background: linear-gradient(135deg, #0f172a, #1d4ed8); color: white; border-radius: 18px; padding: 28px; box-shadow: 0 10px 24px rgba(15, 23, 42, 0.14); }}
        .hero h1 {{ margin: 0 0 8px 0; font-size: 32px; }}
        .hero p {{ margin: 0; color: #dbeafe; font-size: 15px; line-height: 1.5; }}
        .meta {{ margin-top: 12px; font-size: 13px; color: #bfdbfe; }}
        .section-title {{ margin: 26px 0 12px 0; font-size: 21px; }}
        .kpi-grid {{ display: grid; grid-template-columns: repeat(5, 1fr); gap: 14px; margin-top: 18px; }}
        .kpi-card {{ background: var(--card); border: 1px solid var(--line); border-radius: 16px; padding: 18px; box-shadow: 0 6px 16px rgba(15,23,42,0.05); }}
        .kpi-label {{ color: var(--muted); font-size: 13px; margin-bottom: 8px; }}
        .kpi-value {{ font-size: 28px; font-weight: 700; margin-bottom: 8px; }}
        .kpi-note {{ color: var(--muted); font-size: 12px; line-height: 1.4; }}
        .grid-2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 18px; }}
        .grid-1 {{ display: grid; grid-template-columns: 1fr; gap: 18px; }}
        .card {{ background: var(--card); border: 1px solid var(--line); border-radius: 16px; padding: 14px 16px; box-shadow: 0 6px 16px rgba(15,23,42,0.05); }}
        .narrative {{ background: var(--card); border: 1px solid var(--line); border-radius: 16px; padding: 20px; box-shadow: 0 6px 16px rgba(15,23,42,0.05); }}
        .narrative ol {{ margin: 0; padding-left: 18px; }}
        .narrative li {{ margin-bottom: 10px; line-height: 1.6; }}
        .warning-box {{ background: var(--warn-bg); border: 1px solid var(--warn-line); border-radius: 14px; padding: 14px 16px; line-height: 1.6; }}
        .warning-box ul {{ margin: 8px 0 0 18px; padding: 0; }}
        .good-note {{ background: var(--good-bg); border: 1px solid var(--good-line); border-radius: 14px; padding: 14px 16px; line-height: 1.6; }}
        .data-table {{ width: 100%; border-collapse: collapse; font-size: 14px; }}
        .data-table thead th {{ background: #eff6ff; text-align: left; padding: 12px; border-bottom: 1px solid var(--line); }}
        .data-table tbody td {{ padding: 12px; border-bottom: 1px solid #eef2f7; }}
        .data-table tbody tr:hover {{ background: #fafcff; }}
        .code-block {{ background: #0f172a; color: #dbeafe; padding: 16px; border-radius: 14px; overflow-x: auto; white-space: pre-wrap; font-size: 12px; line-height: 1.5; }}
        .footer-note {{ color: var(--muted); font-size: 12px; margin-top: 14px; }}
        @media (max-width: 1200px) {{
            .kpi-grid {{ grid-template-columns: repeat(2, 1fr); }}
            .grid-2 {{ grid-template-columns: 1fr; }}
        }}
        @media (max-width: 700px) {{
            .kpi-grid {{ grid-template-columns: 1fr; }}
            .hero h1 {{ font-size: 26px; }}
        }}
    </style>
</head>
<body>
    <div class="wrap">
        <div class="hero">
            <h1>Olist Customer Segmentation Executive Dashboard</h1>
            <p>This dashboard summarizes the segmentation outputs produced by the standalone Olist customer segmentation model. It is designed for executive review, business prioritization, and pre-CLV decision support.</p>
            <div class="meta">
                Source folder: {output_dir}<br>
                Customers analyzed: {fmt_int(metrics.get('n_rows', 0))} | Segments: {fmt_int(metrics.get('n_clusters', 0))} | Silhouette score: {fmt_num(metrics.get('silhouette_score', metrics.get('silhouette_score_sample', 0)), 4)}
            </div>
        </div>

        <div class="kpi-grid">
            {build_kpi_cards(seg, metrics)}
        </div>

        <h2 class="section-title">Executive Readout</h2>
        <div class="narrative">
            <ol>
                {''.join(f'<li>{line}</li>' for line in narratives)}
            </ol>
        </div>

        <h2 class="section-title">Quality Check</h2>
        {build_warning_html(warnings)}

        <h2 class="section-title">Segment Composition</h2>
        <div class="grid-2">
            <div class="card">{fig_segment_size(seg)}</div>
            <div class="card">{fig_segment_share(seg)}</div>
        </div>

        <h2 class="section-title">Commercial Opportunity</h2>
        <div class="grid-2">
            <div class="card">{fig_revenue_vs_size(seg)}</div>
            <div class="card">{fig_metric_comparison(seg)}</div>
        </div>

        <h2 class="section-title">Relative Segment Profile</h2>
        <div class="grid-1">
            <div class="card">{fig_metric_heatmap(seg)}</div>
        </div>

        <h2 class="section-title">Segment Summary Table</h2>
        <div class="card">{build_segment_table(seg)}</div>

        <h2 class="section-title">Model Output Snapshot</h2>
        <div class="card">
            <div class="code-block">{summary_text}</div>
            <div class="footer-note">This text block is pulled directly from segmentation_summary.txt so stakeholders can compare the dashboard view with the original model output.</div>
        </div>
    </div>
</body>
</html>
"""
    return html


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)

    try:
        segment_profile, segment_sizes, metrics, summary_text = load_inputs(output_dir)
        seg = prepare_tables(segment_profile, segment_sizes)
        html = build_html(seg, metrics, summary_text, output_dir)

        out_file = output_dir / args.html_name
        out_file.write_text(html, encoding="utf-8")

        print("[INFO] Executive dashboard created successfully.")
        print(f"[INFO] Dashboard file: {out_file}")

        if args.open_browser:
            webbrowser.open(out_file.resolve().as_uri())
            print("[INFO] Opened dashboard in your default browser.")

    except Exception as e:
        print(f"[ERROR] {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
