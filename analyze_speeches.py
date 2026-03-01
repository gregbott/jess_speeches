"""Generate an interactive HTML report analyzing PCAOB speeches."""

from pathlib import Path

import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
import polars as pl

DATA_PATH = Path("data/speeches.parquet")
OUTPUT_PATH = Path("data/report.html")

COLORS = px.colors.sequential.Blues[2:]  # skip the very lightest
ACCENT = "#1f77b4"
PLOTLY_TEMPLATE = "plotly_white"


# ---------------------------------------------------------------------------
# Data loading & normalization
# ---------------------------------------------------------------------------

def load_data() -> pl.DataFrame:
    df = pl.read_parquet(DATA_PATH)

    # Normalize locations
    location_map = {
        "Washington": "Washington, DC",
        "Washington, D.C.": "Washington, DC",
        "New York": "New York, NY",
        "New York City": "New York, NY",
        "New York City, NY": "New York, NY",
    }
    df = df.with_columns(
        pl.col("location")
        .replace(location_map)
        .fill_null("Unknown")
        .replace({"": "Unknown"})
        .alias("location"),
    )

    # Flatten event_types list → first element or "Unclassified"
    df = df.with_columns(
        pl.col("event_types").list.first().fill_null("Unclassified").alias("event_type"),
    )

    # Fill missing event_name
    df = df.with_columns(
        pl.col("event_name").fill_null("Unknown").replace({"": "Unknown"}).alias("event_name"),
    )

    # Lowercase keywords for aggregation
    df = df.with_columns(
        pl.col("keywords")
        .list.eval(pl.element().str.to_lowercase())
        .alias("keywords_lower"),
    )

    # Text length
    df = df.with_columns(
        pl.col("text").str.len_chars().fill_null(0).alias("text_length"),
    )

    # Year column
    df = df.with_columns(
        pl.col("speech_date").dt.year().alias("year"),
    )

    return df


# ---------------------------------------------------------------------------
# Section builders – each returns an HTML string
# ---------------------------------------------------------------------------

def _fig_html(fig: go.Figure) -> str:
    fig.update_layout(template=PLOTLY_TEMPLATE, margin=dict(l=40, r=40, t=50, b=40))
    return pio.to_html(fig, include_plotlyjs=False, full_html=False)


def build_summary(df: pl.DataFrame) -> str:
    total = len(df)
    min_date = df["speech_date"].min().strftime("%B %Y")
    max_date = df["speech_date"].max().strftime("%B %Y")
    unique_speakers = df["speaker"].n_unique()
    top_speaker = df["speaker"].value_counts().sort("count", descending=True).row(0)
    avg_length = int(df["text_length"].mean())

    # Top keyword across all speeches
    kw_counts: dict[str, int] = {}
    for kw_list in df["keywords_lower"].to_list():
        if kw_list:
            for kw in kw_list:
                if kw:
                    kw_counts[kw] = kw_counts.get(kw, 0) + 1
    top_kw = max(kw_counts, key=kw_counts.get) if kw_counts else "N/A"

    cards = [
        ("Total Speeches", f"{total:,}"),
        ("Date Range", f"{min_date} – {max_date}"),
        ("Unique Speakers", f"{unique_speakers}"),
        ("Most Prolific Speaker", f"{top_speaker[0]} ({top_speaker[1]})"),
        ("Top Keyword", top_kw),
        ("Avg Speech Length", f"{avg_length:,} chars"),
    ]

    html = '<div class="stat-grid">'
    for label, value in cards:
        html += f"""
        <div class="stat-card">
            <div class="stat-value">{value}</div>
            <div class="stat-label">{label}</div>
        </div>"""
    html += "</div>"
    return html


def build_timeline_charts(df: pl.DataFrame) -> str:
    # --- Stacked bar: speeches per year by event type ---
    year_type = (
        df.group_by(["year", "event_type"])
        .len()
        .sort("year")
    )
    # Group rare event types into "Other"
    type_totals = year_type.group_by("event_type").agg(pl.col("len").sum()).sort("len", descending=True)
    top_types = type_totals.filter(pl.col("len") >= 10)["event_type"].to_list()
    year_type = year_type.with_columns(
        pl.when(pl.col("event_type").is_in(top_types))
        .then(pl.col("event_type"))
        .otherwise(pl.lit("Other"))
        .alias("event_type")
    )
    year_type = year_type.group_by(["year", "event_type"]).agg(pl.col("len").sum()).sort("year")

    pdf = year_type.to_pandas()
    fig1 = px.bar(
        pdf, x="year", y="len", color="event_type",
        title="Speeches per Year by Event Type",
        labels={"len": "Number of Speeches", "year": "Year", "event_type": "Event Type"},
        color_discrete_sequence=px.colors.qualitative.Set2,
    )
    fig1.update_layout(barmode="stack", legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5))

    # --- Cumulative area ---
    yearly = df.group_by("year").len().sort("year")
    yearly = yearly.with_columns(pl.col("len").cum_sum().alias("cumulative"))
    pdf2 = yearly.to_pandas()
    fig2 = px.area(
        pdf2, x="year", y="cumulative",
        title="Cumulative Speech Count Over Time",
        labels={"cumulative": "Cumulative Speeches", "year": "Year"},
        color_discrete_sequence=[ACCENT],
    )

    return _fig_html(fig1) + _fig_html(fig2)


def build_speaker_charts(df: pl.DataFrame) -> str:
    # --- Top 15 speakers ---
    speakers = df["speaker"].value_counts().sort("count", descending=True).head(15)
    pdf = speakers.to_pandas()
    fig1 = px.bar(
        pdf, x="count", y="speaker", orientation="h",
        title="Top 15 Speakers by Number of Speeches",
        labels={"count": "Speeches", "speaker": ""},
        color_discrete_sequence=[ACCENT],
    )
    fig1.update_layout(yaxis=dict(autorange="reversed"))

    # --- Heatmap: top 10 speakers × year ---
    top10 = df["speaker"].value_counts().sort("count", descending=True).head(10)["speaker"].to_list()
    hm = (
        df.filter(pl.col("speaker").is_in(top10))
        .group_by(["speaker", "year"]).len()
        .pivot(on="year", index="speaker", values="len")
        .fill_null(0)
    )
    # Sort speakers by total speeches
    year_cols = sorted([c for c in hm.columns if c != "speaker"])
    hm = hm.with_columns(
        sum(pl.col(str(c)) for c in year_cols).alias("_total")
    ).sort("_total", descending=True).drop("_total")

    speakers_list = hm["speaker"].to_list()
    z = hm.select([str(c) for c in year_cols]).to_numpy()

    fig2 = go.Figure(data=go.Heatmap(
        z=z, x=[str(y) for y in year_cols], y=speakers_list,
        colorscale="Blues", hoverongaps=False,
    ))
    fig2.update_layout(title="Speaker Activity by Year (Top 10)", yaxis=dict(autorange="reversed"))

    return _fig_html(fig1) + _fig_html(fig2)


def build_keyword_charts(df: pl.DataFrame) -> str:
    # Aggregate keyword counts
    kw_counts: dict[str, int] = {}
    for kw_list in df["keywords_lower"].to_list():
        if kw_list:
            for kw in kw_list:
                if kw:
                    kw_counts[kw] = kw_counts.get(kw, 0) + 1
    kw_df = pl.DataFrame({"keyword": list(kw_counts.keys()), "count": list(kw_counts.values())})
    kw_df = kw_df.sort("count", descending=True)

    # --- Top 25 keywords ---
    top25 = kw_df.head(25).to_pandas()
    fig1 = px.bar(
        top25, x="count", y="keyword", orientation="h",
        title="Top 25 Keywords",
        labels={"count": "Occurrences", "keyword": ""},
        color_discrete_sequence=[ACCENT],
    )
    fig1.update_layout(yaxis=dict(autorange="reversed"))

    # --- Keyword trends: pick 8 high-variance keywords ---
    top50_kws = kw_df.head(50)["keyword"].to_list()

    # Explode keywords with year
    kw_year = (
        df.select(["year", "keywords_lower"])
        .explode("keywords_lower")
        .rename({"keywords_lower": "keyword"})
        .filter(pl.col("keyword").is_not_null())
        .filter(pl.col("keyword").is_in(top50_kws))
        .group_by(["keyword", "year"]).len()
    )
    # Compute variance per keyword
    kw_var = kw_year.group_by("keyword").agg(pl.col("len").var().alias("variance"))
    top_var = kw_var.sort("variance", descending=True).head(8)["keyword"].to_list()

    trend_data = kw_year.filter(pl.col("keyword").is_in(top_var)).sort("year").to_pandas()
    fig2 = px.line(
        trend_data, x="year", y="len", color="keyword",
        title="Keyword Trends Over Time (High-Variance Keywords)",
        labels={"len": "Occurrences", "year": "Year", "keyword": "Keyword"},
        color_discrete_sequence=px.colors.qualitative.Set2,
    )
    fig2.update_layout(legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5))

    return _fig_html(fig1) + _fig_html(fig2)


def build_location_chart(df: pl.DataFrame) -> str:
    loc = df["location"].value_counts().sort("count", descending=True)
    pdf = loc.to_pandas()
    fig = px.treemap(
        pdf, path=["location"], values="count",
        title="Speeches by Location",
        color="count", color_continuous_scale="Blues",
    )
    fig.update_layout(height=500)
    return _fig_html(fig)


def build_event_charts(df: pl.DataFrame) -> str:
    # --- Donut: event type breakdown ---
    et = df["event_type"].value_counts().sort("count", descending=True)
    # Group small slices
    et = et.with_columns(
        pl.when(pl.col("count") >= 10)
        .then(pl.col("event_type"))
        .otherwise(pl.lit("Other"))
        .alias("event_type")
    )
    et = et.group_by("event_type").agg(pl.col("count").sum()).sort("count", descending=True)
    pdf = et.to_pandas()
    fig1 = go.Figure(data=[go.Pie(
        labels=pdf["event_type"], values=pdf["count"],
        hole=0.45, textinfo="label+percent",
    )])
    fig1.update_layout(title="Event Type Breakdown", showlegend=False)

    # --- Top 15 event names ---
    en = df["event_name"].value_counts().sort("count", descending=True).head(15)
    pdf2 = en.to_pandas()
    fig2 = px.bar(
        pdf2, x="count", y="event_name", orientation="h",
        title="Top 15 Event Names",
        labels={"count": "Speeches", "event_name": ""},
        color_discrete_sequence=[ACCENT],
    )
    fig2.update_layout(yaxis=dict(autorange="reversed"))

    return _fig_html(fig1) + _fig_html(fig2)


def build_length_charts(df: pl.DataFrame) -> str:
    mean_len = df["text_length"].mean()
    median_len = df["text_length"].median()

    # --- Histogram ---
    pdf = df.select("text_length").to_pandas()
    fig1 = px.histogram(
        pdf, x="text_length", nbins=50,
        title="Speech Length Distribution",
        labels={"text_length": "Characters", "count": "Speeches"},
        color_discrete_sequence=[ACCENT],
    )
    fig1.add_vline(x=mean_len, line_dash="dash", line_color="red", annotation_text=f"Mean: {int(mean_len):,}")
    fig1.add_vline(x=median_len, line_dash="dot", line_color="orange", annotation_text=f"Median: {int(median_len):,}")

    # --- Box plot by top 10 speakers ---
    top10 = df["speaker"].value_counts().sort("count", descending=True).head(10)["speaker"].to_list()
    box_df = df.filter(pl.col("speaker").is_in(top10)).select(["speaker", "text_length"]).to_pandas()
    fig2 = px.box(
        box_df, x="text_length", y="speaker",
        title="Speech Length by Top 10 Speakers",
        labels={"text_length": "Characters", "speaker": ""},
        color_discrete_sequence=[ACCENT],
    )

    return _fig_html(fig1) + _fig_html(fig2)


# ---------------------------------------------------------------------------
# HTML assembly
# ---------------------------------------------------------------------------

def build_html(sections: list[tuple[str, str, str]]) -> str:
    """Build the full HTML document.

    sections: list of (id, title, inner_html)
    """
    nav_items = "".join(f'<a href="#{s[0]}">{s[1]}</a>' for s in sections)
    section_blocks = ""
    for sid, title, content in sections:
        section_blocks += f"""
        <section id="{sid}" class="card">
            <h2>{title}</h2>
            {content}
        </section>"""

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>PCAOB Speeches Analysis</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
    *, *::before, *::after {{ box-sizing: border-box; }}
    body {{
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
        margin: 0; padding: 0;
        background: #f5f7fa; color: #333;
        line-height: 1.6;
    }}
    nav {{
        position: sticky; top: 0; z-index: 100;
        background: #1a365d; color: white;
        padding: 0.6rem 1rem;
        display: flex; flex-wrap: wrap; gap: 0.3rem 1rem;
        justify-content: center;
        box-shadow: 0 2px 8px rgba(0,0,0,0.15);
    }}
    nav a {{ color: #bee3f8; text-decoration: none; font-size: 0.85rem; }}
    nav a:hover {{ color: white; text-decoration: underline; }}
    .container {{ max-width: 1200px; margin: 0 auto; padding: 1.5rem 1rem; }}
    h1 {{
        text-align: center; color: #1a365d; margin: 0 0 0.3rem;
        font-size: 1.8rem;
    }}
    .subtitle {{ text-align: center; color: #666; margin-bottom: 1.5rem; font-size: 0.95rem; }}
    .card {{
        background: white; border-radius: 8px;
        box-shadow: 0 1px 4px rgba(0,0,0,0.08);
        padding: 1.5rem; margin-bottom: 1.5rem;
    }}
    .card h2 {{
        color: #1a365d; border-bottom: 2px solid #bee3f8;
        padding-bottom: 0.4rem; margin-top: 0;
    }}
    .stat-grid {{
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
        gap: 1rem;
    }}
    .stat-card {{
        background: #ebf8ff; border-radius: 8px;
        padding: 1rem; text-align: center;
        border-left: 4px solid #1a365d;
    }}
    .stat-value {{ font-size: 1.3rem; font-weight: 700; color: #1a365d; }}
    .stat-label {{ font-size: 0.82rem; color: #555; margin-top: 0.2rem; }}
    .js-plotly-plot {{ margin: 1rem 0; }}
</style>
</head>
<body>
<nav>{nav_items}</nav>
<div class="container">
    <h1>PCAOB Speeches Analysis</h1>
    <p class="subtitle">Interactive analysis of {927} speeches from the Public Company Accounting Oversight Board</p>
    {section_blocks}
    <footer style="text-align:center; color:#999; font-size:0.8rem; padding:1rem 0;">
        Generated by analyze_speeches.py
    </footer>
</div>
</body>
</html>"""


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    print("Loading data...")
    df = load_data()
    total = len(df)

    print("Building sections...")
    sections = [
        ("summary", "Executive Summary", build_summary(df)),
        ("timeline", "Speeches Over Time", build_timeline_charts(df)),
        ("speakers", "Speaker Analysis", build_speaker_charts(df)),
        ("keywords", "Keyword Analysis", build_keyword_charts(df)),
        ("locations", "Location Analysis", build_location_chart(df)),
        ("events", "Event Analysis", build_event_charts(df)),
        ("length", "Speech Length Analysis", build_length_charts(df)),
    ]

    print("Assembling HTML...")
    html = build_html(sections)
    # Patch the placeholder count with the actual total
    html = html.replace(
        "Interactive analysis of 927 speeches",
        f"Interactive analysis of {total:,} speeches",
    )

    OUTPUT_PATH.write_text(html)
    print(f"Report written to {OUTPUT_PATH} ({len(html):,} bytes)")


if __name__ == "__main__":
    main()
