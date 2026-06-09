import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np
import warnings
warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="Excel Presentation Player",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700;800&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
    .main-title {
        font-size: 2.4rem; font-weight: 800; color: #0f2057;
        text-align: center; padding: 0.5rem 0 0.2rem;
        letter-spacing: -0.02em;
    }
    .slide-title {
        font-size: 1.7rem; font-weight: 700; color: #1a3a8a;
        text-align: center; margin-bottom: 0.2rem;
    }
    .slide-counter { text-align: center; color: #888; font-size: 0.85rem; margin-top: -0.3rem; }
    .kpi-card {
        background: linear-gradient(135deg, #1a3a8a 0%, #2563eb 100%);
        color: white; padding: 1.4rem 1rem; border-radius: 14px;
        text-align: center; box-shadow: 0 6px 20px rgba(37,99,235,0.25);
    }
    .kpi-val { font-size: 2rem; font-weight: 800; letter-spacing: -0.03em; }
    .kpi-lbl { font-size: 0.78rem; opacity: 0.85; text-transform: uppercase; letter-spacing: 0.08em; margin-top: 0.2rem; }
    .kpi-delta-pos { color: #4ade80; font-size: 0.85rem; font-weight: 600; }
    .kpi-delta-neg { color: #f87171; font-size: 0.85rem; font-weight: 600; }
    .insight-box {
        background: #f0f4ff; border-left: 4px solid #2563eb;
        padding: 0.75rem 1.2rem; border-radius: 0 10px 10px 0; margin: 0.4rem 0;
        font-size: 0.92rem;
    }
    .nav-btn button {
        width: 100%; border-radius: 10px; font-weight: 700; font-size: 1rem;
    }
    div[data-testid="metric-container"] { background: #f8faff; border-radius: 12px; padding: 0.8rem; }
    .stProgress > div > div { background: linear-gradient(90deg, #2563eb, #7c3aed); }
</style>
""", unsafe_allow_html=True)

COLORS = px.colors.qualitative.Bold
TEMPLATE = "plotly_white"


# ──────────────────────────────────────────────────────────────────────────────
# Data loading helpers
# ──────────────────────────────────────────────────────────────────────────────

def load_excel(uploaded):
    name = uploaded.name.lower()
    if name.endswith(".csv"):
        df = pd.read_csv(uploaded, thousands=",", encoding_errors="replace")
        return df, ["Data"], "Data"

    import io
    xf = pd.ExcelFile(io.BytesIO(uploaded.read()))
    sheets = xf.sheet_names
    return None, sheets, None


def read_sheet(uploaded, sheet_name):
    import io
    name = uploaded.name.lower()
    raw = uploaded.read() if hasattr(uploaded, "read") else None
    if name.endswith(".csv"):
        import io as _io
        return pd.read_csv(_io.BytesIO(raw), thousands=",", encoding_errors="replace")
    return pd.read_excel(io.BytesIO(raw), sheet_name=sheet_name)


def clean_df(df_raw):
    df = df_raw.copy()
    df = df.dropna(how="all").dropna(axis=1, how="all")
    # Strip currency/percentage symbols and convert to numeric where possible
    for col in df.select_dtypes(include="object").columns:
        cleaned = (
            df[col].astype(str)
            .str.replace(r"[£$€,%\s]", "", regex=True)
            .str.replace(",", "")
            .str.strip()
        )
        converted = pd.to_numeric(cleaned, errors="coerce")
        frac = converted.notna().sum() / max(len(df), 1)
        if frac > 0.55:
            df[col] = converted
    return df


# ──────────────────────────────────────────────────────────────────────────────
# Signal analysis
# ──────────────────────────────────────────────────────────────────────────────

class Analyzer:
    def __init__(self, df):
        self.df = df
        self.numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        raw_obj = df.select_dtypes(include=["object", "category"]).columns.tolist()
        self.date_cols, self.categorical_cols = [], []
        for col in raw_obj:
            try:
                converted = pd.to_datetime(df[col], infer_datetime_format=True, errors="coerce")
                if converted.notna().sum() / max(len(df), 1) > 0.6:
                    self.df = self.df.copy()
                    self.df[col] = converted
                    self.date_cols.append(col)
                    continue
            except Exception:
                pass
            self.categorical_cols.append(col)
        # Also capture actual datetime dtype cols
        for col in df.select_dtypes(include=["datetime", "datetimetz"]).columns:
            if col not in self.date_cols:
                self.date_cols.append(col)

    # Score a numeric column's "interestingness"
    def _col_score(self, col):
        s = self.df[col].dropna()
        if len(s) < 2:
            return 0.0
        mean = s.mean()
        std = s.std()
        cv = abs(std / mean) if mean != 0 else std
        coverage = s.count() / len(self.df)
        return min(cv, 10) * coverage

    def signal_columns(self, n=6):
        scores = {c: self._col_score(c) for c in self.numeric_cols}
        ranked = sorted(scores, key=scores.get, reverse=True)
        # Drop near-constant
        return [c for c in ranked if scores[c] > 0.05][:n]

    def key_category(self):
        best, best_score = None, 0
        for col in self.categorical_cols:
            u = self.df[col].nunique()
            cov = self.df[col].notna().mean()
            if 2 <= u <= 25 and cov > 0.5:
                score = cov / (abs(u - 7) + 1)
                if score > best_score:
                    best_score, best = score, col
        return best

    def trend(self, col):
        s = self.df[col].dropna().reset_index(drop=True)
        if len(s) < 6:
            return None
        x = np.arange(len(s))
        xm, ym = x.mean(), s.mean()
        slope = ((x - xm) * (s - ym)).sum() / ((x - xm) ** 2).sum()
        y_pred = slope * x + (ym - slope * xm)
        ss_res = ((s - y_pred) ** 2).sum()
        ss_tot = ((s - ym) ** 2).sum()
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0
        return {"slope": slope, "r2": r2, "direction": "up" if slope > 0 else "down"}

    def insights(self, col):
        s = self.df[col].dropna()
        if len(s) == 0:
            return []

        def fmt(v):
            if abs(v) >= 1e9: return f"{v/1e9:.1f}B"
            if abs(v) >= 1e6: return f"{v/1e6:.1f}M"
            if abs(v) >= 1e3: return f"{v/1e3:.1f}K"
            return f"{v:,.2f}"

        out = [f"Avg **{fmt(s.mean())}** · Max **{fmt(s.max())}** · Min **{fmt(s.min())}**"]
        t = self.trend(col)
        if t and t["r2"] > 0.25:
            d = "upward ↑" if t["direction"] == "up" else "downward ↓"
            out.append(f"Clear {d} trend (R²={t['r2']:.2f})")
        p95 = np.percentile(s, 95)
        outliers = (s > p95).sum()
        if outliers > 0:
            out.append(f"{outliers} high outliers above {fmt(p95)}")
        return out


# ──────────────────────────────────────────────────────────────────────────────
# Slide builders
# ──────────────────────────────────────────────────────────────────────────────

def build_slides(df, az, filename):
    sigs = az.signal_columns()
    cat = az.key_category()
    date = az.date_cols[0] if az.date_cols else None
    slides = []

    slides.append({"title": "Key Performance Indicators", "type": "kpi", "cols": sigs[:4]})
    if date and sigs:
        slides.append({"title": "Trends Over Time", "type": "timeseries", "date_col": date, "value_cols": sigs[:3]})
    if cat and sigs:
        slides.append({"title": f"Performance by {cat}", "type": "bar", "cat": cat, "val": sigs[0]})
    if sigs:
        slides.append({"title": "Distribution Analysis", "type": "dist", "cols": sigs[:4]})
    if len(sigs) >= 3:
        slides.append({"title": "Correlation Matrix", "type": "heatmap", "cols": sigs})
    if cat and sigs:
        slides.append({"title": "Top & Bottom Analysis", "type": "topbottom", "cat": cat, "val": sigs[0]})
    if len(sigs) >= 2:
        slides.append({"title": "Relationship Explorer", "type": "scatter", "x": sigs[0], "y": sigs[1], "color": cat})
    if cat and sigs and date:
        slides.append({"title": "Category Trends", "type": "grouped_time", "date_col": date, "val": sigs[0], "cat": cat})

    return slides


# ──────────────────────────────────────────────────────────────────────────────
# Slide renderers
# ──────────────────────────────────────────────────────────────────────────────

def fmt_num(v):
    if v is None or (isinstance(v, float) and np.isnan(v)): return "N/A"
    if abs(v) >= 1e9: return f"{v/1e9:.1f}B"
    if abs(v) >= 1e6: return f"{v/1e6:.1f}M"
    if abs(v) >= 1e3: return f"{v/1e3:.1f}K"
    return f"{v:,.1f}"


def render_slide(slide, df, az):
    t = slide["type"]
    try:
        if t == "kpi":         _kpi(slide, df, az)
        elif t == "timeseries": _timeseries(slide, df)
        elif t == "bar":        _bar(slide, df, az)
        elif t == "dist":       _dist(slide, df)
        elif t == "heatmap":    _heatmap(slide, df)
        elif t == "topbottom":  _topbottom(slide, df)
        elif t == "scatter":    _scatter(slide, df)
        elif t == "grouped_time": _grouped_time(slide, df)
    except Exception as e:
        st.warning(f"Could not render slide: {e}")


def _kpi(slide, df, az):
    cols = slide["cols"]
    if not cols:
        st.info("No numeric columns detected.")
        return

    # KPI metric cards
    kcols = st.columns(len(cols))
    for i, col in enumerate(cols):
        s = df[col].dropna()
        total = s.sum()
        val = total if total > s.mean() * len(s) * 0.9 else s.mean()
        # Half-period delta
        delta = None
        if len(s) >= 10:
            h = len(s) // 2
            old, new = s.iloc[:h].mean(), s.iloc[h:].mean()
            if old != 0:
                delta = (new - old) / abs(old) * 100
        with kcols[i]:
            d_str = (f"+{delta:.1f}%" if delta and delta >= 0 else f"{delta:.1f}%") if delta is not None else None
            st.metric(col, fmt_num(val), delta=d_str)

    st.divider()

    # Overview bar chart
    means = {c: df[c].dropna().mean() for c in cols}
    fig = go.Figure()
    for i, (c, v) in enumerate(means.items()):
        fig.add_trace(go.Bar(name=c, x=[c], y=[v], marker_color=COLORS[i % len(COLORS)], showlegend=False))
    fig.update_layout(template=TEMPLATE, height=340, title="Mean Values — Signal Columns", yaxis_title="Value")
    st.plotly_chart(fig, use_container_width=True)

    # Insights
    for col in cols[:3]:
        for ins in az.insights(col):
            st.markdown(f'<div class="insight-box">📌 <b>{col}</b>: {ins}</div>', unsafe_allow_html=True)


def _timeseries(slide, df):
    date_col = slide["date_col"]
    val_cols = slide["value_cols"]

    plot = df.copy()
    plot[date_col] = pd.to_datetime(plot[date_col], errors="coerce")
    plot = plot.dropna(subset=[date_col]).sort_values(date_col)

    fig = go.Figure()
    for i, col in enumerate(val_cols):
        sub = plot.dropna(subset=[col])
        color = COLORS[i % len(COLORS)]
        fig.add_trace(go.Scatter(x=sub[date_col], y=sub[col], name=col,
                                 mode="lines+markers", line=dict(color=color, width=2.5),
                                 marker=dict(size=4)))
        # Numpy trendline
        if len(sub) >= 6:
            xn = np.arange(len(sub))
            z = np.polyfit(xn, sub[col].values, 1)
            trend_y = np.polyval(z, xn)
            fig.add_trace(go.Scatter(x=sub[date_col], y=trend_y, name=f"{col} trend",
                                     mode="lines", line=dict(color=color, dash="dash", width=1.5),
                                     opacity=0.5, showlegend=False))

    fig.update_layout(template=TEMPLATE, height=480, hovermode="x unified",
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                      xaxis_title=date_col)
    st.plotly_chart(fig, use_container_width=True)


def _bar(slide, df, az):
    cat, val = slide["cat"], slide["val"]
    agg = df.groupby(cat)[val].agg(["mean", "sum", "count"]).reset_index()
    agg.columns = [cat, "Mean", "Total", "Count"]
    agg = agg.nlargest(20, "Mean")

    fig = px.bar(agg, x=cat, y="Mean", color="Mean",
                 color_continuous_scale="Blues", template=TEMPLATE, height=460,
                 labels={"Mean": f"Avg {val}"}, text_auto=".2s")
    fig.update_traces(textposition="outside")
    fig.update_layout(showlegend=False, xaxis_tickangle=-30, coloraxis_showscale=False)
    st.plotly_chart(fig, use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown(f'<div class="insight-box">🏆 Leader: <b>{agg.iloc[0][cat]}</b> — {fmt_num(agg.iloc[0]["Mean"])}</div>', unsafe_allow_html=True)
    with c2:
        if len(agg) > 1:
            st.markdown(f'<div class="insight-box">📉 Lowest: <b>{agg.iloc[-1][cat]}</b> — {fmt_num(agg.iloc[-1]["Mean"])}</div>', unsafe_allow_html=True)

    for ins in az.insights(val):
        st.markdown(f'<div class="insight-box">📊 {val}: {ins}</div>', unsafe_allow_html=True)


def _dist(slide, df):
    cols = slide["cols"]
    n = len(cols)
    if n == 0: return

    rows = (n + 1) // 2
    fig = make_subplots(rows=rows, cols=2, subplot_titles=cols)
    for i, col in enumerate(cols):
        r, c = i // 2 + 1, i % 2 + 1
        data = df[col].dropna()
        fig.add_trace(go.Histogram(x=data, name=col, showlegend=False,
                                   marker_color=COLORS[i % len(COLORS)], opacity=0.82), row=r, col=c)
        # Add mean line via shape
        mean_v = data.mean()
        fig.add_vline(x=mean_v, line=dict(color="red", dash="dash", width=1.5),
                      row=r, col=c, annotation_text=f"μ={fmt_num(mean_v)}", annotation_font_size=10)

    fig.update_layout(template=TEMPLATE, height=480, title_text="Value Distributions")
    st.plotly_chart(fig, use_container_width=True)


def _heatmap(slide, df):
    cols = slide["cols"]
    corr = df[cols].dropna().corr()

    fig = px.imshow(corr, color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                    template=TEMPLATE, height=500, text_auto=".2f",
                    title="Correlation Heatmap — Key Metrics")
    fig.update_coloraxes(colorbar_title="r")
    st.plotly_chart(fig, use_container_width=True)

    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            c = corr.iloc[i, j]
            if abs(c) > 0.55:
                dir_ = "positively" if c > 0 else "negatively"
                strength = "strongly" if abs(c) > 0.75 else "moderately"
                st.markdown(
                    f'<div class="insight-box">🔗 <b>{cols[i]}</b> & <b>{cols[j]}</b> are '
                    f'{strength} {dir_} correlated (r={c:.2f})</div>',
                    unsafe_allow_html=True)


def _topbottom(slide, df):
    cat, val = slide["cat"], slide["val"]
    agg = df.groupby(cat)[val].mean().reset_index().sort_values(val, ascending=False)
    n = min(8, max(3, len(agg) // 3))
    top = agg.head(n)
    bot = agg.tail(n).sort_values(val)

    fig = go.Figure()
    fig.add_trace(go.Bar(x=top[cat], y=top[val], name="Top", marker_color="#22c55e", text=top[val].map(fmt_num), textposition="outside"))
    fig.add_trace(go.Bar(x=bot[cat], y=bot[val], name="Bottom", marker_color="#ef4444", text=bot[val].map(fmt_num), textposition="outside"))
    fig.update_layout(template=TEMPLATE, height=460, barmode="group",
                      xaxis_tickangle=-30, yaxis_title=f"Avg {val}",
                      legend=dict(orientation="h", yanchor="bottom", y=1.02))
    st.plotly_chart(fig, use_container_width=True)

    gap = top.iloc[0][val] - bot.iloc[-1][val]
    st.markdown(
        f'<div class="insight-box">📐 Gap between best and worst: <b>{fmt_num(gap)}</b> '
        f'({abs(gap/bot.iloc[-1][val]*100):.0f}% difference)</div>' if bot.iloc[-1][val] != 0 else
        f'<div class="insight-box">📐 Gap between best and worst: <b>{fmt_num(gap)}</b></div>',
        unsafe_allow_html=True)


def _scatter(slide, df):
    x_col, y_col, color_col = slide["x"], slide["y"], slide.get("color")
    extra = [color_col] if color_col and color_col in df.columns else []
    sub = df[[x_col, y_col] + extra].dropna()

    kwargs = dict(x=x_col, y=y_col, template=TEMPLATE, height=480, opacity=0.65)
    if color_col and color_col in df.columns and sub[color_col].nunique() <= 18:
        kwargs["color"] = color_col
        kwargs["color_discrete_sequence"] = COLORS

    fig = px.scatter(sub, **kwargs)

    # Numpy trendline
    xv, yv = sub[x_col].values, sub[y_col].values
    z = np.polyfit(xv, yv, 1)
    x_trend = np.linspace(xv.min(), xv.max(), 100)
    fig.add_trace(go.Scatter(x=x_trend, y=np.polyval(z, x_trend), mode="lines",
                             line=dict(color="red", dash="dash", width=2), name="Trend", showlegend=True))
    fig.update_layout(legend=dict(orientation="h", yanchor="bottom", y=1.02))
    st.plotly_chart(fig, use_container_width=True)

    r = np.corrcoef(xv, yv)[0, 1]
    strength = "strong" if abs(r) > 0.7 else "moderate" if abs(r) > 0.4 else "weak"
    direction = "positive" if r > 0 else "negative"
    st.markdown(
        f'<div class="insight-box">📊 <b>{x_col}</b> & <b>{y_col}</b> show a '
        f'<b>{strength} {direction} relationship</b> (r = {r:.2f})</div>',
        unsafe_allow_html=True)


def _grouped_time(slide, df):
    date_col, val, cat = slide["date_col"], slide["val"], slide["cat"]
    plot = df.copy()
    plot[date_col] = pd.to_datetime(plot[date_col], errors="coerce")
    plot = plot.dropna(subset=[date_col, val, cat]).sort_values(date_col)
    top_cats = plot.groupby(cat)[val].mean().nlargest(6).index
    plot = plot[plot[cat].isin(top_cats)]

    fig = px.line(plot, x=date_col, y=val, color=cat,
                  template=TEMPLATE, height=460,
                  color_discrete_sequence=COLORS,
                  markers=True)
    fig.update_layout(legend=dict(orientation="h", yanchor="bottom", y=1.02))
    st.plotly_chart(fig, use_container_width=True)


# ──────────────────────────────────────────────────────────────────────────────
# Main app
# ──────────────────────────────────────────────────────────────────────────────

def main():
    st.markdown('<div class="main-title">📊 Excel Presentation Player</div>', unsafe_allow_html=True)

    with st.sidebar:
        st.markdown("### 📁 Upload File")
        uploaded = st.file_uploader(
            "Drop any Excel or CSV file",
            type=["xlsx", "xls", "xlsm", "xlsb", "csv"],
            help="Supports all Excel formats and CSV",
        )

    if not uploaded:
        st.markdown("""
        <br>
        <div style="text-align:center; color:#555; max-width:600px; margin:auto;">
        <h3>How it works</h3>
        <p>Upload <b>any Excel or CSV file</b> — the player automatically:</p>
        <ul style="text-align:left; display:inline-block;">
          <li>🔍 Detects the most informative columns (signal extraction)</li>
          <li>🚫 Ignores near-constant, empty, or low-value data (noise removal)</li>
          <li>📈 Picks the right chart type for each pattern</li>
          <li>💡 Generates written insights per slide</li>
          <li>▶️ Plays as a navigable presentation</li>
        </ul>
        </div>
        """, unsafe_allow_html=True)
        return

    # Read file bytes once, store in session
    if "file_bytes" not in st.session_state or st.session_state.get("file_name") != uploaded.name:
        st.session_state.file_bytes = uploaded.read()
        st.session_state.file_name = uploaded.name
        st.session_state.slide_idx = 0
        st.session_state.sheets = None
        st.session_state.df = None

    import io

    file_bytes = st.session_state.file_bytes
    filename = uploaded.name

    # Sheet selection
    if not filename.lower().endswith(".csv"):
        if st.session_state.sheets is None:
            xf = pd.ExcelFile(io.BytesIO(file_bytes))
            st.session_state.sheets = xf.sheet_names

        with st.sidebar:
            sheet = st.selectbox("Sheet", st.session_state.sheets)

        if st.session_state.get("active_sheet") != sheet or st.session_state.df is None:
            df_raw = pd.read_excel(io.BytesIO(file_bytes), sheet_name=sheet)
            st.session_state.df = clean_df(df_raw)
            st.session_state.active_sheet = sheet
            st.session_state.slide_idx = 0
    else:
        if st.session_state.df is None:
            df_raw = pd.read_csv(io.BytesIO(file_bytes), thousands=",", encoding_errors="replace")
            st.session_state.df = clean_df(df_raw)
        sheet = "Data"

    df = st.session_state.df
    az = Analyzer(df)

    with st.sidebar:
        st.divider()
        st.markdown(f"**Rows:** {len(df):,} &nbsp; **Cols:** {len(df.columns)}")
        st.markdown(f"**Numeric:** {len(az.numeric_cols)} &nbsp; **Text:** {len(az.categorical_cols)}")
        if az.date_cols:
            st.markdown(f"**Dates:** {', '.join(az.date_cols[:2])}")
        st.divider()

        st.markdown("### 🎛️ Presentation")
        auto_play = st.toggle("Auto-play", value=False)
        speed = st.slider("Seconds per slide", 3, 20, 7, disabled=not auto_play)

        with st.expander("Data preview"):
            st.dataframe(df.head(10), use_container_width=True)

    # Build slides
    slides = build_slides(df, az, filename)
    if not slides:
        st.warning("No chart-able data patterns found in this sheet.")
        return

    total = len(slides)
    idx = st.session_state.slide_idx

    # Progress bar
    st.progress((idx + 1) / total)

    # Navigation row
    col_prev, col_title, col_next = st.columns([1, 5, 1])
    with col_prev:
        if st.button("◀", disabled=idx == 0, use_container_width=True):
            st.session_state.slide_idx = max(0, idx - 1)
            st.rerun()
    with col_title:
        st.markdown(f'<div class="slide-title">{slides[idx]["title"]}</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="slide-counter">Slide {idx + 1} / {total}</div>', unsafe_allow_html=True)
    with col_next:
        if st.button("▶", disabled=idx == total - 1, use_container_width=True):
            st.session_state.slide_idx = min(total - 1, idx + 1)
            st.rerun()

    st.divider()
    render_slide(slides[idx], df, az)

    # Slide navigator in sidebar
    with st.sidebar:
        st.markdown("### 📑 Jump to slide")
        for i, s in enumerate(slides):
            label = f"{'→ ' if i == idx else '   '}{i+1}. {s['title']}"
            if st.button(label, key=f"nav_{i}", use_container_width=True):
                st.session_state.slide_idx = i
                st.rerun()

    # Auto-play
    if auto_play:
        import time
        time.sleep(speed)
        st.session_state.slide_idx = (idx + 1) % total
        st.rerun()


if __name__ == "__main__":
    main()
