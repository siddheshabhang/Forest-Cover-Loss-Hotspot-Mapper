"""
Forest Cover Loss Hotspot Mapper - Streamlit + geemap dashboard
Kodagu district, Karnataka (Western Ghats)

Run with:  streamlit run app.py
"""

from __future__ import annotations

import os
from datetime import datetime

# Must be set BEFORE importing geemap: selects the folium backend in geemap/__init__.py.
# Without it, geemap star-imports its ipyleaflet module, which shadows the
# `geemap.basemaps` sub-module and breaks `import geemap.foliumap`.
os.environ.setdefault("USE_FOLIUM", "1")

import ee  # noqa: E402
import folium  # noqa: E402
import folium.plugins  # noqa: E402
import geemap.foliumap as geemap  # noqa: E402
import plotly.express as px
import streamlit as st

from src.gee_pipeline import (
    BASELINE_YEAR,
    DNDVI_VIS,
    EVIDENCE_CLASSES,
    INITIAL_DROP_YEAR,
    MODERATE_THRESHOLD,
    NDVI_VIS,
    PERSISTENCE_YEAR,
    STRICT_THRESHOLD,
    EEInitializationError,
    build_analysis,
    generate_validation_samples,
    get_layer_tile_urls,
    initialize_ee,
    summarize_analysis,
)
from src.utils import (
    build_decision_funnel,
    build_threshold_comparison,
    evidence_class_areas,
    format_ha,
    percent_affected,
    summarize_validation_df,
    threshold_key,
    validation_df_to_csv_bytes,
    validation_df_to_kml,
)

# --------------------------------------------------------------------------- #
# Page config & constants
# --------------------------------------------------------------------------- #
st.set_page_config(
    page_title="Forest Cover Loss Hotspot Mapper",
    page_icon="🌳",
    layout="wide",
    initial_sidebar_state="expanded",
)

KODAGU_CENTER = [12.42, 75.74]
THRESHOLD_OPTIONS = {
    f"Moderate Threshold (ΔNDVI ≥ {MODERATE_THRESHOLD:.2f})": MODERATE_THRESHOLD,
    f"Strict Threshold (ΔNDVI ≥ {STRICT_THRESHOLD:.2f})": STRICT_THRESHOLD,
}
THRESHOLD_SHORT_LABELS = {
    threshold_key(MODERATE_THRESHOLD): f"Moderate (≥ {MODERATE_THRESHOLD:.2f})",
    threshold_key(STRICT_THRESHOLD): f"Strict (≥ {STRICT_THRESHOLD:.2f})",
}
EE_ATTRIBUTION = "Google Earth Engine | Copernicus Sentinel-2 | ESA WorldCover | FAO GAUL"
N_PER_CLASS = 25

# --------------------------------------------------------------------------- #
# Session state
#   results    -> client-side summary + tile URLs (pure data, no EE calls needed)
#   products   -> lazy ee objects reused for on-demand validation sampling
#   validation -> {threshold_key: DataFrame}
# --------------------------------------------------------------------------- #
for key, default in (("results", None), ("products", None), ("validation", {})):
    st.session_state.setdefault(key, default)


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.header("⚙️ Analysis Settings")

    project_id = st.text_input(
        "Google Cloud Project ID",
        value=os.getenv("EE_PROJECT_ID", ""),
        placeholder="e.g. my-ee-project-123",
        help="A Google Cloud project registered for Earth Engine access.",
    ).strip()

    threshold_label = st.radio(
        "Change-detection threshold",
        options=list(THRESHOLD_OPTIONS.keys()),
        index=0,
        help=(
            "A pixel is flagged when 2021 tree cover shows an NDVI drop of at least T "
            "in BOTH 2024 and 2025 relative to 2021."
        ),
    )
    threshold = THRESHOLD_OPTIONS[threshold_label]
    tkey = threshold_key(threshold)

    st.subheader("Optional layers")
    show_2024 = st.checkbox(f"{INITIAL_DROP_YEAR} Intermediate RGB", value=False)
    show_tree_mask = st.checkbox(f"{BASELINE_YEAR} Baseline Tree Cover Mask", value=False)

    run_clicked = st.button("🚀 Run / Refresh Analysis", type="primary", width="stretch")

    st.caption(
        "Both thresholds and all map tiles are computed in a single run, so switching "
        "thresholds or layers re-draws instantly without new Earth Engine requests."
    )


# --------------------------------------------------------------------------- #
# Header
# --------------------------------------------------------------------------- #
st.title("🌳 Forest Cover Loss Hotspot Mapper")
st.markdown(
    f"**Kodagu district, Karnataka (Western Ghats)** · Sentinel-2 dry-season (Jan–Mar) "
    f"median composites · Persistent NDVI loss in {BASELINE_YEAR} tree cover, confirmed in "
    f"**{INITIAL_DROP_YEAR}** and **{PERSISTENCE_YEAR}**."
)


# --------------------------------------------------------------------------- #
# Run analysis (only on button click)
# --------------------------------------------------------------------------- #
def run_full_analysis(pid: str) -> None:
    """Initialise EE, compute areas for both thresholds and pre-fetch every tile URL."""
    status = st.status("Running Earth Engine analysis…", expanded=True)
    try:
        status.write("🔐 Initialising Earth Engine…")
        initialize_ee(pid)

        status.write("🛰️ Building Sentinel-2 composites, WorldCover mask and hotspot layers…")
        products = build_analysis((MODERATE_THRESHOLD, STRICT_THRESHOLD))

        status.write("📐 Computing tree-cover and loss areas (30 m)… this can take a minute.")
        summary = summarize_analysis(products)

        status.write("🗺️ Generating map tiles…")
        tile_urls = get_layer_tile_urls(products)
    except EEInitializationError as exc:
        status.update(label="Earth Engine initialisation failed", state="error", expanded=True)
        st.error(str(exc))
        return
    except ee.EEException as exc:
        status.update(label="Earth Engine computation failed", state="error", expanded=True)
        st.error(f"Earth Engine error: {exc}")
        return
    except Exception as exc:  # noqa: BLE001 - surface anything unexpected to the user
        status.update(label="Unexpected error", state="error", expanded=True)
        st.exception(exc)
        return

    st.session_state.results = {
        "project_id": pid,
        "summary": summary,
        "tile_urls": tile_urls,
        "run_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    st.session_state.products = products
    st.session_state.validation = {}  # invalidate samples from a previous run
    status.update(label="Analysis complete ✅", state="complete", expanded=False)


if run_clicked:
    if not project_id:
        st.sidebar.error("Please enter your Google Cloud Project ID first.")
    else:
        run_full_analysis(project_id)

results = st.session_state.results

if results is None:
    st.info(
        "👈 Enter your **Google Cloud Project ID** in the sidebar and click "
        "**Run / Refresh Analysis** to start."
    )
    with st.expander("How the method works", expanded=True):
        st.markdown(
            f"""
1. **ROI** – Kodagu district from FAO GAUL 2015 (level 2).
2. **Imagery** – Sentinel-2 SR Harmonized, Jan 1 – Mar 31 of {BASELINE_YEAR}, {INITIAL_DROP_YEAR}, {PERSISTENCE_YEAR};
   scenes with `CLOUDY_PIXEL_PERCENTAGE < 25`; SCL classes 3, 8, 9, 10 masked; median composite.
3. **Baseline forest** – ESA WorldCover v200 (2021), class 10 (tree cover).
4. **Persistent loss** – `NDVI₂₀₂₁ − NDVI₂₀₂₄ ≥ T` **and** `NDVI₂₀₂₁ − NDVI₂₀₂₅ ≥ T` inside baseline forest,
   with T = {MODERATE_THRESHOLD} (moderate) or {STRICT_THRESHOLD} (strict).
5. **Noise filter** – `connectedPixelCount(10) ≥ 5` removes isolated speckle.
6. **Validation** – stratified random points (hotspot vs. stable forest) for Google Earth Pro spot checks.

After a run, the **Map view** selector lets you follow the reasoning step by step:
① true-colour imagery → ② greenness (NDVI) per year → ③ greenness drop (ΔNDVI) for 2021→2024 and 2021→2025
→ ④ the decision for every candidate pixel (flagged, recovered, unconfirmed, or removed as speckle).
"""
        )
    st.stop()

if project_id and project_id != results["project_id"]:
    st.warning(
        f"Showing results for project `{results['project_id']}`. "
        "Click **Run / Refresh Analysis** to recompute with the new project ID."
    )

summary = results["summary"]
tile_urls = results["tile_urls"]
baseline_ha = summary["tree_cover_ha"]
loss_ha = summary["loss_ha"].get(tkey, 0.0)
pct = percent_affected(loss_ha, baseline_ha)


# --------------------------------------------------------------------------- #
# KPI row
# --------------------------------------------------------------------------- #
k1, k2, k3 = st.columns(3)
k1.metric(f"{BASELINE_YEAR} Baseline Tree Cover", format_ha(baseline_ha, 0))
k2.metric(
    "Suspected Forest Loss",
    format_ha(loss_ha, 1),
    help=f"Persistent loss with ΔNDVI ≥ {threshold:.2f} in both {INITIAL_DROP_YEAR} and {PERSISTENCE_YEAR}.",
)
k3.metric("Forest Affected", f"{pct:.2f} %")

counts = summary.get("scene_counts", {})
st.caption(
    f"Threshold: **{threshold_label}** · Sentinel-2 scenes used (cloud < 25 %): "
    + " · ".join(f"{y}: {counts.get(str(y), '–')}" for y in (BASELINE_YEAR, INITIAL_DROP_YEAR, PERSISTENCE_YEAR))
    + f" · Last run: {results['run_at']} (project `{results['project_id']}`)"
)


# --------------------------------------------------------------------------- #
# Map (rebuilt from cached tile URLs -> no Earth Engine calls here)
# --------------------------------------------------------------------------- #
B, I, P = str(BASELINE_YEAR), str(INITIAL_DROP_YEAR), str(PERSISTENCE_YEAR)

MAP_VIEWS = {
    "rgb": "① True colour",
    "ndvi": "② Greenness (NDVI)",
    "dndvi": "③ Greenness drop (ΔNDVI)",
    "evidence": "④ Decision: why flagged?",
}
VIEW_HELP = {
    "rgb": (
        f"**What the satellite saw.** Left = Jan–Mar {B}, right = Jan–Mar {P}. Drag the slider: "
        "cleared patches are dark green on the left and brown/bright on the right. "
        "🟥 Red = final flagged hotspots."
    ),
    "ndvi": (
        "**Step 1 – greenness score per pixel**, NDVI = (NIR − Red) / (NIR + Red). Dense canopy ≈ 0.7–0.9 "
        f"(dark green); bare or cleared ground ≈ 0.1–0.4 (red/orange). Compare the same spot on both sides. "
        f"The {I} NDVI layer can be switched on from the layer control (top-right)."
    ),
    "dndvi": (
        f"**Step 2 – how much greenness was lost since {B}** (inside {B} tree cover only). "
        f"Left = {B}→{I}, right = {B}→{P}. A pixel is a candidate only if it reaches the threshold "
        "(dashed line in the legend: orange/red) on **both** sides of the slider. Green = greener than in 2021."
    ),
    "evidence": (
        "**Step 3 – the decision.** Every forest pixel that crossed the threshold in at least one year, coloured "
        "by which rule it passed or failed. Only 🟥 red pixels are counted as suspected loss."
    ),
}

has_evidence = "evidence" in tile_urls and "dndvi" in tile_urls and "funnel" in summary
if not has_evidence:
    st.warning("These results come from an older version of the app. Click **Run / Refresh Analysis** "
               "to compute the greenness and decision layers.")


def ee_tile_layer(url: str, name: str, *, opacity: float = 1.0, control: bool = True,
                  show: bool = True) -> folium.TileLayer:
    return folium.TileLayer(
        tiles=url,
        attr=EE_ATTRIBUTION,
        name=name,
        overlay=True,
        control=control,
        show=show,
        opacity=opacity,
        max_zoom=22,
    )


def build_map(urls: dict, bounds: list, tkey_: str, view: str, show_2024_: bool, show_tree_: bool) -> geemap.Map:
    """Swipe map whose left/right layers depend on the selected evidence view."""
    m = geemap.Map(center=KODAGU_CENTER, zoom=10, ee_initialize=False, basemap="OpenStreetMap")

    if view == "ndvi":
        left_url, right_url = urls["ndvi"][B], urls["ndvi"][P]
        names = (f"{B} NDVI", f"{P} NDVI")
        labels = (f"{B} Greenness (NDVI)", f"{P} Greenness (NDVI)")
    elif view == "dndvi":
        left_url, right_url = urls["dndvi"][I], urls["dndvi"][P]
        names = (f"ΔNDVI {B}→{I}", f"ΔNDVI {B}→{P}")
        labels = (f"Drop {B} → {I}", f"Drop {B} → {P}")
    else:  # "rgb" and "evidence" use true-colour imagery as the backdrop
        left_url, right_url = urls["rgb"][B], urls["rgb"][P]
        names = (f"{B} Baseline RGB", f"{P} Follow-Up RGB")
        labels = (f"{B} Baseline (Jan–Mar)", f"{P} Follow-Up (Jan–Mar)")

    left = ee_tile_layer(left_url, names[0], control=False)
    right = ee_tile_layer(right_url, names[1], control=False)
    try:
        m.split_map(left_layer=left, right_layer=right, left_label=labels[0], right_label=labels[1])
    except Exception:  # noqa: BLE001 - fall back to the raw folium plugin
        left.add_to(m)
        right.add_to(m)
        folium.plugins.SideBySideLayers(layer_left=left, layer_right=right).add_to(m)

    # Intermediate year (overlays both sides of the swipe)
    if view == "ndvi":
        ee_tile_layer(urls["ndvi"][I], f"{I} NDVI (intermediate)", show=False).add_to(m)
    elif view in ("rgb", "evidence") and show_2024_:
        ee_tile_layer(urls["rgb"][I], f"{I} Intermediate RGB").add_to(m)

    if show_tree_:
        ee_tile_layer(urls["tree_mask"], f"{B} Baseline Tree Cover", opacity=0.45).add_to(m)

    if view == "evidence":
        ee_tile_layer(urls["evidence"][tkey_], f"Decision classes (ΔNDVI ≥ {tkey_})").add_to(m)
    else:
        # Red hotspots clash with the red end of the NDVI/ΔNDVI ramps -> off by default there.
        ee_tile_layer(urls["hotspots"][tkey_], f"Persistent Loss Hotspots (ΔNDVI ≥ {tkey_})",
                      show=(view == "rgb")).add_to(m)
    ee_tile_layer(urls["boundary"], "Kodagu District Boundary").add_to(m)

    if bounds:
        m.fit_bounds(bounds)
    return m


def render_map(m: geemap.Map, height: int = 620) -> None:
    """Render a geemap folium map. Prefer ``st.iframe`` (newer Streamlit), which replaces
    the deprecated ``components.html`` used by ``Map.to_streamlit``."""
    if hasattr(st, "iframe"):
        m.add_layer_control()
        # HTML is generated locally by folium from trusted tile URLs (no user input).
        st.iframe(m.to_html(), height=height)
    else:
        m.to_streamlit(height=height)


def gradient_legend(title: str, vis: dict, ticks: list[float], markers: list[tuple[float, str]] = ()) -> str:
    """HTML colour-bar legend with tick labels and optional dashed threshold markers."""
    vmin, vmax = vis["min"], vis["max"]
    stops = ", ".join(f"#{c}" for c in vis["palette"])

    def pos(v: float) -> float:
        return max(0.0, min(100.0, 100.0 * (v - vmin) / (vmax - vmin)))

    tick_html = "".join(
        f'<span style="position:absolute;left:{pos(v):.1f}%;transform:translateX(-50%);">{v:g}</span>'
        for v in ticks
    )
    marker_html = "".join(
        f'<div style="position:absolute;left:{pos(v):.1f}%;top:-6px;height:30px;border-left:2px dashed #111;"></div>'
        f'<span style="position:absolute;left:{pos(v):.1f}%;top:-24px;transform:translateX(-50%);'
        f'font-weight:600;white-space:nowrap;">{label}</span>'
        for v, label in markers
    )
    return (
        f'<div style="font-size:0.82rem;margin:2px 0 8px 0;max-width:640px;">'
        f'<div style="font-weight:600;margin-bottom:{26 if markers else 4}px;">{title}</div>'
        f'<div style="position:relative;">'
        f'<div style="height:16px;border-radius:4px;background:linear-gradient(to right, {stops});'
        f'border:1px solid #999;"></div>{marker_html}'
        f'<div style="position:relative;height:18px;margin-top:2px;">{tick_html}</div></div></div>'
    )


def evidence_legend(class_areas: dict[int, float] | None) -> str:
    rows = []
    for cls, meta in EVIDENCE_CLASSES.items():
        area = "" if class_areas is None else f"<td style='text-align:right;padding:2px 10px;white-space:nowrap;'>{format_ha(class_areas.get(cls, 0.0), 1)}</td>"
        rows.append(
            f"<tr><td style='padding:2px 6px;'><span style='display:inline-block;width:14px;height:14px;"
            f"background:#{meta['color']};border:1px solid #555;border-radius:2px;'></span></td>"
            f"<td style='padding:2px 6px;font-weight:600;white-space:nowrap;'>{meta['label']}</td>{area}"
            f"<td style='padding:2px 6px;color:#555;'>{meta['meaning']}</td></tr>"
        )
    return f"<table style='font-size:0.82rem;border-collapse:collapse;'>{''.join(rows)}</table>"


view_keys = list(MAP_VIEWS) if has_evidence else ["rgb"]
view = st.radio(
    "Map view",
    options=view_keys,
    format_func=MAP_VIEWS.get,
    horizontal=True,
    key="map_view",
    help="Walk through the views ①→④ to see why each pixel was (or wasn't) flagged.",
)

st.subheader("🗺️ " + MAP_VIEWS[view].split(" ", 1)[1] + " — drag the slider to compare")
st.markdown(VIEW_HELP[view] + f" · Current threshold **T = {threshold:.2f}**.")

funnel_t = summary.get("funnel", {}).get(tkey)
if view == "ndvi":
    st.markdown(gradient_legend("NDVI (greenness)", NDVI_VIS, [0, 0.2, 0.4, 0.6, 0.8]), unsafe_allow_html=True)
elif view == "dndvi":
    st.markdown(
        gradient_legend(
            f"ΔNDVI = NDVI {B} − NDVI year  (positive = greenness lost)",
            DNDVI_VIS,
            [-0.3, -0.1, 0, 0.1, 0.3, 0.5],
            markers=[(threshold, f"T = {threshold:.2f}")],
        ),
        unsafe_allow_html=True,
    )
elif view == "evidence":
    st.markdown(evidence_legend(evidence_class_areas(funnel_t) if funnel_t else None), unsafe_allow_html=True)

st.caption(
    "🟨 Yellow = Kodagu boundary. Zoom in for full 10 m detail; at coarse zooms Earth Engine computes on "
    "aggregated pixels. Extra layers can be toggled in the layer control (top-right)."
    + (f" The {I} layer overlays both sides of the slider." if show_2024 and view in ("rgb", "evidence") else "")
)
render_map(build_map(tile_urls, summary.get("bounds"), tkey, view, show_2024, show_tree_mask), height=620)


# --------------------------------------------------------------------------- #
# Decision funnel: how many hectares survive each rule
# --------------------------------------------------------------------------- #
if funnel_t:
    st.subheader("🔎 Why were these pixels flagged? — rule by rule")
    f_left, f_right = st.columns([3, 2], gap="large")
    funnel_df = build_decision_funnel(funnel_t, threshold, (BASELINE_YEAR, INITIAL_DROP_YEAR, PERSISTENCE_YEAR))
    with f_left:
        use_log = bool((funnel_df["Area (ha)"] > 0).all())  # log axis can't show 0 ha
        funnel_fig = px.bar(
            funnel_df,
            x="Area (ha)",
            y="Stage",
            orientation="h",
            log_x=use_log,
            color="Stage",
            color_discrete_sequence=["#1a9850", "#fdae61", "#f46d43", "#d7191c"],
            text=[f"{a:,.1f} ha ({p:.2f} %)" for a, p in zip(funnel_df["Area (ha)"], funnel_df["% of forest"])],
            hover_data={"Rule": True, "Stage": False, "% of forest": ":.3f"},
        )
        funnel_fig.update_traces(textposition="outside", cliponaxis=False)
        funnel_fig.update_layout(
            showlegend=False,
            height=320,
            margin=dict(t=10, b=10, l=10, r=90),
            yaxis=dict(categoryorder="array", categoryarray=list(funnel_df["Stage"])[::-1], title=""),
            xaxis_title="Area (ha, log scale)" if use_log else "Area (ha)",
        )
        st.plotly_chart(funnel_fig, width="stretch")
    with f_right:
        st.markdown(
            f"Each bar keeps only the pixels that pass **one more rule** (T = {threshold:.2f}):"
        )
        st.dataframe(funnel_df[["Stage", "Rule", "Area (ha)"]], hide_index=True, width="stretch")
        rejected = evidence_class_areas(funnel_t)
        st.caption(
            f"Rejected along the way: {format_ha(rejected[1])} recovered by {P} (temporary dip), "
            f"{format_ha(rejected[2])} dropped only in {P} (unconfirmed), "
            f"{format_ha(rejected[3])} removed as isolated speckle. See view ④ for where these are."
        )


# --------------------------------------------------------------------------- #
# Bottom analytics row
# --------------------------------------------------------------------------- #
left_col, right_col = st.columns([3, 2], gap="large")

with left_col:
    st.subheader("📊 Threshold Sensitivity")
    comp_df = build_threshold_comparison(summary["loss_ha"], baseline_ha, THRESHOLD_SHORT_LABELS)
    comp_df["Selected"] = comp_df["ThresholdValue"].map(lambda v: "Selected" if threshold_key(v) == tkey else "Other")
    fig = px.bar(
        comp_df,
        x="Threshold",
        y="Suspected Loss (ha)",
        color="Selected",
        color_discrete_map={"Selected": "#d62728", "Other": "#f4a3a3"},
        text=comp_df["Suspected Loss (ha)"].map(lambda v: f"{v:,.1f} ha"),
        hover_data={"Forest Affected (%)": ":.3f", "Selected": False},
    )
    fig.update_traces(textposition="outside", cliponaxis=False)
    fig.update_layout(
        showlegend=False,
        height=380,
        margin=dict(t=30, b=10, l=10, r=10),
        yaxis_title="Suspected Loss (ha)",
        xaxis_title="ΔNDVI threshold",
    )
    st.plotly_chart(fig, width="stretch")

with right_col:
    st.subheader("📍 Validation Points")
    st.markdown(
        f"Stratified random sample of **{N_PER_CLASS} flagged hotspots** and **{N_PER_CLASS} unflagged "
        f"forest** points for the current threshold (ΔNDVI ≥ {threshold:.2f}). Open in **Google Earth Pro** "
        "and use the historical imagery slider to verify each point."
    )

    if st.button("🎯 Generate Validation Points", width="stretch"):
        products = st.session_state.products
        if products is None:
            st.error("Analysis objects are missing – please click **Run / Refresh Analysis** again.")
        else:
            with st.spinner("Sampling points in Earth Engine…"):
                try:
                    initialize_ee(results["project_id"])
                    df = generate_validation_samples(
                        products.hotspots[tkey], products.tree_mask, products.roi, n_per_class=N_PER_CLASS
                    )
                    st.session_state.validation[tkey] = df
                except (EEInitializationError, ee.EEException) as exc:
                    st.error(f"Could not generate validation points: {exc}")

    val_df = st.session_state.validation.get(tkey)
    if val_df is not None:
        if val_df.empty:
            st.warning("No points could be sampled (no hotspots found at this threshold?).")
        else:
            counts_by_class = summarize_validation_df(val_df)
            st.caption(" · ".join(f"{k}: **{v}**" for k, v in counts_by_class.items()))
            if any(v < N_PER_CLASS for v in counts_by_class.values()):
                st.info("Fewer points than requested in some class – too few eligible pixels at this threshold.")

            st.download_button(
                "⬇️ Download validation_points.csv",
                data=validation_df_to_csv_bytes(val_df),
                file_name="validation_points.csv",
                mime="text/csv",
                on_click="ignore",
                type="primary",
                width="stretch",
            )
            st.download_button(
                "⬇️ Download validation_points.kml (Google Earth Pro)",
                data=validation_df_to_kml(val_df).encode("utf-8"),
                file_name="validation_points.kml",
                mime="application/vnd.google-earth.kml+xml",
                on_click="ignore",
                width="stretch",
            )
            st.dataframe(val_df, hide_index=True, width="stretch", height=240)

st.divider()
st.caption(
    "Method: Sentinel-2 SR Harmonized (SCL cloud/shadow masked) dry-season medians · ESA WorldCover v200 tree "
    "cover (2021) · persistent ΔNDVI loss in both 2024 and 2025 · connected-pixel noise filter · areas via "
    "`ee.Image.pixelArea()` at 30 m. Hotspots are *suspected* loss and require visual validation."
)
