"""
Pure-Python helpers (no Earth Engine dependency) for:

* area bookkeeping / KPI formatting
* converting Earth Engine sample features into a tidy validation DataFrame
* serialising validation points to CSV / KML for Google Earth Pro
"""

from __future__ import annotations

from typing import Any, Iterable, Mapping
from xml.sax.saxutils import escape

import pandas as pd

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #
M2_PER_HA = 10_000.0
HA_PER_KM2 = 100.0

HOTSPOT_CLASS_VALUE = 1
FOREST_CLASS_VALUE = 0

CLASS_LABELS = {
    HOTSPOT_CLASS_VALUE: "Hotspot (Flagged)",
    FOREST_CLASS_VALUE: "Forest (Unflagged)",
}
CLASS_PREFIX = {
    HOTSPOT_CLASS_VALUE: "HS",
    FOREST_CLASS_VALUE: "FC",
}

VALIDATION_COLUMNS = ["Point_ID", "Class", "Latitude", "Longitude"]


# --------------------------------------------------------------------------- #
# Area helpers
# --------------------------------------------------------------------------- #
def safe_float(value: Any, default: float = 0.0) -> float:
    """Coerce an Earth Engine reducer output (may be None) to float."""
    try:
        return float(value) if value is not None else default
    except (TypeError, ValueError):
        return default


def m2_to_ha(area_m2: float) -> float:
    return safe_float(area_m2) / M2_PER_HA


def ha_to_km2(area_ha: float) -> float:
    return safe_float(area_ha) / HA_PER_KM2


def percent_affected(loss_ha: float, baseline_ha: float) -> float:
    """Share of baseline forest flagged as loss, in percent (0 if no baseline)."""
    baseline_ha = safe_float(baseline_ha)
    if baseline_ha <= 0:
        return 0.0
    return 100.0 * safe_float(loss_ha) / baseline_ha


def format_ha(area_ha: float, decimals: int = 1) -> str:
    """Human-readable hectares, e.g. '12,345.6 ha'."""
    return f"{safe_float(area_ha):,.{decimals}f} ha"


def format_pct(pct: float, decimals: int = 2) -> str:
    return f"{safe_float(pct):.{decimals}f} %"


def threshold_key(threshold: float) -> str:
    """Stable string key for a threshold (avoids float-equality issues in dicts)."""
    return f"{float(threshold):.2f}"


def build_threshold_comparison(loss_by_threshold: Mapping[str, float],
                               baseline_ha: float,
                               labels: Mapping[str, str] | None = None) -> pd.DataFrame:
    """
    Tidy table used by the threshold-comparison bar chart.

    Parameters
    ----------
    loss_by_threshold : {"0.15": ha, "0.25": ha, ...}
    baseline_ha       : 2021 baseline tree-cover area (ha)
    labels            : optional pretty label per threshold key
    """
    rows = []
    for key, loss in sorted(loss_by_threshold.items(), key=lambda kv: float(kv[0])):
        rows.append(
            {
                "Threshold": (labels or {}).get(key, f"ΔNDVI ≥ {key}"),
                "ThresholdValue": float(key),
                "Suspected Loss (ha)": round(safe_float(loss), 2),
                "Forest Affected (%)": round(percent_affected(loss, baseline_ha), 3),
            }
        )
    return pd.DataFrame(rows)


def build_decision_funnel(funnel: Mapping[str, float], threshold: float,
                          years: tuple[int, int, int] = (2021, 2024, 2025)) -> pd.DataFrame:
    """
    Step-by-step "how many hectares survive each rule" table for one threshold.

    ``funnel`` keys: tree_cover, drop_2024, both_years, final (hectares).
    """
    base, mid, last = years
    tree = safe_float(funnel.get("tree_cover"))
    stages = [
        ("① Baseline forest", f"{base} tree cover (ESA WorldCover)", funnel.get("tree_cover")),
        ("② Dropped by " + str(mid), f"NDVI fell ≥ {threshold:.2f} between {base} and {mid}", funnel.get("drop_2024")),
        ("③ Still dropped in " + str(last), f"…and still ≥ {threshold:.2f} below {base} in {last}", funnel.get("both_years")),
        ("④ Flagged hotspot", "…and in a patch of ≥ 5 connected pixels", funnel.get("final")),
    ]
    return pd.DataFrame(
        [
            {
                "Stage": name,
                "Rule": rule,
                "Area (ha)": round(safe_float(val), 2),
                "% of forest": round(percent_affected(val, tree), 3),
            }
            for name, rule, val in stages
        ]
    )


def evidence_class_areas(funnel: Mapping[str, float]) -> dict[int, float]:
    """
    Area (ha) of each decision class, derived from the funnel stage areas:
    1 = 2024-only drop, 2 = 2025-only drop, 3 = persistent but isolated, 4 = flagged.
    """
    d24 = safe_float(funnel.get("drop_2024"))
    d25 = safe_float(funnel.get("drop_2025"))
    both = safe_float(funnel.get("both_years"))
    final = safe_float(funnel.get("final"))
    return {
        1: max(d24 - both, 0.0),
        2: max(d25 - both, 0.0),
        3: max(both - final, 0.0),
        4: final,
    }


# --------------------------------------------------------------------------- #
# Validation-point helpers
# --------------------------------------------------------------------------- #
def features_to_validation_df(features: Iterable[Mapping[str, Any]],
                              class_property: str = "class",
                              decimals: int = 6) -> pd.DataFrame:
    """
    Convert a GeoJSON-like feature list (``FeatureCollection.getInfo()['features']``)
    into a DataFrame with columns ``Point_ID, Class, Latitude, Longitude``.

    Hotspot points are listed first (HS-01, HS-02, ...), followed by unflagged
    forest control points (FC-01, FC-02, ...).
    """
    records: list[dict[str, Any]] = []
    for feat in features or []:
        geom = feat.get("geometry") or {}
        coords = geom.get("coordinates")
        if geom.get("type") != "Point" or not coords or len(coords) < 2:
            continue
        props = feat.get("properties") or {}
        try:
            cls = int(props.get(class_property))
        except (TypeError, ValueError):
            continue
        if cls not in CLASS_LABELS:
            continue
        lon, lat = float(coords[0]), float(coords[1])
        records.append({"_cls": cls, "Latitude": round(lat, decimals), "Longitude": round(lon, decimals)})

    if not records:
        return pd.DataFrame(columns=VALIDATION_COLUMNS)

    df = pd.DataFrame(records)
    # Hotspots first, then forest controls; stable ordering within class.
    df = df.sort_values(["_cls", "Latitude", "Longitude"], ascending=[False, False, True]).reset_index(drop=True)
    df["_n"] = df.groupby("_cls").cumcount() + 1
    df["Point_ID"] = df.apply(lambda r: f"{CLASS_PREFIX[r['_cls']]}-{int(r['_n']):02d}", axis=1)
    df["Class"] = df["_cls"].map(CLASS_LABELS)
    return df[VALIDATION_COLUMNS]


def summarize_validation_df(df: pd.DataFrame) -> dict[str, int]:
    """Count of points per class label."""
    if df is None or df.empty:
        return {label: 0 for label in CLASS_LABELS.values()}
    counts = df["Class"].value_counts().to_dict()
    return {label: int(counts.get(label, 0)) for label in CLASS_LABELS.values()}


def validation_df_to_csv_bytes(df: pd.DataFrame) -> bytes:
    """CSV bytes ready for ``st.download_button`` (UTF-8, no index)."""
    return df.to_csv(index=False).encode("utf-8")


def validation_df_to_kml(df: pd.DataFrame, document_name: str = "Kodagu validation points") -> str:
    """
    Minimal KML so points open directly in Google Earth Pro, with red pins for
    hotspots and green pins for forest controls. Use the historical-imagery
    slider in Google Earth Pro to compare early-2021 vs. 2024/2025 scenes.
    """
    styles = (
        '<Style id="hotspot"><IconStyle><color>ff0000ff</color>'
        '<Icon><href>http://maps.google.com/mapfiles/kml/paddle/red-circle.png</href></Icon>'
        "</IconStyle></Style>"
        '<Style id="forest"><IconStyle><color>ff00aa00</color>'
        '<Icon><href>http://maps.google.com/mapfiles/kml/paddle/grn-circle.png</href></Icon>'
        "</IconStyle></Style>"
    )
    placemarks = []
    for _, row in df.iterrows():
        style = "hotspot" if str(row["Point_ID"]).startswith(CLASS_PREFIX[HOTSPOT_CLASS_VALUE]) else "forest"
        placemarks.append(
            "<Placemark>"
            f"<name>{escape(str(row['Point_ID']))}</name>"
            f"<description>{escape(str(row['Class']))}</description>"
            f"<styleUrl>#{style}</styleUrl>"
            f"<Point><coordinates>{row['Longitude']},{row['Latitude']},0</coordinates></Point>"
            "</Placemark>"
        )
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<kml xmlns="http://www.opengis.net/kml/2.2"><Document>'
        f"<name>{escape(document_name)}</name>{styles}{''.join(placemarks)}"
        "</Document></kml>"
    )
