"""
Google Earth Engine processing pipeline for the
"Forest Cover Loss Hotspot Mapper" (Kodagu district, Karnataka - Western Ghats).

Workflow
--------
1. Initialise Earth Engine for a Google Cloud project.
2. Load the Kodagu district boundary (FAO GAUL 2015, level 2).
3. Build cloud-masked Sentinel-2 SR dry-season (Jan 1 - Mar 31) median composites
   for 2021 (baseline), 2024 (initial drop) and 2025 (persistence check).
4. Derive a 2021 baseline tree-cover mask from ESA WorldCover v200 (class 10).
5. Flag *persistent* NDVI loss inside baseline forest:
       tree_mask == 1  AND  NDVI21 - NDVI24 >= T  AND  NDVI21 - NDVI25 >= T
   followed by a connected-pixel noise filter.
6. Compute areas (ha), tile URLs for web mapping, and stratified validation points.

All functions build *lazy* server-side ``ee`` objects; only the functions whose
names start with ``get_``/``summarize_``/``generate_`` trigger API round-trips.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Iterable, Mapping

import ee
import pandas as pd

from src.utils import (
    FOREST_CLASS_VALUE,
    HOTSPOT_CLASS_VALUE,
    features_to_validation_df,
    safe_float,
    threshold_key,
)

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
GAUL_LEVEL2 = "FAO/GAUL/2015/level2"
STATE_NAME = "Karnataka"
DISTRICT_NAME = "Kodagu"

S2_COLLECTION = "COPERNICUS/S2_SR_HARMONIZED"
WORLDCOVER = "ESA/WorldCover/v200"  # 2021 epoch
WORLDCOVER_TREE_CLASS = 10

BASELINE_YEAR = 2021
INITIAL_DROP_YEAR = 2024
PERSISTENCE_YEAR = 2025
ANALYSIS_YEARS = (BASELINE_YEAR, INITIAL_DROP_YEAR, PERSISTENCE_YEAR)

# Dry-season window: Jan 1 - Mar 31 (filterDate end is exclusive -> Apr 1).
SEASON_START_MMDD = "01-01"
SEASON_END_MMDD_EXCLUSIVE = "04-01"

MAX_CLOUDY_PIXEL_PERCENTAGE = 25
# Scene Classification Layer classes to drop:
#   3 = cloud shadow, 8 = cloud (medium prob.), 9 = cloud (high prob.), 10 = thin cirrus
SCL_MASK_CLASSES = (3, 8, 9, 10)
S2_REFLECTANCE_SCALE = 10_000

MODERATE_THRESHOLD = 0.15
STRICT_THRESHOLD = 0.25
THRESHOLDS = {"Moderate": MODERATE_THRESHOLD, "Strict": STRICT_THRESHOLD}

# Noise filter: keep only flagged patches with >= 5 connected pixels
# (5 x 10 m x 10 m = 0.05 ha at Sentinel-2 native resolution).
# NOTE: connectedPixelCount is evaluated at the scale of the request, so at
# AREA_SCALE (30 m) the effective minimum patch is ~0.45 ha.
CPC_MAX_SIZE = 10
CPC_MIN_PIXELS = 5

AREA_SCALE = 30
MAX_PIXELS = 1e10
TILE_SCALE = 4  # splits reductions into smaller tiles to avoid memory errors

# Visualisation parameters
RGB_VIS = {"bands": ["B4", "B3", "B2"], "min": 0.0, "max": 0.25, "gamma": 1.2}
TREE_MASK_VIS = {"palette": ["1b7837"]}
HOTSPOT_VIS = {"palette": ["ff0000"]}
BOUNDARY_VIS = {"palette": ["ffff00"]}

# "Show the reasoning" layers ------------------------------------------------
# Greenness: red (bare / sparse) -> yellow -> dark green (dense canopy)
NDVI_PALETTE = ["a50026", "d73027", "f46d43", "fdae61", "fee08b",
                "d9ef8b", "a6d96a", "66bd63", "1a9850", "006837"]
NDVI_VIS = {"min": 0.0, "max": 0.9, "palette": NDVI_PALETTE}

# ΔNDVI = NDVI_2021 - NDVI_year  ->  positive = greenness LOST, negative = GAINED.
# Diverging: green (gain) -> white (no change) -> red (loss). Thresholds 0.15 / 0.25
# fall in the orange / red part of the ramp.
DNDVI_PALETTE = ["1a9641", "a6d96a", "f7f7f7", "fdae61", "d7191c", "67001f"]
DNDVI_VIS = {"min": -0.3, "max": 0.5, "palette": DNDVI_PALETTE}

# Decision ("why was this pixel flagged?") classes inside 2021 tree cover.
# 0 (stable forest: no drop >= T in either year) is left transparent.
EVIDENCE_CLASSES = {
    1: {"label": "Dropped in 2024 only", "color": "74add1",
        "meaning": "NDVI fell ≥ T by 2024 but recovered by 2025 → temporary dip (drought, haze, pruning). NOT flagged."},
    2: {"label": "Dropped in 2025 only", "color": "fdae61",
        "meaning": "NDVI fell ≥ T only in 2025 → new change, not yet confirmed by a second year. NOT flagged."},
    3: {"label": "Persistent, but isolated", "color": "c51b7d",
        "meaning": "Dropped ≥ T in BOTH years, but in a patch of < 5 pixels → removed as speckle/noise. NOT flagged."},
    4: {"label": "Persistent loss hotspot", "color": "ff0000",
        "meaning": "Dropped ≥ T in BOTH 2024 and 2025 and part of a patch of ≥ 5 pixels → FLAGGED."},
}
EVIDENCE_VIS = {"min": 1, "max": 4, "palette": [EVIDENCE_CLASSES[k]["color"] for k in (1, 2, 3, 4)]}


class EEInitializationError(RuntimeError):
    """Raised when Earth Engine cannot be initialised (auth / project issues)."""


# --------------------------------------------------------------------------- #
# 1. Authentication / initialisation
# --------------------------------------------------------------------------- #
def _friendly_init_message(exc: Exception, project_id: str) -> str:
    raw = str(exc)
    low = raw.lower()
    if any(s in low for s in ("authenticate", "credentials", "authorize", "default credentials", "refresh")):
        hint = (
            "Earth Engine credentials were not found or have expired.\n"
            "Run `earthengine authenticate` (or `python -c \"import ee; ee.Authenticate()\"`) "
            "in a terminal, then click **Run / Refresh Analysis** again."
        )
    elif "not been used" in low or "disabled" in low or "service_disabled" in low:
        hint = (
            f"The Earth Engine API is not enabled for project `{project_id}`. Enable it at "
            "https://console.cloud.google.com/apis/library/earthengine.googleapis.com"
        )
    elif "not registered" in low or "permission" in low or "403" in low:
        hint = (
            f"Project `{project_id}` is not registered for Earth Engine, or your account lacks access. "
            "Register it at https://code.earthengine.google.com/register"
        )
    elif "not found" in low or "404" in low:
        hint = f"Google Cloud project `{project_id}` was not found. Check the Project ID (not the project name/number)."
    else:
        hint = "Earth Engine initialisation failed."
    return f"{hint}\n\nOriginal error: {raw}"


def initialize_ee(project_id: str | None = None, authenticate_if_needed: bool = False) -> str:
    """
    Initialise Earth Engine for ``project_id`` and verify the connection.

    Resolution order for the project: explicit argument -> ``EE_PROJECT_ID`` env var.
    If ``EE_SERVICE_ACCOUNT_KEY`` points to a JSON key file, service-account
    credentials are used (handy for headless deployment); otherwise the user's
    stored ``earthengine authenticate`` credentials are used.

    Parameters
    ----------
    project_id : Google Cloud project ID registered for Earth Engine.
    authenticate_if_needed : if True, fall back to the interactive
        ``ee.Authenticate()`` flow when initialisation fails (CLI/notebook use;
        keep False inside Streamlit).

    Returns
    -------
    The project ID that was initialised.

    Raises
    ------
    EEInitializationError with an actionable message.
    """
    project_id = (project_id or os.getenv("EE_PROJECT_ID") or "").strip()
    if not project_id:
        raise EEInitializationError(
            "No Google Cloud Project ID supplied. Enter it in the sidebar "
            "or set the EE_PROJECT_ID environment variable."
        )

    def _init() -> None:
        key_file = os.getenv("EE_SERVICE_ACCOUNT_KEY", "").strip()
        if key_file:
            with open(key_file, "r", encoding="utf-8") as fh:
                email = json.load(fh).get("client_email")
            credentials = ee.ServiceAccountCredentials(email, key_file=key_file)
            ee.Initialize(credentials=credentials, project=project_id)
        else:
            ee.Initialize(project=project_id)
        # Cheap round-trip so auth/project problems surface here, not mid-analysis.
        ee.Number(1).getInfo()

    try:
        _init()
    except Exception as exc:  # noqa: BLE001 - ee raises a variety of exception types
        if not authenticate_if_needed:
            raise EEInitializationError(_friendly_init_message(exc, project_id)) from exc
        try:
            ee.Authenticate()
            _init()
        except Exception as exc2:  # noqa: BLE001
            raise EEInitializationError(_friendly_init_message(exc2, project_id)) from exc2
    return project_id


# --------------------------------------------------------------------------- #
# 2. Region of interest
# --------------------------------------------------------------------------- #
def get_roi() -> ee.FeatureCollection:
    """Kodagu district boundary from FAO GAUL 2015 (level 2)."""
    return (
        ee.FeatureCollection(GAUL_LEVEL2)
        .filter(ee.Filter.eq("ADM1_NAME", STATE_NAME))
        .filter(ee.Filter.eq("ADM2_NAME", DISTRICT_NAME))
    )


def _as_geometry(roi: ee.FeatureCollection | ee.Geometry | ee.Feature) -> ee.Geometry:
    if isinstance(roi, ee.Geometry):
        return roi
    return roi.geometry()


# --------------------------------------------------------------------------- #
# 3. Sentinel-2 composites
# --------------------------------------------------------------------------- #
def mask_s2_clouds(image: ee.Image) -> ee.Image:
    """Mask cloud shadow (3), medium/high cloud (8, 9) and cirrus (10) via the SCL band."""
    scl = image.select("SCL")
    clear = ee.Image.constant(1)
    for cls in SCL_MASK_CLASSES:
        clear = clear.And(scl.neq(cls))
    return image.updateMask(clear)


def _scale_and_add_ndvi(image: ee.Image) -> ee.Image:
    """Scaled RGB reflectance (B4, B3, B2 / 10000) + NDVI = (B8 - B4) / (B8 + B4)."""
    rgb = image.select(["B4", "B3", "B2"]).divide(S2_REFLECTANCE_SCALE)
    ndvi = image.normalizedDifference(["B8", "B4"]).rename("NDVI")
    return rgb.addBands(ndvi)


def get_s2_collection(roi: ee.FeatureCollection, year: int) -> ee.ImageCollection:
    """Filtered (date, bounds, cloud %) Sentinel-2 SR collection for one dry season."""
    return (
        ee.ImageCollection(S2_COLLECTION)
        .filterBounds(_as_geometry(roi))
        .filterDate(f"{year}-{SEASON_START_MMDD}", f"{year}-{SEASON_END_MMDD_EXCLUSIVE}")
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", MAX_CLOUDY_PIXEL_PERCENTAGE))
    )


def make_composite(roi: ee.FeatureCollection, year: int) -> ee.Image:
    """Cloud-masked dry-season median composite with bands B4, B3, B2 (scaled) and NDVI."""
    collection = get_s2_collection(roi, year).map(mask_s2_clouds).map(_scale_and_add_ndvi)
    return (
        collection.median()
        .clip(roi)
        .set({"year": year, "season": f"{SEASON_START_MMDD}..03-31"})
    )


# --------------------------------------------------------------------------- #
# 4. Baseline forest mask
# --------------------------------------------------------------------------- #
def get_tree_mask(roi: ee.FeatureCollection) -> ee.Image:
    """Binary (0/1) 2021 tree-cover mask: ESA WorldCover v200 ``Map == 10``."""
    worldcover = ee.ImageCollection(WORLDCOVER).first().select("Map")
    return worldcover.eq(WORLDCOVER_TREE_CLASS).rename("tree_mask").clip(roi)


# --------------------------------------------------------------------------- #
# 5. Persistent change detection
# --------------------------------------------------------------------------- #
def compute_ndvi_deltas(c2021: ee.Image, c2024: ee.Image, c2025: ee.Image) -> ee.Image:
    """Two-band image: dNDVI_2024 = NDVI21 - NDVI24 and dNDVI_2025 = NDVI21 - NDVI25."""
    n21 = c2021.select("NDVI")
    d24 = n21.subtract(c2024.select("NDVI")).rename("dNDVI_2024")
    d25 = n21.subtract(c2025.select("NDVI")).rename("dNDVI_2025")
    return d24.addBands(d25)


def detect_persistent_loss(c2021: ee.Image, c2024: ee.Image, c2025: ee.Image,
                           tree_mask: ee.Image, threshold: float) -> ee.Image:
    """
    Persistent forest-loss hotspots for ΔNDVI threshold ``threshold``.

    A pixel is flagged when it was tree cover in 2021 AND its NDVI dropped by at
    least ``threshold`` in BOTH 2024 and 2025 relative to 2021. Isolated speckle
    is removed by requiring >= 5 connected (8-neighbour) flagged pixels.

    Returns a self-masked single-band image ``hotspot`` (value 1 where flagged).
    """
    deltas = compute_ndvi_deltas(c2021, c2024, c2025)
    flagged = (
        tree_mask.eq(1)
        .And(deltas.select("dNDVI_2024").gte(threshold))
        .And(deltas.select("dNDVI_2025").gte(threshold))
    ).selfMask()  # mask non-flagged pixels so they don't form "connected" groups

    patch_size = flagged.connectedPixelCount(maxSize=CPC_MAX_SIZE, eightConnected=True)
    return (
        flagged.updateMask(patch_size.gte(CPC_MIN_PIXELS))
        .rename("hotspot")
        .toByte()
        .set("threshold", threshold)
    )


def classify_change_evidence(deltas: ee.Image, tree_mask: ee.Image, hotspot: ee.Image,
                             threshold: float) -> ee.Image:
    """
    Decision layer that explains *why* each 2021 forest pixel was or was not flagged.

    Values (see ``EVIDENCE_CLASSES``):
      1 = dropped >= T in 2024 only (recovered)        -> not flagged
      2 = dropped >= T in 2025 only (unconfirmed)      -> not flagged
      3 = dropped in both years but isolated speckle   -> not flagged
      4 = final persistent-loss hotspot                -> flagged
    Stable forest (no drop in either year) and non-forest are masked.
    """
    forest = tree_mask.eq(1)
    drop24 = deltas.select("dNDVI_2024").gte(threshold).And(forest)
    drop25 = deltas.select("dNDVI_2025").gte(threshold).And(forest)
    final = hotspot.unmask(0).gt(0)

    decision = (
        ee.Image.constant(0)
        .where(drop24.And(drop25.Not()), 1)
        .where(drop25.And(drop24.Not()), 2)
        .where(drop24.And(drop25), 3)
        .where(final, 4)
    )
    return decision.updateMask(decision.gt(0)).rename("evidence").toByte().set("threshold", threshold)


# --------------------------------------------------------------------------- #
# 6. Area computation
# --------------------------------------------------------------------------- #
def _loss_band_name(threshold: float) -> str:
    return "loss_ha_" + threshold_key(threshold).replace(".", "_")


# Decision-funnel stages derived from the evidence classes.
FUNNEL_STAGES = {
    "drop_2024": (1, 3, 4),   # NDVI fell >= T by 2024
    "drop_2025": (2, 3, 4),   # NDVI fell >= T by 2025
    "both_years": (3, 4),     # fell in BOTH years (before speckle filter)
}


def _stage_band_name(stage: str, threshold: float) -> str:
    return f"{stage}_ha_" + threshold_key(threshold).replace(".", "_")


def compute_area_stats(tree_mask: ee.Image, hotspots: Mapping[float, ee.Image],
                       roi: ee.FeatureCollection,
                       evidence: Mapping[float, ee.Image] | None = None) -> ee.Dictionary:
    """
    Server-side dictionary of areas in hectares:
    ``tree_cover_ha`` plus one ``loss_ha_<T>`` entry per threshold and, if
    ``evidence`` layers are given, the decision-funnel stage areas
    (``drop_2024_ha_<T>``, ``drop_2025_ha_<T>``, ``both_years_ha_<T>``).
    All areas are reduced in a single ``reduceRegion`` call.
    """
    pixel_ha = ee.Image.pixelArea().divide(10_000)
    bands = [pixel_ha.multiply(tree_mask.unmask(0)).rename("tree_cover_ha")]
    for threshold, hotspot in hotspots.items():
        bands.append(pixel_ha.multiply(hotspot.unmask(0)).rename(_loss_band_name(threshold)))
    for threshold, ev in (evidence or {}).items():
        ev0 = ev.unmask(0)
        for stage, classes in FUNNEL_STAGES.items():
            in_stage = ee.Image.constant(0)
            for cls in classes:
                in_stage = in_stage.Or(ev0.eq(cls))
            bands.append(pixel_ha.multiply(in_stage).rename(_stage_band_name(stage, threshold)))

    return ee.Image.cat(bands).reduceRegion(
        reducer=ee.Reducer.sum(),
        geometry=_as_geometry(roi),
        scale=AREA_SCALE,
        maxPixels=MAX_PIXELS,
        tileScale=TILE_SCALE,
    )


def get_area_stats(tree_mask: ee.Image, hotspot_img: ee.Image, roi: ee.FeatureCollection,
                   threshold: float) -> dict[str, float]:
    """Client-side convenience wrapper for a single threshold."""
    stats = compute_area_stats(tree_mask, {threshold: hotspot_img}, roi).getInfo()
    return {
        "tree_cover_ha": safe_float(stats.get("tree_cover_ha")),
        "loss_ha": safe_float(stats.get(_loss_band_name(threshold))),
    }


# --------------------------------------------------------------------------- #
# 7. Validation sampling
# --------------------------------------------------------------------------- #
def generate_validation_samples(hotspot_img: ee.Image, tree_mask: ee.Image,
                                roi: ee.FeatureCollection, n_per_class: int = 25,
                                seed: int = 42, scale: int = AREA_SCALE) -> pd.DataFrame:
    """
    Stratified random points for visual spot-checking in Google Earth Pro.

    Strata (restricted to 2021 baseline tree cover):
      * class 1 -> flagged persistent-loss hotspot
      * class 0 -> unflagged (stable) forest

    ``scale`` defaults to the area-computation scale (30 m) so the hotspots that
    are sampled are exactly the ones counted in the KPIs.

    Returns a DataFrame with columns ``Point_ID, Class, Latitude, Longitude``.
    """
    forest = tree_mask.unmask(0).eq(1)
    is_hotspot = ee.Image(hotspot_img).unmask(0).gt(0)
    strata = (
        ee.Image.constant(FOREST_CLASS_VALUE)
        .where(is_hotspot, HOTSPOT_CLASS_VALUE)
        .updateMask(forest)
        .rename("class")
        .toInt()
    )
    samples = strata.stratifiedSample(
        numPoints=n_per_class,
        classBand="class",
        region=_as_geometry(roi),
        scale=scale,
        seed=seed,
        classValues=[FOREST_CLASS_VALUE, HOTSPOT_CLASS_VALUE],
        classPoints=[n_per_class, n_per_class],
        geometries=True,
        tileScale=TILE_SCALE,
    )
    features = samples.getInfo().get("features", [])
    return features_to_validation_df(features, class_property="class")


# --------------------------------------------------------------------------- #
# 8. Orchestration helpers used by the dashboard
# --------------------------------------------------------------------------- #
@dataclass
class AnalysisProducts:
    """Lazy server-side Earth Engine objects produced by :func:`build_analysis`."""

    roi: ee.FeatureCollection
    collections: dict[int, ee.ImageCollection]
    composites: dict[int, ee.Image]
    tree_mask: ee.Image
    hotspots: dict[str, ee.Image] = field(default_factory=dict)  # key = threshold_key(T)
    deltas: ee.Image | None = None                                 # dNDVI_2024, dNDVI_2025
    evidence: dict[str, ee.Image] = field(default_factory=dict)  # key = threshold_key(T)


def build_analysis(thresholds: Iterable[float] = (MODERATE_THRESHOLD, STRICT_THRESHOLD)) -> AnalysisProducts:
    """Construct all server-side objects (no API calls are made here)."""
    roi = get_roi()
    collections = {y: get_s2_collection(roi, y) for y in ANALYSIS_YEARS}
    composites = {y: make_composite(roi, y) for y in ANALYSIS_YEARS}
    c21, c24, c25 = (composites[y] for y in ANALYSIS_YEARS)
    tree_mask = get_tree_mask(roi)
    deltas = compute_ndvi_deltas(c21, c24, c25)
    hotspots, evidence = {}, {}
    for t in thresholds:
        key = threshold_key(t)
        hotspots[key] = detect_persistent_loss(c21, c24, c25, tree_mask, t)
        evidence[key] = classify_change_evidence(deltas, tree_mask, hotspots[key], t)
    return AnalysisProducts(roi, collections, composites, tree_mask, hotspots, deltas, evidence)


def summarize_analysis(products: AnalysisProducts) -> dict:
    """
    ONE ``getInfo`` round-trip returning areas, scene counts and ROI bounds.

    Returns
    -------
    {
      "tree_cover_ha": float,
      "loss_ha": {"0.15": float, "0.25": float},
      "scene_counts": {"2021": int, "2024": int, "2025": int},
      "bounds": [[south, west], [north, east]],   # folium order
      "funnel": {"0.15": {"tree_cover": .., "drop_2024": .., "drop_2025": ..,
                          "both_years": .., "final": ..}, ...},
    }
    """
    hot_by_threshold = {float(k): img for k, img in products.hotspots.items()}
    ev_by_threshold = {float(k): img for k, img in products.evidence.items()}
    areas = compute_area_stats(products.tree_mask, hot_by_threshold, products.roi, ev_by_threshold)
    counts = ee.Dictionary({str(y): c.size() for y, c in products.collections.items()})
    bounds = _as_geometry(products.roi).bounds().coordinates()

    info = ee.Dictionary({"areas": areas, "counts": counts, "bounds": bounds}).getInfo()

    ring = info["bounds"][0]
    lons = [pt[0] for pt in ring]
    lats = [pt[1] for pt in ring]
    a = info["areas"]
    tree_ha = safe_float(a.get("tree_cover_ha"))
    loss_ha = {k: safe_float(a.get(_loss_band_name(float(k)))) for k in products.hotspots}
    funnel = {
        k: {
            "tree_cover": tree_ha,
            **{stage: safe_float(a.get(_stage_band_name(stage, float(k)))) for stage in FUNNEL_STAGES},
            "final": loss_ha[k],
        }
        for k in products.evidence
    }
    return {
        "tree_cover_ha": tree_ha,
        "loss_ha": loss_ha,
        "funnel": funnel,
        "scene_counts": {k: int(v) for k, v in info["counts"].items()},
        "bounds": [[min(lats), min(lons)], [max(lats), max(lons)]],
    }


def get_tile_url(image: ee.Image, vis_params: dict) -> str:
    """XYZ tile URL template for an ``ee.Image`` (usable by folium/leaflet)."""
    map_id = ee.Image(image).getMapId(vis_params)
    return map_id["tile_fetcher"].url_format


def get_layer_tile_urls(products: AnalysisProducts) -> dict:
    """
    Pre-compute tile URLs for every map layer so the dashboard can redraw the
    map (layer toggles, threshold switch) without further Earth Engine calls.
    """
    boundary = ee.Image().byte().paint(featureCollection=products.roi, color=1, width=2)
    urls = {
        "rgb": {str(y): get_tile_url(img, RGB_VIS) for y, img in products.composites.items()},
        "ndvi": {str(y): get_tile_url(img.select("NDVI"), NDVI_VIS) for y, img in products.composites.items()},
        "tree_mask": get_tile_url(products.tree_mask.selfMask(), TREE_MASK_VIS),
        "hotspots": {k: get_tile_url(img, HOTSPOT_VIS) for k, img in products.hotspots.items()},
        "evidence": {k: get_tile_url(img, EVIDENCE_VIS) for k, img in products.evidence.items()},
        "boundary": get_tile_url(boundary, BOUNDARY_VIS),
    }
    if products.deltas is not None:
        # Restricted to 2021 tree cover: only forest pixels take part in the decision.
        forest_deltas = products.deltas.updateMask(products.tree_mask)
        urls["dndvi"] = {
            str(INITIAL_DROP_YEAR): get_tile_url(forest_deltas.select("dNDVI_2024"), DNDVI_VIS),
            str(PERSISTENCE_YEAR): get_tile_url(forest_deltas.select("dNDVI_2025"), DNDVI_VIS),
        }
    return urls


def run_analysis(project_id: str | None = None,
                 thresholds: Iterable[float] = (MODERATE_THRESHOLD, STRICT_THRESHOLD)):
    """
    End-to-end convenience entry point (also usable from a notebook / CLI).

    Returns ``(products, summary, tile_urls)``.
    """
    if project_id is not None:
        initialize_ee(project_id)
    products = build_analysis(thresholds)
    summary = summarize_analysis(products)
    tile_urls = get_layer_tile_urls(products)
    return products, summary, tile_urls


if __name__ == "__main__":  # pragma: no cover - quick CLI smoke test
    import sys

    pid = sys.argv[1] if len(sys.argv) > 1 else None
    initialize_ee(pid, authenticate_if_needed=True)
    _products, _summary, _ = run_analysis()
    print(json.dumps(_summary, indent=2))
