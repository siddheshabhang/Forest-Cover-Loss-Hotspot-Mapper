# 🌳 Forest Cover Loss Hotspot Mapper — Kodagu, Western Ghats

An interactive Streamlit + geemap dashboard that detects **persistent forest cover loss** in
**Kodagu district, Karnataka** using Google Earth Engine (GEE). It compares cloud-masked
Sentinel-2 dry-season composites from **2021 (baseline)**, **2024 (initial drop)** and
**2025 (persistence check)** inside 2021 ESA WorldCover tree cover.

![method](https://img.shields.io/badge/Sentinel--2-SR%20Harmonized-green) ![gee](https://img.shields.io/badge/Google-Earth%20Engine-blue)

---

## Project structure

```
forest-loss-hotspot-mapper/
├── app.py               # Streamlit + geemap dashboard
├── requirements.txt
├── README.md
└── src/
    ├── __init__.py
    ├── gee_pipeline.py  # All Earth Engine processing logic
    └── utils.py         # Area helpers + validation-point formatting (CSV / KML)
```

---

## Method

| Step | Details |
|------|---------|
| ROI | `FAO/GAUL/2015/level2`, `ADM1_NAME == 'Karnataka'`, `ADM2_NAME == 'Kodagu'` |
| Imagery | `COPERNICUS/S2_SR_HARMONIZED`, **Jan 1 – Mar 31** of 2021, 2024, 2025, `CLOUDY_PIXEL_PERCENTAGE < 25` |
| Cloud mask | `SCL` classes **3** (shadow), **8** (medium cloud), **9** (high cloud), **10** (cirrus) removed |
| Composite | Per-year median; `B4, B3, B2 / 10000` + `NDVI = (B8 − B4) / (B8 + B4)` |
| Baseline forest | `ESA/WorldCover/v200` (2021), `Map == 10` |
| Persistent loss | `tree_mask == 1` **AND** `NDVI₂₀₂₁ − NDVI₂₀₂₄ ≥ T` **AND** `NDVI₂₀₂₁ − NDVI₂₀₂₅ ≥ T` |
| Thresholds | **Moderate** `T = 0.15`, **Strict** `T = 0.25` |
| Noise filter | `connectedPixelCount(10).gte(5)` (8-connected) |
| Areas | `ee.Image.pixelArea().divide(10000)` → `reduceRegion(sum, scale=30, maxPixels=1e10)` |
| Validation | `stratifiedSample`: 25 hotspot + 25 unflagged-forest points → CSV / KML |

> **Note on the noise filter:** `connectedPixelCount` runs at the scale of each request. At
> Sentinel-2's native 10 m, 5 pixels = 0.05 ha. For the 30 m area statistics and validation
> sampling, the smallest patch kept is about 0.45 ha. On the map, the filter runs at whatever
> scale matches the current zoom level.

---

## Setup

### 1. Prerequisites
* Python **3.10 – 3.13** (3.14 also works if wheels are available for your platform)
* A Google account with **Earth Engine access**
* A **Google Cloud project** registered for Earth Engine

### 2. Register a Cloud project for Earth Engine (one-time)
1. Go to <https://code.earthengine.google.com/register> and register (or select) a Cloud project.
   Non-commercial/academic use is free.
2. Make sure the **Earth Engine API** is enabled for that project:
   <https://console.cloud.google.com/apis/library/earthengine.googleapis.com>
3. Note the **Project ID** (e.g. `my-ee-project-123`, which is different from the project name).

### 3. Install dependencies
```bash
cd forest-loss-hotspot-mapper
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 4. Authenticate Earth Engine (one-time per machine)
```bash
earthengine authenticate
# or, equivalently:
python -c "import ee; ee.Authenticate()"
```
A browser window opens. Sign in, grant access, and the credentials are stored locally
(`~/.config/earthengine/credentials`). The app reuses them automatically.

Optional check:
```bash
python -c "import ee; ee.Initialize(project='YOUR_PROJECT_ID'); print(ee.Number(1).getInfo())"
```

**Headless / server deployment (optional):** set `EE_SERVICE_ACCOUNT_KEY=/path/to/key.json` and the
pipeline will use service-account credentials instead. You can also pre-fill the sidebar
with `export EE_PROJECT_ID=your-project-id`.

---

## Run the dashboard
```bash
source .venv/bin/activate
streamlit run app.py
```
Streamlit opens <http://localhost:8501>. Then:

1. Enter your **Google Cloud Project ID** in the sidebar.
2. Pick **Moderate (ΔNDVI ≥ 0.15)** or **Strict (ΔNDVI ≥ 0.25)**.
3. Click **🚀 Run / Refresh Analysis**. The first run usually takes 30–90 s.
4. Explore:
   * **KPI row:** 2021 baseline tree cover (ha), suspected loss (ha), and % of forest affected.
   * **Split map:** drag the slider to compare 2021 and 2025 RGB, with red hotspots and the yellow district boundary.
   * **Threshold sensitivity:** a Plotly bar chart of loss under the moderate and strict thresholds.
   * **Validation points:** click *Generate Validation Points*, then download `validation_points.csv`
     (and an optional `.kml`).

### Seeing *why* a pixel was flagged
Above the map, the **Map view** selector walks through the evidence. Each view is a swipe map:

| View | Left ⟷ Right | What to look for |
|------|--------------|------------------|
| ① True colour | 2021 RGB ⟷ 2025 RGB | Dark-green canopy turning brown or bright. Red = final hotspots |
| ② Greenness (NDVI) | NDVI 2021 ⟷ NDVI 2025 (2024 in the layer control) | Dense canopy ≈ 0.7–0.9; cleared ground ≈ 0.1–0.4 |
| ③ Greenness drop (ΔNDVI) | 2021→2024 ⟷ 2021→2025, 2021 tree cover only | A pixel is a candidate only if it is at or above T (dashed line in the legend) on **both** sides |
| ④ Decision | RGB backdrop + decision classes | 🔵 dropped 2024 only (recovered) · 🟠 dropped 2025 only (unconfirmed) · 🟣 persistent but isolated speckle · 🔴 **flagged** |

Below the map, the **"Why were these pixels flagged?"** chart shows how many hectares survive each rule:
2021 forest → NDVI drop ≥ T by 2024 → still ≥ T in 2025 → patch of ≥ 5 pixels (flagged).
It also lists how much area was rejected at each step.

Both thresholds and all map tile URLs are computed in **one run** and stored in
`st.session_state`. Switching thresholds or toggling the optional layers
(*2024 Intermediate RGB*, *2021 Baseline Tree Cover Mask*) redraws instantly without
sending new Earth Engine requests.

### Command-line smoke test (optional)
```bash
python -m src.gee_pipeline YOUR_PROJECT_ID
```
This prints the area summary as JSON. It falls back to `ee.Authenticate()` if you are not authenticated yet.

---

## Validating hotspots in Google Earth Pro
1. **File → Import** `validation_points.csv` (lat/lon columns are detected automatically), or
   simply open `validation_points.kml`. Hotspots (`HS-xx`) show as red pins and forest controls (`FC-xx`) as green pins.
2. Turn on **View → Historical Imagery** and compare scenes from around early 2021 with 2024/2025.
3. Record each point as *true loss / false positive* (or *missed loss* for the forest controls) to estimate
   user's and producer's accuracy.

---

## Troubleshooting
| Symptom | Fix |
|---------|-----|
| *"credentials were not found or have expired"* | Run `earthengine authenticate` again |
| *"not registered for Earth Engine"* / 403 | Register the project at code.earthengine.google.com/register |
| *"Earth Engine API is not enabled"* | Enable `earthengine.googleapis.com` in the Cloud Console |
| *Computation timed out / memory limit* | Click **Run** again (EE caches partial results), or try off-peak hours |
| Map tiles stop loading after many hours | Click **Run / Refresh Analysis** to get fresh tile tokens |

## Limitations
* NDVI drops can also come from phenology, drought stress, coffee-shade pruning, fire, or residual haze.
  Treat hotspots as **suspected** loss that still needs validation.
* WorldCover 2021 tree cover includes plantations such as shade-grown coffee, which is common in Kodagu.
* GAUL 2015 boundaries are generalised.
