# 🌍 Bangladesh Seismic, Tectonic Fault & Vs30 AI System

An interactive geospatial AI and seismic hazard analysis dashboard built with **Streamlit**, **Rasterio**, **Folium**, **Plotly**, and **Scikit-Learn**. It combines real-time USGS earthquake data, Bangladesh's major tectonic fault lines, and pixel-level USGS shear-wave velocity (d_vs30.tif) soil data to evaluate ground-shaking amplification and district-level damage risk across all 64 districts of Bangladesh.

---

## ✨ Key Features

- **Real USGS Vs30 Raster Engine (d_vs30.tif):** Extracts pixel-by-pixel shear-wave velocity (\(V_{s30}\) in m/s), NEHRP site classifications (Class A–E), and soil shaking amplification factors across Bangladesh.
- **Interactive Vs30 Soil Heatmap & Fault Overlay:** Visualizes soft alluvial basins (Dhaka, Sylhet, Coastal Delta) vs. stiffer hill tracts on a live Folium map alongside 5 major regional tectonic fault lines:
  - *Dauki Fault (Sylhet–Meghalaya)*
  - *Indo-Burman Megathrust (Chattogram–Myanmar)*
  - *Madhupur–Sylhet Fault (Dhaka–Mymensingh)*
  - *Bogura Fault (North Bengal)*
  - *Tripura–Chattogram Fold Belt*
- **Live USGS Earthquake Feed & AI Hazard Modeling:**
  - Fetches live & historical earthquake catalogs via the USGS FDSN Event API (with automatic local CSV caching).
  - Trains a **Random Forest Classifier** on spatial, fault-proximity, soil, and temporal features to estimate next-event significance (M ≥ 4.5).
  - Computes 30-day fault-zone occurrence probabilities using a **Poisson Seismic Hazard Model**.
- **64-District & Dhaka Neighborhood Risk Checker:** Simulates a benchmark M 6.5 scenario across all 8 divisions, 64 districts, and key Dhaka zones (Shabujbag, Mirpur, Uttara, Dhanmondi, Gulshan, Old Dhaka, Purbachal).
- **Full Unicode Bangla Support:** Styled with Hind Siliguri, Noto Sans Bengali, and local Nikosh.ttf fallback for clean Bangla rendering across all platforms.

---

## 📂 Project Structure

`	ext
bd_erthquake_predictor_analysis_ai/
├── final_bd_quake_system.py   # Main Streamlit web application
├── bd_vs30.tif                # Georeferenced USGS Vs30 raster (EPSG:4326)
├── extract_vs30.py            # Utility script to sample Vs30 & NEHRP classes
├── load_vs30.py               # Raster metadata & bounding-box inspector
├── bd_cities_vs30.csv         # Sampled Vs30 reference table for major cities
├── fonts/                     # Optional local Nikosh.ttf Unicode font
├── requirements.txt           # Python dependencies
└── README.md                  # Project documentation
`

---

## 🚀 Installation & Running Locally

1. **Clone the repository:**
   `ash
   git clone https://github.com
   cd YOUR_REPO
   `

2. **Install dependencies:**
   `ash
   pip install -r requirements.txt
   `

3. **Launch the Streamlit dashboard:**
   `ash
   python -m streamlit run final_bd_quake_system.py
   `

---

## ⚠️ Scientific Disclaimer

> Exact earthquake dates and times cannot be predicted deterministically. This system is an analytical risk-assessment tool combining historical seismicity, tectonic fault proximity, and local {s30}$ soil amplification data.
