import os
import requests
import pandas as pd
import numpy as np
import folium
import matplotlib
from streamlit_folium import st_folium
import streamlit as st
from datetime import datetime, timedelta
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import rasterio
import matplotlib.cm as cm
import matplotlib.colors as colors
import plotly.express as px

# ================= পেজ কনফিগারেশন =================
st.set_page_config(
    page_title="Bangladesh Seismic, Fault & Vs30 AI System",
    page_icon="🌍",
    layout="wide"
)

# ================= ১. বাংলাদেশের ৫টি প্রধান টেকটোনিক ফল্ট লাইন =================
BD_FAULT_LINES = {
    "Dauki Fault (Sylhet-Meghalaya)": [(25.18, 90.05), (25.15, 91.00), (25.12, 92.05)],
    "Indo-Burman Megathrust (CTG-Myanmar)": [(20.80, 92.25), (22.30, 92.15), (23.80, 92.00)],
    "Madhupur-Sylhet Fault (Dhaka-Mymensingh)": [(24.10, 90.10), (24.55, 90.50), (24.90, 91.40)],
    "Bogura Fault (North Bengal)": [(24.30, 88.80), (24.85, 89.35), (25.40, 89.80)],
    "Tripura-Chattogram Fold Belt": [(22.40, 91.75), (23.10, 91.50), (23.75, 91.30)]
}

def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2.0)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0)**2
    return 2 * R * np.arcsin(np.sqrt(a))

def get_nearest_fault(lat, lon):
    min_dist = float("inf")
    nearest_fault = "Unknown"
    for fault_name, coords in BD_FAULT_LINES.items():
        for f_lat, f_lon in coords:
            dist = haversine_km(lat, lon, f_lat, f_lon)
            if dist < min_dist:
                min_dist = dist
                nearest_fault = fault_name
    return nearest_fault, round(min_dist, 1)

# ================= ২. প্রকৃত USGS Vs30 GeoTIFF র‍্যাস্টার ইঞ্জিন =================
TIF_PATH = "bd_vs30.tif"

@st.cache_resource
def get_raster_dataset():
    if os.path.exists(TIF_PATH):
        return rasterio.open(TIF_PATH)
    return None

def get_vs30_and_amplification(lat, lon, dataset):
    if dataset is not None:
        try:
            sampled = list(dataset.sample([(lon, lat)]))
            vs30 = float(sampled[0][0])
            if vs30 <= 0 or vs30 > 1500:
                vs30 = 220.0
        except Exception:
            vs30 = 220.0
    else:
        if 23.4 <= lat <= 24.3 and 89.8 <= lon <= 90.9:
            vs30 = 185.0  # ঢাকা বেসিন (নরম পলিমাটি)
        elif 24.3 < lat <= 25.2 and 90.9 < lon <= 92.4:
            vs30 = 210.0  # সিলেট বেসিন
        elif lat < 23.4 and 89.0 <= lon <= 91.8:
            vs30 = 195.0  # উপকূলীয় বদ্বীপ
        else:
            vs30 = 340.0  # পাহাড়ি বা বরেন্দ্র অঞ্চল

    amplification = round((760.0 / vs30) ** 0.35, 2)

    if vs30 < 180:
        soil_class = "Class E (Very Soft Soil)"
    elif 180 <= vs30 < 360:
        soil_class = "Class D (Soft/Alluvial Soil)"
    elif 360 <= vs30 < 760:
        soil_class = "Class C (Dense Soil/Soft Rock)"
    else:
        soil_class = "Class B/A (Hard Rock)"

    return round(vs30, 1), amplification, soil_class
# ================= ৩. ৬৪ জেলা ও ঢাকার প্রধান এলাকার স্থানাঙ্ক ডাটাবেজ =================
BD_LOCATIONS_DB = {
    "Dhaka - Shabujbag (সবুজবাগ - নরম পলিমাটি)": (23.7418, 90.4312),
    "Dhaka - Mirpur (মিরপুর - মধুপুর ক্লে)": (23.8223, 90.3654),
    "Dhaka - Uttara (উত্তরা - লাল মাটি/ভরাট)": (23.8759, 90.3795),
    "Dhaka - Dhanmondi (ধানমন্ডি)": (23.7461, 90.3742),
    "Dhaka - Gulshan (গুলশান)": (23.7925, 90.4078),
    "Dhaka - Old Dhaka / Sadarghat (পুরান ঢাকা)": (23.7086, 90.4087),
    "Dhaka - Bashundhara / Purbachal (পূর্বাচল)": (23.8385, 90.4789),
    "Bagerhat (বাগেরহাট)": (22.6516, 89.7859),
    "Bandarban (বান্দরবান)": (22.1953, 92.2184),
    "Barguna (বরগুনা)": (22.1591, 90.1255),
    "Barishal (বরিশাল)": (22.7010, 90.3535),
    "Bhola (ভোলা)": (22.6859, 90.6482),
    "Bogura (বগুড়া)": (24.8465, 89.3773),
    "Brahmanbaria (ব্রাহ্মণবাড়িয়া)": (23.9571, 91.1119),
    "Chandpur (চাঁদপুর)": (23.2333, 90.6712),
    "Chapainawabganj (চাঁপাইনবাবগঞ্জ)": (24.5965, 88.2775),
    "Chattogram (চট্টগ্রাম)": (22.3569, 91.7832),
    "Chuadanga (চুয়াডাঙ্গা)": (23.6402, 88.8418),
    "Cox's Bazar (কক্সবাজার)": (21.4272, 92.0058),
    "Cumilla (কুমিল্লা)": (23.4607, 91.1809),
    "Dhaka District (ঢাকা জেলা)": (23.8103, 90.4125),
    "Dinajpur (দিনাজপুর)": (25.6217, 88.6354),
    "Faridpur (ফরিদপুর)": (23.6071, 89.8429),
    "Feni (ফেনী)": (23.0159, 91.3976),
    "Gaibandha (গাইবান্ধা)": (25.3288, 89.5281),
    "Gazipur (গাজীপুর)": (24.0023, 90.4264),
    "Gopalganj (গোপালগঞ্জ)": (23.0051, 89.8266),
    "Habiganj (হবিগঞ্জ)": (24.3745, 91.4155),
    "Jamalpur (জামালপুর)": (24.9375, 89.9378),
    "Jashore (যশোর)": (23.1634, 89.2182),
    "Jhalokati (ঝালকাঠি)": (22.6406, 90.1987),
    "Jhenaidah (ঝিনাইদহ)": (23.5448, 89.1539),
    "Joypurhat (জয়পুরহাট)": (25.0968, 89.0227),
    "Khagrachhari (খাগড়াছড়ি)": (23.1193, 91.9847),
    "Khulna (খুলনা)": (22.8456, 89.5403),
    "Kishoreganj (কিশোরগঞ্জ)": (24.4449, 90.7766),
    "Kurigram (কুড়িগ্রাম)": (25.8054, 89.6362),
    "Kushtia (কুষ্টিয়া)": (23.9013, 89.1205),
    "Lakshmipur (লক্ষ্মীপুর)": (22.9425, 90.8412),
    "Lalmonirhat (লালমনিরহাট)": (25.9923, 89.2847),
    "Madaripur (মাদারীপুর)": (23.1641, 90.1897),
    "Magura (মাগুরা)": (23.4873, 89.4199),
    "Manikganj (মানিকগঞ্জ)": (23.8644, 90.0047),
    "Meherpur (মেহেরপুর)": (23.7622, 88.6318),
    "Moulvibazar (মৌলভীবাজার)": (24.4829, 91.7774),
    "Munshiganj (মুন্সীগঞ্জ)": (23.5422, 90.5305),
    "Mymensingh (ময়মনসিংহ)": (24.7471, 90.4203),
    "Naogaon (নওগাঁ)": (24.7936, 88.9318),
    "Narail (নড়াইল)": (23.1725, 89.5127),
    "Narayanganj (নারায়ণগঞ্জ)": (23.6238, 90.5000),
    "Narsingdi (নরসিংদী)": (23.9322, 90.7154),
    "Natore (নাটোর)": (24.4206, 89.0003),
    "Netrokona (নেত্রকোনা)": (24.8709, 90.7279),
    "Nilphamari (নীলফামারী)": (25.9318, 88.8560),
    "Noakhali (নোয়াখালী)": (22.8696, 91.0995),
    "Pabna (পাবনা)": (24.0064, 89.2372),
    "Panchagarh (পঞ্চগড়)": (26.3411, 88.5542),
    "Patuakhali (পটুয়াখালী)": (22.3596, 90.3299),
    "Pirojpur (পিরোজপুর)": (22.5841, 89.9720),
    "Rajbari (রাজবাড়ী)": (23.7574, 89.6445),
    "Rajshahi (রাজশাহী)": (24.3745, 88.6042),
    "Rangamati (রাঙ্গামাটি)": (22.6533, 92.1789),
    "Rangpur (রংপুর)": (25.7439, 89.2752),
    "Satkhira (সাতক্ষীরা)": (22.7185, 89.0705),
    "Shariatpur (শরীয়তপুর)": (23.2423, 90.4348),
    "Sherpur (শেরপুর)": (25.0205, 90.0153),
    "Sirajganj (সিরাজগঞ্জ)": (24.4534, 89.7007),
    "Sunamganj (সুনামগঞ্জ)": (25.0658, 91.3950),
    "Sylhet (সিলেট)": (24.8949, 91.8687),
    "Tangail (টাঙ্গাইল)": (24.2513, 89.9167),
    "Thakurgaon (ঠাকুরগাঁও)": (26.0337, 88.4617)
}

DISTRICT_DIVISION_MAP = {
    "Dhaka District (ঢাকা জেলা)": "Dhaka (ঢাকা)", "Faridpur (ফরিদপুর)": "Dhaka (ঢাকা)",
    "Gazipur (গাজীপুর)": "Dhaka (ঢাকা)", "Gopalganj (গোপালগঞ্জ)": "Dhaka (ঢাকা)",
    "Kishoreganj (কিশোরগঞ্জ)": "Dhaka (ঢাকা)", "Madaripur (মাদারীপুর)": "Dhaka (ঢাকা)",
    "Manikganj (মানিকগঞ্জ)": "Dhaka (ঢাকা)", "Munshiganj (মুন্সীগঞ্জ)": "Dhaka (ঢাকা)",
    "Narayanganj (নারায়ণগঞ্জ)": "Dhaka (ঢাকা)", "Narsingdi (নরসিংদী)": "Dhaka (ঢাকা)",
    "Rajbari (রাজবাড়ী)": "Dhaka (ঢাকা)", "Shariatpur (শরীয়তপুর)": "Dhaka (ঢাকা)",
    "Tangail (টাঙ্গাইল)": "Dhaka (ঢাকা)",
    "Bandarban (বান্দরবান)": "Chattogram (চট্টগ্রাম)", "Brahmanbaria (ব্রাহ্মণবাড়িয়া)": "Chattogram (চট্টগ্রাম)",
    "Chandpur (চাঁদপুর)": "Chattogram (চট্টগ্রাম)", "Chattogram (চট্টগ্রাম)": "Chattogram (চট্টগ্রাম)",
    "Cumilla (কুমিল্লা)": "Chattogram (চট্টগ্রাম)", "Cox's Bazar (কক্সবাজার)": "Chattogram (চট্টগ্রাম)",
    "Feni (ফেনী)": "Chattogram (চট্টগ্রাম)", "Khagrachhari (খাগড়াছড়ি)": "Chattogram (চট্টগ্রাম)",
    "Lakshmipur (লক্ষ্মীপুর)": "Chattogram (চট্টগ্রাম)", "Noakhali (নোয়াখালী)": "Chattogram (চট্টগ্রাম)",
    "Rangamati (রাঙ্গামাটি)": "Chattogram (চট্টগ্রাম)",
    "Habiganj (হবিগঞ্জ)": "Sylhet (সিলেট)", "Moulvibazar (মৌলভীবাজার)": "Sylhet (সিলেট)",
    "Sunamganj (সুনামগঞ্জ)": "Sylhet (সিলেট)", "Sylhet (সিলেট)": "Sylhet (সিলেট)",
    "Jamalpur (জামালপুর)": "Mymensingh (ময়মনসিংহ)", "Mymensingh (ময়মনসিংহ)": "Mymensingh (ময়মনসিংহ)",
    "Netrokona (নেত্রকোনা)": "Mymensingh (ময়মনসিংহ)", "Sherpur (শেরপুর)": "Mymensingh (ময়মনসিংহ)",
    "Bogura (বগুড়া)": "Rajshahi (রাজশাহী)", "Chapainawabganj (চাঁপাইনবাবগঞ্জ)": "Rajshahi (রাজশাহী)",
    "Joypurhat (জয়পুরহাট)": "Rajshahi (রাজশাহী)", "Naogaon (নওগাঁ)": "Rajshahi (রাজশাহী)",
    "Natore (নাটোর)": "Rajshahi (রাজশাহী)", "Pabna (পাবনা)": "Rajshahi (রাজশাহী)",
    "Rajshahi (রাজশাহী)": "Rajshahi (রাজশাহী)", "Sirajganj (সিরাজগঞ্জ)": "Rajshahi (রাজশাহী)",
    "Dinajpur (দিনাজপুর)": "Rangpur (রংপুর)", "Gaibandha (গাইবান্ধা)": "Rangpur (রংপুর)",
    "Kurigram (কুড়িগ্রাম)": "Rangpur (রংপুর)", "Lalmonirhat (লালমনিরহাট)": "Rangpur (রংপুর)",
    "Nilphamari (নীলফামারী)": "Rangpur (রংপুর)", "Panchagarh (পঞ্চগড়)": "Rangpur (রংপুর)",
    "Rangpur (রংপুর)": "Rangpur (রংপুর)", "Thakurgaon (ঠাকুরগাঁও)": "Rangpur (রংপুর)",
    "Bagerhat (বাগেরহাট)": "Khulna (খুলনা)", "Chuadanga (চুয়াডাঙ্গা)": "Khulna (খুলনা)",
    "Jashore (যশোর)": "Khulna (খুলনা)", "Jhenaidah (ঝিনাইদহ)": "Khulna (খুলনা)",
    "Khulna (খুলনা)": "Khulna (খুলনা)", "Kushtia (কুষ্টিয়া)": "Khulna (খুলনা)",
    "Magura (মাগুরা)": "Khulna (খুলনা)", "Meherpur (মেহেরপুর)": "Khulna (খুলনা)",
    "Narail (নড়াইল)": "Khulna (খুলনা)", "Satkhira (সাতক্ষীরা)": "Khulna (খুলনা)",
    "Barguna (বরগুনা)": "Barishal (বরিশাল)", "Barishal (বরিশাল)": "Barishal (বরিশাল)",
    "Bhola (ভোলা)": "Barishal (বরিশাল)", "Jhalokati (ঝালকাঠি)": "Barishal (বরিশাল)",
    "Patuakhali (পটুয়াখালী)": "Barishal (বরিশাল)", "Pirojpur (পিরোজপুর)": "Barishal (বরিশাল)"
}
# ================= ৪. USGS Live API ডেটা সংগ্রহ =================
@st.cache_data(ttl=600)
def fetch_live_usgs_data(years_back=15, min_mag=3.0):
    end_time = datetime.utcnow()
    start_time = end_time - timedelta(days=years_back * 365)

    host = "earthquake." + "usgs.gov"
    path = "/fdsnws/event/1/query"
    url = "https://" + host + path

    params = {
        "format": "geojson",
        "starttime": start_time.strftime("%Y-%m-%d"),
        "endtime": end_time.strftime("%Y-%m-%d"),
        "minlatitude": 20.0,
        "maxlatitude": 27.0,
        "minlongitude": 87.5,
        "maxlongitude": 93.5,
        "minmagnitude": min_mag,
        "orderby": "time-asc"
    }

    response = requests.get(url, params=params, timeout=15)
    data = response.json()
    vs30_ds = get_raster_dataset()

    records = []
    for feature in data["features"]:
        props = feature["properties"]
        geom = feature["geometry"]["coordinates"]
        bd_time = pd.to_datetime(props["time"], unit="ms") + timedelta(hours=6)
        lat, lon, depth = geom[1], geom[0], geom[2]

        fault_name, fault_dist = get_nearest_fault(lat, lon)
        vs30, amp_factor, soil_class = get_vs30_and_amplification(lat, lon, vs30_ds)

        raw_energy = (10 ** (0.75 * props["mag"])) / max(depth, 5.0)
        damage_index = min(round((raw_energy * amp_factor) / 8.5, 1), 100.0)

        records.append({
            "time_bd": bd_time,
            "place": props["place"],
            "magnitude": props["mag"],
            "longitude": lon,
            "latitude": lat,
            "depth_km": depth,
            "nearest_fault": fault_name,
            "fault_dist_km": fault_dist,
            "vs30_ms": vs30,
            "soil_amp": amp_factor,
            "soil_class": soil_class,
            "damage_risk_score": damage_index
        })

    return pd.DataFrame(records)

# ================= ৫. AI মডেল ও Poisson Probability =================
def run_ai_and_hazard_models(df):
    df = df.sort_values("time_bd").reset_index(drop=True)
    df["hours_since_last"] = df["time_bd"].diff().dt.total_seconds() / 3600.0
    df["hours_since_last"] = df["hours_since_last"].fillna(df["hours_since_last"].median())
    df["rolling_mag_5"] = df["magnitude"].rolling(5, min_periods=1).mean()

    df["next_mag"] = df["magnitude"].shift(-1)
    df["is_significant_next"] = (df["next_mag"] >= 4.5).astype(int)

    df_clean = df.dropna(subset=["next_mag"])

    features = ["latitude", "longitude", "depth_km", "fault_dist_km", "vs30_ms", "hours_since_last", "rolling_mag_5"]
    X = df_clean[features]
    y = df_clean["is_significant_next"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    clf = RandomForestClassifier(n_estimators=150, random_state=42)
    clf.fit(X_train, y_train)

    latest_features = X.iloc[[-1]]
    ai_prob = clf.predict_proba(latest_features)[0][1] * 100

    return df, ai_prob

# ================= ৬. Folium ম্যাপে Vs30 হিটম্যাপ ওভারলে =================
def add_vs30_heatmap_overlay(folium_map, tif_path=TIF_PATH, opacity=0.45):
    if not os.path.exists(tif_path):
        return folium_map

    with rasterio.open(tif_path) as src:
        vs30_data = src.read(1).astype(float)
        bounds = src.bounds
        vs30_data[(vs30_data <= 0) | (vs30_data > 1500)] = np.nan

        norm = colors.Normalize(vmin=150, vmax=600)
        cmap = matplotlib.colormaps["RdYlGn"]
        rgba_img = cmap(norm(vs30_data))
        rgba_img[np.isnan(vs30_data), 3] = 0.0

        image_bounds = [[bounds.bottom, bounds.left], [bounds.top, bounds.right]]
        folium.raster_layers.ImageOverlay(
            image=rgba_img,
            bounds=image_bounds,
            opacity=opacity,
            name="🧱 Vs30 Soil Heatmap (Red=Soft, Green=Hard)",
            interactive=True,
            cross_origin=False
        ).add_to(folium_map)

    return folium_map
# ================= ৭. ড্যাশবোর্ড ইউজার ইন্টারফেস (UI) =================
st.title("🌍 বাংলাদেশ লাইভ ভূমিকম্প, টেকটোনিক ফল্ট ও Vs30 AI সিস্টেম")

if os.path.exists(TIF_PATH):
    st.success("✅ **USGS Real GeoTIFF (`bd_vs30.tif`) সংযুক্ত:** পিক্সেল-বাই-পিক্সেল প্রকৃত মাটির গঠন ও হিটম্যাপ সক্রিয় আছে।")
else:
    st.info("ℹ️ **ব্যাকআপ সয়েল মডেল সক্রিয়:** প্রকৃত র‍্যাস্টার হিটম্যাপের জন্য প্রজেক্ট ফোল্ডারে `bd_vs30.tif` ফাইলটি রাখুন।")

# Location Risk Checker বক্স
with st.expander("📍 Location Risk Checker (৬৪ জেলা, সবুজবাগ, মিরপুর, উত্তরা বা কাস্টম স্থানাঙ্ক চেক করুন)", expanded=True):
    chk_col1, chk_col2, chk_col3 = st.columns([1.5, 1, 1])
    with chk_col1:
        selected_loc_name = st.selectbox(
            "জেলা বা ঢাকার এলাকা নির্বাচন করুন:",
            options=["Custom Coordinates (নিজে স্থানাঙ্ক দিন)"] + list(BD_LOCATIONS_DB.keys()),
            index=1
        )
    if selected_loc_name == "Custom Coordinates (নিজে স্থানাঙ্ক দিন)":
        with chk_col2:
            check_lat = st.number_input("Latitude (অক্ষাংশ)", min_value=20.0, max_value=27.0, value=23.7418, format="%.4f")
        with chk_col3:
            check_lon = st.number_input("Longitude (দ্রাঘিমাংশ)", min_value=87.5, max_value=93.5, value=90.4312, format="%.4f")
    else:
        default_lat, default_lon = BD_LOCATIONS_DB[selected_loc_name]
        with chk_col2:
            check_lat = st.number_input("Latitude (অক্ষাংশ)", value=default_lat, format="%.4f", disabled=True)
        with chk_col3:
            check_lon = st.number_input("Longitude (দ্রাঘিমাংশ)", value=default_lon, format="%.4f", disabled=True)

    vs30_ds = get_raster_dataset()
    loc_vs30, loc_amp, loc_soil_class = get_vs30_and_amplification(check_lat, check_lon, vs30_ds)
    loc_fault, loc_fault_dist = get_nearest_fault(check_lat, check_lon)
    sim_energy = (10 ** (0.75 * 6.5)) / max(loc_fault_dist, 15.0)
    sim_damage_score = min(round((sim_energy * loc_amp) / 8.5, 1), 100.0)

    r1, r2, r3, r4 = st.columns(4)
    r1.metric("মাটির গতিবেগ (Vs30)", f"{loc_vs30} m/s", loc_soil_class.split("(")[0])
    r2.metric("কম্পন বিবর্ধন (Amplification)", f"{loc_amp}x গুণ", "শক্ত শিলার তুলনায়")
    r3.metric("নিকটতম ফল্ট লাইন", f"{loc_fault_dist} km দূরে", loc_fault.split("(")[0])
    r4.metric("M 6.5 সিমুলেটেড ঝুঁকি", f"{sim_damage_score} / 100", "Damage Risk Index", delta_color="inverse")

# সাইডবার কন্ট্রোল
st.sidebar.header("⚙️ ড্যাশবোর্ড কন্ট্রোল")
years_filter = st.sidebar.slider("ঐতিহাসিক ডেটার সময়কাল (বছর)", 5, 30, 15)
min_mag_filter = st.sidebar.slider("সর্বনিম্ন মাত্রা (Magnitude)", 2.5, 5.0, 3.0, 0.5)
map_count = st.sidebar.slider("ম্যাপে সর্বশেষ ভূমিকম্পের সংখ্যা", 20, 150, 60)
show_faults = st.sidebar.checkbox("৫টি প্রধান ফল্ট লাইন দেখান", value=True)
heatmap_opacity = st.sidebar.slider("Vs30 মাটির হিটম্যাপ স্বচ্ছতা (Opacity)", 0.1, 0.8, 0.45)

if st.sidebar.button("🔄 এখনই Live Data রিফ্রেশ করুন"):
    st.cache_data.clear()

with st.spinner("USGS লাইভ ডেটা, ফল্ট দূরত্ব, Vs30 র‍্যাস্টার এবং AI মডেল প্রসেস হচ্ছে..."):
    df_raw = fetch_live_usgs_data(years_back=years_filter, min_mag=min_mag_filter)
    df_processed, ai_prob = run_ai_and_hazard_models(df_raw)

latest = df_processed.iloc[-1]

col1, col2, col3, col4 = st.columns(4)
col1.metric("সর্বশেষ কম্পন", f"M {latest['magnitude']:.1f}", f"গভীরতা: {latest['depth_km']:.1f} km")
col2.metric("নিকটতম ফল্ট ও দূরত্ব", f"{latest['fault_dist_km']} km", latest['nearest_fault'].split("(")[0])
col3.metric("AI পরবর্তী ঝুঁকি (M≥4.5)", f"{ai_prob:.1f}%", "Random Forest Prediction", delta_color="inverse")
col4.metric("সর্বশেষ Damage Risk Index", f"{latest['damage_risk_score']}/100", f"Vs30: {latest['vs30_ms']} m/s ({latest['soil_amp']}x)", delta_color="inverse")

st.divider()

left_col, right_col = st.columns([1.65, 1])

with left_col:
    st.subheader("🗺️ লাইভ ভূমিকম্প, ফল্ট লাইন ও Vs30 মাটির হিটম্যাপ")
    m = folium.Map(location=[check_lat, check_lon], zoom_start=8, tiles="CartoDB positron")

    folium.Marker(
        location=[check_lat, check_lon],
        popup=f"<b>নির্বাচিত স্থান:</b> {selected_loc_name}<br><b>Vs30:</b> {loc_vs30} m/s<br><b>Amplification:</b> {loc_amp}x",
        tooltip=f"📍 {selected_loc_name} (Vs30: {loc_vs30} m/s)",
        icon=folium.Icon(color="blue", icon="info-sign")
    ).add_to(m)

    m = add_vs30_heatmap_overlay(m, tif_path=TIF_PATH, opacity=heatmap_opacity)

    if show_faults:
        fault_group = folium.FeatureGroup(name="⚠️ Tectonic Fault Lines")
        for fault_name, coords in BD_FAULT_LINES.items():
            folium.PolyLine(
                locations=coords,
                color="#d90429",
                weight=3.5,
                dash_array="8, 6",
                tooltip=f"Fault: {fault_name}"
            ).add_to(fault_group)
        fault_group.add_to(m)

    quake_group = folium.FeatureGroup(name="🔴 Live Earthquakes")
    for _, row in df_processed.tail(map_count).iterrows():
        mag = row["magnitude"]
        color = "#d90429" if mag >= 5.0 else ("#f77f00" if mag >= 4.0 else "#2a9d8f")

        popup_html = f"""
        <b>স্থান:</b> {row['place']}<br>
        <b>মাত্রা:</b> M {mag} | <b>গভীরতা:</b> {row['depth_km']} km<br>
        <b>নিকটতম ফল্ট:</b> {row['nearest_fault']} ({row['fault_dist_km']} km)<br>
        <b>মাটির ধরন:</b> {row['soil_class']} (Vs30: {row['vs30_ms']} m/s)<br>
        <b>কম্পন বিবর্ধন:</b> {row['soil_amp']}x | <b>Risk Score:</b> {row['damage_risk_score']}/100<br>
        <b>সময় (BD):</b> {row['time_bd'].strftime('%Y-%m-%d %I:%M %p')}
        """
        folium.CircleMarker(
            location=[row["latitude"], row["longitude"]],
            radius=mag * 2.3,
            popup=folium.Popup(popup_html, max_width=290),
            color=color,
            fill=True,
            fill_color=color,
            fill_opacity=0.7
        ).add_to(quake_group)
    quake_group.add_to(m)

    folium.LayerControl(collapsed=False).add_to(m)
    st_folium(m, width=750, height=520)
    st.caption("📍 নীল পিন: নির্বাচিত এলাকা | 🔴 লাল ড্যাশ রেখা: টেকটোনিক ফল্ট | 🟢 M < 4.0 | 🟠 M 4.0–4.9 | 🔴 M ≥ 5.0")

with right_col:
    st.subheader("📊 ফল্ট লাইনভিত্তিক আগামী ৩০ দিনের সম্ভাব্যতা")
    st.markdown("**Poisson Seismic Hazard Model** অনুযায়ী প্রতিটি ফল্ট অঞ্চলে আগামী ৩০ দিনে অন্তত একটি **M ≥ 4.5** কম্পনের গাণিতিক সম্ভাবনা:")

    total_days = max((df_processed["time_bd"].max() - df_processed["time_bd"].min()).days, 1)

    for fault_name, group in df_processed.groupby("nearest_fault"):
        sig_quakes = group[group["magnitude"] >= 4.5]
        daily_rate = len(sig_quakes) / total_days
        prob_30_days = (1 - np.exp(-daily_rate * 30)) * 100
        short_name = fault_name.split("(")[0].strip()

        st.write(f"**{short_name}**")
        st.progress(min(int(prob_30_days), 100))
        st.caption(f"৩০ দিনের সম্ভাব্যতা: **{prob_30_days:.2f}%** (গত {years_filter} বছরে M≥4.5 কম্পন: {len(sig_quakes)} বার)")

    st.divider()
    st.warning("⚠️ **বিজ্ঞানসম্মত সতর্কতা:** ভূমিকম্পের সুনির্দিষ্ট তারিখ ও সময় পূর্বাভাস দেওয়া সম্ভব নয়। এটি রিয়েল-টাইম ডেটা, ফল্ট প্রক্সিমিটি ও Vs30 মাটির গঠনের ওপর ভিত্তি করে একটি ঝুঁকি বিশ্লেষণ মডেল।")
# ================= ৮. সর্বশেষ ১৫টি ভূমিকম্পের লাইভ ডেটা টেবিল =================
st.subheader("📋 সর্বশেষ ১৫টি ভূমিকম্পের বিস্তারিত ডেটা ও ক্ষয়ক্ষতির ঝুঁকি (BD Time)")
table_df = df_processed[[
    "time_bd", "place", "magnitude", "depth_km", "nearest_fault", "fault_dist_km", "vs30_ms", "soil_amp", "damage_risk_score"
]].tail(15).iloc[::-1]

table_df.columns = [
    "সময় (BD)", "উৎপত্তিস্থল", "মাত্রা", "গভীরতা (km)", "নিকটতম ফল্ট", "ফল্ট দূরত্ব (km)", "Vs30 (m/s)", "Amplification", "Damage Risk (0-100)"
]
st.dataframe(table_df, use_container_width=True, hide_index=True)

# ================= ৯. ৮টি বিভাগ অনুযায়ী ৬৪ জেলার তুলনামূলক র‍্যাঙ্কিং =================
st.divider()
st.subheader("📊 বাংলাদেশের ৮টি বিভাগ ও ৬৪ জেলার তুলনামূলক ভূমিকম্প ঝুঁকি বিশ্লেষণ")

district_records = []
for loc_name, (d_lat, d_lon) in BD_LOCATIONS_DB.items():
    if loc_name.startswith("Dhaka - "):
        continue

    d_vs30, d_amp, d_soil = get_vs30_and_amplification(d_lat, d_lon, vs30_ds)
    d_fault, d_dist = get_nearest_fault(d_lat, d_lon)

    sim_energy = (10 ** (0.75 * 6.5)) / max(d_dist, 15.0)
    sim_risk = min(round((sim_energy * d_amp) / 8.5, 1), 100.0)

    if sim_risk >= 70:
        risk_level = "High Risk (উচ্চ ঝুঁকি)"
    elif sim_risk >= 45:
        risk_level = "Moderate-High (মাঝারি-উচ্চ)"
    else:
        risk_level = "Moderate/Low (তুলনামূলক কম)"

    district_records.append({
        "জেলা (District)": loc_name,
        "বিভাগ (Division)": DISTRICT_DIVISION_MAP.get(loc_name, "Other"),
        "Damage Risk Score": sim_risk,
        "Soil Amplification (x)": d_amp,
        "Vs30 (m/s)": d_vs30,
        "নিকটতম ফল্ট": d_fault.split("(")[0].strip(),
        "ফল্ট দূরত্ব (km)": d_dist,
        "ঝুঁকির মাত্রা": risk_level
    })

df_districts = pd.DataFrame(district_records).sort_values(by="Damage Risk Score", ascending=False).reset_index(drop=True)
df_districts.index += 1

div_options = [
    "All Divisions (সকল ৮টি বিভাগ - ৬৪ জেলা)",
    "Dhaka (ঢাকা)", "Chattogram (চট্টগ্রাম)", "Sylhet (সিলেট)", "Mymensingh (ময়মনসিংহ)",
    "Rajshahi (রাজশাহী)", "Rangpur (রংপুর)", "Khulna (খুলনা)", "Barishal (বরিশাল)"
]

selected_division = st.selectbox("🏛️ বিভাগ নির্বাচন করুন (Division Filter):", options=div_options, index=0)

if selected_division == "All Divisions (সকল ৮টি বিভাগ - ৬৪ জেলা)":
    filtered_df = df_districts.copy()
    chart_title = "বাংলাদেশের শীর্ষ ঝুঁকিপূর্ণ জেলাসমূহ (M 6.5 Simulation)"
else:
    filtered_df = df_districts[df_districts["বিভাগ (Division)"] == selected_division].reset_index(drop=True)
    filtered_df.index += 1
    chart_title = f"{selected_division} বিভাগের সকল জেলার ঝুঁকি র‍্যাঙ্কিং"

m1, m2, m3 = st.columns(3)
m1.metric("বিভাগের গড় ঝুঁকি স্কোর", f"{filtered_df['Damage Risk Score'].mean():.1f} / 100", f"মোট জেলা: {len(filtered_df)} টি")
m2.metric("সর্বোচ্চ ঝুঁকিপূর্ণ জেলা", filtered_df.iloc[0]["জেলা (District)"].split("(")[0].strip(), f"স্কোর: {filtered_df.iloc[0]['Damage Risk Score']}/100")
m3.metric("গড় মাটির বিবর্ধন (Amplification)", f"{filtered_df['Soil Amplification (x)'].mean():.2f}x", f"গড় Vs30: {filtered_df['Vs30 (m/s)'].mean():.0f} m/s")

chart_col1, chart_col2 = st.columns([1.45, 1])

with chart_col1:
    if selected_division == "All Divisions (সকল ৮টি বিভাগ - ৬৪ জেলা)":
        top_n = st.slider("চার্টে শীর্ষ কয়টি জেলা দেখাবেন?", min_value=10, max_value=64, value=16)
        plot_df = filtered_df.head(top_n)
    else:
        plot_df = filtered_df

    fig_risk = px.bar(
        plot_df,
        x="Damage Risk Score",
        y="জেলা (District)",
        orientation="h",
        color="ঝুঁকির মাত্রা",
        color_discrete_map={
            "High Risk (উচ্চ ঝুঁকি)": "#d90429",
            "Moderate-High (মাঝারি-উচ্চ)": "#f77f00",
            "Moderate/Low (তুলনামূলক কম)": "#2a9d8f"
        },
        hover_data=["বিভাগ (Division)", "নিকটতম ফল্ট", "ফল্ট দূরত্ব (km)", "Vs30 (m/s)", "Soil Amplification (x)"],
        title=chart_title
    )
    fig_risk.update_layout(yaxis=dict(autorange="reversed"), height=480, margin=dict(l=10, r=10, t=40, b=10))
    st.plotly_chart(fig_risk, use_container_width=True)

with chart_col2:
    st.markdown(f"#### 📋 {selected_division.split('(')[0].strip()} - বিস্তারিত র‍্যাঙ্কিং টেবিল")
    st.dataframe(
        filtered_df[["জেলা (District)", "Damage Risk Score", "ফল্ট দূরত্ব (km)", "Vs30 (m/s)", "Soil Amplification (x)"]],
        use_container_width=True,
        height=440
    )

if selected_division == "All Divisions (সকল ৮টি বিভাগ - ৬৪ জেলা)":
    st.markdown("#### 🏛️ ৮টি বিভাগের গড় ভূমিকম্প ঝুঁকি তুলনা (Division-wise Average Risk)")
    div_summary = df_districts.groupby("বিভাগ (Division)", as_index=False).agg({
        "Damage Risk Score": "mean",
        "Soil Amplification (x)": "mean",
        "ফল্ট দূরত্ব (km)": "mean"
    }).sort_values(by="Damage Risk Score", ascending=False)

    fig_div = px.bar(
        div_summary,
        x="বিভাগ (Division)",
        y="Damage Risk Score",
        color="Damage Risk Score",
        color_continuous_scale="YlOrRd",
        text_auto=".1f",
        title="৮টি প্রশাসনিক বিভাগের গড় Damage Risk Score তুলনা"
    )
    fig_div.update_layout(height=360)
    st.plotly_chart(fig_div, use_container_width=True)

# ================= ১০. About, ব্যবহার নির্দেশিকা ও জরুরি করণীয় =================
st.divider()
with st.expander("ℹ️ About, ব্যবহার নির্দেশিকা ও ভূমিকম্পে জরুরি করণীয় (Safety Guide)", expanded=False):
    guide_tab1, guide_tab2 = st.tabs(["📖 অ্যাপ ব্যবহার নির্দেশিকা", "🚨 ভূমিকম্পে করণীয় ও জরুরি নম্বর"])

    with guide_tab1:
        st.markdown("""
        ### 🌍 বাংলাদেশ লাইভ ভূমিকম্প, টেকটোনিক ফল্ট ও Vs30 AI সিস্টেম
        এই ড্যাশবোর্ডটি **USGS (United States Geological Survey)**-এর লাইভ ভূমিকম্পের তথ্য, বাংলাদেশের ৫টি প্রধান টেকটোনিক ফল্ট লাইন এবং প্রকৃত ভূ-তাত্ত্বিক মাটির গঠন ($V_{s30}$ GeoTIFF র‍্যাস্টার) সমন্বয় করে তৈরি একটি ঝুঁকি বিশ্লেষণ প্ল্যাটফর্ম।

        #### 🛠️ কীভাবে ব্যবহার করবেন?
        1. **এলাকা বা জেলা যাচাই করুন:** উপরের **Location Risk Checker** বক্স থেকে আপনার জেলা অথবা ঢাকার নির্দিষ্ট এলাকা (যেমন: সবুজবাগ, মিরপুর, উত্তরা, পুরান ঢাকা) নির্বাচন করুন—অথবা নিজস্ব Latitude/Longitude দিন।
        2. **মাটির ধরন ও বিবর্ধন ($V_{s30}$) বুঝুন:**
           - **$V_{s30}$ (m/s):** মাটির উপরের ৩০ মিটার স্তরে ভূকম্পন তরঙ্গের গতিবেগ। মান যত কম (যেমন ১৮০–২৪০ m/s), মাটি তত নরম পলিযুক্ত।
           - **Amplification (গুণ):** শক্ত শিলার তুলনায় আপনার এলাকার নরম মাটিতে ভূমিকম্পের ঝাঁকুনি কত গুণ বেশি অনুভূত হতে পারে তা নির্দেশ করে।
        3. **লাইভ ম্যাপ ও হিটম্যাপ:** ম্যাপের ডান পাশের লেয়ার কন্ট্রোল থেকে **Vs30 Soil Heatmap** (লাল = নরম মাটি/বেশি বিবর্ধন, সবুজ = শক্ত মাটি) এবং **Tectonic Fault Lines** চালু বা বন্ধ করতে পারবেন।
        4. **৬৪ জেলার তুলনা:** নিচের বিভাগীয় ফিল্টার ব্যবহার করে ৮টি বিভাগ ও ৬৪ জেলার মধ্যে তুলনামূলক ঝুঁকি র‍্যাঙ্কিং দেখুন।

        #### ⚠️ গুরুত্বপূর্ণ বৈজ্ঞানিক সতর্কতা
        - **ভূমিকম্পের সুনির্দিষ্ট তারিখ, সময় বা মাত্রা আগে থেকে পূর্বাভাস দেওয়া বিজ্ঞানের পক্ষে সম্ভব নয়।**
        - এই অ্যাপে প্রদর্শিত **AI Probability** এবং **Poisson ৩০ দিনের সম্ভাব্যতা** কেবল অতীতের ভূমিকম্পের হার, ফল্ট লাইনের দূরত্ব এবং স্থানীয় মাটির গঠনের ওপর ভিত্তি করে একটি গাণিতিক ঝুঁকি মূল্যায়ন মাত্র।
        """)

    with guide_tab2:
        st.error("📞 **বাংলাদেশ জরুরি সেবা (২৪/৭ টোল-ফ্রি):** জাতীয় জরুরি সেবা: **৯৯৯** | ফায়ার সার্ভিস ও সিভিল ডিফেন্স: **১০২** | দুর্যোগ আগাম বার্তা (IVR): **১০৯০**")

        s_col1, s_col2, s_col3 = st.columns(3)
        with s_col1:
            st.markdown("""
            #### 🟡 ভূমিকম্পের আগে (প্রস্তুতি)
            - ভারী আলমারি, বুকশেলফ ও টিভি দেয়ালের সাথে শক্ত করে আটকে রাখুন।
            - একটি **জরুরি ব্যাগ (Emergency Kit)** প্রস্তুত রাখুন (টর্চলাইট, অতিরিক্ত ব্যাটারি, শুকনো খাবার, পানি, ফার্স্ট এইড বক্স, প্রয়োজনীয় ওষুধ ও বাঁশি)।
            - বাসার গ্যাস, বিদ্যুৎ ও পানির মেইন সুইচ কোথায় তা পরিবারের সবাইকে চিনিয়ে রাখুন।
            """)

        with s_col2:
            st.markdown("""
            #### 🔴 ভূমিকম্প চলাকালীন (Drop, Cover, Hold On)
            - আতঙ্কিত হয়ে তাড়াহুড়ো করে সিঁড়ি দিয়ে নামবেন না বা লিফট ব্যবহার করবেন না।
            - **বসে পড়ুন (Drop), শক্ত টেবিল বা ডেস্কের নিচে আশ্রয় নিন (Cover) এবং শক্ত করে ধরে রাখুন (Hold On)।**
            - জানালা, কাঁচের দরজা, আয়না ও ভারী আসবাবপত্র থেকে দূরে থাকুন; হাত বা বালিশ দিয়ে মাথা ও ঘাড় ঢেকে রাখুন।
            - খোলা জায়গায় থাকলে ভবন, বৈদ্যুতিক খুঁটি ও গাছ থেকে দূরে সরে যান।
            """)

        with s_col3:
            st.markdown("""
            #### 🟢 ভূমিকম্পের পরে (সতর্কতা)
            - মূল কম্পনের পর **আফটারশক (Aftershock)** হতে পারে, তাই সতর্ক থাকুন।
            - গ্যাসের গন্ধ পেলে বা শর্ট-সার্কিট দেখলে দ্রুত মেইন সুইচ বন্ধ করুন; দিয়াশলাই বা লাইটার জ্বালাবেন না।
            - ধ্বংসস্তূপে আটকা পড়লে চিৎকার করে শক্তি নষ্ট না করে বাঁশি বাজান বা দেয়ালে/পাইপে শব্দ করুন।
            """)
