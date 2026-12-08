import os
import pandas as pd
import rasterio

TIF_PATH = "bd_vs30.tif"
OUTPUT_CSV = "bd_cities_vs30.csv"

def get_nehrp_class(vs30):
    """Classify shear-wave velocity (Vs30) into standard NEHRP site classes."""
    if pd.isna(vs30):
        return "Unknown"
    elif vs30 > 1500:
        return "A (Hard Rock)"
    elif vs30 > 760:
        return "B (Rock)"
    elif vs30 > 360:
        return "C (Very Dense Soil/Soft Rock)"
    elif vs30 >= 180:
        return "D (Stiff Soil)"
    else:
        return "E (Soft Soil)"

def extract_vs30_at_points(df, tif_path, lat_col="lat", lon_col="lon"):
    """Extract Vs30 values from a GeoTIFF for a DataFrame of coordinates."""
    if not os.path.exists(tif_path):
        raise FileNotFoundError(f"Could not find '{tif_path}' in {os.getcwd()}")

    with rasterio.open(tif_path) as src:
        # rasterio.sample expects (longitude, latitude) pairs
        coords = list(zip(df[lon_col], df[lat_col]))
        sampled_values = [val[0] for val in src.sample(coords)]

        nodata = src.nodata
        clean_values = []
        for v in sampled_values:
            if nodata is not None and v == nodata:
                clean_values.append(None)
            elif v <= 0:
                clean_values.append(None)
            else:
                clean_values.append(round(float(v), 2))

        df["vs30_m_s"] = clean_values
        df["nehrp_site_class"] = df["vs30_m_s"].apply(get_nehrp_class)

    return df

if __name__ == "__main__":
    # Major cities across Bangladesh to verify raster extraction
    locations = pd.DataFrame({
        "city": ["Dhaka", "Chattogram", "Sylhet", "Rangpur", "Khulna", "Rajshahi", "Barishal", "Cox's Bazar"],
        "lat": [23.8103, 22.3569, 24.8949, 25.7439, 22.8456, 24.3745, 22.7010, 21.4272],
        "lon": [90.4125, 91.7832, 91.8687, 89.2752, 89.5403, 88.6042, 90.3535, 92.0058]
    })

    result_df = extract_vs30_at_points(locations, TIF_PATH)

    print("\n--- Extracted Vs30 Values for Bangladesh Cities ---")
    print(result_df.to_string(index=False))

    result_df.to_csv(OUTPUT_CSV, index=False)
    print(f"\nSaved output to: {OUTPUT_CSV}")
