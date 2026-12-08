import rasterio
import matplotlib.pyplot as plt

# Example path if you downloaded it to your Downloads folder:
# Windows: r"C:\Users\YourName\Downloads\bd_vs30.tif"
# Mac/Linux: "/Users/yourname/Downloads/bd_vs30.tif"
file_path = "bd_vs30.tif"  # If it is in the same folder as your script

with rasterio.open(file_path) as dataset:
    vs30_data = dataset.read(1)
    print("Dimensions (rows, cols):", vs30_data.shape)
    print("Coordinate Reference System (CRS):", dataset.crs)
    print("Bounding Box:", dataset.bounds)

plt.figure(figsize=(8, 8))
plt.imshow(vs30_data, cmap='viridis')
plt.colorbar(label='Vs30 (m/s)')
plt.title('Bangladesh Vs30 Raster')
plt.show()
