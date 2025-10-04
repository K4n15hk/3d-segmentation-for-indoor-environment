import open3d as o3d
import numpy as np
import matplotlib.pyplot as plt

# pcd_point_cloud = o3d.data.PLYPointCloud()
# pcd = o3d.io.read_point_cloud(pcd_point_cloud.path)

npy_file = "/home/pacman/Downloads/s3dis/Area_1/office_27/"
coords = np.load(npy_file + "coord.npy")
colors = np.load(npy_file + "color.npy") / 255.0  # normalize
pcd = o3d.geometry.PointCloud()
pcd.points = o3d.utility.Vector3dVector(coords)
pcd.colors = o3d.utility.Vector3dVector(colors)

o3d.visualization.draw_geometries([pcd],
                                  zoom=0.3412,
                                  front=[0.4257, -0.2125, -0.8795],
                                  lookat=[2.6172, 2.0475, 1.532],
                                  up=[-0.0694, -0.9768, 0.2024])

# -------------------------
# 2. Denoise
# -------------------------
pcd, ind = pcd.remove_statistical_outlier(nb_neighbors=20,
                                          std_ratio=2.0)
print("After denoising:", np.asarray(pcd.points).shape[0])

# -------------------------
# 3. Downsample
# -------------------------
pcd = pcd.voxel_down_sample(voxel_size=0.02)
print("After downsampling:", np.asarray(pcd.points).shape[0])


o3d.visualization.draw_geometries([pcd],
                                  zoom=0.3412,
                                  front=[0.4257, -0.2125, -0.8795],
                                  lookat=[2.6172, 2.0475, 1.532],
                                  up=[-0.0694, -0.9768, 0.2024])

# -------------------------
# 4. Find planes iteratively
# -------------------------
planes = []
remaining_cloud = pcd
threshold = None  # will be set after first plane
while True:
    # Segment plane
    plane_model, inliers = remaining_cloud.segment_plane(
        distance_threshold=0.03,
        ransac_n=3,
        num_iterations=1000
    )

    if len(inliers) == 0:
        break

    # If first plane, initialize threshold
    if threshold is None:
        threshold = int(1/3 * len(inliers))
        print(f"First plane has {len(inliers)} points → "
              f"threshold set to {threshold}")
    # Check significance
    if len(inliers) < threshold:
        print("No more significant planes found.")
        break

    [a, b, c, d] = plane_model
    print(f"Plane {len(planes)+1}: {a:.2f}x + {b:.2f}y + "
          f"{c:.2f}z + {d:.2f} = 0 ({len(inliers)} points)")

    # Extract plane
    inlier_cloud = remaining_cloud.select_by_index(inliers)
    inlier_cloud.paint_uniform_color(np.random.rand(3))  # random color
    planes.append(inlier_cloud)

    # Remove plane
    remaining_cloud = remaining_cloud.select_by_index(inliers, invert=True)

o3d.visualization.draw_geometries(planes,
                                  zoom=0.5,
                                  front=[0, 0, -1],   # camera looking straight down along -z
                                  lookat=[0, 0, 0],   # center of the scene
                                  up=[0, 1, 0])       # y-axis is up in the image

o3d.visualization.draw_geometries([remaining_cloud],
                                  zoom=0.8,
                                  front=[-0.5, -0.2, -0.85],
                                  lookat=[2.18, 2.06, 2.1],
                                  up=[0.12, -0.98, 0.12])


# -------------------------
# 5. Denoise
# -------------------------
pcd, ind = remaining_cloud.remove_statistical_outlier(nb_neighbors=20,
                                          std_ratio=2.0)


# -------------------------
# 6. Run DBSCAN on leftovers
# -------------------------
remaining_pcd = pcd

labels = np.array(remaining_pcd.cluster_dbscan(eps=0.05, min_points=10, print_progress=True))
max_label = labels.max()
print(f"DBSCAN found {max_label + 1} clusters (and noise)")

# Remove noise points (label == -1)
mask = labels != -1
filtered_points = np.asarray(remaining_pcd.points)[mask]
filtered_colors = np.asarray(remaining_pcd.colors)[mask]

filtered_pcd = o3d.geometry.PointCloud()
filtered_pcd.points = o3d.utility.Vector3dVector(filtered_points)
filtered_pcd.colors = o3d.utility.Vector3dVector(filtered_colors)

# Recompute labels without noise for visualization
filtered_labels = labels[mask]
max_label = filtered_labels.max()

# Assign colors by cluster
colors = plt.get_cmap("tab20")(filtered_labels / (max_label if max_label > 0 else 1))
colors = colors[:, :3]  # RGB only
filtered_pcd.colors = o3d.utility.Vector3dVector(colors)

# o3d.visualization.draw_geometries([filtered_pcd] + planes,
#                                   zoom=0.8,
#                                   front=[-0.4999, -0.1659, -0.8499],
#                                   lookat=[2.1813, 2.0619, 2.0999],
#                                   up=[0.1204, -0.9852, 0.1215])


o3d.visualization.draw_geometries([filtered_pcd]    ,
                                  zoom=0.8,
                                  front=[-0.4999, -0.1659, -0.8499],
                                  lookat=[2.1813, 2.0619, 2.0999],
                                  up=[0.1204, -0.9852, 0.1215])


#-------------------------------------
# 6) Data-driven Plane Naming & Color Coding
#-------------------------------------

# If no planes detected, skip classification
if len(planes) == 0:
    print("No planes detected, skipping classification.")
    exit()

# Compute mean heights for each plane
plane_heights = []
for plane in planes:
    z_mean = np.mean(np.asarray(plane.points)[:, 2])
    plane_heights.append(z_mean)

# Identify floor and ceiling
min_idx = np.argmin(plane_heights)
max_idx = np.argmax(plane_heights)

floor_plane = planes[min_idx]
ceiling_plane = planes[max_idx]

floor_planes = [floor_plane]
ceiling_planes = [ceiling_plane]

# All remaining are walls
wall_planes = []
for i, plane in enumerate(planes):
    if i != min_idx and i != max_idx:
        wall_planes.append(plane)

# Color them
floor_plane.paint_uniform_color([0.8, 0.8, 0])      # yellow
ceiling_plane.paint_uniform_color([0.5, 0.5, 0.5])  # gray
for wall in wall_planes:
    wall.paint_uniform_color([0.8, 0.2, 0.2])       # red

# Treat leftover points as furniture
furniture_points = remaining_cloud
furniture_points.paint_uniform_color([0.2, 0.8, 0.2])  # green

# Combine for visualization
all_classes = floor_planes + ceiling_planes + wall_planes + [furniture_points]

print("Classification complete (data-driven).")
o3d.visualization.draw_geometries(
    all_classes,
    zoom=0.8,
    front=[-0.5, -0.2, -0.85],
    lookat=[2.18, 2.06, 2.1],
    up=[0.12, -0.98, 0.12]
)


# -------------------------------------
# 7) EXPORT final labeled point cloud
# -------------------------------------

# Merge all segmented parts into a single point cloud
final_pcd = o3d.geometry.PointCloud()

for segment in all_classes:
    final_pcd += segment  # merges all labeled parts

# Save as .ply (recommended for color)
output_path = "/home/pacman/Documents/final_segmented.ply"
o3d.io.write_point_cloud(output_path, final_pcd)
print(f"Exported final point cloud to: {output_path}")
