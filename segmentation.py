import numpy as np
from sklearn.cluster import DBSCAN
from sklearn.neighbors import NearestNeighbors


def ransac_plane_fit_generic(points, distance_threshold=0.03, max_iterations=1000):
    best_inliers = []
    best_normal = None
    best_d = None

    n = len(points)
    if n < 3:
        return np.array([], dtype=int), None, None

    for _ in range(max_iterations):
        idx = np.random.choice(n, 3, replace=False)
        p1, p2, p3 = points[idx]

        v1 = p2 - p1
        v2 = p3 - p1
        normal = np.cross(v1, v2)
        norm = np.linalg.norm(normal)
        if norm < 1e-10:
            continue
        normal = normal / norm

        d = -np.dot(normal, p1)
        distances = np.abs(points @ normal + d)
        inliers = np.where(distances < distance_threshold)[0]

        if len(inliers) > len(best_inliers):
            best_inliers = inliers
            best_normal = normal.copy()
            best_d = d

            if len(inliers) > n * 0.4:
                break

    return np.array(best_inliers, dtype=int), best_normal, best_d


def segment_ransac(points, distance_threshold=0.03, max_iterations=2000, min_inliers=50):
    n = len(points)
    predicted_labels = np.zeros(n, dtype=int)
    remaining_indices = np.arange(n)
    remaining_points = points.copy()

    iteration = 0
    max_planes = 30

    while len(remaining_points) > min_inliers and iteration < max_planes:
        inliers, normal, d = ransac_plane_fit_generic(
            remaining_points, distance_threshold, max_iterations
        )

        if len(inliers) < min_inliers:
            break

        original_indices = remaining_indices[inliers]

        if abs(normal[2]) > 0.80:
            predicted_labels[original_indices] = 1
        elif abs(normal[2]) < 0.50:
            predicted_labels[original_indices] = 2
        else:
            predicted_labels[original_indices] = 3

        mask = np.ones(len(remaining_points), dtype=bool)
        mask[inliers] = False
        remaining_points = remaining_points[mask]
        remaining_indices = remaining_indices[mask]
        iteration += 1

    unlabeled = np.where(predicted_labels == 0)[0]
    predicted_labels[unlabeled] = 3

    return predicted_labels


def compute_normals_pca(points, k=20):
    actual_k = min(k, len(points))
    if actual_k < 3:
        return np.zeros((len(points), 3)), np.zeros(len(points))

    nn = NearestNeighbors(n_neighbors=actual_k)
    nn.fit(points)
    distances, indices = nn.kneighbors(points)

    normals = np.zeros_like(points)
    eigenvalue_ratios = np.zeros(len(points))

    for i in range(len(points)):
        neighbors = points[indices[i]]
        centered = neighbors - neighbors.mean(axis=0)
        cov = (centered.T @ centered) / actual_k
        eigenvalues, eigenvectors = np.linalg.eigh(cov)

        sorted_idx = np.argsort(eigenvalues)
        eigenvalues = eigenvalues[sorted_idx]
        eigenvectors = eigenvectors[:, sorted_idx]

        normals[i] = eigenvectors[:, 0]

        total = eigenvalues.sum()
        if total > 0:
            eigenvalue_ratios[i] = eigenvalues[0] / total
        else:
            eigenvalue_ratios[i] = 0

    return normals, eigenvalue_ratios


def segment_pca_normal(points, k=20, horizontal_threshold=0.6):
    normals, eigenvalue_ratios = compute_normals_pca(points, k)

    abs_normal_z = np.abs(normals[:, 2])

    predicted_labels = np.zeros(len(points), dtype=int)

    planarity_threshold = 0.3
    high_planarity = eigenvalue_ratios < planarity_threshold

    horizontal_mask = abs_normal_z > horizontal_threshold
    vertical_mask = abs_normal_z <= (1.0 - horizontal_threshold)
    ambiguous = ~horizontal_mask & ~vertical_mask

    predicted_labels[horizontal_mask & high_planarity] = 1
    predicted_labels[vertical_mask & high_planarity] = 2
    predicted_labels[ambiguous & high_planarity] = 3

    unclassified = predicted_labels == 0
    predicted_labels[unclassified & horizontal_mask] = 1
    predicted_labels[unclassified & vertical_mask] = 2
    predicted_labels[unclassified] = 3

    return predicted_labels, normals, eigenvalue_ratios


def _find_height_regions(points, step_height_approx=0.18):
    heights = points[:, 2]
    h_min, h_max = heights.min(), heights.max()

    bin_width = 0.005
    bins = np.arange(h_min - 0.01, h_max + 0.02, bin_width)
    hist, edges = np.histogram(heights, bins=bins)
    centers = (edges[:-1] + edges[1:]) / 2

    from scipy.ndimage import gaussian_filter1d
    smoothed = gaussian_filter1d(hist.astype(float), sigma=2)

    peaks = []
    for i in range(1, len(smoothed) - 1):
        if smoothed[i] > smoothed[i - 1] and smoothed[i] > smoothed[i + 1]:
            if smoothed[i] > np.max(smoothed) * 0.05:
                peaks.append((centers[i], smoothed[i]))

    if len(peaks) < 2:
        return np.array([(h_min - 0.05, h_max + 0.05)])

    peaks.sort(key=lambda x: x[0])
    filtered = [peaks[0]]
    for h, v in peaks[1:]:
        if h - filtered[-1][0] > step_height_approx * 0.4:
            filtered.append((h, v))
        elif v > filtered[-1][1]:
            filtered[-1] = (h, v)

    regions = []
    for i in range(len(filtered)):
        if i == 0:
            low = h_min - 0.05
        else:
            low = (filtered[i - 1][0] + filtered[i][0]) / 2
        if i == len(filtered) - 1:
            high = h_max + 0.05
        else:
            high = (filtered[i][0] + filtered[i + 1][0]) / 2
        regions.append((low, high))

    return np.array(regions)


def segment_dbscan_clustering(points, eps=0.05, min_samples=10):
    regions = _find_height_regions(points)

    predicted_labels = np.zeros(len(points), dtype=int)
    heights = points[:, 2]

    all_cluster_labels = np.full(len(points), -1, dtype=int)
    global_cluster_id = 0

    for layer_idx, (h_low, h_high) in enumerate(regions):
        mask = (heights >= h_low) & (heights < h_high)
        layer_count = np.sum(mask)

        if layer_count < min_samples:
            continue

        layer_pts = points[mask]
        layer_indices = np.where(mask)[0]

        xy_pts = layer_pts[:, :2]
        db = DBSCAN(eps=eps, min_samples=min_samples)
        labels_2d = db.fit_predict(xy_pts)

        for c in range(labels_2d.max() + 1):
            c_mask_local = labels_2d == c
            all_cluster_labels[layer_indices[c_mask_local]] = global_cluster_id
            global_cluster_id += 1

        noise_local = labels_2d == -1
        for idx in layer_indices[noise_local]:
            all_cluster_labels[idx] = -1

    for c in range(global_cluster_id):
        c_mask = all_cluster_labels == c
        c_pts = points[c_mask]
        n_pts = len(c_pts)

        if n_pts < 5:
            predicted_labels[c_mask] = 3
            continue

        k_val = min(15, n_pts)
        normals_c, _ = compute_normals_pca(c_pts, k=k_val)
        mean_nz = np.mean(np.abs(normals_c[:, 2]))

        z_range = c_pts[:, 2].max() - c_pts[:, 2].min()
        x_range = c_pts[:, 0].max() - c_pts[:, 0].min()
        y_range = c_pts[:, 1].max() - c_pts[:, 1].min()
        xy_spread = max(x_range, y_range)

        if mean_nz > 0.6 and xy_spread > 0.15:
            predicted_labels[c_mask] = 1
        elif mean_nz < 0.4:
            predicted_labels[c_mask] = 2
        elif mean_nz > 0.5 and z_range < 0.06:
            predicted_labels[c_mask] = 1
        else:
            predicted_labels[c_mask] = 3

    noise_mask = all_cluster_labels == -1
    for idx in np.where(noise_mask)[0]:
        p = points[idx]
        neighbors_idx = np.where(np.linalg.norm(points - p, axis=1) < 0.1)[0]
        if len(neighbors_idx) > 5:
            neighbor_labels = predicted_labels[neighbors_idx]
            unique, counts = np.unique(neighbor_labels[neighbor_labels > 0], return_counts=True)
            if len(unique) > 0:
                predicted_labels[idx] = unique[np.argmax(counts)]
            else:
                predicted_labels[idx] = 3
        else:
            predicted_labels[idx] = 3

    return predicted_labels, all_cluster_labels


def hybrid_segmentation(points):
    n = len(points)
    final_labels = np.zeros(n, dtype=int)

    pca_labels, normals, eigenvalue_ratios = segment_pca_normal(points, k=20)
    ransac_labels = segment_ransac(points, distance_threshold=0.03, max_iterations=500)

    agreement = (pca_labels == ransac_labels) & (pca_labels > 0) & (ransac_labels > 0)
    final_labels[agreement] = pca_labels[agreement]

    uncertain = final_labels == 0
    final_labels[uncertain] = pca_labels[uncertain]

    still_unlabeled = final_labels == 0
    final_labels[still_unlabeled] = 3

    return final_labels
