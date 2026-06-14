import numpy as np


def generate_staircase_pointcloud(
    width=2.5,
    num_steps=4,
    step_height=0.18,
    tread_depth=0.30,
    noise_std=0.02,
    num_tread_points=3000,
    num_riser_points=1500,
    num_outliers=500,
    random_seed=42,
):
    np.random.seed(random_seed)

    points_list = []
    labels_list = []

    for i in range(num_steps):
        z_level = i * step_height
        y_start = i * tread_depth
        y_end = (i + 1) * tread_depth

        x_tread = np.random.uniform(0, width, num_tread_points)
        y_tread = np.random.uniform(y_start, y_end, num_tread_points)
        z_tread = z_level + np.random.normal(0, noise_std, num_tread_points)

        tread_pts = np.column_stack([x_tread, y_tread, z_tread])
        points_list.append(tread_pts)
        labels_list.append(np.ones(num_tread_points, dtype=int))

        if i > 0:
            z_bottom = (i - 1) * step_height
            z_top = i * step_height

            x_riser = np.random.uniform(0, width, num_riser_points)
            y_riser = y_start + np.random.normal(0, 0.005, num_riser_points)
            z_riser = np.random.uniform(z_bottom, z_top, num_riser_points)

            riser_pts = np.column_stack([x_riser, y_riser, z_riser])
            points_list.append(riser_pts)
            labels_list.append(np.full(num_riser_points, 2, dtype=int))

    x_out = np.random.uniform(-0.5, width + 0.5, num_outliers)
    y_out = np.random.uniform(-0.5, num_steps * tread_depth + 0.5, num_outliers)
    z_out = np.random.uniform(-0.3, num_steps * step_height + 0.5, num_outliers)
    outlier_pts = np.column_stack([x_out, y_out, z_out])
    points_list.append(outlier_pts)
    labels_list.append(np.full(num_outliers, 3, dtype=int))

    points = np.vstack(points_list)
    labels = np.concatenate(labels_list)

    shuffle_idx = np.random.permutation(len(points))
    points = points[shuffle_idx]
    labels = labels[shuffle_idx]

    return points, labels
