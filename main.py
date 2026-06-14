import os
import sys
import numpy as np
import json

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_DIR = os.path.join(BASE_DIR, "output")
FIGURES_DIR = os.path.join(OUTPUT_DIR, "figures")

os.makedirs(FIGURES_DIR, exist_ok=True)

from generate_pointcloud import generate_staircase_pointcloud
from segmentation import (
    segment_ransac,
    segment_pca_normal,
    segment_dbscan_clustering,
    hybrid_segmentation,
)
from evaluation import (
    plot_pointcloud_3d,
    plot_side_view,
    plot_comparison,
    plot_confusion_matrix_cm,
    compute_metrics,
    compute_multiclass_metrics,
    print_metrics_table,
    plot_noise_analysis,
    plot_method_comparison_bar,
)


def main():
    print("=" * 80)
    print("STAIRCASE POINT CLOUD SEGMENTATION - Mini Project UAS")
    print("=" * 80)

    print("\n[1/6] Generating Staircase Point Cloud...")
    WIDTH = 2.5
    NUM_STEPS = 4
    STEP_HEIGHT = 0.18
    TREAD_DEPTH = 0.30
    NOISE_STD = 0.02
    NUM_TREAD = 3000
    NUM_RISER = 1500
    NUM_OUTLIERS = 500

    points, gt_labels = generate_staircase_pointcloud(
        width=WIDTH,
        num_steps=NUM_STEPS,
        step_height=STEP_HEIGHT,
        tread_depth=TREAD_DEPTH,
        noise_std=NOISE_STD,
        num_tread_points=NUM_TREAD,
        num_riser_points=NUM_RISER,
        num_outliers=NUM_OUTLIERS,
    )

    total_points = len(points)
    print(f"  Total points generated: {total_points}")
    print(f"  Tread points: {np.sum(gt_labels == 1)}")
    print(f"  Riser points: {np.sum(gt_labels == 2)}")
    print(f"  Outlier points: {np.sum(gt_labels == 3)}")
    print(f"  Point cloud range X: [{points[:,0].min():.3f}, {points[:,0].max():.3f}]")
    print(f"  Point cloud range Y: [{points[:,1].min():.3f}, {points[:,1].max():.3f}]")
    print(f"  Point cloud range Z: [{points[:,2].min():.3f}, {points[:,2].max():.3f}]")

    np.save(os.path.join(OUTPUT_DIR, "pointcloud.npy"), points)
    np.save(os.path.join(OUTPUT_DIR, "ground_truth_labels.npy"), gt_labels)

    print("\n[2/6] Visualizing Raw Point Cloud...")
    plot_pointcloud_3d(points, gt_labels, "Raw Point Cloud - Ground Truth (4-Step Staircase)",
                       os.path.join(FIGURES_DIR, "01_raw_pointcloud_3d.png"))
    plot_side_view(points, gt_labels, "Side View - Ground Truth",
                   os.path.join(FIGURES_DIR, "02_side_view_gt.png"))

    all_metrics = {}
    all_multiclass = {}
    all_pred_labels = {}

    print("\n[3/6] Running RANSAC Plane Fitting Segmentation...")
    ransac_labels = segment_ransac(points, distance_threshold=0.03, max_iterations=1000, min_inliers=100)
    all_pred_labels["RANSAC"] = ransac_labels
    all_metrics["RANSAC"] = compute_metrics(gt_labels, ransac_labels)
    all_multiclass["RANSAC"] = compute_multiclass_metrics(gt_labels, ransac_labels)

    print(f"  Tread detected: {np.sum(ransac_labels == 1)}")
    print(f"  Riser detected: {np.sum(ransac_labels == 2)}")
    print(f"  Other detected: {np.sum(ransac_labels == 3)}")

    plot_comparison(points, gt_labels, ransac_labels, "RANSAC", FIGURES_DIR)
    plot_confusion_matrix_cm(gt_labels, ransac_labels, "RANSAC", FIGURES_DIR)
    np.save(os.path.join(OUTPUT_DIR, "pred_ransac.npy"), ransac_labels)

    print("\n[4/6] Running PCA + Normal Vector Analysis Segmentation...")
    pca_labels, normals, eigenvalue_ratios = segment_pca_normal(points, k=20)
    all_pred_labels["PCA+Normal"] = pca_labels
    all_metrics["PCA+Normal"] = compute_metrics(gt_labels, pca_labels)
    all_multiclass["PCA+Normal"] = compute_multiclass_metrics(gt_labels, pca_labels)

    print(f"  Tread detected: {np.sum(pca_labels == 1)}")
    print(f"  Riser detected: {np.sum(pca_labels == 2)}")
    print(f"  Other detected: {np.sum(pca_labels == 3)}")

    plot_comparison(points, gt_labels, pca_labels, "PCA+Normal", FIGURES_DIR)
    plot_confusion_matrix_cm(gt_labels, pca_labels, "PCA+Normal", FIGURES_DIR)
    np.save(os.path.join(OUTPUT_DIR, "pred_pca.npy"), pca_labels)

    print("\n[5/6] Running DBSCAN Clustering + Slope Analysis...")
    dbscan_labels, cluster_ids = segment_dbscan_clustering(points, eps=0.08, min_samples=15)
    all_pred_labels["DBSCAN+Slope"] = dbscan_labels
    all_metrics["DBSCAN+Slope"] = compute_metrics(gt_labels, dbscan_labels)
    all_multiclass["DBSCAN+Slope"] = compute_multiclass_metrics(gt_labels, dbscan_labels)

    print(f"  Tread detected: {np.sum(dbscan_labels == 1)}")
    print(f"  Riser detected: {np.sum(dbscan_labels == 2)}")
    print(f"  Other detected: {np.sum(dbscan_labels == 3)}")
    print(f"  Number of clusters: {cluster_ids.max() + 1}")

    plot_comparison(points, gt_labels, dbscan_labels, "DBSCAN+Slope", FIGURES_DIR)
    plot_confusion_matrix_cm(gt_labels, dbscan_labels, "DBSCAN+Slope", FIGURES_DIR)
    np.save(os.path.join(OUTPUT_DIR, "pred_dbscan.npy"), dbscan_labels)

    print("\n[5b/6] Running Hybrid Segmentation (PCA+RANSAC+DBSCAN)...")
    hybrid_labels = hybrid_segmentation(points)
    all_pred_labels["Hybrid (PCA+RANSAC+DBSCAN)"] = hybrid_labels
    all_metrics["Hybrid (PCA+RANSAC+DBSCAN)"] = compute_metrics(gt_labels, hybrid_labels)
    all_multiclass["Hybrid (PCA+RANSAC+DBSCAN)"] = compute_multiclass_metrics(gt_labels, hybrid_labels)

    print(f"  Tread detected: {np.sum(hybrid_labels == 1)}")
    print(f"  Riser detected: {np.sum(hybrid_labels == 2)}")
    print(f"  Other detected: {np.sum(hybrid_labels == 3)}")

    plot_comparison(points, gt_labels, hybrid_labels, "Hybrid", FIGURES_DIR)
    plot_confusion_matrix_cm(gt_labels, hybrid_labels, "Hybrid", FIGURES_DIR)
    np.save(os.path.join(OUTPUT_DIR, "pred_hybrid.npy"), hybrid_labels)

    print("\n[6/6] Computing Evaluation Metrics...")
    print_metrics_table(all_metrics)

    plot_method_comparison_bar(all_metrics, FIGURES_DIR)

    print("\n[6b/6] Noise Sensitivity Analysis...")
    noise_levels = [0.005, 0.01, 0.02, 0.03, 0.05, 0.08]
    noise_results = {}

    for nl in noise_levels:
        print(f"  Testing noise level: {nl}")
        pts_noise, gt_noise = generate_staircase_pointcloud(
            width=WIDTH, num_steps=NUM_STEPS, step_height=STEP_HEIGHT,
            tread_depth=TREAD_DEPTH, noise_std=nl, random_seed=99,
        )

        r_noise = segment_ransac(pts_noise, distance_threshold=0.03, max_iterations=500)
        p_noise, _, _ = segment_pca_normal(pts_noise, k=20)
        d_noise, _ = segment_dbscan_clustering(pts_noise, eps=0.08, min_samples=15)

        noise_results[nl] = {
            "RANSAC": compute_metrics(gt_noise, r_noise),
            "PCA+Normal": compute_metrics(gt_noise, p_noise),
            "DBSCAN+Slope": compute_metrics(gt_noise, d_noise),
        }

    plot_noise_analysis(noise_results, FIGURES_DIR)

    print("\n[Done] Saving all results...")

    results_summary = {
        "parameters": {
            "width": WIDTH,
            "num_steps": NUM_STEPS,
            "step_height": STEP_HEIGHT,
            "tread_depth": TREAD_DEPTH,
            "noise_std": NOISE_STD,
            "total_points": int(total_points),
            "num_tread": int(np.sum(gt_labels == 1)),
            "num_riser": int(np.sum(gt_labels == 2)),
            "num_outliers": int(np.sum(gt_labels == 3)),
        },
        "metrics": {},
        "multiclass": {},
        "noise_analysis": {},
    }

    for method, m in all_metrics.items():
        results_summary["metrics"][method] = {k: float(v) for k, v in m.items()}

    for method, m in all_multiclass.items():
        mc = {}
        for k, v in m.items():
            if isinstance(v, dict):
                mc[k] = {kk: float(vv) if isinstance(vv, (int, float, np.floating)) else vv for kk, vv in v.items()}
            elif isinstance(v, (int, float, np.floating)):
                mc[k] = float(v)
        results_summary["multiclass"][method] = mc

    for nl, methods in noise_results.items():
        results_summary["noise_analysis"][str(nl)] = {}
        for method, m in methods.items():
            results_summary["noise_analysis"][str(nl)][method] = {k: float(v) for k, v in m.items()}

    with open(os.path.join(OUTPUT_DIR, "results_summary.json"), "w") as f:
        json.dump(results_summary, f, indent=2, default=str)

    print(f"\nResults saved to: {OUTPUT_DIR}")
    print(f"Figures saved to: {FIGURES_DIR}")
    print("\nAll processing complete!")

    return points, gt_labels, all_pred_labels, all_metrics


if __name__ == "__main__":
    main()
