import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import os
import sys

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE_DIR, 'segmentation-code'))

from generate_pointcloud import generate_staircase_pointcloud
from segmentation import segment_ransac, segment_pca_normal, segment_dbscan_clustering, hybrid_segmentation
from evaluation import get_colors_for_labels, LABEL_MAP, LABEL_COLORS

OUTPUT_DIR = os.path.join(BASE_DIR, "output", "figures")
os.makedirs(OUTPUT_DIR, exist_ok=True)

points, gt_labels = generate_staircase_pointcloud()
ransac_labels = segment_ransac(points, distance_threshold=0.03, max_iterations=2000, min_inliers=50)
pca_labels, _, _ = segment_pca_normal(points, k=20)
dbscan_labels, _ = segment_dbscan_clustering(points, eps=0.05, min_samples=10)
hybrid_labels = hybrid_segmentation(points)

all_labels = {
    'Ground Truth': gt_labels,
    'RANSAC': ransac_labels,
    'PCA+Normal': pca_labels,
    'DBSCAN+Slope': dbscan_labels,
    'Hybrid (PCA+RANSAC+DBSCAN)': hybrid_labels,
}

fig = plt.figure(figsize=(25, 20))
fig.suptitle('Staircase Point Cloud Segmentation - 5 Views Comparison', fontsize=20, fontweight='bold', y=0.98)

elevations = [30, 25, 20]
azimuths = [135, 45, 225]
views = ['View 1 (elev=30, azim=135)', 'View 2 (elev=25, azim=45)', 'View 3 (elev=20, azim=225)']

row = 0
for method_name, labels in all_labels.items():
    colors = get_colors_for_labels(labels)
    for col, (elev, azim, view_name) in enumerate(zip(elevations, azimuths, views)):
        idx = row * 3 + col + 1
        ax = fig.add_subplot(5, 3, idx, projection='3d')
        ax.scatter(points[:, 0], points[:, 1], points[:, 2], c=colors, s=1.0, alpha=0.8)
        ax.set_xlabel('X (m)', fontsize=8)
        ax.set_ylabel('Y (m)', fontsize=8)
        ax.set_zlabel('Z (m)', fontsize=8)
        ax.set_title(f'{method_name}\n{view_name}', fontsize=9, fontweight='bold')
        ax.view_init(elev=elev, azim=azim)
        ax.tick_params(labelsize=6)

        if row == 0 and col == 0:
            unique_labels = np.unique(labels)
            for label_id in unique_labels:
                count = np.sum(labels == label_id)
                ax.scatter([], [], [], c=[LABEL_COLORS[label_id]], s=30, label=f'{LABEL_MAP[label_id]}')
            ax.legend(loc='upper left', fontsize=7)
    row += 1

plt.tight_layout()
save_path = os.path.join(OUTPUT_DIR, "multi_view_comparison.png")
plt.savefig(save_path, dpi=200, bbox_inches='tight')
plt.close()
print(f"Saved: {save_path}")

fig = plt.figure(figsize=(20, 15))
fig.suptitle('3D Multi-Angle View - Ground Truth Point Cloud', fontsize=18, fontweight='bold')

colors_gt = get_colors_for_labels(gt_labels)
angles = [(30, 135), (30, 45), (30, 225), (30, 315),
          (60, 135), (60, 45), (60, 225), (60, 315),
          (10, 135)]

for i, (elev, azim) in enumerate(angles):
    ax = fig.add_subplot(3, 3, i + 1, projection='3d')
    ax.scatter(points[:, 0], points[:, 1], points[:, 2], c=colors_gt, s=1.5, alpha=0.8)
    ax.set_xlabel('X (m)', fontsize=8)
    ax.set_ylabel('Y (m)', fontsize=8)
    ax.set_zlabel('Z (m)', fontsize=8)
    ax.set_title(f'elev={elev}, azim={azim}', fontsize=10)
    ax.view_init(elev=elev, azim=azim)
    ax.tick_params(labelsize=6)

    if i == 0:
        unique_labels = np.unique(gt_labels)
        for label_id in unique_labels:
            count = np.sum(gt_labels == label_id)
            ax.scatter([], [], [], c=[LABEL_COLORS[label_id]], s=30, label=f'{LABEL_MAP[label_id]} ({count})')
        ax.legend(loc='upper left', fontsize=7)

plt.tight_layout()
save_path = os.path.join(OUTPUT_DIR, "ground_truth_multi_angle.png")
plt.savefig(save_path, dpi=200, bbox_inches='tight')
plt.close()
print(f"Saved: {save_path}")

fig = plt.figure(figsize=(20, 15))
fig.suptitle('Segmentation Results - Multi-Angle 3D View', fontsize=18, fontweight='bold')

methods = [('RANSAC', ransac_labels), ('PCA+Normal', pca_labels), ('DBSCAN+Slope', dbscan_labels)]
view_angles = [(30, 135), (30, 45), (30, 225)]

row = 0
for method_name, labels in methods:
    colors = get_colors_for_labels(labels)
    for col, (elev, azim) in enumerate(view_angles):
        idx = row * 3 + col + 1
        ax = fig.add_subplot(3, 3, idx, projection='3d')
        ax.scatter(points[:, 0], points[:, 1], points[:, 2], c=colors, s=1.5, alpha=0.8)
        ax.set_xlabel('X (m)', fontsize=8)
        ax.set_ylabel('Y (m)', fontsize=8)
        ax.set_zlabel('Z (m)', fontsize=8)
        ax.set_title(f'{method_name}\n(elev={elev}, azim={azim})', fontsize=10, fontweight='bold')
        ax.view_init(elev=elev, azim=azim)
        ax.tick_params(labelsize=6)

        if col == 0:
            unique_labels = np.unique(labels)
            for label_id in unique_labels:
                count = np.sum(labels == label_id)
                ax.scatter([], [], [], c=[LABEL_COLORS[label_id]], s=30, label=f'{LABEL_MAP[label_id]} ({count})')
            ax.legend(loc='upper left', fontsize=7)
    row += 1

plt.tight_layout()
save_path = os.path.join(OUTPUT_DIR, "segmentation_multi_angle.png")
plt.savefig(save_path, dpi=200, bbox_inches='tight')
plt.close()
print(f"Saved: {save_path}")

fig = plt.figure(figsize=(20, 8))
fig.suptitle('Top-Down View (Bird Eye) - All Methods', fontsize=16, fontweight='bold')

all_methods = [
    ('Ground Truth', gt_labels),
    ('RANSAC', ransac_labels),
    ('PCA+Normal', pca_labels),
    ('DBSCAN+Slope', dbscan_labels),
    ('Hybrid', hybrid_labels),
]

for i, (name, labels) in enumerate(all_methods):
    ax = fig.add_subplot(1, 5, i + 1)
    colors = get_colors_for_labels(labels)
    ax.scatter(points[:, 0], points[:, 1], c=colors, s=2, alpha=0.8)
    ax.set_xlabel('X (m)')
    ax.set_ylabel('Y (m)')
    ax.set_title(name, fontsize=11, fontweight='bold')
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)

    if i == 0:
        unique_labels = np.unique(labels)
        for label_id in unique_labels:
            count = np.sum(labels == label_id)
            ax.scatter([], [], c=[LABEL_COLORS[label_id]], s=30, label=f'{LABEL_MAP[label_id]}')
        ax.legend(loc='lower right', fontsize=7)

plt.tight_layout()
save_path = os.path.join(OUTPUT_DIR, "top_down_view_comparison.png")
plt.savefig(save_path, dpi=200, bbox_inches='tight')
plt.close()
print(f"Saved: {save_path}")

fig = plt.figure(figsize=(20, 8))
fig.suptitle('Front View - All Methods', fontsize=16, fontweight='bold')

for i, (name, labels) in enumerate(all_methods):
    ax = fig.add_subplot(1, 5, i + 1)
    colors = get_colors_for_labels(labels)
    ax.scatter(points[:, 0], points[:, 2], c=colors, s=2, alpha=0.8)
    ax.set_xlabel('X (m)')
    ax.set_ylabel('Z (m)')
    ax.set_title(name, fontsize=11, fontweight='bold')
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)

    if i == 0:
        unique_labels = np.unique(labels)
        for label_id in unique_labels:
            count = np.sum(labels == label_id)
            ax.scatter([], [], c=[LABEL_COLORS[label_id]], s=30, label=f'{LABEL_MAP[label_id]}')
        ax.legend(loc='lower right', fontsize=7)

plt.tight_layout()
save_path = os.path.join(OUTPUT_DIR, "front_view_comparison.png")
plt.savefig(save_path, dpi=200, bbox_inches='tight')
plt.close()
print(f"Saved: {save_path}")

fig = plt.figure(figsize=(15, 12))
fig.suptitle('Detailed 3D Comparison - Best Views', fontsize=16, fontweight='bold')

methods_for_detail = [
    ('Ground Truth', gt_labels),
    ('PCA+Normal (Best)', pca_labels),
    ('Hybrid (PCA+RANSAC+DBSCAN)', hybrid_labels),
]

detail_angles = [(35, 120), (25, 60), (45, 200)]

for row, (name, labels) in enumerate(methods_for_detail):
    colors = get_colors_for_labels(labels)
    for col, (elev, azim) in enumerate(detail_angles):
        idx = row * 3 + col + 1
        ax = fig.add_subplot(3, 3, idx, projection='3d')
        ax.scatter(points[:, 0], points[:, 1], points[:, 2], c=colors, s=2, alpha=0.8)
        ax.set_xlabel('X (m)')
        ax.set_ylabel('Y (m)')
        ax.set_zlabel('Z (m)')
        ax.set_title(f'{name}\nView {col+1}', fontsize=10, fontweight='bold')
        ax.view_init(elev=elev, azim=azim)

        if col == 0:
            unique_labels = np.unique(labels)
            for label_id in unique_labels:
                count = np.sum(labels == label_id)
                ax.scatter([], [], [], c=[LABEL_COLORS[label_id]], s=40, label=f'{LABEL_MAP[label_id]} ({count})')
            ax.legend(loc='upper left', fontsize=8)

plt.tight_layout()
save_path = os.path.join(OUTPUT_DIR, "detailed_3d_comparison.png")
plt.savefig(save_path, dpi=200, bbox_inches='tight')
plt.close()
print(f"Saved: {save_path}")

print("\n" + "="*80)
print("VERIFICATION OF METRICS CALCULATION")
print("="*80)

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, jaccard_score, confusion_matrix

print("\n1. BINARY CLASSIFICATION (Walkable vs Not Walkable)")
print("-" * 80)

for method_name, labels in [('RANSAC', ransac_labels), ('PCA+Normal', pca_labels), ('DBSCAN+Slope', dbscan_labels), ('Hybrid', hybrid_labels)]:
    gt_binary = (gt_labels == 1).astype(int)
    pred_binary = (labels == 1).astype(int)

    TP = np.sum((gt_binary == 1) & (pred_binary == 1))
    TN = np.sum((gt_binary == 0) & (pred_binary == 0))
    FP = np.sum((gt_binary == 0) & (pred_binary == 1))
    FN = np.sum((gt_binary == 1) & (pred_binary == 0))

    accuracy = (TP + TN) / (TP + TN + FP + FN)
    precision = TP / (TP + FP) if (TP + FP) > 0 else 0
    recall = TP / (TP + FN) if (TP + FN) > 0 else 0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    iou = TP / (TP + FP + FN) if (TP + FP + FN) > 0 else 0

    print(f"\n{method_name}:")
    print(f"  TP={TP}, TN={TN}, FP={FP}, FN={FN}")
    print(f"  Accuracy:  (TP+TN)/(TP+TN+FP+FN) = ({TP}+{TN})/({TP}+{TN}+{FP}+{FN}) = {accuracy:.4f}")
    print(f"  Precision: TP/(TP+FP) = {TP}/({TP}+{FP}) = {precision:.4f}")
    print(f"  Recall:    TP/(TP+FN) = {TP}/({TP}+{FN}) = {recall:.4f}")
    print(f"  F1-Score:  2*P*R/(P+R) = 2*{precision:.4f}*{recall:.4f}/({precision:.4f}+{recall:.4f}) = {f1:.4f}")
    print(f"  IoU:       TP/(TP+FP+FN) = {TP}/({TP}+{FP}+{FN}) = {iou:.4f}")

    accuracy_sklearn = accuracy_score(gt_binary, pred_binary)
    precision_sklearn = precision_score(gt_binary, pred_binary, zero_division=0)
    recall_sklearn = recall_score(gt_binary, pred_binary, zero_division=0)
    f1_sklearn = f1_score(gt_binary, pred_binary, zero_division=0)
    iou_sklearn = jaccard_score(gt_binary, pred_binary, zero_division=0)

    print(f"\n  Verification (sklearn):")
    print(f"    Accuracy:  {accuracy_sklearn:.4f} [OK]" if abs(accuracy - accuracy_sklearn) < 0.001 else f"    Accuracy:  {accuracy_sklearn:.4f} [MISMATCH]")
    print(f"    Precision: {precision_sklearn:.4f} [OK]" if abs(precision - precision_sklearn) < 0.001 else f"    Precision: {precision_sklearn:.4f} [MISMATCH]")
    print(f"    Recall:    {recall_sklearn:.4f} [OK]" if abs(recall - recall_sklearn) < 0.001 else f"    Recall:    {recall_sklearn:.4f} [MISMATCH]")
    print(f"    F1-Score:  {f1_sklearn:.4f} [OK]" if abs(f1 - f1_sklearn) < 0.001 else f"    F1-Score:  {f1_sklearn:.4f} [MISMATCH]")
    print(f"    IoU:       {iou_sklearn:.4f} [OK]" if abs(iou - iou_sklearn) < 0.001 else f"    IoU:       {iou_sklearn:.4f} [MISMATCH]")

print("\n\n2. MULTI-CLASS CONFUSION MATRIX")
print("-" * 80)

for method_name, labels in [('RANSAC', ransac_labels), ('PCA+Normal', pca_labels), ('DBSCAN+Slope', dbscan_labels)]:
    cm = confusion_matrix(gt_labels, labels, labels=[1, 2, 3])
    print(f"\n{method_name}:")
    print("        Predicted")
    print("        Tread  Riser  Other")
    print(f"  Tread  {cm[0][0]:5d}  {cm[0][1]:5d}  {cm[0][2]:5d}")
    print(f"  Riser  {cm[1][0]:5d}  {cm[1][1]:5d}  {cm[1][2]:5d}")
    print(f"  Other  {cm[2][0]:5d}  {cm[2][1]:5d}  {cm[2][2]:5d}")

print("\n" + "="*80)
print("ALL VISUALIZATIONS AND VERIFICATIONS COMPLETE!")
print("="*80)
