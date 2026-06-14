import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    jaccard_score,
    confusion_matrix,
    classification_report,
)
import os


LABEL_MAP = {0: "Unlabeled", 1: "Tread (Walkable)", 2: "Riser (Vertical)", 3: "Other/Edge"}
LABEL_COLORS = {0: [0.5, 0.5, 0.5], 1: [0.0, 0.8, 0.0], 2: [0.8, 0.0, 0.0], 3: [0.7, 0.7, 0.7]}
LABEL_NAMES_BINARY = {0: "Not Walkable", 1: "Walkable"}


def get_colors_for_labels(labels):
    colors = np.zeros((len(labels), 3))
    for label_id, color in LABEL_COLORS.items():
        mask = labels == label_id
        colors[mask] = color
    return colors


def plot_pointcloud_3d(points, labels, title, save_path, elev=25, azim=135):
    fig = plt.figure(figsize=(12, 9))
    ax = fig.add_subplot(111, projection="3d")

    colors = get_colors_for_labels(labels)
    ax.scatter(
        points[:, 0], points[:, 1], points[:, 2],
        c=colors, s=1.5, alpha=0.8, edgecolors="none",
    )

    unique_labels = np.unique(labels)
    for label_id in unique_labels:
        count = np.sum(labels == label_id)
        ax.scatter([], [], [], c=[LABEL_COLORS[label_id]], s=50,
                   label=f"{LABEL_MAP[label_id]} ({count} pts)")

    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z (m)")
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.legend(loc="upper left", fontsize=9)
    ax.view_init(elev=elev, azim=azim)

    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


def plot_side_view(points, labels, title, save_path):
    fig, ax = plt.subplots(figsize=(12, 6))

    colors = get_colors_for_labels(labels)
    ax.scatter(
        points[:, 1], points[:, 2],
        c=colors, s=3, alpha=0.8, edgecolors="none",
    )

    unique_labels = np.unique(labels)
    for label_id in unique_labels:
        count = np.sum(labels == label_id)
        ax.scatter([], [], c=[LABEL_COLORS[label_id]], s=50,
                   label=f"{LABEL_MAP[label_id]} ({count} pts)")

    ax.set_xlabel("Y (m)")
    ax.set_ylabel("Z (m)")
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.legend(fontsize=9)
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


def plot_comparison(points, gt_labels, pred_labels, method_name, save_dir):
    fig = plt.figure(figsize=(20, 8))

    ax1 = fig.add_subplot(121, projection="3d")
    colors_gt = get_colors_for_labels(gt_labels)
    ax1.scatter(points[:, 0], points[:, 1], points[:, 2],
                c=colors_gt, s=1.5, alpha=0.8, edgecolors="none")
    ax1.set_title("Ground Truth", fontsize=13, fontweight="bold")
    ax1.set_xlabel("X (m)")
    ax1.set_ylabel("Y (m)")
    ax1.set_zlabel("Z (m)")
    ax1.view_init(elev=25, azim=135)

    ax2 = fig.add_subplot(122, projection="3d")
    colors_pred = get_colors_for_labels(pred_labels)
    ax2.scatter(points[:, 0], points[:, 1], points[:, 2],
                c=colors_pred, s=1.5, alpha=0.8, edgecolors="none")
    ax2.set_title(f"{method_name}", fontsize=13, fontweight="bold")
    ax2.set_xlabel("X (m)")
    ax2.set_ylabel("Y (m)")
    ax2.set_zlabel("Z (m)")
    ax2.view_init(elev=25, azim=135)

    unique_labels = np.unique(np.concatenate([gt_labels, pred_labels]))
    for label_id in unique_labels:
        ax1.scatter([], [], [], c=[LABEL_COLORS[label_id]], s=50,
                    label=LABEL_MAP[label_id])
        ax2.scatter([], [], [], c=[LABEL_COLORS[label_id]], s=50,
                    label=LABEL_MAP[label_id])
    ax1.legend(loc="upper left", fontsize=8)
    ax2.legend(loc="upper left", fontsize=8)

    plt.suptitle(f"Comparison: {method_name}", fontsize=15, fontweight="bold", y=1.02)
    plt.tight_layout()
    save_path = os.path.join(save_dir, f"comparison_{method_name.lower().replace(' ', '_')}.png")
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


def plot_confusion_matrix_cm(gt_labels, pred_labels, method_name, save_dir):
    cm = confusion_matrix(gt_labels, pred_labels, labels=[1, 2, 3])
    class_names = ["Tread", "Riser", "Other"]

    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)

    ax.set(
        xticks=np.arange(cm.shape[1]),
        yticks=np.arange(cm.shape[0]),
        xticklabels=class_names,
        yticklabels=class_names,
        ylabel="True Label",
        xlabel="Predicted Label",
        title=f"Confusion Matrix - {method_name}",
    )

    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], "d"),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black")

    plt.tight_layout()
    save_path = os.path.join(save_dir, f"confusion_matrix_{method_name.lower().replace(' ', '_')}.png")
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


def compute_metrics(gt_labels, pred_labels):
    gt_binary = (gt_labels == 1).astype(int)
    pred_binary = (pred_labels == 1).astype(int)

    metrics = {
        "accuracy": accuracy_score(gt_binary, pred_binary),
        "precision": precision_score(gt_binary, pred_binary, zero_division=0),
        "recall": recall_score(gt_binary, pred_binary, zero_division=0),
        "f1_score": f1_score(gt_binary, pred_binary, zero_division=0),
        "iou": jaccard_score(gt_binary, pred_binary, zero_division=0),
    }

    return metrics


def compute_multiclass_metrics(gt_labels, pred_labels):
    labels_present = sorted(set(gt_labels) | set(pred_labels))
    labels_present = [l for l in labels_present if l > 0]

    report = classification_report(
        gt_labels, pred_labels,
        labels=labels_present,
        target_names=[LABEL_MAP[l] for l in labels_present],
        zero_division=0,
        output_dict=True,
    )
    return report


def print_metrics_table(all_metrics):
    print("\n" + "=" * 80)
    print("SEGMENTATION EVALUATION METRICS (Binary: Walkable vs Not Walkable)")
    print("=" * 80)
    print(f"{'Method':<25} {'Accuracy':>10} {'Precision':>10} {'Recall':>10} {'F1-Score':>10} {'IoU':>10}")
    print("-" * 80)

    for method_name, metrics in all_metrics.items():
        print(
            f"{method_name:<25} "
            f"{metrics['accuracy']:>10.4f} "
            f"{metrics['precision']:>10.4f} "
            f"{metrics['recall']:>10.4f} "
            f"{metrics['f1_score']:>10.4f} "
            f"{metrics['iou']:>10.4f}"
        )

    print("=" * 80)


def plot_noise_analysis(results, save_dir):
    noise_levels = sorted(results.keys())
    methods = list(list(results.values())[0].keys())

    metrics_to_plot = ["accuracy", "precision", "recall", "f1_score", "iou"]

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    axes = axes.flatten()

    for idx, metric in enumerate(metrics_to_plot):
        ax = axes[idx]
        for method in methods:
            values = [results[nl][method][metric] for nl in noise_levels]
            ax.plot(noise_levels, values, marker="o", label=method, linewidth=2)

        ax.set_xlabel("Noise Std Dev (m)")
        ax.set_ylabel(metric.replace("_", " ").title())
        ax.set_title(f"{metric.replace('_', ' ').title()} vs Noise Level")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    axes[-1].axis("off")

    plt.suptitle("Effect of LiDAR Noise on Segmentation Performance", fontsize=15, fontweight="bold")
    plt.tight_layout()
    save_path = os.path.join(save_dir, "noise_analysis.png")
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


def plot_method_comparison_bar(all_metrics, save_dir):
    methods = list(all_metrics.keys())
    metrics_names = ["accuracy", "precision", "recall", "f1_score", "iou"]

    x = np.arange(len(metrics_names))
    width = 0.25

    fig, ax = plt.subplots(figsize=(12, 6))

    for i, method in enumerate(methods):
        values = [all_metrics[method][m] for m in metrics_names]
        bars = ax.bar(x + i * width, values, width, label=method, alpha=0.85)
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                    f"{val:.3f}", ha="center", va="bottom", fontsize=8)

    ax.set_xlabel("Metric")
    ax.set_ylabel("Score")
    ax.set_title("Method Comparison - Walkable Surface Detection", fontsize=14, fontweight="bold")
    ax.set_xticks(x + width)
    ax.set_xticklabels([m.replace("_", " ").title() for m in metrics_names])
    ax.legend()
    ax.set_ylim(0, 1.1)
    ax.grid(True, axis="y", alpha=0.3)

    plt.tight_layout()
    save_path = os.path.join(save_dir, "method_comparison.png")
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")
