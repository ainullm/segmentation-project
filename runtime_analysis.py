"""
Computational complexity and runtime analysis for Q4 paper
"""
import numpy as np
import time
import psutil
import os
from sklearn.neighbors import NearestNeighbors
import sys

# Add segmentation-code to path
sys.path.insert(0, r"E:\Data\Kuliah\S2\Semester 2\Signal dan Sensor\Tugas\UAS-2\segmentation-code")

from generate_pointcloud import generate_staircase_pointcloud
from segmentation import segment_ransac, segment_pca_normal, segment_dbscan_clustering

output_dir = r"E:\Data\Kuliah\S2\Semester 2\Signal dan Sensor\Tugas\UAS-2\output"

print("="*70)
print("COMPUTATIONAL COMPLEXITY & RUNTIME ANALYSIS")
print("="*70)

# Generate test data
print("\n[1/4] Generating test data...")
points, gt_labels = generate_staircase_pointcloud()
n_points = len(points)
print(f"  Total points: {n_points:,}")

# Measure runtime for each method
print("\n[2/4] Measuring runtime for each method...")

# RANSAC
start_time = time.time()
pred_ransac = segment_ransac(points)
time_ransac = time.time() - start_time

# PCA + Normal
start_time = time.time()
pred_pca, _, _ = segment_pca_normal(points)
time_pca = time.time() - start_time

# DBSCAN
start_time = time.time()
pred_dbscan, _ = segment_dbscan_clustering(points)
time_dbscan = time.time() - start_time

print(f"  RANSAC:        {time_ransac:.3f} seconds")
print(f"  PCA + Normal:  {time_pca:.3f} seconds")
print(f"  DBSCAN:        {time_dbscan:.3f} seconds")

# Memory usage
print("\n[3/4] Analyzing memory usage...")
process = psutil.Process()
memory_mb = process.memory_info().rss / 1024 / 1024
print(f"  Peak memory usage: {memory_mb:.1f} MB")

# Computational complexity analysis
print("\n[4/4] Computational complexity analysis...")

print("\nTheoretical Complexity:")
print("  RANSAC:")
print("    - Time: O(k × n) where k = iterations, n = points")
print("    - Space: O(n) for storing points and inliers")
print("    - Typical k: 100-1000 iterations")

print("\n  PCA + Normal Vector:")
print("    - Time: O(n × k × d) where k = neighbors, d = dimensions")
print("    - Space: O(n × d) for storing points and normals")
print("    - KD-tree construction: O(n log n)")
print("    - Neighbor search: O(n × log n)")
print("    - Covariance matrix: O(n × k × d²)")
print("    - Eigenvalue decomposition: O(n × d³)")

print("\n  DBSCAN:")
print("    - Time: O(n²) worst case, O(n log n) with spatial indexing")
print("    - Space: O(n) for storing points and labels")
print("    - Neighbor search: O(n × log n) with KD-tree")

# Test scalability with different point counts
print("\nScalability Analysis:")
test_sizes = [1000, 5000, 10000, 17000, 25000]
scalability_results = []

for size in test_sizes:
    # Subsample points
    idx = np.random.choice(len(points), size, replace=False) if size < len(points) else np.arange(len(points))
    test_points = points[idx]
    
    # Time each method
    start = time.time()
    segment_ransac(test_points)
    time_r = time.time() - start
    
    start = time.time()
    segment_pca_normal(test_points)
    time_p = time.time() - start
    
    start = time.time()
    segment_dbscan_clustering(test_points)
    time_d = time.time() - start
    
    scalability_results.append({
        'size': size,
        'ransac': time_r,
        'pca': time_p,
        'dbscan': time_d
    })
    
    print(f"  {size:>6,} points: RANSAC={time_r:.3f}s, PCA={time_p:.3f}s, DBSCAN={time_d:.3f}s")

# Save results
results = {
    'runtime_17k': {
        'ransac': time_ransac,
        'pca': time_pca,
        'dbscan': time_dbscan
    },
    'memory_mb': memory_mb,
    'scalability': scalability_results
}

np.save(os.path.join(output_dir, 'runtime_analysis.npy'), results)
print(f"\n[OK] Results saved to: {output_dir}/runtime_analysis.npy")

# Create summary table
print("\n" + "="*70)
print("SUMMARY TABLE")
print("="*70)
print(f"{'Method':<20} {'Time (s)':<12} {'Complexity':<30} {'Memory':<15}")
print("-"*70)
print(f"{'RANSAC':<20} {time_ransac:<12.3f} {'O(k×n), k=100-1000':<30} {'Low':<15}")
print(f"{'PCA + Normal':<20} {time_pca:<12.3f} {'O(n×k×d + n×log(n))':<30} {'Medium':<15}")
print(f"{'DBSCAN':<20} {time_dbscan:<12.3f} {'O(n×log(n)) w/ KD-tree':<30} {'Medium':<15}")
print("="*70)

print("\n[OK] Computational complexity analysis complete!")
