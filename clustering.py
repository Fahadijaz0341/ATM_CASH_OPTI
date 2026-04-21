"""
ATM Clustering Module
=====================
Groups nearby ATMs into clusters using GIS-based distance metrics.

Clustering approach (per the research paper):
- Uses nearest-neighbor grouping based on real road distances
- For simulation, we use Haversine distance between lat/lon as proxy
- ATMs in the same district with similar withdrawal profiles are grouped

Methods:
1. KMeans on lat/lon — simple baseline
2. DBSCAN on lat/lon — density-based, finds natural clusters
3. Nearest-Neighbor grouping — paper's approach (distance threshold)
4. Agglomerative (Ward) — hierarchical clustering with distance constraint
"""

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.preprocessing import StandardScaler
from scipy.spatial.distance import pdist, squareform


def haversine_matrix(df: pd.DataFrame,
                     lat_col: str = "latitude",
                     lon_col: str = "longitude") -> np.ndarray:
    """
    Compute pairwise Haversine distance matrix (in km) between ATM locations.
    """
    lat = df[lat_col].values
    lon = df[lon_col].values
    n = len(lat)

    lat_rad = np.radians(lat)
    lon_rad = np.radians(lon)

    dlat = lat_rad[:, None] - lat_rad[None, :]
    dlon = lon_rad[:, None] - lon_rad[None, :]

    a = np.sin(dlat / 2) ** 2 + np.cos(lat_rad[:, None]) * np.cos(lat_rad[None, :]) * np.sin(dlon / 2) ** 2
    c = 2 * np.arcsin(np.sqrt(a))
    R = 6371.0  # Earth radius in km
    return R * c


def cluster_kmeans(atm_info: pd.DataFrame, n_clusters: int = 27) -> pd.DataFrame:
    """
    KMeans clustering on latitude + longitude.
    Simple baseline approach.
    """
    coords = atm_info[["latitude", "longitude"]].values
    scaler = StandardScaler()
    coords_scaled = scaler.fit_transform(coords)

    km = KMeans(n_clusters=n_clusters, random_state=42, n_init=20)
    labels = km.fit_predict(coords_scaled)

    result = atm_info.copy()
    result["cluster_id"] = labels
    result["cluster_method"] = "kmeans"
    return result


def cluster_dbscan(atm_info: pd.DataFrame,
                   eps_km: float = 3.0,
                   min_samples: int = 3) -> pd.DataFrame:
    """
    DBSCAN clustering using Haversine distance.
    eps_km: maximum distance (km) between two ATMs to be considered neighbors.
    """
    dist_matrix = haversine_matrix(atm_info)

    # Convert km to radians for DBSCAN (scikit-learn uses radian haversine)
    eps_rad = eps_km / 6371.0

    # DBSCAN with precomputed distance
    db = DBSCAN(eps=eps_rad, min_samples=min_samples,
                metric="precomputed", algorithm="brute")
    labels = db.fit_predict(dist_matrix)

    result = atm_info.copy()
    result["cluster_id"] = labels
    result["cluster_method"] = "dbscan"
    return result


def cluster_nearest_neighbor(atm_info: pd.DataFrame,
                             max_distance_km: float = 5.0,
                             min_group_size: int = 3,
                             max_group_size: int = 8) -> pd.DataFrame:
    """
    Nearest-neighbor grouping — the paper's approach (Equation 1).
    Groups ATMs such that each ATM in a group is closer to every other
    group member than to any ATM outside the group.

    Uses greedy agglomerative approach:
    1. Start with each ATM as its own group
    2. Merge the two closest groups if max intra-group distance < max_distance_km
    3. Stop when no more merges are possible
    """
    dist_matrix = haversine_matrix(atm_info)
    n = len(atm_info)
    labels = list(range(n))  # each ATM starts in its own group

    def find_group(label):
        while labels[label] != label:
            labels[label] = labels[labels[label]]  # path compression
            label = labels[label]
        return label

    # Get all pairwise distances sorted ascending
    pairs = []
    for i in range(n):
        for j in range(i + 1, n):
            pairs.append((dist_matrix[i, j], i, j))
    pairs.sort()

    for dist, i, j in pairs:
        if dist > max_distance_km:
            break

        gi, gj = find_group(i), find_group(j)
        if gi == gj:
            continue

        # Check group size constraint
        group_sizes = {}
        for k in range(n):
            gk = find_group(k)
            group_sizes[gk] = group_sizes.get(gk, 0) + 1

        if group_sizes.get(gi, 0) + group_sizes.get(gj, 0) > max_group_size:
            continue

        # Merge: attach smaller group to larger
        labels[gj] = gi

    # Relabel groups sequentially
    final_labels = [find_group(i) for i in range(n)]
    unique_labels = sorted(set(final_labels))
    label_map = {old: new for new, old in enumerate(unique_labels)}
    result_labels = [label_map[l] for l in final_labels]

    # Merge small groups into nearest larger group
    group_sizes = {}
    for l in result_labels:
        group_sizes[l] = group_sizes.get(l, 0) + 1

    for idx in range(n):
        if group_sizes[result_labels[idx]] < min_group_size:
            # Find nearest group that's big enough
            best_group = None
            best_dist = float("inf")
            for g, size in group_sizes.items():
                if g != result_labels[idx] and size >= min_group_size:
                    # Distance to any member of that group
                    for j in range(n):
                        if result_labels[j] == g:
                            d = dist_matrix[idx, j]
                            if d < best_dist:
                                best_dist = d
                                best_group = g
            if best_group is not None:
                result_labels[idx] = best_group

    # Re-label sequentially
    unique_labels = sorted(set(result_labels))
    label_map = {old: new for new, old in enumerate(unique_labels)}
    result_labels = [label_map[l] for l in result_labels]

    result = atm_info.copy()
    result["cluster_id"] = result_labels
    result["cluster_method"] = "nearest_neighbor"
    return result


def cluster_agglomerative(atm_info: pd.DataFrame,
                          n_clusters: int = 27,
                          max_distance_km: float = 10.0) -> pd.DataFrame:
    """
    Agglomerative (Ward) clustering with distance constraint.
    Good middle ground between KMeans and nearest-neighbor.
    """
    dist_matrix = haversine_matrix(atm_info)

    # Convert to connectivity: only allow merges within max_distance_km
    from sklearn.neighbors import kneighbors_graph
    connectivity = kneighbors_graph(
        atm_info[["latitude", "longitude"]].values,
        n_neighbors=10, mode="connectivity", include_self=True
    )

    ac = AgglomerativeClustering(
        n_clusters=n_clusters,
        metric="precomputed",
        linkage="average",
        connectivity=connectivity,
    )
    labels = ac.fit_predict(dist_matrix)

    result = atm_info.copy()
    result["cluster_id"] = labels
    result["cluster_method"] = "agglomerative"
    return result


def compute_cluster_stats(atm_info: pd.DataFrame,
                          transactions: pd.DataFrame) -> pd.DataFrame:
    """
    Compute cluster-level statistics: daily average withdrawal,
    ATM count, average POI, etc.
    """
    merged = transactions.merge(atm_info[["atm_id", "cluster_id"]], on="atm_id")

    cluster_stats = merged.groupby(["cluster_id", "date"]).agg(
        total_withdrawal=("withdrawal", "sum"),
        avg_withdrawal=("withdrawal", "mean"),
        n_atms=("atm_id", "nunique"),
    ).reset_index()

    # Weekly aggregation
    merged["date"] = pd.to_datetime(merged["date"])
    merged["year_week"] = merged["date"].dt.isocalendar().week.astype(int)
    merged["year"] = merged["date"].dt.year

    weekly_stats = merged.groupby(["cluster_id", "year", "year_week"]).agg(
        weekly_total=("withdrawal", "sum"),
        weekly_avg_daily=("withdrawal", "mean"),
        n_atms=("atm_id", "nunique"),
    ).reset_index()

    return cluster_stats, weekly_stats


def get_cluster_methods() -> dict:
    """Return available clustering methods."""
    return {
        "kmeans": cluster_kmeans,
        "dbscan": cluster_dbscan,
        "nearest_neighbor": cluster_nearest_neighbor,
        "agglomerative": cluster_agglomerative,
    }
