"""
STEP 1-final project
"""
import time
from itertools import product

import numpy as np
import pandas as pd
import laspy
from scipy.ndimage import minimum_filter
from scipy.spatial import cKDTree
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

# PARAMETERS 
INPUT_LAZ  = "finalproject.laz"
VOXEL_SIZE = 0.5       
N_CLUSTERS = 8
MIN_PTS    = 12          # min points in the 3x3x3 neighbourhood to compute PCA features
GROUND_WIN = 20.0       # window used to estimate the local ground level
SEED       = 0

# Features given to k-means:
FEATURES = ["height_agl", "z_range", "planarity","slope","mean_intensity", "scattering","density_ratio", "mean_returns"]

# Context relabelling of ambiguous clusters 
AMBIGUOUS     = [2, 3, 6]
RELABEL_ITERS = 4

OUT = f"vox{VOXEL_SIZE}"

t0 = time.time()
def log(msg):
    print(f"[{time.time() - t0:7.1f}s] {msg}", flush=True)

#load file + subtract the minimum from coordinates for semplicity
las = laspy.read(INPUT_LAZ)
xyz = np.column_stack([las.x, las.y, las.z])
origin = xyz.min(axis=0)
p = xyz - origin                      # small local coordinates 
log(f"Loaded {len(p):,} points")

#  Voxelization (fixed voxel size) --> For each point compute which 0.5 m cube it falls in 
ijk = np.floor(p / VOXEL_SIZE).astype(np.int64) + 1      # +1: padding for neighbours
DX, DY, DZ = (int(v) for v in ijk.max(axis=0) + 2)
key = (ijk[:, 0] * DY + ijk[:, 1]) * DZ + ijk[:, 2]
del ijk
ukeys, inv, counts = np.unique(key, return_inverse=True, return_counts=True)
inv = inv.ravel()
del key
nv = len(ukeys)
vk = ukeys % DZ
vj = (ukeys // DZ) % DY
vi = ukeys // (DZ * DY)
log(f"Voxelization: {nv:,} occupied voxels (size {VOXEL_SIZE} m)")

x, y, z = p[:, 0], p[:, 1], p[:, 2]
def vsum(w):
    return np.bincount(inv, weights=w, minlength=nv)

# sums needed for the covariance matrix of any group of voxels
# compute the number of points, the sums of x, y, z and the sums of products 
S = np.column_stack([counts.astype(float), vsum(x), vsum(y), vsum(z),
                     vsum(x * x), vsum(x * y), vsum(x * z),
                     vsum(y * y), vsum(y * z), vsum(z * z)])
order = np.argsort(inv, kind="stable")
starts = np.r_[0, np.cumsum(counts)[:-1]]
zs = z[order]
zmin_v = np.minimum.reduceat(zs, starts)
zmax_v = np.maximum.reduceat(zs, starts)
z_mean = S[:, 3] / S[:, 0]
del order, zs

extra = {}
if any(f in FEATURES for f in ("mean_returns", "mean_intensity")):
    extra["mean_returns"] = vsum(np.asarray(las.number_of_returns, float)) / counts
    extra["mean_intensity"] = vsum(np.asarray(las.intensity, float)) / counts

#Neighbourhood features
def neigh(keys, vals, offsets, mode):
    """Aggregate values over the neighbours of every cell (keys must be sorted)."""
    init = {"sum": 0.0, "min": np.inf, "max": -np.inf}[mode]
    out = np.full(vals.shape, init)
    for off in offsets:
        nk = keys + off
        pos = np.minimum(np.searchsorted(keys, nk), len(keys) - 1)
        ok = keys[pos] == nk
        if mode == "sum":
            out[ok] += vals[pos[ok]]
        elif mode == "min":
            out[ok] = np.minimum(out[ok], vals[pos[ok]])
        else:
            out[ok] = np.maximum(out[ok], vals[pos[ok]])
    return out

# 3D neighbourhood = 3x3x3 voxels around the voxel (approximation of a sphere)
offs3 = [(a * DY + b) * DZ + c for a, b, c in product((-1, 0, 1), repeat=3)]
# 2D neighbourhood = 3x3 columns, all heights (approximation of a vertical cylinder)
offs2 = [a * DY + b for a, b in product((-1, 0, 1), repeat=2)]

N3 = neigh(ukeys, S, offs3, "sum")
n3 = N3[:, 0]
log("3D neighbourhood sums done")

# columns (2D grid)-->2D grid with the minimum elevation of each column
ckeys, cinv = np.unique(ukeys // DZ, return_inverse=True)
cinv = cinv.ravel()
cstart = np.r_[0, np.flatnonzero(np.diff(cinv)) + 1]
c_cnt = np.add.reduceat(counts.astype(float), cstart)
c_zmin = np.minimum.reduceat(zmin_v, cstart)
c_zmax = np.maximum.reduceat(zmax_v, cstart)
n2 = neigh(ckeys, c_cnt, offs2, "sum")[cinv]
zmin2 = neigh(ckeys, c_zmin, offs2, "min")[cinv]
zmax2 = neigh(ckeys, c_zmax, offs2, "max")[cinv]

#local ground level (minimum z in a large window) -> height above ground
#minimum filter over a 20 m window 
grid = np.full((DX, DY), np.inf)
grid[ckeys // DY, ckeys % DY] = c_zmin
win = int(round(GROUND_WIN / VOXEL_SIZE)) | 1
ground = minimum_filter(grid, size=win, mode="nearest")
height_agl = z_mean - ground[vi, vj]

# PCA on the 3x3x3 neighbourhood --> 3×3 covariance matrix and obtain the eigenvalues
valid = n3 >= MIN_PTS
nn = np.where(valid, n3, 1.0)
m = N3[:, 1:4] / nn[:, None]
C = np.empty((nv, 3, 3))
C[:, 0, 0] = N3[:, 4] / nn - m[:, 0] ** 2
C[:, 1, 1] = N3[:, 7] / nn - m[:, 1] ** 2
C[:, 2, 2] = N3[:, 9] / nn - m[:, 2] ** 2
C[:, 0, 1] = C[:, 1, 0] = N3[:, 5] / nn - m[:, 0] * m[:, 1]
C[:, 0, 2] = C[:, 2, 0] = N3[:, 6] / nn - m[:, 0] * m[:, 2]
C[:, 1, 2] = C[:, 2, 1] = N3[:, 8] / nn - m[:, 1] * m[:, 2]
C[~valid] = np.eye(3)
del N3

w = np.empty((nv, 3))
nz = np.empty(nv)
CH = 500_000
for s in range(0, nv, CH):
    ev, evec = np.linalg.eigh(C[s:s + CH])         # eigenvalues in ascending order
    w[s:s + CH] = ev
    nz[s:s + CH] = np.abs(evec[:, 2, 0])           # z component of the normal vector
del C
w = np.clip(w, 1e-12, None)
l3, l2, l1 = w[:, 0], w[:, 1], w[:, 2]             # l1 >= l2 >= l3
sm = l1 + l2 + l3
e = w / sm[:, None]
log("PCA done")

feat = {
    "height":           z_mean,
    "height_agl":       height_agl,
    "z_range":          zmax2 - zmin2,
    "density_ratio":    n3 / n2,
    "slope":            np.degrees(np.arccos(np.clip(nz, 0, 1))),
    "std_plane":        np.sqrt(l3),
    "linearity":        (l1 - l2) / l1,
    "planarity":        (l2 - l3) / l1,
    "scattering":       l3 / l1,
    "omnivariance":     np.cbrt(l1 * l2 * l3),
    "anisotropy":       (l1 - l3) / l1,
    "eigenentropy":     -np.sum(e * np.log(e), axis=1),
    "change_curvature": l3 / sm,
    "sum_eigenvalues":  sm,
}
feat.update(extra)

#Standardization + k-means 
#Standard Scaler brings them to mean 0 and standard deviation 1
X = np.column_stack([feat[f] for f in FEATURES])
good = valid & np.isfinite(X).all(axis=1)
log(f"Voxels with enough neighbours: {good.sum():,} / {nv:,}")

Xs = StandardScaler().fit_transform(X[good])
km = KMeans(n_clusters=N_CLUSTERS, n_init=5, random_state=SEED).fit(Xs)
labels = np.full(nv, -1, dtype=np.int64)
labels[good] = km.labels_

centres = (np.column_stack([vi, vj, vk]) - 1 + 0.5) * VOXEL_SIZE + origin
if (~good).any():   # sparse voxels (e.g. water): take the cluster of the nearest valid voxel
    _, nearest = cKDTree(centres[good]).query(centres[~good])
    labels[~good] = km.labels_[nearest]
log("k-means done")

#Context relabelling of the ambiguous clusters -->each ambiguous voxel takes the most frequent cluster among its 26 neighbouring voxels 
labels_raw = labels.copy()
if AMBIGUOUS:
    for it in range(RELABEL_ITERS):
        todo = np.isin(labels, AMBIGUOUS)
        if not todo.any():
            break
        onehot = np.zeros((nv, N_CLUSTERS), dtype=np.float32)
        solid = np.flatnonzero(~todo)                       
        onehot[solid, labels[solid]] = 1
        votes = neigh(ukeys, onehot, offs3, "sum")          
        sel = todo & (votes.sum(axis=1) > 0)
        labels[sel] = votes[sel].argmax(axis=1)             
        del onehot, votes
        log(f"Relabelling iteration {it + 1}: {sel.sum():,} ambiguous voxels reassigned")
    todo = np.isin(labels, AMBIGUOUS)
    if todo.any():                                      
        _, nn_ = cKDTree(centres[~todo]).query(centres[todo])
        labels[todo] = labels[~todo][nn_]
    changed = (labels != labels_raw).sum()
    log(f"Relabelling done: {changed:,} voxels changed ({changed / nv * 100:.1f} % of all voxels)")

#Summary to help the interpretation of the clusters
df = pd.DataFrame(X[good], columns=FEATURES)
df["cluster"] = km.labels_
summary = df.groupby("cluster").mean().round(2)
summary["n_voxels"] = df.groupby("cluster").size()
pd.set_option("display.width", 200)
print("\nMean feature values per cluster:\n", summary)
print("\nCorrelation between the selected features:\n", df[FEATURES].corr().round(2))
summary.to_csv(f"{OUT}_cluster_summary.csv")

# Export 
header = "x y z cluster cluster_raw " + " ".join(FEATURES)
fmt = ["%.3f", "%.3f", "%.3f", "%d", "%d"] + ["%.4f"] * len(FEATURES)
np.savetxt(f"{OUT}_voxels_clusters.txt", np.column_stack([centres, labels, labels_raw, X]),
           fmt=fmt, header=header, comments="")

point_cluster = labels[inv].astype(np.uint8)
np.save(f"{OUT}_point_cluster.npy", point_cluster)
point_cluster_raw = labels_raw[inv].astype(np.uint8)      # labels before the relabelling
np.save(f"{OUT}_point_cluster_raw.npy", point_cluster_raw)

las.add_extra_dim(laspy.ExtraBytesParams(name="cluster", type=np.uint8))
las.cluster = point_cluster
las.add_extra_dim(laspy.ExtraBytesParams(name="cluster_raw", type=np.uint8))
las.cluster_raw = point_cluster_raw
las.write(f"{OUT}_clusters.laz")
log(f"Done. Open {OUT}_clusters.laz in CloudCompare (scalar field 'cluster')")
