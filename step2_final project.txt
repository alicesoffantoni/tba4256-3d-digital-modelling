"""
STEP 2 - final project 
"""
import numpy as np
import pandas as pd
import laspy
from scipy.spatial import cKDTree

# PARAMETERS 
INPUT_LAZ = "finalproject.laz"
OUT       = "vox0.5"            

# Mapping cluster -> class "Terrain", "Buildings", "Trees".
CLUSTER_TO_CLASS = {
    0: "Trees",       # scattering 0.40, 1.75 returns: tree crowns
    1: "Terrain",     # 2.3 m, slope 7 deg, planarity 0.85, 1 return: flat ground
    4: "Trees",       # 19 m, z_range 17 m: tall trees
    5: "Trees",       # 2.8 returns, density 0.18: dense crowns
    7: "Buildings",   # planarity 0.72, density 0.87, 1 return: roofs
}

# Mapping for the labels BEFORE the relabelling 
CLUSTER_TO_CLASS_RAW = {
    0: "Trees",
    1: "Terrain",
    2: "Trees",       
    3: "Buildings",  
    4: "Trees",
    5: "Trees",
    6: "Buildings",   
    7: "Buildings",
}

VERSIONS = ["refined", "raw"]

# Reference samples exported from CloudCompare
GT_FILES = {
    "Terrain":   "gt_terrain.txt",
    "Buildings": "gt_buildings.txt",
    "Trees":     "gt_trees.txt",
}

WRITE_CLASSIFIED_LAZ = ["refined"]

# Export the wrongly classified reference points 
EXPORT_ERRORS = True
ERROR_VERSIONS = ["refined"]


CLASSES = ["Terrain", "Buildings", "Trees"]
CODE = {c: i for i, c in enumerate(CLASSES)}
ASPRS_LUT = np.array([2, 6, 5], dtype=np.uint8)   
SETUP = {
    "refined": ("",     CLUSTER_TO_CLASS,     "with context relabelling"),
    "raw":     ("_raw", CLUSTER_TO_CLASS_RAW, "without relabelling"),
}

def load_xyz(path):
    """Read the first three columns of a CloudCompare ASCII file (header and separators are detected)."""
    for skip in (0, 1):
        for delim in (None, ",", ";"):
            try:
                a = np.loadtxt(path, usecols=(0, 1, 2), delimiter=delim,
                               skiprows=skip, comments=("//", "#"), ndmin=2)
                if a.shape[0] > 0:
                    return a
            except (ValueError, IndexError):
                pass
    raise SystemExit(f"Cannot read the file {path}")

def latex_tables(cm, met, acc, caption_tag, label_tag):
    """LaTeX code of the confusion matrix and of the metrics, ready to paste in Overleaf."""
    s = []
    s.append("\\begin{table}[H]\n  \\centering\n"
             f"  \\caption{{Confusion matrix of the reference samples ({caption_tag}). Rows: ground truth, columns: prediction.}}\n"
             f"  \\label{{tab:cm_{label_tag}}}\n  \\begin{{tabular}}{{@{{}}lrrr@{{}}}}\n    \\toprule\n"
             "    Ground truth & Terrain & Buildings & Trees \\\\\n    \\midrule")
    for i, c in enumerate(CLASSES):
        s.append(f"    {c} & " + " & ".join(f"\\num{{{v}}}" for v in cm[i]) + " \\\\")
    s.append("    \\bottomrule\n  \\end{tabular}\n\\end{table}\n")
    s.append("\\begin{table}[H]\n  \\centering\n"
             f"  \\caption{{Precision, recall and F1 score per class ({caption_tag}). Overall accuracy: {acc:.2f}.}}\n"
             f"  \\label{{tab:metrics_{label_tag}}}\n  \\begin{{tabular}}{{@{{}}lrrr@{{}}}}\n    \\toprule\n"
             "    Class & Precision & Recall & F1 \\\\\n    \\midrule")
    for c in CLASSES:
        s.append(f"    {c} & {met.loc[c, 'Precision']:.2f} & {met.loc[c, 'Recall']:.2f} & {met.loc[c, 'F1']:.2f} \\\\")
    s.append("    \\bottomrule\n  \\end{tabular}\n\\end{table}\n")
    return "\n".join(s)

# Reference samples and nearest original points
las = laspy.read(INPUT_LAZ)
xyz = np.column_stack([las.x, las.y, las.z])
tree = cKDTree(xyz, balanced_tree=False, compact_nodes=False)
del xyz

y_true, idx_all, coords = [], [], []
print("Reference samples:")
for name, path in GT_FILES.items():
    g = load_xyz(path)
    dist, idx = tree.query(g, workers=-1)
    print(f"  {name:10s} {len(g):9,d} points, distance to the cloud: median {np.median(dist):.4f} m, max {dist.max():.4f} m")
    if np.median(dist) > 0.05:
        print("  WARNING: the reference points do not overlap the cloud. "
              "Check the global shift when exporting from CloudCompare.")
    coords.append(g)
    y_true.append(np.full(len(g), CODE[name]))
    idx_all.append(idx)
del tree
y_true = np.concatenate(y_true)
idx_all = np.concatenate(idx_all)
g_all = np.vstack(coords)
del coords

# . Evaluation of every version 
comparison = []
for version in VERSIONS:
    tag, mapping, descr = SETUP[version]
    print(f"\n==================== {version.upper()} ({descr}) ====================")
    path = f"{OUT}_point_cluster{tag}.npy"
    try:
        point_cluster = np.load(path)
    except FileNotFoundError:
        print(f"  File {path} not found: version skipped (run step 1 again).")
        continue

    lut = np.full(256, -1, dtype=np.int8)
    for cl, name in mapping.items():
        lut[cl] = CODE[name]
    point_class = lut[point_cluster]
    if (point_class < 0).any():
        missing = np.unique(point_cluster[point_class < 0])
        raise SystemExit(f"Clusters {missing.tolist()} are present in the data but not in the mapping.")

    print("Share of points per class:")
    for c in CLASSES:
        print(f"  {c:10s} {np.mean(point_class == CODE[c]) * 100:5.1f} %")

    if version in WRITE_CLASSIFIED_LAZ:
        las.classification = ASPRS_LUT[point_class]
        las.write(f"{OUT}{tag}_classified.laz")
        print(f"Written {OUT}{tag}_classified.laz")

    y_pred = point_class[idx_all]
    cm = np.zeros((3, 3), dtype=int)
    np.add.at(cm, (y_true, y_pred), 1)
    tp = np.diag(cm).astype(float)
    precision = tp / np.maximum(cm.sum(axis=0), 1)
    recall = tp / np.maximum(cm.sum(axis=1), 1)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    accuracy = tp.sum() / cm.sum()

    if EXPORT_ERRORS and version in ERROR_VERSIONS:
        for i, true_name in enumerate(CLASSES):
            for j, pred_name in enumerate(CLASSES):
                m = (y_true == i) & (y_pred == j)
                if i != j and m.any():
                    np.savetxt(f"{OUT}{tag}_err_{true_name}_as_{pred_name}.txt", g_all[m], fmt="%.3f")
        print("Wrongly classified reference points exported (files *_err_<true>_as_<predicted>.txt)")

    cm_df = pd.DataFrame(cm, index=[f"GT {c}" for c in CLASSES],
                         columns=[f"Pred {c}" for c in CLASSES])
    met_df = pd.DataFrame({"Precision": precision, "Recall": recall, "F1": f1}, index=CLASSES).round(2)
    print("\nConfusion matrix (rows = ground truth, columns = prediction):\n", cm_df)
    print("\nMetrics:\n", met_df)
    print(f"\nOverall accuracy: {accuracy:.3f}   Mean F1: {f1.mean():.3f}")

    cm_df.to_csv(f"{OUT}{tag}_confusion_matrix.csv")
    met_df.to_csv(f"{OUT}{tag}_metrics.csv")
    with open(f"{OUT}{tag}_tables.tex", "w") as f:
        f.write(latex_tables(cm, met_df, accuracy, descr, version))
    print(f"Saved {OUT}{tag}_confusion_matrix.csv, {OUT}{tag}_metrics.csv and {OUT}{tag}_tables.tex (LaTeX tables)")

    row = {"version": version, "accuracy": round(accuracy, 3), "mean_F1": round(f1.mean(), 3)}
    for c in CLASSES:
        row[f"precision_{c}"] = met_df.loc[c, "Precision"]
        row[f"recall_{c}"] = met_df.loc[c, "Recall"]
    comparison.append(row)

if len(comparison) > 1:
    comp = pd.DataFrame(comparison).set_index("version")
    pd.set_option("display.width", 200)
    print("\n==================== COMPARISON ====================\n", comp)
    comp.to_csv(f"{OUT}_comparison.csv")
