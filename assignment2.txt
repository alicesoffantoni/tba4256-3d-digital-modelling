import os
import argparse
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.cluster import DBSCAN
from tqdm import tqdm
import concurrent.futures


def natural_key(path):
    """Sort key: numeric part of the file name (slice_2 before slice_10)."""
    return int(''.join(filter(str.isdigit, path.stem)) or 0)


def safe_to_csv(df, path):
    """Save a CSV; if the file is locked by another program, save under an alternative name."""
    try:
        df.to_csv(path, index=False)
        return path
    except PermissionError:
        alt = path.replace('.csv', f'_{pd.Timestamp.now():%H%M%S}.csv')
        print(f"  !! '{path}' is open in another program. Saving to: {alt}")
        df.to_csv(alt, index=False)
        return alt


# 1: HORIZONTAL SLICING 
def main_slice(args):
    import open3d as o3d
    from pyntcloud import PyntCloud

    print(f"[slice] :: Configuration parameters:\n{args}")

    os.makedirs(args.save_dir, exist_ok=True)

    print("[slice] :: Loading point cloud...")
    pcd = o3d.io.read_point_cloud(args.cloud_path)
    df_points = PyntCloud.from_instance('open3d', pcd).points
    print(f"[slice] :: Initial dataset shape: {df_points.shape}")

    # To keep only points below the maximum tree height
    df_filtered = df_points[df_points['z'] < args.tree_max_height]
    min_z, max_z = df_filtered['z'].min(), df_filtered['z'].max()
    print(f"[slice] :: Minimum Z: {min_z:.2f} | Filtered maximum Z: {max_z:.2f}")

    slice_thickness = (max_z - min_z) / args.slice_num
    limits = [min_z + slice_thickness * i for i in range(args.slice_num + 1)]
    limits[-1] += 0.1  # safety margin on the last interval

    print("[slice] :: Generating and saving horizontal slices...")
    for i in tqdm(range(args.slice_num), desc="Slicing Z", smoothing=0.9):
        mask = (df_filtered['z'] >= limits[i]) & (df_filtered['z'] < limits[i + 1])
        df_filtered[mask].to_csv(os.path.join(args.save_dir, f"slice_{i}.csv"), index=False)

    print("\n[slice] :: --- Summary of Slices Generated ---")
    for i in range(args.slice_num):
        fn = os.path.join(args.save_dir, f"slice_{i}.csv")
        if os.path.exists(fn):
            print(f"  > slice_{i}.csv | Points: {len(pd.read_csv(fn))}")
    print()


# 2: DBSCAN CLUSTERING PER SLICE
def inspect_dbscan_results(results_dir_path):
    print(f"{'Slice':<12} | {'Clusters':<10} | {'Noise Points':<12} | {'Avg Z (m)':<10}")
    print("-" * 52)
    for f in sorted(Path(results_dir_path).glob("*.csv"), key=natural_key):
        df = pd.read_csv(f)
        if df.empty:
            continue
        labels = df['dbclass']
        print(f"{f.name:<12} | {len(set(labels) - {-1}):<10} | {(labels == -1).sum():<12} | {df['z'].mean():<10.2f}")


def main_dbscan(args):
    print(f"[dbscan] :: Configuration parameters:\n{args}")
    slice_dir, save_dir = Path(args.slice_dir), Path(args.db_save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    slice_files = sorted(slice_dir.glob("*.csv"), key=natural_key)
    print(f"[dbscan] :: Found {len(slice_files)} slice files to process.")

    for file_path in tqdm(slice_files, desc="DBSCAN Processing", smoothing=0.9):
        df = pd.read_csv(file_path)
        if df.empty:
            continue

        heavy = len(df) > 3000
        df_work = df.iloc[::2].copy() if heavy else df.copy()

        labels = DBSCAN(eps=args.eps, min_samples=args.min_pts).fit_predict(df_work[['x', 'y']].to_numpy())
        df_work['dbclass'] = labels

        if heavy:
            df['dbclass'] = -1
            df.update(df_work[['dbclass']])
            df_work = df
        df_work.to_csv(save_dir / file_path.name, index=False)

    print(f"[dbscan] :: Clustering completed. Results saved in: {save_dir}")
    print("\n[dbscan] :: --- Summary of DBSCAN Clustering ---")
    inspect_dbscan_results(save_dir)
    print()


# 3: RANSAC CIRCLE FITTING
def fit_circle_ransac(xy_points, max_iter=5, threshold_dis=0.1):
    n_points = len(xy_points)
    if n_points < 3:
        return None

    centroid = xy_points.mean(axis=0)
    xy_local = xy_points - centroid

    if n_points > 200:
        xy_fit = xy_local[np.random.choice(n_points, 200, replace=False)]
    else:
        xy_fit = xy_local

    best_circle, best_mask, max_inliers = None, None, -1

    for _ in range(max_iter):
        p1, p2, p3 = xy_fit[np.random.choice(len(xy_fit), 3, replace=False)]

        d = 2 * (p1[0] * (p2[1] - p3[1]) + p2[0] * (p3[1] - p1[1]) + p3[0] * (p1[1] - p2[1]))
        if abs(d) < 1e-6:
            continue

        s1 = p1[0]**2 + p1[1]**2
        s2 = p2[0]**2 + p2[1]**2
        s3 = p3[0]**2 + p3[1]**2
        ux = (s1 * (p2[1] - p3[1]) + s2 * (p3[1] - p1[1]) + s3 * (p1[1] - p2[1])) / d
        uy = (s1 * (p3[0] - p2[0]) + s2 * (p1[0] - p3[0]) + s3 * (p2[0] - p1[0])) / d
        radius = np.sqrt((p1[0] - ux)**2 + (p1[1] - uy)**2)

        if radius < 0.05 or radius > 1.5:
            continue

        xc, yc = ux + centroid[0], uy + centroid[1]
        distances = np.abs(np.hypot(xy_points[:, 0] - xc, xy_points[:, 1] - yc) - radius)
        mask = distances < threshold_dis
        count = mask.sum()

        if count > max_inliers:
            max_inliers = count
            best_circle = (xc, yc, radius, distances[mask].mean() if count > 0 else 0.0)
            best_mask = mask

    if best_circle is None:
        return None
    return best_circle, best_mask


def process_single_slice(sid, f_i, save_dir, max_iter, threshold_dis):
    df = pd.read_csv(f_i)
    if df.empty or 'dbclass' not in df.columns:
        return None

    df_filtered = df[df['dbclass'] != -1]
    results = []
    for cluster_id in sorted(df_filtered['dbclass'].unique()):
        subset = df_filtered[df_filtered['dbclass'] == cluster_id]
        if len(subset) < 40:
            continue

        out = fit_circle_ransac(subset[['x', 'y']].to_numpy(), max_iter=max_iter, threshold_dis=threshold_dis)
        if out is None:
            continue

        (xc, yc, radius, err), _ = out
        res = subset.copy()
        res['c_x'], res['c_y'], res['r'], res['err'] = xc, yc, radius, err
        res['class'] = cluster_id
        results.append(res)

    if not results:
        return None
    res_df = pd.concat(results, ignore_index=True)
    savename = f_i.name.replace('.csv', '_res.csv')
    res_df.to_csv(save_dir / savename, index=False)
    return savename


def main_ransac(args):
    print(f"[ransac] :: Configuration parameters:\n{args}")
    db_dir, save_dir = Path(args.dbscan_dir), Path(args.rans_save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    slice_files = sorted(db_dir.glob("*.csv"), key=natural_key)
    print(f"[ransac] :: Found {len(slice_files)} clustered slice files to process in parallel.")

    n_workers = max(1, min(getattr(args, 'n_workers', 4), os.cpu_count() or 1))
    print(f"[ransac] :: Starting parallel RANSAC circle fitting ({n_workers} workers)...")
    with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers) as executor:
        futures = [executor.submit(process_single_slice, sid, f, save_dir, args.max_iter, args.threshold_dis)
                   for sid, f in enumerate(slice_files)]
        concurrent.futures.wait(futures)
        for fut in futures:
            fut.result()

    print(f"[ransac] :: RANSAC completed. Results saved in: {save_dir}")


# 4: CLEANING OF RANSAC CIRCLES 
def main_clean_ransac(args):
    print("\n[clean_ransac] :: Starting RANSAC results cleaning...")
    rans_dir = Path(args.ransac_dir)
    tpn = getattr(args, 'tpn', 150)
    tpn_low = getattr(args, 'tpn_low', 50)
    low_slices = getattr(args, 'low_slices', 5)
    r_min = getattr(args, 'r_min', 0.05)
    r_max = getattr(args, 'r_max', 0.8)

    res_files = sorted(rans_dir.glob("*_res.csv"), key=natural_key)
    cleaned, total = [], 0

    for f_path in res_files:
        f_idx = natural_key(f_path)
        df = pd.read_csv(f_path)
        if df.empty or 'r' not in df.columns or 'class' not in df.columns:
            continue

        df = df[(df['r'] >= r_min) & (df['r'] <= r_max)]
        if df.empty:
            continue

        threshold = tpn_low if f_idx <= low_slices else tpn
        counts = df['class'].value_counts()
        df_clean = df[df['class'].isin(counts[counts >= threshold].index)].copy()
        if df_clean.empty:
            continue

        df_clean['class'] = df_clean['class'] + f_idx * 10000
        total += df_clean['class'].nunique()
        cleaned.append(df_clean)

    if cleaned:
        out = rans_dir / "slice_all_r2_p50_500.csv"
        pd.concat(cleaned, ignore_index=True).to_csv(out, index=False)
        print(f"[clean_ransac] :: Master clean file saved at: {out}")


# 5: MERGE CIRCLES INTO TRUNKS 
def main_get_trunks_A(rans_dir, eps=0.3, minpts=2, min_slices=4, max_r=0.8):
    print("\n=== EXECUTION STEP 5: MERGE TRUNKS ===")
    f = os.path.join(rans_dir, 'slice_all_r2_p50_500.csv')
    if not os.path.exists(f):
        return
    pcd = pd.read_csv(f)

    circ = pcd.groupby('class').agg(c_x=('c_x', 'first'), c_y=('c_y', 'first'), r=('r', 'first')).reset_index()
    circ['slice'] = circ['class'] // 10000
    circ = circ[circ['r'] <= max_r].copy()

    labels = DBSCAN(eps=eps, min_samples=minpts).fit_predict(circ[['c_x', 'c_y']].to_numpy())
    circ['newclass'] = labels

    n_slices = circ[circ['newclass'] >= 0].groupby('newclass')['slice'].nunique()
    good = n_slices[n_slices >= min_slices].index
    circ.loc[~circ['newclass'].isin(good), 'newclass'] = -1

    pcd['newclass'] = pcd['class'].map(dict(zip(circ['class'], circ['newclass']))).fillna(-1).astype(int)
    safe_to_csv(pcd, f.replace('.csv', '_newclass.csv'))


# 6: FINAL TRUNKS BY BBOX EXPANSION 
def main_get_trunks_B_fast(rans_dir, Ex=0.2, Ey=0.2, cell=2.0, max_height=6.0):
    print("\n=== EXECUTION STEP 6: FINAL BBOX EXPANSION ===")
    f = os.path.join(rans_dir, 'slice_all_r2_p50_500_newclass.csv')
    if not os.path.exists(f):
        return
    pcd = pd.read_csv(f)

    valid = pcd['newclass'] != -1
    class_num = pcd.loc[valid, 'newclass'].nunique()
    if class_num == 0:
        return

    bb = pcd.loc[valid].groupby('newclass').agg(
        x_min=('x', 'min'), x_max=('x', 'max'), y_min=('y', 'min'), y_max=('y', 'max'),
        z_min=('z', 'min'), z_max=('z', 'max'))

    bb['z_max'] = np.minimum(bb['z_max'], bb['z_min'] + max_height)
    x_all, y_all, z_all = pcd['x'].to_numpy(), pcd['y'].to_numpy(), pcd['z'].to_numpy()

    x0, y0 = x_all.min(), y_all.min()
    ix = ((x_all - x0) // cell).astype(np.int64)
    iy = ((y_all - y0) // cell).astype(np.int64)
    nx, ny = ix.max() + 1, iy.max() + 1
    key = ix * ny + iy
    order = np.argsort(key, kind='stable')
    key_sorted = key[order]

    idx_parts, lab_parts = [], []
    for cls, row in tqdm(bb.iterrows(), total=len(bb), desc="Expanding BBoxes", smoothing=0.9):
        xmin, xmax = row['x_min'] - Ex, row['x_max'] + Ex
        ymin, ymax = row['y_min'] - Ey, row['y_max'] + Ey

        cx0, cx1 = max(int((xmin - x0) // cell), 0), min(int((xmax - x0) // cell), nx - 1)
        cy0, cy1 = max(int((ymin - y0) // cell), 0), min(int((ymax - y0) // cell), ny - 1)

        cand = []
        for cx in range(cx0, cx1 + 1):
            lo = np.searchsorted(key_sorted, cx * ny + cy0, side='left')
            hi = np.searchsorted(key_sorted, cx * ny + cy1, side='right')
            if hi > lo:
                cand.append(order[lo:hi])
        if not cand:
            continue
        cand = np.concatenate(cand)

        xc, yc, zc = x_all[cand], y_all[cand], z_all[cand]
        sel = cand[(xc >= xmin) & (xc <= xmax) & (yc >= ymin) & (yc <= ymax)
                   & (zc >= row['z_min']) & (zc <= row['z_max'])]
        if sel.size:
            idx_parts.append(sel)
            lab_parts.append(np.full(sel.size, cls, dtype=np.int64))

    if idx_parts:
        idx_all, lab_all = np.concatenate(idx_parts), np.concatenate(lab_parts)
        pcd_output = pcd.iloc[idx_all].copy()
        pcd_output['finclass'] = lab_all
        safe_to_csv(pcd_output, f.replace('.csv', '_finclass.csv'))


# 7: EXPORT METRICS FOR SELECTED TRUNKS 
def export_selected_trunks_metrics(rans_dir, selected_ids):
    print("\n=== EXECUTION STEP 7: METRICS FOR SELECTED TRUNKS ===")
    filename = os.path.join(rans_dir, 'slice_all_r2_p50_500_newclass_finclass.csv')
    if not os.path.exists(filename):
        print(f"[metrics] :: Error: File not found at {filename}")
        return
    
    df = pd.read_csv(filename)
    if 'finclass' not in df.columns:
        print("[metrics] :: Error: 'finclass' column not found.")
        return

    # Print all available IDs and point counts
    available_ids = df['finclass'].unique()
    print(f"[metrics] :: Available Trunk IDs in finclass ({len(available_ids)} total):")
    print(sorted([int(x) for x in available_ids]))
    print("-" * 80)

    print(f"{'Trunk ID':<10} | {'Diameter (2r) [m]':<18} | {'Height (z_max - z_min) [m]':<25} | {'Point Count'}")
    print("-" * 80)

    for tid in selected_ids:
        subset = df[df['finclass'] == tid]
        if subset.empty:
            print(f"{tid:<10} | NOT FOUND")
            continue
        
        z_min, z_max = subset['z'].min(), subset['z'].max()
        height = z_max - z_min
        
        diameter = 2 * subset['r'].median() if 'r' in subset.columns and not subset['r'].isna().all() else 0.0

        print(f"{tid:<10} | {diameter:<18.2f} | {height:<25.2f} | {len(subset)}")


# MAIN EXECUTION BLOCK ----->parameters
if __name__ == "__main__":
    slice_args = argparse.Namespace(cloud_path='./Data/off-ground points.pcd', save_dir='./Data/slice',
                                    tree_max_height=20.0, slice_num=30)
    dbscan_args = argparse.Namespace(slice_dir='./Data/slice', db_save_dir='./Data/results/numSlice30_zMax20',
                                     eps=0.25, min_pts=4)
    ransac_args = argparse.Namespace(dbscan_dir='./Data/results/numSlice30_zMax20',
                                     rans_save_dir='./Data/results/numSlice30_zMax20_rans',
                                     max_iter=5, threshold_dis=0.1, n_workers=4)
    clean_args = argparse.Namespace(ransac_dir='./Data/results/numSlice30_zMax20_rans',
                                    tpn=150, tpn_low=50, low_slices=5, r_min=0.05, r_max=0.8)
    ransac_dir_path = './Data/results/numSlice30_zMax20_rans'

    RUN_STEP_1_SLICE  = True
    RUN_STEP_2_DBSCAN = True
    RUN_STEP_3_RANSAC = True
    RUN_STEP_4_CLEAN  = True
    RUN_STEP_5_MERGE  = True
    RUN_STEP_6_ASSIGN = True
    RUN_STEP_7_METRICS = True 

    if RUN_STEP_1_SLICE:
        main_slice(slice_args)

    if RUN_STEP_2_DBSCAN:
        main_dbscan(dbscan_args)

    if RUN_STEP_3_RANSAC:
        main_ransac(ransac_args)

    if RUN_STEP_4_CLEAN:
        main_clean_ransac(clean_args)

    if RUN_STEP_5_MERGE:
        main_get_trunks_A(ransac_dir_path, eps=0.3, minpts=2, min_slices=4, max_r=0.8)

    if RUN_STEP_6_ASSIGN:
        main_get_trunks_B_fast(ransac_dir_path, Ex=0.2, Ey=0.2, max_height=6.0)

    if RUN_STEP_7_METRICS:
        selected_trunk_ids = [43, 47, 48, 50, 58, 65, 75, 80, 84, 94]
        export_selected_trunks_metrics(ransac_dir_path, selected_trunk_ids)

    print("done.")
