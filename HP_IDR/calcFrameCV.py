import os
import warnings
import gc
import time
import numpy as np
import mdtraj as md
import pyemma
import ray
from writhe_tools.writhe import Writhe
from scipy.ndimage import uniform_filter1d

# --- CONFIG & PATCHES ---
warnings.filterwarnings("ignore")
np.bool = np.bool_
import mdtraj
mdtraj.version = type('Mock', (object,), {'version': '1.9.7'})()

# ========================================================
# FUNCTIONAL MODULES FOR FES COORDINATES
# ========================================================

def compute_rg(pdb_path, traj_path):
    """Computes Radius of Gyration (Rg) for CA atoms per frame."""
    print("--- STEP 1: Computing Radius of Gyration (Rg) ---")
    start = time.time()
    ca_idx = md.load(pdb_path).top.select("name CA")
    traj = md.load(traj_path, top=pdb_path, atom_indices=ca_idx)
    rg = md.compute_rg(traj)
    print(f"Rg computed in {time.time() - start:.2f}s")
    return rg.astype(np.float32)

def compute_sum_rbar_sliding(pdb_path, traj_path, window=40):
    """
    Calculates the mean resultant length (Rbar) for backbone dihedrals 
    using a sliding window, and sums them up per frame.
    """
    print(f"--- STEP 2: Computing Sum of Rbar (Window={window}) ---")
    start = time.time()
    
    # 1. Extract raw dihedrals
    feat = pyemma.coordinates.featurizer(pdb_path)
    feat.add_backbone_torsions(periodic=False, cossin=False) # Get raw radians
    dih_raw = pyemma.coordinates.load(traj_path, features=feat)
    data = dih_raw[0] if isinstance(dih_raw, list) else dih_raw
    
    # 2. Circular statistics components
    cos_d, sin_d = np.cos(data), np.sin(data)

    # 3. Sliding window average using fast uniform filter
    mean_cos = uniform_filter1d(cos_d, size=window, axis=0, mode='nearest')
    mean_sin = uniform_filter1d(sin_d, size=window, axis=0, mode='nearest')

    # R_bar is the mean resultant length vector magnitude per feature per frame
    r_bar_matrix = np.sqrt(mean_cos**2 + mean_sin**2)
    
    # Sum across all dihedral angles to get a single scalar per frame
    sum_rbar = np.sum(r_bar_matrix, axis=1)
    
    print(f"Sum of Rbar computed in {time.time() - start:.2f}s")
    return sum_rbar.astype(np.float32)

def compute_sum_writhe_l1(pdb_path, traj_path):
    """Computes the sum of absolute Writhe values (\sum |Wr|) for L=1 per frame."""
    print("--- STEP 3: Computing Writhe Sum (|Wr_L1|) ---")
    start = time.time()
    
    ca_idx = md.load(pdb_path).top.select("name CA")
    t = md.load(traj_path, top=pdb_path, atom_indices=ca_idx).center_coordinates()
    
    if ray.is_initialized(): 
        ray.shutdown()
    ray.init()
    
    writhe_obj = Writhe(xyz=t.xyz)
    res = writhe_obj.compute_writhe(length=1, matrix=True, cuda=False)
    mats = res['writhe_matrix']
    
    # Extract upper triangle to isolate unique pairwise residue writhe values
    iu = np.triu_indices(mats.shape[1], k=1)
    
    # Sum the absolute values per frame
    n_frames = t.n_frames
    sum_wr_l1 = np.zeros(n_frames, dtype=np.float32)
    for frame in range(n_frames):
        sum_wr_l1[frame] = np.sum(np.abs(mats[frame, iu[0], iu[1]]))
        
    ray.shutdown()
    print(f"Writhe L=1 computed in {time.time() - start:.2f}s")
    return sum_wr_l1

# ========================================================
# MAIN PIPELINE
# ========================================================

def run_pipeline():
    pdb = "/home/mccartygroup/Raphael/Villin-4/HP_IDR/T7/HP_IDR_ref.pdb"
    traj = "/home/mccartygroup/Raphael/Villin-4/HP_IDR/T7/HP_IDR_T7.xtc"
    output = "fes_coordinates_combined.npz"
    WINDOW = 40

    global_start = time.time()

    # Compute coordinate tracking arrays
    rg_data = compute_rg(pdb, traj)
    sum_rbar_data = compute_sum_rbar_sliding(pdb, traj, window=WINDOW)
    sum_wr_data = compute_sum_writhe_l1(pdb, traj)
    
    # Assert alignment sanity check
    assert len(rg_data) == len(sum_rbar_data) == len(sum_wr_data), "Frame counts mismatch!"

    # Save all structural combinations
    print(f"\n--- STEP 4: Saving variables to {output} ---")
    np.savez_compressed(
        output,
        rg=rg_data,
        sum_rbar=sum_rbar_data,
        sum_wr_l1=sum_wr_data
    )
    
    print("="*75)
    print(f"Pipeline Finished! Total execution time: {time.time() - global_start:.2f} seconds.")
    print(f"Saved arrays: 'rg', 'sum_rbar', and 'sum_wr_l1' for {len(rg_data)} frames.")
    print("="*75)

if __name__ == "__main__":
    run_pipeline()
