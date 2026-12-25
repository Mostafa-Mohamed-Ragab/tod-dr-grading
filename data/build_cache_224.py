# Builds the 224 px image cache used by every experiment script: cache/img224.u8 (uint8 memmap, N x 224 x 224 x 3) and cache/cache_table.csv (row i of the table = image i of the array, with columns dataset, label, idx, ...).
# Input: unified/final_table.csv with one row per image and the columns dataset, label, proc_path (path of the preprocessed image, 384 px in our pipeline). The script that creates final_table.csv and the preprocessed images, and the separate Messidor-2 cache (cache/img384_messidor2.u8 + cache/messidor2_table.csv), are NOT included here yet.
try:
    from google.colab import drive
    drive.mount("/content/drive")
except ImportError:
    pass

import os, time, shutil
import numpy as np, pandas as pd
from PIL import Image
from concurrent.futures import ThreadPoolExecutor

ROOT = os.environ.get("PILOT_ROOT", "/content/drive/MyDrive/datasets")
CACHE_LOCAL = os.environ.get("CACHE_LOCAL", "/content/cache")
RES = 224
WORKERS = 16

TABLE = f"{ROOT}/unified/final_table.csv"
DRIVE_CACHE = f"{ROOT}/cache"
os.makedirs(CACHE_LOCAL, exist_ok=True)
os.makedirs(DRIVE_CACHE, exist_ok=True)

T = pd.read_csv(TABLE)
if T.label.isna().any():
    raise ValueError("NaN labels in final_table.csv")
T = T.reset_index(drop=True)
T["idx"] = np.arange(len(T))
N = len(T)
print(f"{N} images")
print(pd.crosstab(T.dataset, T.label, margins=True).to_string())

arr_path = f"{CACHE_LOCAL}/img{RES}.u8"
drive_arr = f"{DRIVE_CACHE}/img{RES}.u8"
tab_path = f"{DRIVE_CACHE}/cache_table.csv"
done_flag = f"{CACHE_LOCAL}/DONE"

if os.path.exists(drive_arr) and os.path.exists(tab_path) and not os.path.exists(done_flag):
    # a finished cache exists on Drive: just copy it to local disk
    old = pd.read_csv(tab_path)
    if len(old) == N and (old.proc_path.values == T.proc_path.values).all():
        t0 = time.time()
        shutil.copy(drive_arr, arr_path)
        open(done_flag, "w").write("ok")
        print(f"copied cache from Drive in {time.time() - t0:.0f}s")

if not os.path.exists(done_flag):
    arr = np.memmap(arr_path, dtype=np.uint8, mode="w+", shape=(N, RES, RES, 3))

    def load(i):
        p = T.proc_path.iloc[i]
        for attempt in range(4):
            try:
                im = Image.open(p).convert("RGB").resize((RES, RES), Image.LANCZOS)
                arr[i] = np.asarray(im)
                return i, True
            except OSError:
                time.sleep(1.5 * (attempt + 1))
        return i, False

    t0 = time.time()
    bad = []
    with ThreadPoolExecutor(WORKERS) as ex:
        for k, (i, ok) in enumerate(ex.map(load, range(N)), 1):
            if not ok:
                bad.append(i)
            if k % 2000 == 0:
                el = time.time() - t0
                print(f"{k}/{N}  {el / 60:.1f} min  ETA {el / k * (N - k) / 60:.1f} min")
    arr.flush()
    if len(bad) > 0:
        raise RuntimeError(f"{len(bad)} images failed to load, run the cell again. First: {T.proc_path.iloc[bad[0]]}")
    open(done_flag, "w").write("ok")
    t1 = time.time()
    shutil.copy(arr_path, drive_arr)
    T.to_csv(tab_path, index=False)
    print(f"cache built in {(t1 - t0) / 60:.1f} min, copied to Drive in {time.time() - t1:.0f}s")

T.to_csv(f"{CACHE_LOCAL}/cache_table.csv", index=False)
arr = np.memmap(arr_path, dtype=np.uint8, mode="r", shape=(N, RES, RES, 3))
print("sanity: mean pixel of 5 random images:", [round(float(arr[i].mean()), 1) for i in np.random.default_rng(0).integers(0, N, 5)])
print("cache ready:", arr_path)
