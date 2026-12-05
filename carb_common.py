"""
Shared utilities for the Nutrition5k carbohydrate project (no PyTorch needed).

Used by train_carb.py, llm_baseline.py and summarize_results.py:
  * load_metadata      -> per-dish carbs, mass and ingredient ids
  * build_splits       -> official train/test, validation carved from train
                          (random, or grouped so incremental scans stay together)
  * split_diagnostics  -> how many incremental-scan groups the heuristic finds
  * carb_metrics       -> MAE plus the diabetes-oriented metrics
"""
import csv, glob, json, os, random

import numpy as np

# Carbohydrate categories, in grams (1 exchange = 15 g; 3 exchanges = 45 g)
CAT_EDGES = (15.0, 45.0)
CAT_NAMES = ("low (<15 g)", "moderate (15-45 g)", "high (>=45 g)")


# ------------------------------------------------------------------ metadata
def load_metadata(data_root):
    """dish_id -> {"carb", "mass", "ingr"(frozenset of ingredient ids)}.

    Each CSV row: dish_id, total_calories, total_mass, total_fat, total_carb,
    total_protein, then 7 fields per ingredient (id, name, grams, cal, fat,
    carb, protein). Rows have different lengths, so we parse with csv.reader.
    """
    meta = {}
    paths = sorted(glob.glob(os.path.join(data_root, "metadata", "dish_metadata_cafe*.csv")))
    if not paths:
        raise FileNotFoundError(f"No dish_metadata_cafe*.csv under {data_root}/metadata")
    for path in paths:
        with open(path) as f:
            for row in csv.reader(f):
                try:
                    dish_id, mass, carb = row[0], float(row[2]), float(row[4])
                except (IndexError, ValueError):
                    continue
                if carb < 0 or mass <= 0:          # invalid annotation
                    continue
                ingr = frozenset(row[i] for i in range(6, len(row), 7) if row[i])
                meta[dish_id] = {"carb": carb, "mass": mass, "ingr": ingr}
    return meta


def read_ids(path):
    with open(path) as f:
        return [l.strip() for l in f if l.strip()]


def find_split_file(data_root, which):
    hits = sorted(glob.glob(os.path.join(data_root, "dish_ids", "splits", f"*rgb*{which}*.txt")))
    if not hits:
        raise FileNotFoundError(f"No rgb {which} split file in {data_root}/dish_ids/splits")
    return hits[0]


def dish_time(dish_id):
    """Dish ids look like 'dish_1556572657' (a Unix timestamp)."""
    try:
        return int(dish_id.split("_")[-1])
    except ValueError:
        return None


# ------------------------------------------------------------------ grouping
def group_incremental_scans(ids, meta, gap_sec=900):
    """Heuristic grouping of incremental scans of the same plate.

    Consecutive dishes (sorted by timestamp) are put in the same group when
    they were scanned within `gap_sec` seconds of each other AND the earlier
    dish's ingredient set is contained in the later one's, i.e. the later scan
    looks like the same plate with food added. Returns a list of groups.
    """
    timed = sorted((d for d in ids if dish_time(d) is not None), key=dish_time)
    untimed = [d for d in ids if dish_time(d) is None]
    groups, cur = [], []
    for d in timed:
        if cur:
            prev = cur[-1]
            same_plate = (dish_time(d) - dish_time(prev) <= gap_sec and
                          meta[prev]["ingr"] and meta[prev]["ingr"] <= meta[d]["ingr"])
            if not same_plate:
                groups.append(cur); cur = []
        cur.append(d)
    if cur:
        groups.append(cur)
    groups += [[d] for d in untimed]
    return groups


def has_image(data_root, dish_id, need_depth=False):
    base = os.path.join(data_root, "imagery", "realsense_overhead", dish_id)
    ok = os.path.exists(os.path.join(base, "rgb.png"))
    if need_depth:
        ok = ok and os.path.exists(os.path.join(base, "depth_raw.png"))
    return ok


def build_splits(data_root, val_mode="grouped", val_frac=0.2, split_seed=0,
                 gap_sec=900, need_depth=False):
    """Returns meta, train_ids, val_ids, test_ids.

    test  = official test split (never touched until the end)
    train/val = official train split, divided either
        "random":  dish by dish (incremental scans can leak into val), or
        "grouped": group by group (scans of one plate stay on one side).
    """
    meta = load_metadata(data_root)
    keep = lambda ids: [d for d in ids if d in meta and has_image(data_root, d, need_depth)]
    train_all = keep(read_ids(find_split_file(data_root, "train")))
    test_ids = keep(read_ids(find_split_file(data_root, "test")))

    rng = random.Random(split_seed)
    n_val_target = int(len(train_all) * val_frac)
    if val_mode == "random":
        ids = sorted(train_all); rng.shuffle(ids)
        val_ids, train_ids = ids[:n_val_target], ids[n_val_target:]
    elif val_mode == "grouped":
        groups = group_incremental_scans(train_all, meta, gap_sec)
        rng.shuffle(groups)
        val_ids, train_ids = [], []
        for g in groups:
            (val_ids if len(val_ids) < n_val_target else train_ids).extend(g)
    else:
        raise ValueError(val_mode)
    return meta, sorted(train_ids), sorted(val_ids), sorted(test_ids)


def split_diagnostics(data_root, gap_sec=900):
    """Prints how the grouping heuristic behaves, as a sanity check.

    If the heuristic is sensible, groups should almost never straddle the
    official train/test split, because the official split keeps scans of a
    plate together.
    """
    meta = load_metadata(data_root)
    keep = lambda ids: [d for d in ids if d in meta and has_image(data_root, d)]
    tr = set(keep(read_ids(find_split_file(data_root, "train"))))
    te = set(keep(read_ids(find_split_file(data_root, "test"))))
    groups = group_incremental_scans(sorted(tr | te), meta, gap_sec)
    sizes = np.array([len(g) for g in groups])
    straddle = sum(1 for g in groups if (set(g) & tr) and (set(g) & te))
    multi = sizes[sizes > 1]
    out = {
        "gap_sec": gap_sec,
        "dishes": int(sizes.sum()),
        "groups": len(groups),
        "groups_with_2plus_dishes": int(len(multi)),
        "dishes_in_multi_dish_groups": int(multi.sum()) if len(multi) else 0,
        "largest_group": int(sizes.max()),
        "groups_straddling_official_train_test": straddle,
    }
    for k, v in out.items():
        print(f"{k:40s} {v}")
    return out


# ------------------------------------------------------------------ metrics
def carb_category(v):
    return np.digitize(np.asarray(v, dtype=float), CAT_EDGES)   # 0 low, 1 moderate, 2 high


def carb_metrics(pred, true):
    """MAE plus diabetes-oriented metrics. pred, true: arrays in grams."""
    pred, true = np.asarray(pred, float), np.asarray(true, float)
    err = pred - true
    q75 = np.percentile(true, 75)
    top = true >= q75
    cp, ct = carb_category(pred), carb_category(true)
    high = ct == 2
    m = {
        "n": int(len(true)),
        "mae": float(np.abs(err).mean()),
        "percent_mae": float(100 * np.abs(err).mean() / true.mean()),   # as in Nutrition5k paper
        "mean_signed_error": float(err.mean()),                         # < 0: under-estimates
        "within_15g_pct": float(100 * np.mean(np.abs(err) <= 15)),      # within one exchange
        "category_acc_pct": float(100 * np.mean(cp == ct)),
        "top_quartile_threshold_g": float(q75),
        "top_quartile_mae": float(np.abs(err[top]).mean()),
        "top_quartile_signed_error": float(err[top].mean()),
        "high_carb_n": int(high.sum()),
        "high_carb_recall_pct": float(100 * np.mean(cp[high] == 2)) if high.any() else float("nan"),
    }
    return m


def write_predictions(path, ids, true, pred):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dish_id", "true_carb", "pred_carb"])
        for d, t, p in zip(ids, true, pred):
            w.writerow([d, round(float(t), 3), round(float(p), 3)])


def save_json(path, obj):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)
