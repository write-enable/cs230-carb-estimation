"""
CS230: predict total carbohydrate (g) of a meal from an overhead image (Nutrition5k).

One run = one experiment. Everything an experiment needs is set by flags:
  --backbone        resnet18 | resnet34 | resnet50 | efficientnet_b0 | convnext_tiny | mobilenet_v3_large
  --scratch         random-initialize the backbone instead of ImageNet weights
  --freeze_backbone keep backbone weights fixed, train only the regression head
  --hidden          size of the head's hidden layer (0 = a single linear layer)
  --val_mode        grouped (default: scans of one plate stay together) | random
  --input           rgb (default) | rgbd (needs depth_raw.png, adds depth as a 4th channel)

Outputs in --out_dir:
  config.json, history.csv, val_predictions.csv, test_predictions.csv,
  metrics.json (written last, so its presence means the run finished).

Example:
  python train_carb.py --data_root /content/data --out_dir results/r18_ft
  python train_carb.py --data_root /content/data --split_stats_only
"""
import argparse, copy, csv, os, random, sys, time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T
import torchvision.transforms.functional as TF
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from carb_common import (build_splits, carb_metrics, save_json, split_diagnostics,
                         write_predictions)

H, W = 240, 320                    # keep the 4:3 aspect of the 640x480 images
DEPTH_MAX = 4000.0                 # raw depth units; 4000 = 0.4 m, the dataset's cap
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


# =================================================================== data
def load_rgb(path):
    img = Image.open(path).convert("RGB").resize((W, H), Image.BILINEAR)
    return torch.from_numpy(np.asarray(img).copy()).permute(2, 0, 1)      # uint8 3xHxW


def load_depth(path):
    d = np.asarray(Image.open(path)).astype(np.float32)
    d = np.clip(d, 0, DEPTH_MAX) / DEPTH_MAX                               # 0..1
    t = F.interpolate(torch.from_numpy(d)[None, None], size=(H, W), mode="nearest")[0]
    return (t * 255).round().to(torch.uint8)                               # uint8 1xHxW


def build_cache(ids, data_root, use_depth, cache_dir):
    """Decode and resize every image once and keep them in memory (uint8).

    Decoding 640x480 PNGs every epoch is the main bottleneck on Colab; the
    cache (about 0.75 GB for RGB) is also saved to disk and reused by later runs.
    """
    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, f"cache_{'rgbd' if use_depth else 'rgb'}_{H}x{W}.pt")
    if os.path.exists(path):
        c = torch.load(path, weights_only=False)
        if set(ids) <= set(c["index"]):
            print(f"Loaded image cache {path}")
            return c
    print(f"Building image cache for {len(ids)} dishes (one-time, a few minutes)...")
    img_root = os.path.join(data_root, "imagery", "realsense_overhead")
    x = torch.empty((len(ids), 4 if use_depth else 3, H, W), dtype=torch.uint8)
    for i, d in enumerate(ids):
        x[i, :3] = load_rgb(os.path.join(img_root, d, "rgb.png"))
        if use_depth:
            x[i, 3:] = load_depth(os.path.join(img_root, d, "depth_raw.png"))
        if (i + 1) % 500 == 0:
            print(f"  {i + 1}/{len(ids)}")
    c = {"index": {d: i for i, d in enumerate(ids)}, "x": x}
    torch.save(c, path)
    return c


COLOR_JITTER = T.ColorJitter(0.1, 0.1, 0.1)


def augment(x):
    """x: float CxHxW in [0,1]. Flips and small rotations (no crops: cropping
    would remove food and change the apparent portion size). The same geometric
    transform is applied to the depth channel; color jitter only to RGB."""
    if random.random() < 0.5:
        x = x.flip(-1)
    if random.random() < 0.5:
        x = x.flip(-2)                       # valid for top-down images
    angle = random.uniform(-10, 10)
    rgb = TF.rotate(x[:3], angle, interpolation=TF.InterpolationMode.BILINEAR)
    rgb = COLOR_JITTER(rgb)
    if x.shape[0] == 3:
        return rgb
    dep = TF.rotate(x[3:], angle, interpolation=TF.InterpolationMode.NEAREST)
    return torch.cat([rgb, dep])


class CarbDataset(Dataset):
    def __init__(self, ids, meta, cache, train, depth_stats=(0.5, 0.25)):
        self.ids, self.meta, self.cache, self.train = ids, meta, cache, train
        self.depth_stats = depth_stats

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        d = self.ids[i]
        x = self.cache["x"][self.cache["index"][d]].float() / 255.0
        if self.train:
            x = augment(x)
        out = (x[:3] - IMAGENET_MEAN) / IMAGENET_STD
        if x.shape[0] == 4:
            dep = (x[3:] - self.depth_stats[0]) / self.depth_stats[1]
            out = torch.cat([out, dep])
        return out, torch.tensor(self.meta[d]["carb"], dtype=torch.float32), d


# =================================================================== model
def build_backbone(name, pretrained):
    """Returns (backbone without its classifier, feature dimension)."""
    w = "DEFAULT" if pretrained else None
    if name in ("resnet18", "resnet34", "resnet50"):
        m = getattr(models, name)(weights=w)
        n = m.fc.in_features; m.fc = nn.Identity()
    elif name == "efficientnet_b0":
        m = models.efficientnet_b0(weights=w)
        n = m.classifier[-1].in_features; m.classifier = nn.Identity()
    elif name == "convnext_tiny":
        m = models.convnext_tiny(weights=w)
        n = m.classifier[-1].in_features; m.classifier[-1] = nn.Identity()
    elif name == "mobilenet_v3_large":
        m = models.mobilenet_v3_large(weights=w)
        n = m.classifier[0].in_features; m.classifier = nn.Identity()
    else:
        raise ValueError(f"Unknown backbone {name}")
    return m, n


def expand_first_conv_to_rgbd(model):
    """Replace the first 3-channel conv with a 4-channel one. RGB weights are
    copied; the depth channel starts as the mean of the RGB filters."""
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Conv2d) and mod.in_channels == 3:
            new = nn.Conv2d(4, mod.out_channels, mod.kernel_size, mod.stride, mod.padding,
                            mod.dilation, mod.groups, bias=mod.bias is not None)
            with torch.no_grad():
                new.weight[:, :3] = mod.weight
                new.weight[:, 3:] = mod.weight.mean(dim=1, keepdim=True)
                if mod.bias is not None:
                    new.bias.copy_(mod.bias)
            parent, parts = model, name.split(".")
            for p in parts[:-1]:
                parent = getattr(parent, p)
            setattr(parent, parts[-1], new)
            return
    raise RuntimeError("No 3-channel input conv found")


class CarbRegressor(nn.Module):
    def __init__(self, backbone, n_feat, hidden=128, dropout=0.3):
        super().__init__()
        self.backbone = backbone
        if hidden > 0:
            self.head = nn.Sequential(nn.Linear(n_feat, hidden), nn.ReLU(),
                                      nn.Dropout(dropout), nn.Linear(hidden, 1))
        else:                                    # linear head ablation
            self.head = nn.Linear(n_feat, 1)

    def forward(self, x):
        return self.head(self.backbone(x)).squeeze(1)      # standardized carbs


# =================================================================== train / eval
@torch.no_grad()
def predict(model, loader, y_mean, y_std, device, use_amp):
    model.eval()
    preds, targets, ids = [], [], []
    for x, y, d in loader:
        with torch.autocast(device_type=device, dtype=torch.float16, enabled=use_amp):
            z = model(x.to(device, non_blocking=True))
        preds.append((z.float() * y_std + y_mean).cpu()); targets.append(y); ids += list(d)
    preds = torch.cat(preds).clamp(min=0).numpy()
    return preds, torch.cat(targets).numpy(), ids


def make_scaler(enabled):
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(enabled=enabled)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", default="data")
    ap.add_argument("--out_dir", default="results/run")
    ap.add_argument("--cache_dir", default=None, help="default: <data_root>/cache")
    # experiment
    ap.add_argument("--backbone", default="resnet18")
    ap.add_argument("--scratch", action="store_true", help="random-init backbone")
    ap.add_argument("--freeze_backbone", action="store_true")
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--input", choices=["rgb", "rgbd"], default="rgb")
    ap.add_argument("--val_mode", choices=["grouped", "random"], default="grouped")
    ap.add_argument("--group_gap_sec", type=int, default=900)
    # optimization
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--lr_backbone", type=float, default=1e-4)
    ap.add_argument("--lr_head", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=0, help="training seed")
    ap.add_argument("--split_seed", type=int, default=0, help="keep fixed across runs")
    ap.add_argument("--num_workers", type=int, default=2)
    ap.add_argument("--no_amp", action="store_true", help="disable mixed precision")
    ap.add_argument("--keep_model", action="store_true", help="save best_model.pt")
    ap.add_argument("--split_stats_only", action="store_true")
    ap.add_argument("--build_cache_only", action="store_true",
                    help="decode/resize all images into the cache and exit (no GPU needed)")
    args = ap.parse_args()

    if args.split_stats_only:
        split_diagnostics(args.data_root, args.group_gap_sec)
        return

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = device == "cuda" and not args.no_amp
    torch.backends.cudnn.benchmark = True
    os.makedirs(args.out_dir, exist_ok=True)
    save_json(os.path.join(args.out_dir, "config.json"), vars(args))
    use_depth = args.input == "rgbd"

    # ---------------- data
    meta, tr, va, te = build_splits(args.data_root, args.val_mode, split_seed=args.split_seed,
                                    gap_sec=args.group_gap_sec, need_depth=use_depth)
    print(f"[{args.val_mode} split] train {len(tr)}  val {len(va)}  test {len(te)}")
    y_train = np.array([meta[d]["carb"] for d in tr])
    y_mean, y_std = float(y_train.mean()), float(y_train.std())
    print(f"train carbs: mean {y_mean:.2f} g, std {y_std:.2f} g, median {np.median(y_train):.2f} g")

    cache = build_cache(sorted(set(tr) | set(va) | set(te)), args.data_root, use_depth,
                        args.cache_dir or os.path.join(args.data_root, "cache"))
    if args.build_cache_only:
        print("Cache ready."); return
    depth_stats = (0.5, 0.25)
    if use_depth:
        idx = [cache["index"][d] for d in tr]
        dvals = cache["x"][idx, 3].float() / 255.0
        depth_stats = (float(dvals.mean()), float(dvals.std()))

    mk = lambda ids, train: DataLoader(
        CarbDataset(ids, meta, cache, train, depth_stats), batch_size=args.batch_size,
        shuffle=train, num_workers=args.num_workers, pin_memory=(device == "cuda"),
        persistent_workers=args.num_workers > 0)
    train_dl, val_dl, test_dl = mk(tr, True), mk(va, False), mk(te, False)

    # ---------------- constant baselines (same split, same metrics)
    baselines = {}
    for name, c in [("train_mean", y_mean), ("train_median", float(np.median(y_train)))]:
        baselines[name] = {s: carb_metrics(np.full(len(ids), c), [meta[d]["carb"] for d in ids])
                           for s, ids in [("val", va), ("test", te)]}
        print(f"Baseline [{name}] val MAE {baselines[name]['val']['mae']:.2f} g | "
              f"test MAE {baselines[name]['test']['mae']:.2f} g")

    # ---------------- model
    backbone, n_feat = build_backbone(args.backbone, pretrained=not args.scratch)
    if use_depth:
        expand_first_conv_to_rgbd(backbone)
    model = CarbRegressor(backbone, n_feat, args.hidden, args.dropout).to(device)
    if args.freeze_backbone:
        for p in model.backbone.parameters():
            p.requires_grad = False
    groups = [{"params": model.head.parameters(), "lr": args.lr_head}]
    if not args.freeze_backbone:
        groups.append({"params": model.backbone.parameters(), "lr": args.lr_backbone})
    opt = torch.optim.AdamW(groups, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    scaler = make_scaler(use_amp)
    loss_fn = nn.SmoothL1Loss()          # Huber loss on standardized targets
    n_total = sum(p.numel() for p in model.parameters())
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"{args.backbone} ({'scratch' if args.scratch else 'ImageNet'}"
          f"{', frozen' if args.freeze_backbone else ''}, {args.input}) "
          f"params {n_total/1e6:.2f}M, trainable {n_train/1e6:.2f}M")

    # ---------------- training loop
    best_val, best_epoch, best_state, history = float("inf"), 0, None, []
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        if args.freeze_backbone:
            model.backbone.eval()            # keep BatchNorm statistics fixed too
        running, te0 = 0.0, time.time()
        for x, y, _ in train_dl:
            x = x.to(device, non_blocking=True)
            z = ((y - y_mean) / y_std).to(device)
            with torch.autocast(device_type=device, dtype=torch.float16, enabled=use_amp):
                out = model(x)
            loss = loss_fn(out.float(), z)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update()
            running += loss.item() * x.size(0)
        sched.step()
        train_loss = running / len(tr)
        vp, vt, _ = predict(model, val_dl, y_mean, y_std, device, use_amp)
        val_mae = float(np.abs(vp - vt).mean())
        history.append((epoch, train_loss, val_mae))
        flag = ""
        if val_mae < best_val:
            best_val, best_epoch = val_mae, epoch
            best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
            flag = "  *"
        print(f"epoch {epoch:2d}  train loss {train_loss:.4f}  val MAE {val_mae:.2f} g  "
              f"({time.time() - te0:.0f}s){flag}")
    train_min = (time.time() - t0) / 60

    # ---------------- final evaluation with the checkpoint chosen on validation
    model.load_state_dict(best_state)
    vp, vt, vids = predict(model, val_dl, y_mean, y_std, device, use_amp)
    tp, tt, tids = predict(model, test_dl, y_mean, y_std, device, use_amp)
    write_predictions(os.path.join(args.out_dir, "val_predictions.csv"), vids, vt, vp)
    write_predictions(os.path.join(args.out_dir, "test_predictions.csv"), tids, tt, tp)
    with open(os.path.join(args.out_dir, "history.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["epoch", "train_loss", "val_mae"]); w.writerows(history)
    if args.keep_model:
        torch.save(best_state, os.path.join(args.out_dir, "best_model.pt"))

    result = {
        "config": vars(args),
        "split_sizes": {"train": len(tr), "val": len(va), "test": len(te)},
        "train_target_mean": y_mean, "train_target_std": y_std,
        "best_epoch": best_epoch,
        "params_total": n_total, "params_trainable": n_train,
        "train_minutes": train_min,
        "val": carb_metrics(vp, vt),
        "test": carb_metrics(tp, tt),
        "baselines": baselines,
    }
    save_json(os.path.join(args.out_dir, "metrics.json"), result)     # written last
    m = result["test"]
    print(f"\nBest epoch {best_epoch} | val MAE {result['val']['mae']:.2f} g | "
          f"test MAE {m['mae']:.2f} g ({m['percent_mae']:.1f}%) | within 15 g {m['within_15g_pct']:.1f}% | "
          f"category acc {m['category_acc_pct']:.1f}% | signed err {m['mean_signed_error']:+.2f} g | "
          f"{train_min:.1f} min")


if __name__ == "__main__":
    main()
