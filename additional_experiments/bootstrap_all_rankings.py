#!/usr/bin/env python
"""
Bootstrap confidence intervals for the city sustainability ranking models
(RMSE and r2 on the test set, Table 6 of the paper).

Three bootstrap schemes are reported for every ranking:

  image     Resample individual images with replacement (2000 iterations).
            Original method; reproduces the earlier Table 6 intervals.
            Assumes images are independent, which they are not (images of
            the same city share one label, are spatially correlated and
            overlap), so these intervals are too narrow.

  city      Cluster bootstrap: resample whole cities with replacement and
            keep all images of each drawn city together; metrics are computed
            over images. Accounts for shared city-level labels, spatial
            dependence and patch overlap. Use these intervals.

  citymean  Average the predictions per city (one point per city), then
            resample cities. Evaluation at the level of the labels.

=============================================================================
BEFORE RUNNING: EDIT THESE PATHS (all in the CONFIG section below)
=============================================================================
  ARCADIS_CSV   score table for the four Arcadis rankings
  SCI2_CSV      score table for the other rankings
  RANKINGS      for each ranking:
                  test_dir  folder with the test images
                  model     trained model file (.pth, full pickled model)
                  column    score column in the CSV
                  n_max     largest rank (predictions are scaled by it)

Paths are relative to the folder you run the script from.

Expected data layout
  <test_dir>/<any city folder>/<CITYCODE>_<anything>.jpg
      The city code is the part of the file name before the first "_".
  Score CSV: index column "city"; one column per ranking.
      Arcadis CSV: the index is the city code itself.
      SCI2 CSV:    the index looks like "Name (CODE)"; the code in
                   parentheses is extracted (index_regex).

Requirements: python 3, numpy, pandas, torch, torchvision, pillow, imutils, tqdm
=============================================================================

Usage
  python bootstrap_all_rankings.py                     # all rankings
  python bootstrap_all_rankings.py --only overall people
  python bootstrap_all_rankings.py --reuse             # reuse saved predictions, no GPU
  python bootstrap_all_rankings.py --device cuda:3     # GPU to use (default cuda:0)

Outputs
  predictions/<key>.csv              per-image city, true, pred (cached)
  table6_bootstrap_all_rankings.csv  one row per ranking with all metrics/CIs
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# CONFIG: edit paths here. One entry per ranking.
# Paths are relative to the folder the script is run from.
# ---------------------------------------------------------------------------
ARCADIS_CSV = 'workspace/dataset/sustainability_index.csv'
SCI2_CSV = 'workspace/dataset/SCI2.csv'
CODE_IN_PARENS = r"\(([A-Za-z]+)\)"   # SCI2.csv index looks like "Name (CODE)"

RANKINGS = [
    dict(key='overall', name='Overall Arcadis SCI',
         csv=ARCADIS_CSV, column='overall', n_max=100, index_regex=None,
         test_dir='workspace/dataset/reg_240/test',
         model='models/index_prediction/overall_arcadis/best.pth'),
    dict(key='people', name='People Arcadis SCI',
         csv=ARCADIS_CSV, column='people', n_max=100, index_regex=None,
         test_dir='workspace/dataset/reg_240/test',
         model='models/index_prediction/people_arcadis/best.pth'),
    dict(key='profit', name='Profit Arcadis SCI',
         csv=ARCADIS_CSV, column='profit', n_max=100, index_regex=None,
         test_dir='workspace/dataset/reg_240/test',
         model='models/index_prediction/profit_arcadis/best.pth'),
    dict(key='planet', name='Planet Arcadis SCI',
         csv=ARCADIS_CSV, column='planet', n_max=100, index_regex=None,
         test_dir='workspace/dataset/reg_240/test',
         model='models/index_prediction/planet_arcadis/best.pth'),

    # ---- TODO: fill in the three below (column name, n_max, test_dir, model)
    dict(key='corporate_knights', name='Sustainable Cities by Corporate Knights',
         csv=SCI2_CSV, column='Sustainable cities by Corporate Knights', n_max=50,
         index_regex=CODE_IN_PARENS,
         test_dir='workspace/dataset/reg_240_ck/test',
         model='models/index_prediction/corp_knights/best.pth'),
    dict(key='grosvenor', name='Resilient Cities by Grosvenor',
         csv=SCI2_CSV, column='Resilient Cities by Grosvenor', n_max=50,
         index_regex=CODE_IN_PARENS,
         test_dir='workspace/dataset/reg_240_gr/test',
         model='models/index_prediction/grosvenor/best.pth'),
    # ----

    dict(key='at_kearney', name='Global Cities by AT Kearney',
         csv=SCI2_CSV, column='Global Cities by AT Kearney', n_max=156,
         index_regex=CODE_IN_PARENS,
         test_dir='workspace/dataset/reg_240_atk/test',
         model='models/index_prediction/at_kearney/best.pth'),

    # ---- TODO
    dict(key='european_gc', name='European Green City Index',
         csv=SCI2_CSV, column='European Green City index', n_max=30,
         index_regex=CODE_IN_PARENS,
         test_dir='workspace/dataset/reg_240_eu_gc/test',
         model='models/index_prediction/eu_green_cities/best.pth'),
    # ----

    dict(key='us_gc', name='US and Canada Green City Index',
         csv=SCI2_CSV, column='US and Canada Green City index', n_max=27,
         index_regex=CODE_IN_PARENS,
         test_dir='workspace/dataset/reg_240_us_gc/test',
         model='models/index_prediction/us_canada_green_cities/best.pth'),
]

N_ITER = 2000
SEED = 42
PRED_DIR = 'predictions'
OUT_CSV = 'table6_bootstrap_all_rankings.csv'


def city_from_path(img_name):
    # City code = file name up to the first "_", e.g. "PAR_0123.jpg" -> "PAR"
    return os.path.basename(img_name).split('_')[0]


def load_scores(cfg):
    df = pd.read_csv(cfg['csv'], index_col='city')
    if cfg['index_regex']:
        df.index = df.index.str.extract(cfg['index_regex'], expand=False)
    return df[cfg['column']].to_dict()


# ---------------------------------------------------------------------------
# Inference (only needed once per ranking; results are cached)
# ---------------------------------------------------------------------------
def predict(cfg, device, batch_size, workers):
    import torch
    from torch import nn
    import torch.nn.functional as F
    from torch.utils.data import Dataset, DataLoader
    from torchvision import transforms
    from PIL import Image
    from imutils import paths
    from tqdm import tqdm

    # Same helper class as the original scripts; it must exist in __main__
    # in case the pickled model refers to it.
    class net(nn.Module):
        def __init__(self):
            super(net, self).__init__()
            self.fc2 = nn.Linear(38, 1)

        def forward(self, x):
            return F.relu(self.fc2(x))
    sys.modules['__main__'].net = net

    t = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])

    class CityDataset(Dataset):
        def __init__(self, image_paths):
            self.image_paths = image_paths

        def __len__(self):
            return len(self.image_paths)

        def __getitem__(self, idx):
            p = self.image_paths[idx]
            return t(Image.open(p)), city_from_path(p)

    scores = load_scores(cfg)
    # Unsorted on purpose: same order as the original scripts, so the
    # image-level bootstrap reproduces the published numbers.
    test_paths = list(paths.list_files(cfg['test_dir'], validExts='jpg'))
    loader = DataLoader(CityDataset(test_paths), batch_size=batch_size,
                        num_workers=workers, shuffle=False)

    try:
        model = torch.load(cfg['model'], map_location=device, weights_only=False)
    except TypeError:  # older torch without weights_only
        model = torch.load(cfg['model'], map_location=device)
    # The saved models are wrapped in DataParallel, which is tied to the GPU
    # they were trained on. Unwrap so every model runs on the chosen GPU.
    if isinstance(model, (nn.DataParallel, nn.parallel.DistributedDataParallel)):
        model = model.module
    model.to(device)
    model.eval()

    preds, cities = [], []
    with torch.no_grad():
        for x, c in tqdm(loader, desc=cfg['key']):
            out = model(x.to(device)).view(-1).float().cpu().numpy()
            preds.append(out)
            cities.extend(c)

    n_max = cfg['n_max']
    pred = np.concatenate(preds) * n_max
    # same as original: round(score / N_max * N_max)
    true = np.round(np.array([np.float32(scores[c] / n_max) for c in cities],
                             dtype=np.float64) * n_max)
    return pd.DataFrame({'city': cities, 'true': true, 'pred': pred})


# ---------------------------------------------------------------------------
# Bootstrap
# ---------------------------------------------------------------------------
def point_metrics(true, pred):
    res = pred - true
    sse = np.sum(res ** 2)
    sst = np.sum((true - true.mean()) ** 2)
    return np.sqrt(sse / len(true)), (1 - sse / sst) if sst > 0 else np.nan


def bootstrap(true, pred, groups, n_iter=N_ITER, seed=SEED):
    """Resample groups with replacement; all rows of a drawn group come along.
    groups = np.arange(n) gives the ordinary row-level bootstrap.

    Uses per-group sums, so each iteration is cheap even with many images.
    With groups = arange(n) and RandomState(seed).choice this gives exactly
    the same resamples as the original scripts."""
    _, g = np.unique(groups, return_inverse=True)
    G = g.max() + 1
    y = true - true.mean()                       # centring: r2 unchanged, better numerics
    res = pred - true
    stats = np.stack([
        np.bincount(g, minlength=G).astype(float),
        np.bincount(g, res ** 2, G),
        np.bincount(g, y, G),
        np.bincount(g, y ** 2, G),
    ], axis=1)

    rs = np.random.RandomState(seed)
    rmse, r2 = np.empty(n_iter), np.empty(n_iter)
    for i in range(n_iter):
        w = np.bincount(rs.choice(G, size=G, replace=True), minlength=G)
        n, sse, sy, syy = w @ stats
        sst = syy - sy * sy / n
        rmse[i] = np.sqrt(sse / n)
        r2[i] = 1 - sse / sst if sst > 1e-9 else np.nan   # all draws same city
    return rmse, r2


def summarize(arr):
    return dict(mean=np.nanmean(arr),
                lo=np.nanpercentile(arr, 2.5),
                hi=np.nanpercentile(arr, 97.5),
                n_nan=int(np.isnan(arr).sum()))


# ---------------------------------------------------------------------------
def run(cfg, args):
    missing = [k for k in ('column', 'n_max', 'test_dir', 'model') if cfg[k] is None]
    if missing:
        print(f"[skip] {cfg['name']}: fill in {missing} in RANKINGS")
        return None

    os.makedirs(PRED_DIR, exist_ok=True)
    pred_file = os.path.join(PRED_DIR, f"{cfg['key']}.csv")
    if args.reuse and os.path.exists(pred_file):
        df = pd.read_csv(pred_file)
    else:
        for p in (cfg['test_dir'], cfg['model'], cfg['csv']):
            if not os.path.exists(p):
                print(f"[skip] {cfg['name']}: not found: {p}")
                return None
        device = args.device if args.cuda else 'cpu'
        print(f"{cfg['name']}: using {device}")
        df = predict(cfg, device, args.batch_size, args.workers)
        df.to_csv(pred_file, index=False)

    true, pred = df['true'].to_numpy(float), df['pred'].to_numpy(float)
    cities = df['city'].astype(str).to_numpy()
    n_img, n_city = len(df), len(np.unique(cities))

    rmse_pt, r2_pt = point_metrics(true, pred)

    row = dict(Ranking=cfg['name'], N_images=n_img, N_cities=n_city,
               RMSE=rmse_pt, r2=r2_pt)

    # 1) image-level (original)  2) city cluster bootstrap
    for scheme, groups in (('image', np.arange(n_img)), ('city', cities)):
        b_rmse, b_r2 = bootstrap(true, pred, groups)
        s_rmse, s_r2 = summarize(b_rmse), summarize(b_r2)
        row.update({
            f'RMSE_boot_mean_{scheme}': s_rmse['mean'],
            f'RMSE_CI_lo_{scheme}': s_rmse['lo'], f'RMSE_CI_hi_{scheme}': s_rmse['hi'],
            f'r2_boot_mean_{scheme}': s_r2['mean'],
            f'r2_CI_lo_{scheme}': s_r2['lo'], f'r2_CI_hi_{scheme}': s_r2['hi'],
            f'r2_undefined_draws_{scheme}': s_r2['n_nan'],
        })

    # 3) city-mean level: one point per city
    cm = df.groupby('city').agg(true=('true', 'first'), pred=('pred', 'mean'))
    ct, cp = cm['true'].to_numpy(float), cm['pred'].to_numpy(float)
    c_rmse_pt, c_r2_pt = point_metrics(ct, cp)
    b_rmse, b_r2 = bootstrap(ct, cp, np.arange(len(ct)))
    s_rmse, s_r2 = summarize(b_rmse), summarize(b_r2)
    row.update({
        'RMSE_citymean': c_rmse_pt,
        'RMSE_CI_lo_citymean': s_rmse['lo'], 'RMSE_CI_hi_citymean': s_rmse['hi'],
        'r2_citymean': c_r2_pt,
        'r2_CI_lo_citymean': s_r2['lo'], 'r2_CI_hi_citymean': s_r2['hi'],
        'r2_undefined_draws_citymean': s_r2['n_nan'],
    })

    print(f"\n{cfg['name']}  ({n_img} images, {n_city} cities)")
    print(f"  RMSE {rmse_pt:.2f} | image CI [{row['RMSE_CI_lo_image']:.2f}, {row['RMSE_CI_hi_image']:.2f}]"
          f" | city CI [{row['RMSE_CI_lo_city']:.2f}, {row['RMSE_CI_hi_city']:.2f}]")
    print(f"  r2   {r2_pt:.4f} | image CI [{row['r2_CI_lo_image']:.4f}, {row['r2_CI_hi_image']:.4f}]"
          f" | city CI [{row['r2_CI_lo_city']:.4f}, {row['r2_CI_hi_city']:.4f}]")
    print(f"  city-mean level: RMSE {c_rmse_pt:.2f} [{s_rmse['lo']:.2f}, {s_rmse['hi']:.2f}],"
          f" r2 {c_r2_pt:.4f} [{s_r2['lo']:.4f}, {s_r2['hi']:.4f}]")
    if n_city < 20:
        print(f"  NOTE: only {n_city} test cities; city-level CIs are themselves imprecise.")
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--only', nargs='*', help='ranking keys to run, e.g. overall people')
    ap.add_argument('--reuse', action='store_true', help='reuse predictions/<key>.csv if present')
    ap.add_argument('--device', default='cuda:0', help='single GPU for all models')
    ap.add_argument('--batch-size', type=int, default=256)
    ap.add_argument('--workers', type=int, default=4)
    args = ap.parse_args()

    try:
        import torch
        args.cuda = torch.cuda.is_available()
    except ImportError:
        args.cuda = False

    rows = []
    for cfg in RANKINGS:
        if args.only and cfg['key'] not in args.only:
            continue
        r = run(cfg, args)
        if r:
            rows.append(r)
            pd.DataFrame(rows).to_csv(OUT_CSV, index=False)   # save as we go
    print(f"\nSaved {len(rows)} rankings to {OUT_CSV}")


if __name__ == '__main__':
    main()
