# Nepal Road Network Time Series

Yearly road time series (2016 → present) for Nepal from Sentinel-2 composites
with OSM roads as labels, to separate **creation** (new alignments) from
**expansion** (extensions / upgrades). Working document: "Nepal Road Network
Time Series: Working Document".

## Status (19 Dec 2026)

| Area | State |
|---|---|
| OSM label tiles, Kaski + Bajhang | **done** (`data/processed/*`, 125 + 146 tiles @ 10 m) |
| Sentinel-2 dry-season composites | **not yet** - needs Copernicus Data Space credentials |
| U-Net / UNet++ implementation | **done** (`src/nrt/models.py`) |
| Losses (BCE+Dice, focal, clDice) | **done** (`src/nrt/losses.py`) |
| Metrics (relaxed P/R/F1, IoU, km) | **done** (`src/nrt/metrics.py`) |
| Training loop (AMP, accumulation, ckpt) | **done** (`src/nrt/train.py`) |
| Thin-road smoke test (synthetic) | **pipeline check done** - F1 1.0 for both models; not model evidence (see caveats) |
| Test district, class list, validation labels | open (see below) |
| Spatial block split | **done** (`--block-px`, default 1024) |
| GroupNorm option (small-batch BN noise) | **done** (`--norm gn`) |

### Smoke-test results and caveats (19 Dec 2026)

Synthetic 128 px tiles, 6 epochs, batch 4:

| | UNet | UNet++ |
|---|---|---|
| val F1 epoch 1 | 0.738 | 0.951 |
| final val F1 / IoU | 1.000 / 0.996 | 1.000 / 0.997 |
| sec/epoch | 40.2 | 35.5 |

These are **pipeline checks, not model evidence**. Synthetic roads are clean
high-contrast lines with no haze, shadows, field boundaries, riverbeds or
label noise, and both models saturate, so they are not separated. The
UNet++ head start in epoch 1 is a weak signal from one run on easy data;
it needs real imagery and 2-3 seeds before any claim goes in the document.

Label stats caveat: Bajhang has 1.1 % road pixels vs 3.1 % in Kaski. That
fits sparse OSM, but could also mean real roads are labelled as background
- training on Bajhang as-is teaches the model to suppress true roads.
First run should be Kaski-heavy, or hand-correct a subset of Bajhang tiles.
Splits are by spatial block (not random tiles) and the test district stays
fully held out.

## Quickstart

```bash
cd ~/Projects/nepal-road-timeseries
uv pip install --python .venv/bin/python -e .

# thin-road smoke test on synthetic tiles (no downloads needed)
.venv/bin/python -m nrt.train --data synthetic --model unet   --epochs 6 --batch 4 --steps-per-epoch 150
.venv/bin/python -m nrt.train --data synthetic --model unet++ --epochs 6 --batch 4 --steps-per-epoch 150

# rasterize OSM labels for a district
.venv/bin/python scripts/prepare_tiles.py --district kaski \
    --shp /home/sid/Downloads/kaski_roads/kaski_roads.shp --out data/processed/kaski

# real tiles, once S2 composites exist (image.npy next to mask.npy)
.venv/bin/python -m nrt.train --data tiles --tiles data/processed/kaski --batch 2 --accum 4
```

### 8 GB VRAM notes

At 256 px tiles with the 2x thin-road input upsample, use `--batch 2 --accum 4`
(or `--batch 4` at 128 px). AMP is on by default (`--no-amp` to disable).

## Data pipeline

1. `scripts/prepare_tiles.py` reads the OSM shapefile (pure-Python reader,
   no GDAL), rasterizes roads at 10 m with a 1 px buffer (3 px strokes),
   and cuts 256 px tiles, keeping tiles with ≥ 50 road pixels plus 5 % empty
   negatives. Each tile gets `mask.npy` + `meta.json` (bounds, district).
2. Sentinel-2 L2A dry-season composites (Nov-Apr, SCL cloud masking,
   B2/B3/B4/B8/B11/B12) must be exported per tile bounds from Copernicus Data
   Space and saved as `image.npy` (6, 256, 256) next to each mask.
3. `nrt.data.SentinelRoadTiles` loads them; `nrt.train` trains and evaluates.

## Where we are, in the working document's terms

- Task board items 1-5 are partly done: labels exist for both districts,
  categories are still unassigned, S2 export is blocked on credentials.
- Items 6-9: the code for both baselines and all loss terms is in place; the
  synthetic smoke test currently verifies the thin-road behaviour end to end.
- The OSM vs Sentinel comparison shows **missing roads in OSM** in both
  districts (much denser imagery than mapped roads, especially Bajhang).
  That is label noise: the model can learn to *miss* roads there. Mitigation
  from the document stands: hand-correct a few validation tiles, report per
  district, and treat OSM first-seen dates as biased.

## Layout

```
configs/        JSON run configs
src/nrt/        shp.py geo.py models.py losses.py metrics.py data.py synthetic.py train.py
scripts/        prepare_tiles.py
data/raw/       source shapefiles / zips
data/processed/ per-district mask tiles
outputs/        logs, checkpoints
checkpoints/    long-run weights
```

## Open questions (from the document)

- Test district: pick one differing in terrain/mapping density.
- Road class list: currently 15 OSM classes (motorway → track, `road`); no
  footpaths. Decide if tracks count as roads.
- High-resolution imagery for validation (300-500 hand-labelled tiles)?
- Single-year input for the first baseline (suggested).

## Copernicus-FM backbone (19 Dec 2026)

`nrt.fm.CopernicusFeatureExtractor` wraps the frozen Copernicus-FM ViT-base
(code vendored in `third_party/Copernicus-FM`, weights in
`third_party/weights/`, 533 MB). `--model fm-unet` attaches a 1.02M-param
upsampling decoder to it, so the FM is never trained - only the head.

```bash
.venv/bin/python -m nrt.train --data synthetic --size 128 --model fm-unet \
    --epochs 2 --batch 4 --out outputs/smoke_fm_unet
```

Synthetic smoke run: val F1 0.955 after 2 epochs (28-44 s/epoch on the 4070).
Again a pipeline check, not model evidence. Input 128 px with `--fm-kernel 4`
gives a 32x32 token grid - coarse for 1-2 px roads, so watch thin-road recall
on real imagery. `--fm-kernel 2` doubles the token grid if VRAM allows.
