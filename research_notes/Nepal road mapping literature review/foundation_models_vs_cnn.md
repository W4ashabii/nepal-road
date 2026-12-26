# Geospatial Foundation Models vs supervised CNN/UNet baselines (and ImageNet vs remote-sensing pretraining) for Sentinel-2 segmentation, with a focus on thin linear features like roads

Project context used for reconciling: an ImageNet-pretrained UNet++ (ResNet encoder, first conv adapted 3→6 bands B02/B03/B04/B08/B11/B12) is our best 10 m road model. Copernicus-FM (ViT-B, patch 4 on 128 px tiles, frozen + UNet-style decoder, and a CNN+FM hybrid) did not beat it. A frozen-FM UNet generalised badly to a sparse-label mountain district. A patch-2 FM ran out of memory on an 8 GB GPU. ImageNet init gave +0.05 F1 over scratch across 5 folds.

## Q1. What do PANGAEA, GEO-Bench, GEO-Bench-2, Copernicus-Bench and similar benchmarks report about GFMs vs UNet baselines on segmentation?

### Takeaway
In every major benchmark, a plain UNet trained from scratch stays a top-tier baseline on medium-resolution (10–30 m) multispectral segmentation. In PANGAEA (frozen GFM encoders + UPerNet) it reaches the top 2 on more datasets than any of the 9 GFMs. It wins outright on Sentinel-2 field-boundary delineation (AI4SmallFarms: 46.3 vs ≤27.2 mIoU for every GFM), which is the closest analogue to roads. Only the newest, largest multimodal models (TerraMind) beat UNet *on average*, and they still lose to it on 5–6 of 9 PANGAEA datasets. GFMs win mainly where labels are scarce, on multi-temporal or multimodal data, and on very-high-resolution data with natural-image-like statistics.

### Cited Findings
**PANGAEA (Marsocci et al., arXiv:2412.04204v2, 30 Apr 2025)**
- Evaluates 9 GFMs (CROMA, DOFA, GFM-Swin, Prithvi 1.0, RemoteCLIP, SatlasNet, Scale-MAE, SpectralGPT, SSL4EO-S12 MoCo/DINO/MAE/Data2Vec) against a UNet and a ViT-B/16, both trained from scratch on all bands. The main protocol freezes the GFM encoder and trains a UPerNet decoder on 4 intermediate feature levels (80 epochs, Adam, lr 1e-4, batch 8) — [PANGAEA](https://arxiv.org/html/2412.04204)
- mIoU with 100% labels, UNet vs best GFM per dataset — [PANGAEA](https://arxiv.org/html/2412.04204):
  - HLS Burn Scars: UNet **84.51**; best GFM Prithvi 83.62
  - Sen1Floods11: UNet **91.42**; best GFM CROMA 90.89
  - AI4SmallFarms (Sentinel-2 field boundaries): UNet **46.34**; best GFM GFM-Swin 27.19, DOFA 27.07, CROMA 25.65
  - BioMassters (RMSE, lower is better): UNet **35.67**; best GFM SpectralGPT 36.11
  - SpaceNet7: UNet 62.09; best GFM Scale-MAE 62.96
  - DynamicEarthNet: UNet 39.46; best GFM DOFA 39.29
  - MADOS: UNet 54.79; best GFM CROMA **67.55**
  - PASTIS (multi-temporal crops): UNet 31.60; best GFM S12-DINO 36.18 (the ViT baseline scored 38.53)
  - FBP (VHR): UNet 60.47; best GFM RemoteCLIP **69.19**
  - xView2: UNet 58.68; best GFM Scale-MAE 60.72
- PANGAEA counts UNet as top-2 on 6 datasets at 100% labels, the most of any model. It says GFMs "struggle most" on low-resolution multispectral tasks because UNet can use the full spectral range directly. GFMs pretrained at matching high resolution (Scale-MAE, RemoteCLIP) compete on FBP and SpaceNet7 — [PANGAEA](https://arxiv.org/html/2412.04204)
- Label efficiency: UNet's top-2 count falls from 6 (100% labels) to 4 (50%) to 2 (10%), while CROMA's rises from 2 to 4 to 6. With 10% labels on AI4SmallFarms, UNet 34.84 vs CROMA 38.48; on CropMap, UNet 13.88 vs CROMA 36.77; on MADOS, 24.30 vs 32.44. UNet still leads at 10% labels on HLS Burns (79.46 vs 76.44), Sen1Floods11 (88.55 vs 87.22) and FBP (52.58 vs 37.39) — [PANGAEA](https://arxiv.org/html/2412.04204)
- Fine-tuning the encoder instead of freezing it gives inconsistent gains. RemoteCLIP falls from 76.59 to 65.13 on HLS Burns, while DOFA rises from 43.82 to 63.74 on FBP — [PANGAEA](https://arxiv.org/html/2412.04204)
- Resolution matters. Downsampling FBP to each model's pretraining GSD drops CROMA from 51.83 to 21.10, Prithvi from 46.81 to 30.99 and S12-DINO from 51.15 to 36.75 — [PANGAEA](https://arxiv.org/html/2412.04204)

**TerraMind on PANGAEA (Jakubik et al., arXiv:2504.11171, v5 17 Jun 2026)**
- Average mIoU over 9 PANGAEA datasets: TerraMind-L 59.57 (avg rank 3.44), TerraMind-B 58.35 (3.94), UNet 57.58 (4.89), CROMA 55.29 (6.61), DOFA 53.59 (8.22), ViT 54.13 (10.28) — [TerraMind](https://arxiv.org/html/2504.11171)
- The authors call TerraMind "the only foundation model approach in EO that across the PANGAEA benchmark outperforms task-specific U-Net models." Per dataset, though, TerraMind-B trails UNet on Burn Scars, Sen1Floods11, FBP, DynamicEarthNet, SpaceNet7 and AI4Farms. On AI4Farms, TerraMind scores about 27–28 vs UNet 46.34 — [TerraMind](https://arxiv.org/html/2504.11171)
- The table caption says pretrained encoders were frozen while UNet/ViT were trained from scratch, but the body text describes fine-tuning. The paper contradicts itself on this — [TerraMind](https://arxiv.org/html/2504.11171)

**Copernicus-Bench (Wang et al., arXiv:2503.11849v3, 31 Jul 2025)**
- The protocol uses a frozen encoder with a UPerNet decoder for segmentation (50 epochs). Supervised baselines are **ViT-S/16 and ViT-B/16 trained from scratch** (80 epochs, LR grid search), not CNN UNets. Results are 3-run means — [Copernicus-FM](https://arxiv.org/html/2503.11849)
- Sentinel-2 segmentation mIoU: Cloud-S2: Copernicus-FM 66.7 vs SoftCon 66.9, CROMA 65.0, DOFA 65.0, supervised ViT-S 64.2. DFC2020-S2: Copernicus-FM 64.5 vs CROMA 66.5, supervised ViT-B 66.2, ViT-S 65.3, SoftCon 64.1, DOFA 61.8 — [Copernicus-FM](https://arxiv.org/html/2503.11849)
- The authors claim Copernicus-FM beats supervised training on 11 of 15 tasks. Its largest segmentation margin is on low-resolution Sentinel-3 land cover (LC100Seg-S3: 24.1 vs 20.1) — [Copernicus-FM](https://arxiv.org/html/2503.11849)

**GEO-Bench v1 (Lacoste et al., arXiv:2306.03831)**
- The segmentation baselines are ResNet18/50/101 with UNet or DeepLabV3 decoders, using timm ImageNet weights. The appendix says the UNet decoder performed more strongly. ResNet101-DeepLabV3 was best in aggregate but underperformed on some datasets — [GEO-Bench](https://arxiv.org/html/2306.03831)
- For classification, remote-sensing-pretrained models (SeCo, MoCo-S2, DINO-S2) "do not exhibit any improvement" over timm ImageNet weights on aggregate — [GEO-Bench](https://arxiv.org/html/2306.03831)

**GEO-Bench-2 (Simumba et al., arXiv:2511.15658, v2 Feb 2026)**
- Covers 19 datasets with results grouped by "capability". No single model dominates. Natural-image models (ConvNeXt ImageNet, DINOv3) do best on high-resolution tasks, while EO-specific models (TerraMind, Prithvi, Clay) outperform them on multispectral applications such as agriculture and disaster response — [GEO-Bench-2](https://arxiv.org/abs/2511.15658)

**PEFT study with UNet and ImageNet baselines (Marti-Escofet et al., arXiv:2504.17397, Apr 2025)**
- Mean test mIoU over 5 datasets (Sen1Floods11, Burn Scars, reBEN 7k, m-Cashew, m-SA-Crop): random-init UNet **66.30**; ViT-B/16 ImageNet-21k 67.14; Prithvi-2.0-300M full FT 68.14 / LoRA 68.02 / linear probe 51.55; Clay v1 full FT 66.58 / LoRA 64.75 / linear probe 52.80; Prithvi-1.0 full FT 64.03; DeCUR full FT 65.24 — [Marti-Escofet et al.](https://arxiv.org/html/2504.17397v1)
- So the best 300M-parameter GFM beats a scratch UNet by only about 1.8 mIoU, and only when fully fine-tuned or adapted with LoRA. Frozen or linear probing loses by about 14 mIoU — [Marti-Escofet et al.](https://arxiv.org/html/2504.17397v1)

**PhilEO Bench (Fibaek et al., arXiv:2401.04464, Jan 2024)**
- This is a global Sentinel-2 10 m, 11-band dataset with road-density, building-density and land-cover tasks. The authors conclude that "even a basic U-Net" outperforms SatMAE and Prithvi on image-to-image tasks. For building density, Prithvi had lower MSE, but the UNet captured finer detail. The authors note that Prithvi's 30 m pretraining skews the comparison. The road-density results were not reported in the text I read — [PhilEO Bench](https://arxiv.org/html/2401.04464.pdf)

### Inferences
- "GFM beats UNet" claims usually mean beating a *from-scratch* UNet *on average* across heterogeneous tasks, often helped by multi-temporal or multimodal datasets (PASTIS, MADOS, CTM-SS). On single-date 10 m Sentinel-2 binary segmentation of fine structures, the evidence consistently favours the UNet. Our result (UNet++ > Copernicus-FM) matches the benchmark consensus and is not an anomaly.
- Our baseline is stronger than the benchmark UNets: those are from scratch, while ours uses an ImageNet init and a UNet++ decoder. The ImageNet init alone gave us +0.05 F1. A GFM therefore has to clear a higher bar than the PANGAEA/TerraMind numbers imply.
- Copernicus-Bench never compares against a CNN UNet, only against ViTs trained from scratch. ViTs from scratch are weak dense predictors (in PANGAEA the ViT baseline averages 54.13 vs UNet 57.58), so Copernicus-FM's "beats supervised" claim does not carry over to a CNN baseline.
- PANGAEA's label-scarcity result suggests a GFM could help in our sparse-label mountain district. Our frozen-FM result went the other way, which points to a domain or resolution mismatch rather than a lack of labels (see Q2 and Q4).

### Gaps
- GEO-Bench-2 per-model segmentation numbers (paper HTML timed out; only the abstract was read).
- PANGAEA patch sizes per model were not stated in the portion read.
- PhilEO Bench road-density numbers were not in the extracted text.
- No benchmark found that includes Galileo, AnySat or SatlasPretrain-Swin alongside a CNN UNet on 10 m road-like targets.

## Q2. Why do ViT-based GFMs struggle on thin/small objects at 10 m, and what fixes exist?

### Takeaway
Standard GFMs tokenise Sentinel-2 into 16×16-pixel patches, so each token covers 160 m × 160 m. A 1–2-pixel-wide road becomes a sub-token signal that the decoder has to recover without high-resolution skip features. Smaller patches help but cost attention compute that grows quadratically with token count. Better-supported fixes are: (a) a UNet-style decoder rather than UPerNet, (b) full fine-tuning or LoRA rather than a frozen encoder, and (c) hybrids that keep a CNN high-resolution path.

### Cited Findings
- Copernicus-FM's native patch size is 16×16 for Sentinel-1/2, 8×8 for S3, 4×4 for S5P and 64×64 for DEM. Its kernels are generated by a hypernetwork and resized FlexiViT-style, so other patch sizes are possible but were not what it was trained or benchmarked on — [Copernicus-FM](https://arxiv.org/html/2503.11849)
- TerraMind's pixel encoder uses 16×16 patches — [TerraMind](https://arxiv.org/html/2504.11171)
- In a TerraMind road-extraction project on 10 m Sentinel-1/2 data, a fully fine-tuned U-Net (IoU 0.486) beat every TerraMind configuration (best: FCN decoder + full FT, IoU 0.415), with about a quarter of the parameters. The author attributes this to U-Net's multi-scale fusion preserving roughly 20 m resolution versus the 160 m × 160 m tokens TerraMind sees. Vanilla LoRA "could not match full fine-tuning" because road extraction has high intrinsic rank. This is a non-peer-reviewed GitHub project — [TerraMind road extraction repo](https://github.com/Catherine4444/Adapting-and-Benchmarking-TerraMind-for-Road-Extraction)
- PhilEO Bench argues that encoder-decoder bottlenecks compress only high-level features, which makes fine-grained reconstruction hard, and that U-Net skip connections that pass low-level features help — [PhilEO Bench](https://arxiv.org/html/2401.04464.pdf)
- Decoder choice: across Prithvi 1.0/2.0, Clay and DeCUR, a UNet decoder ranks in the top two, while UPerNet "underperforms in most settings". The authors recommend UNet decoders as the default for GFMs — [Marti-Escofet et al.](https://arxiv.org/html/2504.17397v1). PANGAEA and Copernicus-Bench both use UPerNet — [PANGAEA](https://arxiv.org/html/2412.04204), [Copernicus-FM](https://arxiv.org/html/2503.11849)
- Frozen vs adapted (mean mIoU over 5 datasets): Prithvi-2.0 linear probe 51.55 → VPT 64.24 → LoRA 68.02 → full FT 68.14; Clay linear probe 52.80 → LoRA 64.75 → full FT 66.58. LoRA adds 1.8–2.4% parameters (5.5M for Prithvi 2.0) — [Marti-Escofet et al.](https://arxiv.org/html/2504.17397v1)
- Generalisation to unseen regions (Sen1Floods11, test → held-out region): Prithvi-2.0 LoRA 90.04 → 87.57; Prithvi-2.0 full FT 90.13 → 82.07; random UNet 90.75 → 87.81; ViT IN-21k 89.19 → 82.67. LoRA gave the best held-out result for Prithvi 2.0, and full fine-tuning can degrade generalisation — [Marti-Escofet et al.](https://arxiv.org/html/2504.17397v1)
- DEFLECT (ICCV 2025) adapts RGB-pretrained geospatial models to multispectral input by tuning less than 1% of encoder parameters, performs "almost as well as full fine-tuning", and is compatible with LoRA — [DEFLECT](https://arxiv.org/pdf/2503.09493)
- FlexiMo reports that smaller patch sizes extract building edges better on WHU-Building and proposes adjustable patch sizes — [FlexiMo](https://arxiv.org/html/2503.23844). Another RS contrastive FM found a non-monotonic effect (AID OA 90.1% at patch 16, 90.5% at 14, 89.3% at 8) and notes that very small patches raise compute and weaken the pretext task — [arXiv:2505.19447](https://arxiv.org/pdf/2505.19447)
- Matching pretraining preprocessing (input size, normalisation) changes results a lot: +32.28 OA on So2Sat and +11.16 on EuroSAT. Mismatched preprocessing has distorted earlier GFM evaluations — [Corley et al. 2023](https://arxiv.org/abs/2305.13456)

### Inferences
- Our patch-4 setup on 128 px tiles gives a 32×32 = 1,024-token sequence. Patch 2 gives 64×64 = 4,096 tokens, 4× the sequence length and about 16× the attention-matrix memory per layer. For a ViT-B on 8 GB, the patch-2 OOM is expected rather than a bug (arithmetic, not from a source).
- Running Copernicus-FM at patch 4 when it was pretrained at patch 16 for S2 means relying on FlexiViT-style kernel resizing, far from its pretraining distribution. Combined with the PANGAEA and Corley findings that preprocessing or resolution mismatch can cost tens of points, this may explain part of the gap. It could also explain the poor transfer to the mountain district, which is out of distribution in both terrain and token scale.
- Frozen encoders are the weakest option in every study found (about 14–16 mIoU below full FT/LoRA in Marti-Escofet). Our frozen-FM results therefore understate what the FM could do. Comparisons that matter would be LoRA + UNet decoder and full FT, not frozen.

### Gaps
- No peer-reviewed study found that measures performance vs patch size (16/8/4/2) for an S2 GFM on thin linear targets.
- No published evidence specifically on CNN+ViT feature-fusion hybrids (like our hybrid) for Sentinel-2 roads.

## Q3. ImageNet vs remote-sensing-pretrained CNN weights for multispectral segmentation, and how to adapt the first layer

### Takeaway
Gains from remote-sensing pretraining over ImageNet are modest and inconsistent. Several systematic studies conclude that ImageNet stays competitive once preprocessing is handled properly. SSL4EO-S12 ResNet-50 weights (MoCo/DINO, 13-band S2) are the most commonly reported RS-CNN improvement, with small gains on some S2 segmentation tasks and losses on others. For extra bands, the usual method is to repeat the RGB filters and rescale them (timm). GEO-Bench found that randomly initialising the extra channels gave no systematic improvement and slowed fine-tuning.

### Cited Findings
- Lahrichi et al. 2025 pretrained SwAV and MAE on a global Sentinel-2 dataset (GeoNet) and on ImageNet, then evaluated six downstream tasks few-shot. RS pretraining gave only "modest performance improvements", and the authors conclude that "the presumed benefits of SSL pre-training on RS data may be overstated" — [Lahrichi et al., arXiv:2502.10669](https://arxiv.org/abs/2502.10669)
- With matched resizing and normalisation, ImageNet pretraining "remains a competitive baseline" for satellite transfer learning — [Corley et al. 2023](https://arxiv.org/abs/2305.13456)
- GEO-Bench v1: RS-pretrained models (SeCo, MoCo-S2, DINO-S2) showed no aggregate improvement over timm ImageNet weights on classification — [GEO-Bench](https://arxiv.org/html/2306.03831)
- GEO-Bench-2: ImageNet ConvNeXt and DINOv3 lead on high-resolution tasks, while EO-specific models lead on multispectral tasks — [GEO-Bench-2](https://arxiv.org/abs/2511.15658)
- SSL4EO-S12 paper: on DFC2020 segmentation, MoCo-v2 ResNet-50 beat ImageNet on average accuracy and mIoU but was worse on overall accuracy (Table VII) — [SSL4EO-S12, arXiv:2211.07044](https://arxiv.org/pdf/2211.07044) (as summarised in search results; table values not extracted)
- In PANGAEA, the frozen SSL4EO-S12 ViT models are mid-pack. AI4SmallFarms: S12-MoCo 25.38 / DINO 25.62 vs UNet 46.34. Sen1Floods11: 87.8–89.3 vs UNet 91.42 — [PANGAEA](https://arxiv.org/html/2412.04204)
- Practitioner benchmark (DPIRD ManySeg, GitHub, not peer-reviewed): with their pretraining normalisation, SSL4EO DINO ResNet-50 weights beat ImageNet on all three S2 datasets tested (full fine-tuning). ImageNet vs random was mixed: it helped on CloudSEN12+ and PASTIS but was slightly worse on Sen1Floods11 and BigEarthNet — [ManySeg](https://github.com/DPIRD-DMA/ManySeg)
- On a crop-type mapping generalisation study, SSL4EO-S12 weights consistently beat ImageNet and SatlasPretrain weights across regions — [arXiv:2409.09451](https://arxiv.org/html/2409.09451v2)
- On DeepGlobe segmentation (UNet with ResNet-50), SSL4EO-S12 init had the highest mIoU (0.6438) but was "notably slow to converge" — [arXiv:2601.01781](https://arxiv.org/pdf/2601.01781)
- First-layer adaptation in timm: repeat the pretrained 3-channel conv1 weights `ceil(in_chans/3)` times, keep the first `in_chans` channels, then multiply by `3/in_chans`. For 6 bands, RGB filters are tiled twice and scaled by 0.5 — [timm docs](https://timm.fast.ai/models)
- GEO-Bench's "+R-Multi" approach randomly initialises the missing channels of the first layer. It "does not lead to systematic improvement", makes fine-tuning much slower, and for ViT-S multispectral input systematically hurt performance — [GEO-Bench](https://arxiv.org/html/2306.03831)
- Position paper: satellite data "constitutes a distinct modality for machine learning research", and methods designed for natural images may not suit it — [Rolf et al. 2024, arXiv:2402.01444](https://arxiv.org/abs/2402.01444)

### Inferences
- Our +0.05 F1 from ImageNet over scratch is in line with the literature: ImageNet init is a strong, cheap prior for CNN UNets on S2. Gains from swapping to SSL4EO-S12 ResNet-50 (13-band, native multispectral first layer) are plausible but would likely be small, on the order of a few F1 points at most. A 5-fold test against our seed-std rule would be needed to call it "better".
- If we try SSL4EO-S12 weights (available in torchgeo as ResNet-50 MoCo/DINO for S2 all-band), we should select the 6 matching input channels from the pretrained 13-channel conv1 rather than repeating RGB. We should also apply the pretraining normalisation, since the Corley and ManySeg results show normalisation mismatch dominates. The channel-selection step is our inference; neither source prescribes it.
- With repeat-and-scale, the B08/B11/B12 channels start as copies of RGB filters. An alternative is to initialise NIR/SWIR from the mean RGB filter. Neither the sources nor our runs compare the two.

### Gaps
- Exact SSL4EO-S12 DFC2020 segmentation numbers vs ImageNet were not extracted.
- No head-to-head found of ImageNet vs SSL4EO-S12 vs SatlasPretrain ResNet/Swin vs SeCo on the *same* S2 segmentation dataset with a UNet decoder. GEO-Bench-2 may contain this, but its tables were not read.
- torchgeo documentation was not fetched. The weight availability statement above relies on general knowledge and should be checked.

## Q4. Copernicus-FM specifically: claims, intended use, limitations

### Takeaway
Copernicus-FM is a ViT-B "any-sensor" model for all Sentinel missions plus DEM. It was pretrained and benchmarked frozen at patch 16 for S1/S2 with UPerNet decoders and compared against ViTs, not CNN UNets. On S2 segmentation it does not beat CROMA, SoftCon or a supervised ViT-B (DFC2020-S2: 64.5 vs 66.5/66.2). Its strength is breadth across sensors, metadata and low-resolution S3/S5P, not fine-grained 10 m geometry.

### Cited Findings
- Authors: Yi Wang, Zhitong Xiong, Chenying Liu, Adam J. Stewart, et al., and Xiao Xiang Zhu (TUM / NVIDIA / NTUA). arXiv:2503.11849v3, 31 Jul 2025 — [Copernicus-FM](https://arxiv.org/html/2503.11849)
- Pretraining data (Copernicus-Pretrain): 18.7M images across 8 modalities (S1 GRD, S2 TOA, S3 OLCI, 4× S5P, DEM) on 0.25° ERA5-aligned grid cells — [Copernicus-FM](https://arxiv.org/html/2503.11849)
- Architecture: ViT-B (768-d, 12 blocks). A DOFA-derived spectral hypernetwork generates patch-embedding kernels from wavelength and bandwidth. A variable hypernetwork uses Llama-3.2 text embeddings for non-spectral inputs. Kernels are resized FlexiViT-style. Lon/lat, patch area and time metadata are Fourier-encoded, with 0.7 metadata dropout — [Copernicus-FM](https://arxiv.org/html/2503.11849)
- Objective: MAE (70% masking) plus continual distillation from DINOv2 (RGB) and SoftCon (S1/S2). 100 epochs — [Copernicus-FM](https://arxiv.org/html/2503.11849)
- Benchmark protocol: frozen encoder, UPerNet for segmentation, patch 16 for S1/S2 — [Copernicus-FM](https://arxiv.org/html/2503.11849)
- Stated limitation: "the scope of this work is restricted to the Sentinel series and a temporal range of about 1 year." Time-series processing is listed as future work — [Copernicus-FM](https://arxiv.org/html/2503.11849)

### Inferences
- Our use differs from the authors' validated regime in three ways: patch 4 instead of 16, 128 px tiles, and a UNet-style decoder (which Marti-Escofet suggests is actually better than UPerNet). Its distillation teachers (DINOv2, SoftCon) and 16-px tokens favour scene-level semantics. Neither property suits 10–20 m-wide roads.
- Within its own benchmark, Copernicus-FM is about level with SoftCon and CROMA on S2. It is not a clearly superior S2 encoder that we "failed to unlock". Even under ideal conditions, the expected ceiling on S2 segmentation is roughly that of a supervised baseline.

### Gaps
- No published Copernicus-FM results at patch sizes below 16 on S2, with fine-tuning or LoRA, or on linear features were found.
- No independent third-party evaluation of Copernicus-FM (e.g., in PANGAEA or GEO-Bench-2 tables) was retrieved.

## Q5. GFM results on road / linear-feature extraction

### Takeaway
Direct evidence is thin. The closest benchmark proxy, Sentinel-2 field-boundary delineation (PANGAEA AI4SmallFarms), shows the largest UNet advantage in the whole benchmark: about 19 mIoU over the best GFM. The only explicit GFM-on-S2-roads comparison found, a TerraMind project, also has a fine-tuned U-Net winning (IoU 0.486 vs 0.415).

### Cited Findings
- AI4SmallFarms (S2 thin field boundaries): UNet 46.34; all 13 GFM variants scored 21.5–27.2; TerraMind-B/L 28.12/27.47 — [PANGAEA](https://arxiv.org/html/2412.04204); [TerraMind](https://arxiv.org/html/2504.11171)
- TerraMind adapted for S1/S2 road extraction: best IoU 0.415 (FCN decoder, full FT) vs U-Net 0.486, with vanilla LoRA worse than full FT (GitHub, not peer-reviewed) — [repo](https://github.com/Catherine4444/Adapting-and-Benchmarking-TerraMind-for-Road-Extraction)
- PhilEO Bench includes S2 road density. The authors' general conclusion is that a basic U-Net beats SatMAE/Prithvi on image-to-image tasks and captures finer detail — [PhilEO Bench](https://arxiv.org/html/2401.04464.pdf)
- A non-GFM S2 road study with GPS-trajectory fusion found ResUNet beating U-Net and D-LinkNet, with best mIoU around 0.76 for fused models — [arXiv:2312.17040](https://arxiv.org/html/2312.17040v1) (snippet-level; not fetched)

### Inferences
- For our task, the evidence suggests an ImageNet or SSL4EO CNN-UNet(++) will remain the strongest single model. If we use a GFM, the most promising role is a fully fine-tuned or LoRA-adapted encoder fused into a CNN high-resolution path with a UNet decoder, at its native patch size. A frozen add-on is the least promising.

**Practical recommendations for our case (inferences built on the findings above):**
1. Keep the ImageNet UNet++ as the production model. Our result matches PANGAEA, PhilEO and the TerraMind road project.
2. Cheapest likely gain: try torchgeo SSL4EO-S12 ResNet-50 (MoCo or DINO, S2 all-band) as the UNet++ encoder. Select the 6 matching conv1 channels and use its normalisation. Judge it with our seed-std rule on both splits.
3. If we revisit the FM, stop using it frozen. Use LoRA (about 2% params, best held-out-region generalisation in Marti-Escofet) or full FT, with a UNet decoder. Run at native patch 16 (or 8) on larger tiles (e.g., 256 px) to fit 8 GB, and feed CNN skip features for full-resolution detail.
4. For the sparse-label mountain district, PANGAEA's label-efficiency trend says pretraining should help most there. Test held-out-district transfer with LoRA rather than frozen features before writing the FM off.
5. Don't pursue patch-2 ViTs on 8 GB. Memory scales quadratically with token count, and the patch-size literature shows non-monotonic returns.

### Gaps
- No peer-reviewed GFM-vs-UNet study on Sentinel-2 road segmentation was found. Galileo, AnySat, Clay and SatlasPretrain have no road-specific S2 results in the sources retrieved.
- No evaluation of GFMs in mountainous or Himalayan terrain was found.
- Blog-post evaluations (Development Seed, Element 84, Clay) were not retrieved within the tool budget.
