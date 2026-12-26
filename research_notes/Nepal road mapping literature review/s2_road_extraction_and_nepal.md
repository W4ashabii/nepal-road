# Road extraction from Sentinel-2 / medium-resolution imagery, and road mapping in Nepal and the Himalaya

Scope note: these notes cover published results for road extraction at 10–30 m, and Nepal/Himalaya road data sources and studies. "Our project" means the user's setup: a Sentinel-2 dry-season median, 6 bands, 128×128 tiles, OSM labels rasterised 3 px wide, UNet++ test F1 of 0.39–0.51 at 1 px tolerance. One search result was the project's own GitHub repo (W4ashabii/nepal-road). It is excluded as evidence.

## Q1. What F1/IoU/completeness do Sentinel-2/Landsat road papers report, how are labels built, and are our numbers in line?

### Takeaway
Published F1 at native 10 m with OSM or OSM-like labels ranges from about 0.28 (small roads, strict pixel matching) to about 0.53 (urban Spain, relaxed edges). Values of 0.68–0.82 appear only with hand-digitised labels, super-resolved 2.5 m outputs, or relaxed metrics. Our UNet++ F1 of 0.39–0.51 at 1 px tolerance is in line with the native-10 m literature. Mountains and sparse OSM likely depress it further. Label construction and the evaluation protocol (buffer, relaxation, which classes count) vary so much that cross-paper comparison is only approximate.

### Cited Findings
**Oehmcke et al. 2019, "Detecting Hardly Visible Roads in Low-Resolution Satellite Time Series Data"** (Univ. Copenhagen; IEEE, arXiv:1912.05026) — [arXiv](https://arxiv.org/html/1912.05026)
- Data: Sentinel-2 L2A, all 13 bands, 12 dates from 2016–2018, quarterly. No compositing; the time-series model learns to handle clouds. Study area is Denmark/southern Scandinavia (S2 tiles 32UMG, 32UNG, 32UPG, 32VMH, 32VNH, 32VNJ).
- Labels: OSM (Geofabrik) centrelines rasterised as lines, with no buffer width stated. Classes: Big (motorway to tertiary plus links), Medium (unclassified), Small (everything else). Labels are at 10 m for the baseline and 5 m for the other models.
- Patches: 240×240 at 10 m, 1,000 random patches per tile. Tversky loss (β = 0.7).
- Strict per-pixel F1 with no tolerance, as Small / Medium / Big:
  - U-Net at 10 m: 0.281 / 0.307 / 0.439. Precision 0.196 / 0.211 / 0.327, recall 0.499 / 0.564 / 0.668.
  - U-Net+ with 5 m output: 0.345 / 0.404 / 0.585.
  - U-Net+Time(3d), 12 dates: 0.357 / 0.417 / 0.563.
  - Single-scene model applied to a different date: F1 < 0.05.
- The authors say roads about 5 m wide or narrower may be undetectable at 10 m. They note label noise: wrong classes, and labels a pixel or more off.
- Caveat: the paper's Jaccard formula is printed incorrectly.

**Ayala, Aranda & Galar 2021, "Towards fine-grained road maps extraction using Sentinel-2 imagery"**, ISPRS Annals V-3-2021, 9–14. DOI 10.5194/isprs-annals-V-3-2021-9-2021 — [PDF](https://isprs-annals.copernicus.org/articles/V-3-2021/9/2021/isprs-annals-V-3-2021-9-2021.pdf)
- Data: 20 Spanish cities, split city-wise into train and test. Inputs are RGB + NIR + NDVI at 10 m only.
- Labels: OSM classes from motorway to residential, living street, pedestrian and links. Centrelines are "buffered to match S2 spatial resolution (10 m) before rasterizing", at both 10 m and 2.5 m.
- Training: 128×128 S2 px tiles, keeping only samples with ≥5% road pixels. Loss is 0.5·BCE + 0.5·Dice.
- Evaluation applies "precision relaxation", which "discarded doubtful pixels located on the edges of the roads".
- Overall test results:
  - Vanilla U-Net at 1×: IoU 0.366, F1 0.535 (per city, F1 ranges 0.456–0.576).
  - U-Net + Deconv at 4× output (2.5 m): IoU 0.610, F1 0.757.
  - U-Net with bicubic 4× input upsampling: IoU 0.689, F1 0.816.

**Botelho Jr., Costa, Ribeiro & Souza Jr. 2022, "Mapping Roads in the Brazilian Amazon with Artificial Intelligence and Sentinel-2"**, Remote Sensing 14(15):3625 (Imazon) — [MDPI](https://www.mdpi.com/2072-4292/14/15/3625/html)
- Data: SWIR1 + NIR + Red median composite of June–October 2020 scenes with <30% cloud. 2,500 chips of 256×256.
- Labels: hand-digitised by visual interpretation (Brandão & Souza 2006 protocol) and rasterised at 10 m. Classes are visible, fragmented and partially visible roads. Not OSM.
- Model: modified U-Net with soft Dice loss and a 0.2 probability threshold. Post-processing: dilation/erosion, skeletonising, vectorising, removing segments under 1 km.
- Pixel-wise test results: precision 71.7%, recall 65.6%, F1 68.4% (validation F1 65.5%).
- Mapped about 3.46 million km of roads in the Legal Amazon.
- The authors say accuracy is conservative because the reference misses roads the model detects.

**Jia et al. 2023, "Super-Resolution Rural Road Extraction from Sentinel-2 Imagery Using a Spatial Relationship-Informed Network" (SRSNet)**, Remote Sensing 15(17):4193. DOI 10.3390/rs15174193 — [MDPI](https://www.mdpi.com/2072-4292/15/17/4193/html)
- Produces 2.5 m rural road maps from 10 m S2.
- IoU 68.9%, which is 4.7 points higher than the same model without settlement features.
- States that rural roads are "generally less than 10 m in width" and subpixel in S2.

**Trier & Salberg 2024, "National-Scale Detection of New Forest Roads in Sentinel-2 Time Series"**, Remote Sensing 16(21):3972. DOI 10.3390/rs16213972 — [MDPI](https://www.mdpi.com/2072-4292/16/21/3972)
- Inputs: S2 L1C, 10 m and 20 m bands plus a DTM gradient band (11 inputs). 512×512 patches.
- Labels: Norwegian Environment Agency road vectors, with an "ignore" buffer around roads.
- Pixel true-positive rate is about 57% with ignore buffers, 41% with background labels, and 29% when vehicle tracks are included. Pixel false-positive rate is about 18% with ignore buffers.
- New-road detection, scored visually: 61 of 62 new roads found (98%) by aggregating across dates, versus 26% from one cloud-free image. 46% of predicted new roads were false positives.

**Indian Sentinel-2 roads dataset (2025)**
- 5,634 samples of 256×256 px from 7 Indian regions (urban, rural and mountainous), with binary OSM-derived masks, manually refined. Focus is major and medium roads — [Zenodo record 15765738](https://zenodo.org/records/15765738); [PMC article](https://pmc.ncbi.nlm.nih.gov/articles/PMC12589905/)
- A search snippet says a Deep Residual U-Net reached F1 ≈ 0.46 with overall accuracy ≈ 0.99, and that roads cover under 5% of pixels — [PMC12589905](https://pmc.ncbi.nlm.nih.gov/articles/PMC12589905/). The full text could not be fetched (bot check), so this number is unverified.

**Buffer-based completeness and correctness** (Wiedemann-style): reinforced road indices for S2 report completeness 85.85% and correctness 68.99% for one case. Year and full details were not verified — [ResearchGate](https://www.researchgate.net/publication/365610072_Automated_road_extraction_using_reinforced_road_indices_for_Sentinel-2_data)

**High-resolution context**: a review reports F1 of 0.78–0.94 for deep-learning road extraction on SpaceNet, Massachusetts, DeepGlobe and similar benchmarks. That is sub-metre imagery and not comparable to S2 — [ResearchGate review](https://www.researchgate.net/publication/405209073_A_comprehensive_review_of_road_segmentation_extraction_and_classification_from_satellite_imagery)

**Over-prediction relative to reference maps** (relevant to our models predicting 2–4× OSM length)
- Engert et al. 2024, "Ghost roads and the destruction of Asia-Pacific tropical forests", Nature 629:370–375. DOI 10.1038/s41586-024-07303-5. Volunteers hand-mapped 1.42 million 1 km² plots (about 7,000 hours). They found 1.37 million km of roads, 3.0–6.6× more than OSM or GRIP (0.45 and 0.21 million km). In parts of Borneo, the existing datasets held under 5% of roads — [Nature](https://www.nature.com/articles/s41586-024-07303-5); [Mongabay](https://news.mongabay.com/2024/04/unseen-and-unregulated-ghost-roads-carve-up-asia-pacific-tropical-forests/)
- Microsoft's ML road detections from Bing imagery (2020–2022): 47.8M km of roads detected, 1.16M km of them missing from OSM — [GEE community catalog](https://gee-community-catalog.org/projects/msroads/); [Bing blog](https://blogs.bing.com/maps/2022-12/Bing-Maps-is-bringing-new-roads)

### Inferences
- Our 1 px-tolerance F1 of 0.39–0.51 sits between Oehmcke's strict native-10 m F1 and Ayala's relaxed native-10 m F1.
  - Oehmcke: 0.28–0.44 by class.
  - Ayala: 0.53 (urban Spain, edge pixels discarded, which is similar to a tolerance).
  - The Indian dataset's ≈0.46 (unverified) is also comparable.
- Results above 0.65 come from one of these:
  - (a) Hand-digitised labels that match what is actually visible (Botelho).
  - (b) Super-resolved outputs scored at 2.5 m with relaxation (Ayala, Jia).
  - (c) Easy urban or flat scenes.
- Our numbers are therefore "in line". The main levers suggested by the literature are label quality and output resolution, not architecture.
- Model length of 2–4× OSM is consistent with Engert et al.'s 3.0–6.6× reference gap and Botelho's statement that reference omissions depress precision.
  - Low precision against OSM may therefore partly reflect OSM omissions, especially in Bajhang.
  - The rest is genuine false positives: river edges, field boundaries and forest edges, the confusions Botelho and Trier & Salberg report.
  - Spot-checking false positives against VHR imagery would quantify the split.
- Our "3 px wide" label (about 30 m) is wider than Ayala's buffer, which was about one 10 m pixel. Wider labels inflate recall-friendly pixel overlap but blur thin-road localisation, so check that the tolerance metric uses centrelines and not the 3 px mask.

### Gaps
- No S2 paper found reporting APLS or topology metrics with OSM labels at 10 m.
- No paper found reporting results specifically on steep mountain terrain.
- Full results tables were not retrieved for Jia 2023 (test region, baselines), the Indian dataset paper (PMC blocked), or the DLR IGARSS 2025 super-resolution paper (PDF too large).
- No standardised S2 road benchmark with a fixed relaxed-metric protocol was found.

## Q2. Which architectures, bands, temporal compositing, tile sizes and super-resolution work best at 10 m?

### Takeaway
Plain U-Net-family encoder-decoders dominate, and no S2 paper shows a decisive architecture win. The consistent gains come from predicting at a finer output resolution than 10 m. In Ayala et al., 4× output roughly doubled IoU (0.37 → 0.69, F1 0.53 → 0.82) under relaxed metrics. Multi-date input mainly buys robustness to clouds and date shift, with small accuracy gains. NIR and SWIR are commonly used, but no clean band ablation was found.

### Cited Findings
**Super-resolution and higher output resolution**
- Ayala 2021: bicubic 4× upsampling of the input before a ResNet-34 U-Net beat both a deconvolution 4× output head (IoU 0.69 vs 0.61) and vanilla 1× (0.37). The bicubic variant "allows… to detect roads with sub-pixel width" — [ISPRS Annals 2021](https://isprs-annals.copernicus.org/articles/V-3-2021/9/2021/isprs-annals-V-3-2021-9-2021.pdf)
- Oehmcke 2019: adding a pixel-shuffle block for 5 m output raised Big-road F1 from 0.439 to 0.585 and Small-road F1 from 0.281 to 0.345 — [arXiv:1912.05026](https://arxiv.org/html/1912.05026)
- Jia 2023 (SRSNet): 2.5 m output from 10 m S2 with settlement-relationship features gave IoU 68.9%, +4.7 points from the settlement prior — [MDPI rs15174193](https://www.mdpi.com/2072-4292/15/17/4193/html)
- Sirko et al. 2023/2024, Google Research, arXiv:2310.11622: a teacher-student method in which a student takes a stack of multi-temporal S2 frames (13 bands, each upsampled to 4 m) and reproduces 50 cm teacher outputs for buildings and roads.
  - Building mIoU: 79.0% (student) vs 85.5% (teacher).
  - The paper explicitly does not report road metrics. Frame-count ablations (1/4/16/32 frames) are for buildings only.
  - Source: [arXiv abs](https://arxiv.org/abs/2310.11622); [HTML v3](https://arxiv.org/html/2310.11622v3)
- A DLR IGARSS 2025 paper studies super-resolution to about 62.5 cm from single-image S2 RGB for road segmentation (Japan). Results were not retrieved — [DLR elib](https://elib.dlr.de/219135/1/IGARSS_2025.pdf)
- Trier & Salberg 2024 list super-resolution as future work to overcome 10 m limits — [MDPI rs16213972](https://www.mdpi.com/2072-4292/16/21/3972)

**Temporal compositing**
- Oehmcke 2019: a 3D-conv model over 12 dates (Time3d) gave F1 0.357 / 0.417 / 0.563 vs single-date U-Net+ at 0.345 / 0.404 / 0.585. That is a small gain on small and medium roads and a small loss on big roads.
  - The main benefit is that no cloud-free scene selection is needed. A single-date model applied to another date collapsed to F1 < 0.05.
  - Source: [arXiv:1912.05026](https://arxiv.org/html/1912.05026)
- Trier & Salberg 2024 accumulated per-date U-Net predictions over 5 summers, requiring a road to be detected at least twice.
  - Recall of new roads rose from 26% (one image) to 98%, and false negatives fell from 74% to 2%.
  - The per-date pixel true-positive rate varied from 48% to 68% across dates.
  - Source: [MDPI rs16213972](https://www.mdpi.com/2072-4292/16/21/3972)
- Botelho 2022 used a single June–October median composite and reached F1 68% (hand labels) — [MDPI](https://www.mdpi.com/2072-4292/14/15/3625/html)
- Sirko et al. argue a stack helps because roads and buildings change slowly relative to the 5-day revisit — [arXiv:2310.11622](https://arxiv.org/html/2310.11622v3)

**Bands**
- Ayala: RGB + NIR + NDVI (10 m bands only) — [ISPRS 2021](https://isprs-annals.copernicus.org/articles/V-3-2021/9/2021/isprs-annals-V-3-2021-9-2021.pdf)
- Botelho: SWIR1 + NIR + Red — [MDPI 2022](https://www.mdpi.com/2072-4292/14/15/3625/html)
- Oehmcke: all 13 bands — [arXiv](https://arxiv.org/html/1912.05026)
- Trier & Salberg: 10 m and 20 m bands plus DTM gradient. They note that NIR contrast with vegetation makes forest roads visible, and that roads on bare high-elevation terrain were missed because gravel resembles bare rock — [MDPI 2024](https://www.mdpi.com/2072-4292/16/21/3972)
- A review claims multispectral models outperform RGB-only models (high-resolution context) — [ResearchGate review](https://www.researchgate.net/publication/405209073_A_comprehensive_review_of_road_segmentation_extraction_and_classification_from_satellite_imagery)

**Tile sizes and sampling**
- 128×128 with ≥5% road-pixel sampling (Ayala); 240×240 (Oehmcke); 256×256 (Botelho, Indian dataset); 512×512 with 50 px overlap (Trier & Salberg).
- A South African ROSA dataset pairs S2 mosaics with government road vectors: 1,254 chips of 512×512 across 60 scenes — [GitHub thesis repo](https://github.com/Goamhobala/Task-Driven-Super-Resolution-)

**Losses**
- Tversky (Oehmcke), BCE + Dice (Ayala), soft Dice (Botelho).

### Inferences
- The highest-leverage change for our pipeline is likely a 2–4× output head, or bicubic input upsampling, trained on labels rasterised at 2.5–5 m with a narrower road width.
- Multi-date evidence suggests a single dry-season median is a reasonable choice for accuracy. Ensembling per-date predictions, or a small temporal stack, may help recall of faint tracks and robustness, at the cost of more false positives.
- Trier & Salberg's finding that roads are missed on bare high-elevation terrain is directly relevant to Bajhang's upper reaches.
- Terrain inputs such as a DEM gradient may help, since cut-slopes in hill roads create shading and slope breaks.

### Gaps
- No controlled S2 band ablation (with vs without SWIR/NIR, or indices) for roads was found.
- No controlled "median composite vs multi-temporal stack" comparison for narrow roads was found.
- No S2 study compared transformer or foundation-model backbones against U-Net at 10 m for roads. Trier & Salberg only speculate that ViTs may do better.

## Q3. Which unpaved/rural roads and tracks are detectable at 10 m, and what width limits exist?

### Takeaway
Roads of about 5 m or narrower are often undetectable at 10 m unless they contrast strongly with their surroundings, such as a bare-soil track through forest or green fields. Detectability depends more on contrast and canopy than on width alone. Small or unpaved OSM classes consistently score lowest, at F1 ≈ 0.28–0.36 in Oehmcke.

### Cited Findings
- Oehmcke 2019: large and medium roads are detected reliably. Narrow and unpaved roads are generally missed, and roads about 5 m wide or narrower may be undetectable — [arXiv:1912.05026](https://arxiv.org/html/1912.05026)
- Jia 2023: rural roads are "generally less than 10 m" wide and subpixel in S2, causing mixed pixels — [MDPI rs15174193](https://www.mdpi.com/2072-4292/15/17/4193/html)
- Trier & Salberg 2024 (forest roads, Norway): new forest roads are "usually visible" where NIR contrast with vegetation is high. Many forest roads are less distinct, and roads in vegetation-free terrain were missed — [MDPI rs16213972](https://www.mdpi.com/2072-4292/16/21/3972)
- Botelho 2022: vegetation cover obscures roads, and similarity to pasture, cropland and compacted soil causes confusion. Predicted roads are 1–3 px wide — [MDPI](https://www.mdpi.com/2072-4292/14/15/3625/html)
- Amazon logging-road context: logging roads are 4–6 m wide. Logging infrastructure was detected better by S2 (43.2%) than Landsat 8 (35.5%) — [Lima et al. 2019, Remote Sensing 11(8):961](https://doi.org/10.3390/rs11080961)
- Peru: S2 detected 82% of logging activity vs 75% for Landsat — [IOPscience ERL](https://iopscience.iop.org/article/10.1088/1748-9326/ae3787/meta)
- The Indian S2 dataset excludes dirt roads and leaves them as future work — [Zenodo 15765738](https://zenodo.org/records/15765738)
- PlanetScope (3–4 m) road-surface work found even 3–4 m resolution limits precise road-width estimation — [Nature Communications 2026 / arXiv:2512.04092](https://arxiv.org/html/2512.04092v1)

### Inferences
- Nepal's earthen "dozer" roads often have a wide disturbance footprint: cut slope, spoil and debris below the road. That may make them more visible at 10 m than their 3–5 m carriageway suggests, especially in forest.
- Old tracks with regrown verges, or tracks in terraced farmland, will be hard to see.
- Expect the "track" class to have the lowest F1.

### Gaps
- No study quantified a minimum detectable road width at 10 m with a controlled experiment.
- No study evaluated detectability of Himalayan cut-slope roads specifically.

## Q4. Nepal/Himalaya: road mapping studies, OSM completeness, rural road construction and landslides, official datasets

### Takeaway
No peer-reviewed study was found that extracts Nepal's road network from Sentinel-2. Nepal road work in the literature is mostly about landslide–road links, using OSM or manual digitising from VHR or PlanetScope. Official network lengths are about 36,000 km (DoR strategic network, 2025) plus a local network of about 57,600 km (2016). An unofficial estimate puts the total at about 100,000 km. HOT reports about 283,000 km of roads in OSM for Nepal, which it estimates at about 84% of total length. OSM therefore holds far more length than the official inventories, presumably because it includes tracks, paths and residential streets.

### Cited Findings
**Official road network data**
- Structure: the Department of Roads (DoR) manages the Strategic Road Network (SRN), national highways and feeder roads. DoLIDAR (now under the Department of Local Infrastructure) manages district and urban roads, which form the Local Road Network (LRN) — [Slideshare, SSRN foreword](https://www.slideshare.net/bibek120/1-covepage-foreword-content-introduction)
- DoR publishes "Statistics of Strategic Road Network (SSRN)"; the latest edition found covers 2017/18 — [Scribd SSRN 2017-18](https://www.scribd.com/document/522856098/Part-2-SSRN-2017-18)
- DoR as of Falgun 2081 BS (Feb–Mar 2025): 36,132 km total, of which 19,163 km blacktopped, 8,204 km gravel and 8,765 km earthen.
  - The Economic Survey FY2081/82 (mid-July 2024) gives 35,490 km.
  - An unnamed senior MoPIT official estimates about 100,000 km in total, including provincial, local and former DDC roads.
  - Source: [Republica](https://www.myrepublica.nagariknetwork.com/index.php/news/dor-constructs-over-36000-kilometers-of-roads-across-nepal-so-far-63-71.html)
- Growth, per Sudmeier-Rieux et al. 2019 (NHESS 19:655–660, DOI 10.5194/nhess-19-655-2019), citing DoR and DoLIDAR (2016) — [NHESS](https://nhess.copernicus.org/articles/19/655/2019/):
  - SRN: 4,740 km (1998) → 15,404 km (2016).
  - LRN: 4,780 km (1998) → 57,632 km (2016).
  - Road density: 13.7 → 49.6 km per 100 km².
  - McAdoo et al. 2018 quote the same density figures as "km/km²", which appears to be a unit error.
- DoLIDAR figures cited by FNCCI (date unclear): 6,683 rural roads totalling 50,943 km, of which 1,575 km blacktop, 14,601 km gravel and 34,766 km earthen fair-weather — [FNCCI](https://www.fncci.org/infrastructure-153.html)
- The Economic Survey 2014/15 (via Wikipedia) gives 80,078 km: 26,935 km DoR and 53,143 km local bodies — [Wikipedia, Roads in Nepal](https://www.Wikipedia.org/wiki/Roads_in_Nepal)
- The World Bank cites a provincial and local road network of 63,500 km — [World Bank doc](https://documents1.worldbank.org/curated/en/099700403182421281/pdf/IDU14cac52b61349114bd01b242170dca3316202.pdf)
- Rural Access Index for Nepal: 54% of rural people within 2 km of an all-season road (2015 data, World Bank blog), conflicting with 47% under the "New RAI" in a World Bank note. The RAI methodology uses OSM and GRIP for all-season roads — [World Bank blog](https://blogs.worldbank.org/en/opendata/road-sustainable-growth-measuring-access-rural-populations-0); [UN SDG 9.1.1 metadata](https://unstats.un.org/sdgs/metadata/files/Metadata-09-01-01.pdf)

**OSM in Nepal: completeness and mapping history**
- HOT's HDX export says OSM holds about 283.3 thousand km of roads in Nepal, about 84% of total road length based on AI-mapped estimates. The AI baseline is not specified — [HDX hotosm_npl_roads](https://data.humdata.org/dataset/hotosm_npl_roads)
- An HDX road-surface dataset (Mapillary street-view deep learning, arXiv:2410.19874) puts about 0.29 million km of OSM roads in Nepal.
  - Paved: 2.59% (0.0075M km). Unpaved: 17.05% (0.0495M km).
  - About 80% of roads lack surface information.
  - Source: [BTAA Geoportal](https://geo.btaa.org/resources/4adba866-0f3c-46d9-87e1-92af010f6065)
- Rural Nepal is sparsely mapped compared with Kathmandu and Pokhara. The DIAL youth internship (Kathmandu Living Labs and partners) filled gaps by remote mapping in iD and field mapping with OSM Tracker and Field Papers. Authors were not verified — [Open Geospatial Data, Software and Standards 2019, DOI 10.1186/s40965-019-0071-1](https://link.springer.com/article/10.1186/s40965-019-0071-1)
- After the 2015 Gorkha earthquake, KLL and HOT coordinated remote mapping. One report says volunteers mapped 13,199 miles of roads and 110,681 buildings. World Bank/GFDRR-supported KLL road mapping began in 2012 — [National Geographic](https://www.nationalgeographic.com/science/article/150501-nepal-crisis-mapping-disaster-relief-earthquake); [OSM wiki: 2015 Nepal earthquake](https://wiki.openstreetmap.org/wiki/2015_Nepal_earthquake); [World Bank feature](https://www.worldbank.org/en/news/feature/2015/10/27/harnessing-the-power-of-the-crowd-reflections-six-months-after-the-gorkha-earthquake-in-nepal)
- Klonner et al. 2017 (ISCRAM) assessed OSM quality in central Kathmandu only, noting a "lack of independent reference data" — [Heidelberg archive](https://archiv.ub.uni-heidelberg.de/volltextserver/37174/1/klonner_et_al_2017_iscram.pdf)
- A State of the Map 2022 talk on integrating OSM in local governance in Nepal reports 402 km of roads and 22,000+ buildings uploaded via remote mapping — [SotM 2022 PDF](https://2022.stateofthemap.org/attachments/FABJFJ_Integrating_OSM_in_the_local_governance_of_Nepal_XwirWca.pdf)
- OSM Nepal road-tagging guidelines exist (Nepal:Roads wiki) — [OSM wiki](https://wiki.openstreetmap.org/wiki/Nepal:Roads)
- Global context: Barrington-Leigh & Millard-Ball 2017 (PLOS ONE) estimated OSM roads at about 83% complete globally, noting intense humanitarian mapping in countries like Nepal — [PDF](https://wellbeing.research.mcgill.ca/publications/Barrington-Leigh-Millard-Ball-PLOS2017.pdf)

**Rural roads and landslides (bulldozer roads)**
- McAdoo et al. 2018, "Roads and landslides in Nepal: how development affects environmental risk", NHESS 18:3203–3210. DOI 10.5194/nhess-18-3203-2018 — [NHESS](https://nhess.copernicus.org/articles/18/3203/2018/)
  - Sindhupalchok district.
  - Roads from OSM with footpaths removed, keeping vehicle-capable tracks based on field observation.
  - Landslides digitised from Google Earth VHR.
  - 45% of pre-earthquake (monsoon) landslides lay within 100 m of a road, versus 21–26% expected at random. Informal roads appear to roughly double monsoon-triggered landslides.
- Sudmeier-Rieux et al. 2019, "Invited perspectives: Mountain roads in Nepal at a new crossroads", NHESS 19:655–660. Roads are "one of the greatest anthropogenic drivers of environmental degradation, erosion and landslides in Nepal". Gives the LRN growth figures above — [NHESS](https://nhess.copernicus.org/articles/19/655/2019/)
- Awasthi et al. 2026 (EGUsphere preprint, not yet peer reviewed), "Road Construction-Triggered Landslides…", Lali and Baku Gad watersheds, Darchula, Far-Western Nepal.
  - Bulldozer roads began in 2017. Uses daily PlanetScope imagery plus construction records.
  - Finds most slope failures occurred on dry days at active excavation fronts.
  - A reviewer disputes attributing them to construction alone.
  - Source: [EGUsphere](https://egusphere.copernicus.org/preprints/2026/egusphere-2026-4364/)
- Yale E360 describes Nepal's road-building spree, with hastily trained bulldozer operators deciding alignments on the spot — [Yale E360](https://e360.yale.edu/features/paving-the-himalayas-a-road-building-spree-rolls-over-nepal)
- Laban (1979) found only about 5% of landslides road-related in early road-building, per McAdoo 2018 — [NHESS 2018](https://nhess.copernicus.org/articles/18/3203/2018/)

**Other datasets**
- Microsoft ML Road Detections (Bing imagery, 2020–2022) is a global layer with per-country partitions and can be filtered to Nepal. No Nepal-specific total was found — [source.coop mirror](https://source.coop/nlebovits/microsoft-ml-road-detections); [GEE catalog](https://gee-community-catalog.org/projects/msroads/)
- Using Rapid/MapWithAI to estimate OSM completeness is plausible as the basis of HOT's 84% figure, but this is unconfirmed.
- A GIS study of the Tarai plains used a "Nepal Road Network" dataset as input to an urban-expansion model — [ResearchGate](https://www.researchgate.net/publication/339272502_Pattern_of_Historical_and_Future_Urban_Expansion_in_Nepal)

### Inferences
- OSM holds about 283k km while official inventories hold about 36k km SRN plus about 58–64k km LRN, roughly 100k km in total. So in Nepal, OSM "road" length is dominated by classes the government does not inventory: tracks, paths, residential and unclassified roads.
  - Our major/minor/track scheme should be mapped carefully to DoR and DoLIDAR categories if official data is used for validation.
  - DoR SSRN data covers mostly major roads and is suitable for validating the "major" class only.
- Even 84% length completeness, an AI-estimated national figure, is uneven: rural mountain districts such as Bajhang are sparser.
  - Together with Engert et al.'s finding of 3–6.6× more roads than OSM in rural Asia-Pacific, 2–4× over-prediction in Bajhang is not implausible as partly real.
  - It must still be validated against VHR imagery.
- McAdoo 2018 and Awasthi 2026 show Nepal road mapping for hazard studies relies on OSM plus manual VHR/PlanetScope digitising. A validated S2-based road layer, especially with a time dimension that captures dozer-road construction dates, would be novel for Nepal.

### Gaps
- No peer-reviewed study was found that maps Nepal roads automatically from Sentinel-2, Landsat or PlanetScope, or that measures OSM road completeness in rural Nepal against independent reference data.
- No current DoLIDAR / Department of Local Infrastructure LRN inventory was retrieved. A downloadable GIS layer for official local roads was not confirmed public.
- No Nepal total from the Microsoft road detections was found. It would need computing from the parquet files.
- ICIMOD road datasets were not found in this search round.
- The basis of HOT's "84% complete" AI estimate is not documented on the HDX page.

## Q5. Public Sentinel-2 road datasets or benchmarks to use or compare with

### Takeaway
There is no standard global S2 road benchmark. The usable public options are small regional datasets: India (S2 with OSM-refined masks) and South Africa's ROSA (S2 with government vectors). Global road vector layers (Microsoft detections, OSM, GRIP) can serve as labels or references, not benchmarks.

### Cited Findings
- **Sentinel-2 Roads Dataset (India, 2025)**: 5,634 samples of 256×256 at 10 m, with binary road masks from 7 regions, including mountainous terrain. TIF and PNG on Zenodo — [Zenodo 15765738](https://zenodo.org/records/15765738); [Kaggle](https://www.kaggle.com/datasets/sonisuyash/sentinel-2-roads-dataset). Reported baseline F1 ≈ 0.46, unverified — [PMC12589905](https://pmc.ncbi.nlm.nih.gov/articles/PMC12589905/)
- **ROSA (South Africa)**: S2 mosaics with government road vectors, 1,254 chips of 512×512 from 60 scenes, stratified by urbanisation and biome. Public availability is not confirmed — [GitHub thesis](https://github.com/Goamhobala/Task-Driven-Super-Resolution-)
- **Ayala et al. 2021 Spain dataset**: S2 with OSM for 20 cities. Release status is not confirmed. Tracasa published an Iberian road map — [ISPRS 2021](https://isprs-annals.copernicus.org/articles/V-3-2021/9/2021/isprs-annals-V-3-2021-9-2021.pdf)
- **Imazon Amazon roads**: about 3.46M km of roads mapped from S2 for 2020. Training labels are hand-digitised — [Imazon](https://imazon.org.br/artigos/mapping-roads-in-the-brazilian-amazon-with-artificial-intelligence-and-sentinel-2)
- **sentinel_traj_nn**: S2 plus GPS-trajectory road extraction code — [GitHub](https://github.com/nagellette/sentinel_traj_nn)
- **Microsoft ML Road Detections**: 256.6M segments, about 54.2M km across 235 countries — [source.coop](https://source.coop/nlebovits/microsoft-ml-road-detections)
- **Global road surface (paved/unpaved)** from PlanetScope (9.2M km of arterial roads) and from Mapillary (OSM attribute) — [arXiv:2512.04092](https://arxiv.org/html/2512.04092v1); [arXiv:2410.19874](https://arxiv.org/html/2410.19874v1)
- **Engert et al. 2024 Asia-Pacific hand-mapped roads** (1.42M plots): a potential independent reference for tropical Asia, not Nepal — [Nature](https://www.nature.com/articles/s41586-024-07303-5)

### Inferences
- The India dataset, being South Asian with OSM-derived masks and mountain regions, is the closest external comparison. Running our UNet++ on it, or training on it and testing on Kaski, would give a cross-dataset reference point.
- Microsoft's Nepal detections, from VHR Bing imagery, could serve as a semi-independent reference for checking whether our "extra" predicted roads are real.

### Gaps
- No Himalaya- or Nepal-specific S2 road benchmark exists that I could find.
- Licence and download details for ROSA and the Spanish dataset were not confirmed.
