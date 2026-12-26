# Global ML Road Datasets and OSM Gap-Filling (Conflation): What Is Usable for an All-Nepal Road Shapefile

Research date: 2026-12-24. About 20 tool calls. Primary sources fetched directly: the Microsoft RoadDetections GitHub README, the Bing Maps blog, the OSM wiki (AI-Assisted Road Tracing, Nepal/Roads, HOT Nepal 2024 validation), Meta AI blog, Overture docs, PLOS ONE (Barrington-Leigh & Millard-Ball 2017), and the Copernicus legal notice. Statements sourced only to search-result snippets are marked "(snippet)".

## 1. Microsoft Global ML Road Detections: coverage, imagery, model, precision, OSM filtering, format, licence

### Takeaway
Microsoft's dataset is a global, geometry-only, ODbL road-line dataset mined from roughly 1 m Bing/Maxar/Airbus imagery (2020–2022). It has a "Southern Asia" regional file of about 5.68M km, which should contain Nepal. Its "95% precision" figure applies only to the roads it found missing from OSM, after conflation and a classifier. Nothing breaks out Nepal, describes the OSM-matching thresholds, or confirms human review. As of Oct 2026 the repo is archived (read-only), so treat it as a frozen ~2025 snapshot.

### Cited Findings
- **Size.** The world total is 54,225.2 thousand km (~54.2M km), 16,564 MB, in 18 regional files plus a World file, organised by UN geoscheme. — [microsoft/RoadDetections README](https://github.com/microsoft/RoadDetections)
- **Regional rows.** Southern Asia: 5,676.3 thousand km (1,467 MB). Southeastern Asia: 2,777 thousand km. Eastern Asia: 153.9 thousand km. Nepal and India have no rows of their own. — [microsoft/RoadDetections README](https://github.com/microsoft/RoadDetections)
- **Status.** Data-drop URLs are dated 2025.04.28 and the heatmap file is v.2025.01.01. The owner archived the repository on Oct 26, 2026 and it is now read-only. The README says the NN model and geometry code would be open-sourced in 2025; the page does not confirm that this happened. — [microsoft/RoadDetections README](https://github.com/microsoft/RoadDetections)
- **Original 2022 release.** It reported 47.8M km of all roads and 1.16M km (1,165K km) of roads missing from OSM. — [Bing Maps blog, Dec 2022](https://blogs.bing.com/maps/2022-12/Bing-Maps-is-bringing-new-roads); [GEE community catalog](https://gee-community-catalog.org/projects/msroads/index.md)
  - The later 54.2M km figure is the all-roads total, not missing-roads. A community mirror lists "54.2 million kilometers … across 235 countries" (snippet). — [source.coop mirror](https://source.coop/nlebovits/microsoft-ml-road-detections)
- **Imagery.**
  - Bing Maps imagery "including Maxar and Airbus", captured 2020–2022.
  - Training and inference tiles were 1088×1088 px at 100 cm/pixel, a size limited by GPU memory.
  - Bing imagery is a composite, so the vintage of individual roads is hard to determine.
  - — [Bing Maps blog](https://blogs.bing.com/maps/2022-12/Bing-Maps-is-bringing-new-roads); [README](https://github.com/microsoft/RoadDetections)
- **Model, stage 1 (semantic segmentation).** A CNN based on U-Net + ResNet, trained on 512×512 tiles from 20,000 labelled images. — [README](https://github.com/microsoft/RoadDetections)
- **Model, stage 2 (geometry generation).** Image post-processing, thinning, connectivity improvement, graph construction, road-shape finalisation, and stitching across neighbouring images. — [README](https://github.com/microsoft/RoadDetections)
- **Model, stages 3–4 (for the missing-roads track only).** Stage 3 is "conflation and cutting", which removes roads and road parts already in OSM. Stage 4 is a classifier that filters out low-confidence roads and predicts road type. The full all-roads drop went through stages 1–2 only. — [GEE catalog](https://gee-community-catalog.org/projects/msroads/index.md); [Bing blog](https://blogs.bing.com/maps/2022-12/Bing-Maps-is-bringing-new-roads)
- **Metrics.**

  | Measure | Precision | Recall |
  |---|---|---|
  | Pixel-level (CNN) | 85.24% | 82.81% |
  | APLS (after geometry) | 87.53% | 79.33% |
  | Missing-OSM roads, after conflation, cutting, filtering and QC | 95% (re-measured before release) | not reported |

  No per-region metrics are published. — [README](https://github.com/microsoft/RoadDetections); [Bing blog](https://blogs.bing.com/maps/2022-12/Bing-Maps-is-bringing-new-roads)
- **OSM filtering.** The only description is "Excluding roads and parts of roads that already exist in the road network (OSM)". No buffer distance, overlap ratio or confidence cut-off is published. — [Bing blog](https://blogs.bing.com/maps/2022-12/Bing-Maps-is-bringing-new-roads)
- **Format.**
  - Tab-separated rows: ISO Alpha-3 country code, then a GeoJSON geometry. Each geometry has a `WidthMeters` property (approximate road width). — [README](https://github.com/microsoft/RoadDetections)
  - An OSM community commenter said the published data carry "exactly zero additional tags to indicate the type of road" (snippet). This means the stage-4 road type is not exposed, apart from width. — [OSM Community forum](https://community.openstreetmap.org/t/microsoft-road-detections/7313)
  - The GEE copy says it is "available only to members of the insiders program". It ships region assets including "AsiaSouth". — [GEE catalog](https://gee-community-catalog.org/projects/msroads/index.md)
- **Licence.** Open Data Commons Open Database License (ODbL). — [README](https://github.com/microsoft/RoadDetections)

### Inferences
- **Nepal coverage.** Nepal is a UN-M49 "Southern Asia" country, so it should be in the Southern Asia file and can be filtered by the `NPL` country code. This was not explicitly verified. Download the file and count `NPL` rows and km before relying on it.
- **Role in our pipeline.** It is a useful independent ~1 m reference for validating our Sentinel-2 detections in remote districts, and a candidate third source in the merge. Agreement between MS and our UNet++ could be one input to a confidence score. However:
  - It is ODbL, so our product would be ODbL in any case if it includes OSM.
  - It has no reliable dates (2020–2022 imagery composite).
  - It has no road class.
- **What the 95% means.** It is precision of *new* roads after a classifier filter, not of all detections. The equivalent target for us is precision of the "model-only" additions, measured by human review. Raw pixel precision of 85% at 1 m suggests that at 10 m we should expect lower raw precision and need stronger filtering.

### Gaps
- Nepal-specific statistics (km of `NPL` rows, missing-roads share) are not published, and I did not download the file.
- The conflation thresholds (buffer and overlap) and the classifier's features and threshold are undisclosed.
- How the 95% was measured (sample size, human vs automated) is not stated in either the README or the blog.
- I could not confirm whether the stage-4 "road type" prediction is in the public files. Evidence suggests only `WidthMeters` is.

## 2. Meta MapWithAI / RapiD: AI-assisted road mapping in OSM, conflation, quality control, coverage

### Takeaway
Meta's approach was human-in-the-loop, not an automatic import:
1. Segment roads from ~50 cm Maxar imagery, using a D-LinkNet trained weakly on OSM rasterised roads.
2. Vectorise the predictions.
3. Conflate against live OSM to drop existing roads and suggest connections and tags.
4. Mappers accept or fix each feature in RapiD; reviewers re-check in JOSM.

Meta publishes no thresholds or precision figures. Nepal has never been a named target country.

### Cited Findings
- **Pipeline.** Predictions are raster masks that are vectorised. They are then conflated with OSM "to remove roads already mapped, add connections, and suggest tags". The imagery is Maxar Vivid+ (~50 cm, cloud-free), and predictions are rerun only occasionally, so they can lag the imagery. — [OSM wiki: AI-Assisted Road Tracing](https://wiki.openstreetmap.org/wiki/AI-Assisted_Road_Tracing)
- **Training labels (weak supervision).** OSM road vectors were rasterised 5 px wide. Tiles with fewer than 25 mapped roads were discarded, because they usually contained only major roads.
  - Training set: ~1.8M tiles of 2048×2048 at ~24 in/px, covering over 700,000 sq mi.
  - Architecture: a modified D-LinkNet.
  - Mean IoU: 0.355 when trained on OSM vs 0.218 when trained on DeepGlobe.
  - — [Meta AI blog](https://ai.meta.com/blog/mapping-roads-through-deep-learning-and-weakly-supervised-training/)
- **Conflation behaviour.** The system "advises how new roads should join existing ones and prevents suggested roads from overwriting existing road data". RapiD lets reviewers change a road's class to fit its surroundings. No distance thresholds are given. — [Meta AI blog](https://ai.meta.com/blog/mapping-roads-through-deep-learning-and-weakly-supervised-training/)
- **Known false positives.** Dry riverbeds, narrow beaches and canals are mistaken for roads, and the model misses connections. — [Meta AI blog](https://ai.meta.com/blog/mapping-roads-through-deep-learning-and-weakly-supervised-training/)
- **Quality control.**
  - Mappers edit in RapiD. Reviewers check in JOSM with a custom style that distinguishes AI roads.
  - Reviewers look for: short unclassified ways, highways crossing waterways or buildings without proper tags, overlapping or unmerged ways, inconsistencies between task squares, and wrong highway tags.
  - The whole grid is reviewed after a project completes.
  - No validation precision figures are published.
  - — [OSM wiki: AI-Assisted Road Tracing](https://wiki.openstreetmap.org/wiki/AI-Assisted_Road_Tracing)
- **Road class.** Mappers assign it using OSM highway guidelines, local wiki guides, common tags in the area, and matching nearby roads. Classification "needs human judgement". — [OSM wiki: AI-Assisted Road Tracing](https://wiki.openstreetmap.org/wiki/AI-Assisted_Road_Tracing)
- **Coverage.**
  - Completed: Thailand (2017–18), Indonesia (2018–19), Malaysia (2019–20), Haiti (Dec 2019).
  - Ongoing since 2020: Vietnam and Tanzania.
  - India is a "targeted project". Nepal is not mentioned.
  - — [OSM wiki: AI-Assisted Road Tracing](https://wiki.openstreetmap.org/wiki/AI-Assisted_Road_Tracing)
  - Thailand: >300,000 miles of previously unmapped roads added in 18 months. Accuracy was "high in Thailand but dropped sharply elsewhere". In India, the tool helped HOT map Kerala after the 2018 floods. — [Meta AI blog](https://ai.meta.com/blog/mapping-roads-through-deep-learning-and-weakly-supervised-training/)
- **Provenance tags.** `source=maxar` (formerly `source=digitalglobe`). Thailand and Indonesia also used `import=yes`. Changeset hashtags: `#mapwithai #<country>`, `#nsroadimport`. — [OSM wiki: AI-Assisted Road Tracing](https://wiki.openstreetmap.org/wiki/AI-Assisted_Road_Tracing)
- **Controversy.** Poor-quality data in Egypt (2018) was reverted, per a Hacker News thread cited on the wiki. Some community members treat these edits as an import requiring community consultation. — [OSM wiki: AI-Assisted Road Tracing](https://wiki.openstreetmap.org/wiki/AI-Assisted_Road_Tracing); [OSM wiki Talk page](https://wiki.openstreetmap.org/wiki/Talk:AI-Assisted_Road_Tracing)
- **Status (snippet, not verified on the page).** The Rapid wiki reportedly says v2.5.7 (April 2026) removed the dependency on mapwith.ai conflation, and that development briefly resumed in early 2026 after a period of limited activity. — [OSM wiki: Rapid](https://wiki.openstreetmap.org/wiki/Rapid)

### Inferences
- **Weak supervision.** Meta's success with OSM-rasterised labels and its tile filter (drop tiles with sparse OSM roads, because missing labels become false negatives) is directly relevant to us. We face the same problem: unmapped roads in sparse districts look like negatives in training.
- **Provenance.** We should copy the provenance idea: `source=*` and per-feature attributes that separate OSM from model-added features. We should also flag failure modes common in Nepal (dry riverbeds, terraces, trails, canals) for review.
- **Human acceptance.** RapiD's design assumes a human accepts every AI feature. A fully automatic shapefile has no such step, so we need a measured precision on a hand-reviewed sample, plus a confidence attribute.

### Gaps
- No public distance thresholds, connection-snapping rules or precision numbers for MapWithAI conflation.
- Whether the MapWithAI layer (mapwith.ai) still serves road suggestions for Nepal or India in late 2026 is unverified. The Rapid status claim is snippet-only.

## 3. Other global/regional road datasets and OSM completeness studies (GRIP, Overture, Sentinel-2 research, completeness)

### Takeaway
- **GRIP (2018, CC0).** A harmonised compilation of national vector datasets, ~21M km over 222 countries. It is old and coarse for Nepal.
- **Overture transportation.** OSM plus TomTom and other authoritative sources, under ODbL, released monthly. It adds no ML-detected roads.
- **OSM completeness, global.** About 83% complete in Jan 2016 by edge count, excluding tracks and service roads. Nepal is named as an outlier boosted by post-disaster humanitarian mapping.
- **OSM completeness, remote forested regions.** Regional ground-truthing (Engert et al. 2024) found actual road length 3.0–6.6× that in OSM+GRIP.
- **Sentinel-2 roads.** Global road mapping from Sentinel-2 is still a research topic. No production global S2 road product was found.

### Cited Findings
- **GRIP (Meijer et al. 2018, *Environ. Res. Lett.* 13, 064006).**
  - Over 21 million km of roads in 222 countries, "two to three times" the length of earlier country-based global datasets.
  - Built by harmonising public national and supra-national vector datasets (governments, research institutes, NGOs, crowdsourcing) and correcting cross-border connections.
  - Distributed as ESRI FGDB/shapefile plus 5-arcmin (~8×8 km) road-density rasters, under CC0 on Zenodo. Not suitable for navigation.
  - — [Meijer et al. 2018](https://dx.doi.org/10.1088/1748-9326/aabd42); [Zenodo v4](https://zenodo.org/records/6420961); [GLOBIO download page](https://www.globio.info/download-grip-dataset)
  - Country-level tables (including Nepal) are in the paper's Supplementary Information. — [GLOBIO](https://www.globio.info/download-grip-dataset)
- **PBL follow-up (2022).** Tested Sentinel-1 SAR for extending GRIP, noting the dataset "is still spatially and temporally incomplete". — [PBL: Detecting roads from space](https://pbl.nl/en/publications/detecting-roads-from-space)
- **Overture Maps transportation theme.**
  - Sources: OSM is primary, "enhanced with commercial road data from TomTom and other local and regional authoritative sources". The docs do not mention Microsoft ML roads.
  - Schema: segments (LineString centrelines) and connectors (points), with subtypes road/rail/water and classes such as motorway, primary, residential, footway and service.
  - Licence: ODbL, because it contains OSM.
  - Releases are monthly, with GERS IDs and changelogs. No Nepal-specific notes.
  - — [Overture transportation guide](https://docs.overturemaps.org/guides/transportation/)
- **Barrington-Leigh & Millard-Ball 2017 (PLOS ONE), method.** Two estimates were reconciled:
  - (a) Visual assessment of OSM against imagery at 8,370 sample points (~45 per country), with multilevel regression and post-stratification.
  - (b) Sigmoid "saturation" curves fitted to cumulative mapped length, with jumps added for imports and mapping parties.
  - — [PLOS ONE](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0180698)
- **Barrington-Leigh & Millard-Ball 2017, results.**
  - Global completeness ~83% (95% CI 81–84%) as of Jan 2016. About 42% of countries are more than 95% complete.
  - Kiribati, Afghanistan, Egypt, China and Pakistan are below one-third complete.
  - Nepal is cited as an outlier where intense mapping followed humanitarian disasters (i.e., the 2015 earthquake) and raised completeness. No numeric estimate for Nepal appears in the text.
  - — [PLOS ONE](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0180698)
- **Barrington-Leigh & Millard-Ball 2017, caveats.**
  - Only motorway, trunk, primary, secondary, tertiary, residential, road, unclassified, living_street and their links were counted. `highway=track` and `highway=service` were excluded.
  - Completeness is measured by edge count, not length.
  - Presence only: no attributes or positional accuracy.
  - — [PLOS ONE](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0180698)
  - An April 2017 update put completeness at ~89%. Commenters, e.g. imagico, argue that per-country estimates of ≥90% are often unreliable. The authors say existing World Bank-used global datasets "undercount roads by more than 30%". — [OSM diary, amb_santacruz](https://www.openstreetmap.org/user/amb_santacruz/diary/42057)
- **Engert et al. 2024 (*Nature* 629: 370–375), "Ghost roads".**
  - Volunteers mapped roads in 1.42M 1-km² plots across Borneo, Sumatra and New Guinea, finding 1.37M km of roads.
  - That is 3.0–6.6× the length in OSM and GRIP; nearly 1M km were absent from OSM. In some places the databases had mapped <5% of roads.
  - Road density was the strongest of 38 correlates of deforestation.
  - — [Nature PDF](https://www.nature.com/articles/s41586-024-07303-5.pdf); [Univ. Sydney news](https://www.sydney.edu.au/news-opinion/news/2024/04/16/ghost-roads-south-east-asia-speed-deforestation-indonesia.html)
- **Sentinel-2 road-extraction research (no production global product found).**
  - DLR IGARSS 2025: deep super-resolution of S2, then OneFormer segmentation. The authors note road segmentation at 10 m "is challenging due to its coarse … resolution". — [DLR IGARSS 2025](https://elib.dlr.de/219135/1/IGARSS_2025.pdf)
  - Detecting hardly visible roads in S2 time series with OSM-derived labels: models identify large and medium roads. — [arXiv 1912.05026](https://arxiv.org/pdf/1912.05026)
  - S2 + OSM labels with super-resolution to 2.5 m roads in 20 Spanish cities. — [ISPRS Annals 2021](https://isprs-annals.copernicus.org/articles/V-3-2021/9/2021/)
- **Related attribute products.**
  - A Nov 2025 PlanetScope-based global road-surface dataset classifies pavedness and width for 9.2M km of arterial roads. It notes OSM surface attributes cover only 30–40% of the global network. — [arXiv 2512.04092](https://arxiv.org/html/2512.04092v1)
  - EGU 2026 abstract (Halbgewachs et al.): S2 + OSM deep learning for paved/unpaved classification. — [EGU26-7537](https://meetingorganizer.copernicus.org/EGU26/EGU26-7537.html)
- **Nepal OSM context.**
  - HOT's 2024 "Nepal Road Network Validation" targeted Kalikot, Mugu and Jumla (Karnali Province). It cited "missing and outdated road networks, inaccurate routing, and disconnected roads" and roads overlapping buildings. It used 6 Tasking Manager projects and MapRoulette challenge #44315. No AI or Microsoft data are mentioned. — [OSM wiki: HOT Nepal Road Network Validation 2024](https://wiki.openstreetmap.org/wiki/Humanitarian_OSM_Team/Open_Mapping_Hub_-_Asia_Pacific/Mapping_Cities_for_Climate/OM4R/Nepal_Road_Network_Validation_2024)
  - Apple Maps (Andrew Wiseman) created Nepal MapRoulette challenges for overlapping, disconnected and crossing roads (Sept 2020, updated April and Oct 2022). — [talk-np mailing list, Oct 2022](https://lists.openstreetmap.org/pipermail/talk-np/2022-October/000326.html)
  - I found no source describing a Microsoft or Meta AI road import for Nepal. — (negative finding; searched OSM wiki and talk-np)

### Inferences
- **Engert et al. is the closest analogue to Nepal's remote hills.** It was steep, forested and sampled with OSM as the baseline, so ML gap-fill there could add a multiple of existing OSM length in some districts. However, most of those "ghost roads" were narrow logging tracks. Many such roads are below 10 m S2 resolution and will be invisible or fragmented in our maps.
- **The 2017 completeness study excluded tracks.** Its country estimates therefore say little about the unpaved rural and agricultural roads that dominate gaps in Nepal's hills.
- **GRIP and Overture are not gap-fill sources for remote Nepal.** Overture is still OSM-based. Their value is as cross-checks (GRIP has DoR-style highway classes) and as a schema reference: Overture's segment/connector model is a good template for the output topology.
- **Our product is relatively novel.** No production 10 m S2 global road product was found, so performance numbers from 0.5–1 m products (MS, Meta) should not be taken as achievable baselines.

### Gaps
- Nepal-specific numbers: OSM completeness (the PLOS SI country table was not retrieved because the McGill server timed out), GRIP km for Nepal, and MS `NPL` km.
- I did not find a published, quantitative OSM-vs-truth comparison for Nepal's mountain districts.
- Not covered due to tool-call budget: GLOBIOM's road data, GROADS (the older CIESIN gROADS), and Google road datasets. As far as I found, Google has no open-buildings-style open road dataset; this was not confirmed by a source.

## 4. Conflation methods: matching, connecting to the network, filters, thresholds, road class, topology

### Takeaway
The industrial pipelines (MS, Meta) publish the steps but not the parameters:
1. Vectorise via thinning and graph construction.
2. Remove segments already in OSM ("conflation and cutting").
3. Connect to existing roads.
4. Filter with a confidence classifier.
5. Assign class: predicted (MS) or by humans from neighbours (Meta).

The academic literature offers buffer/angle matching, Hausdorff (unstable for short features) and turning-function distances, and optimisation or HMM-based network matching. We will need to choose and empirically tune thresholds ourselves.

### Cited Findings
- **MS pipeline order.** Segmentation, then geometry generation (post-processing, thinning, connectivity improvement, graph construction, shape finalisation, stitching), then conflation and cutting against OSM, then a classifier that filters low-confidence roads and predicts road type. — [GEE catalog](https://gee-community-catalog.org/projects/msroads/index.md); [README](https://github.com/microsoft/RoadDetections)
- **Meta conflation.** It removes already-mapped roads, adds connections to existing roads, suggests tags, and never overwrites existing OSM geometry. — [OSM wiki: AI-Assisted Road Tracing](https://wiki.openstreetmap.org/wiki/AI-Assisted_Road_Tracing); [Meta AI blog](https://ai.meta.com/blog/mapping-roads-through-deep-learning-and-weakly-supervised-training/)
- **Post-conflation QC checklist (Meta reviewers).** Short unclassified ways, highways crossing waterways or buildings without bridge/tunnel tags, overlapping or unmerged ways, mismatches at tile/task boundaries, and wrong highway tags. — [OSM wiki: AI-Assisted Road Tracing](https://wiki.openstreetmap.org/wiki/AI-Assisted_Road_Tracing)
- **Buffer-based matching.** A common OSM road-matching approach buffers reference segments and picks the best candidate within the buffer by distance and angle. The paper compares segment-based and node-based matching of OSM to authority data. — [ICA Generalisation workshop 2014](https://kartographie.geo.tu-dresden.de/downloads/ica-gen/workshop2014/genemr2014_submission_4.pdf)
- **Hausdorff weakness.** Offset-based measures such as Hausdorff are unstable for short features. The authors propose combining a turning-function measure with point-offset distances. — [Map turning-function distance paper (NSF PAR)](https://par.nsf.gov/servlets/purl/10308762)
- **Network-level conflation.**
  - Node-arc optimisation models (2024). — [NSF PAR 10525066](https://par.nsf.gov/servlets/purl/10525066)
  - HMM map-matching for conflating LRS road maps to OSM (2025). — [arXiv 2507.13939](https://www.arxiv.org/abs/2507.13939)
  - A knowledge-graph-based automated map conflation framework, KRAFT (2025). — [arXiv 2509.04684](https://arxiv.org/pdf/2509.04684)
- **Road class for new segments in Nepal.** The OSM Nepal guideline for rural and mountain vehicular roads says:
  - `highway=unclassified` is "usually the best choice", and `tertiary` suits longer roads serving several villages.
  - `highway=track` is mainly for agricultural roads.
  - `highway=road` ("unverified satellite-traced") is a temporary tag, not appropriate when data are needed short-term.
  - Add `surface=unpaved` and `ford=yes` at river crossings.
  - National highways are trunk/primary/secondary with `ref=NHxx`.
  - DoR manages the Strategic Road Network (NH + feeder roads). DoLIDAR manages the Local Road Network (district + urban roads).
  - — [OSM wiki: Nepal/Roads](https://wiki.openstreetmap.org/wiki/Nepal/Roads)

### Inferences
These are proposed pipeline rules for our merge. They are not sourced parameters.

**Matching (drop model segments already in OSM)**
- Skeletonise or vectorise the probability map, then split model lines into short pieces (e.g. 20–50 m).
- Drop a piece when it lies within a buffer of OSM (on the order of 1–3 S2 pixels, i.e. 10–30 m, to absorb S2 misregistration and OSM offset) *and* its bearing is within ~20–30° of the OSM line.
- Use buffer+angle on pieces, not Hausdorff on whole lines, because of the short-feature instability.
- Tune the buffer on districts where OSM is believed complete, such as Kaski. Choose the value that minimises "new" detections there, since those are likely all false positives or offsets.

**Connecting to the network**
- Snap dangling ends of new segments to the nearest OSM node or edge within a gap tolerance (e.g. ≤50–100 m), as Meta "adds connections".
- Keep isolated components only above a minimum length, and flag them, e.g. `connected=0/1`.
- Remove tiny spurs left over from skeletonisation.

**Confidence**
- Per segment: mean or median probability along the line, length, and component connectivity. Optionally, agreement with an independent source such as MS roads where available.
- Analogue of MS's final classifier: a simple filter (logistic regression or GBM) on these features, trained on a human-labelled sample of candidate segments.

**Class**
- Default new rural roads to `highway=unclassified` or `highway=track` with `surface=unpaved`, following the Nepal guideline.
- Alternatively, tag `highway=road` to mark "unverified", accepting that the guideline discourages it.
- Record `source=model_s2_unetpp`, `prob_mean`, `s2_year` and `osm_match=0`.
- Never alter OSM geometry; carry `source=osm` plus OSM ID and highway tag through.

**Topology QC (adapting Meta's checklist)**
- Crossings with rivers (a major false-positive class: dry riverbeds), duplicates and overlaps, and seams at tile/block boundaries.
- Seams matter because our export is block-based.

### Gaps
- No published numeric conflation thresholds from MS or Meta.
- No study found that tunes conflation buffers specifically for 10 m-derived roads against OSM.
- No source found on automatic class assignment for ML roads, beyond "MS's classifier predicts road type" and "Meta uses human judgement".

## 5. Licensing and attribution: ODbL (OSM, MS roads, Overture) and Copernicus Sentinel terms

### Takeaway
Any merged database containing OSM roads, or MS roads, or using OSM to select or difference model roads, is very likely an ODbL Derivative Database. It must therefore be shared under ODbL with attribution ("© OpenStreetMap contributors"). Copernicus Sentinel-2 data are free, full and open, with attribution required: "Contains modified Copernicus Sentinel data [Year]". GRIP is CC0.

### Cited Findings
- **Licences of the other datasets.**
  - MS road detections: ODbL. — [README](https://github.com/microsoft/RoadDetections)
  - Overture transportation: ODbL, because it includes OSM. — [Overture docs](https://docs.overturemaps.org/guides/transportation/)
  - GRIP: CC0 on Zenodo. — [Zenodo](https://zenodo.org/records/6420961)
- **Derivative Database vs Produced Work.** OSMF guidance says a published result meant for extracting the original data is a database (Derivative Database); otherwise it is a Produced Work. Publishing a produced work still requires making the underlying database, or the alterations to it, available under ODbL §4.6. — [OSMF: Produced Work Guideline](https://osmfoundation.org/wiki/Community_Guidelines/Produced_Work_-_Guideline); [OSM wiki copy](https://wiki.openstreetmap.org/wiki/Open_Data_License/Produced_Work_-_Guideline)
- **Collective and horizontal layers.** The Collective Database guideline (OSMF board, 2016-06-17) and the Horizontal Layers guideline define when combining OSM with other data does *not* trigger share-alike, e.g. separate layers combined only in a rendered product. — [OSMF Community Guidelines](https://osmfoundation.org/wiki/Community_Guidelines); [Horizontal Layers Guideline](https://wiki.openstreetmap.org/wiki/Open_Data_License/Horizontal_Layers_-_Guideline)
- **Spatial operations.** A 2019 legal-talk post states that existing guidelines suggest operations such as `ST_Difference()`/`ST_Intersection()` with OSM yield Derivative Databases subject to share-alike. This is mailing-list opinion, not binding. — [OSM legal-talk, Dec 2019](https://lists.openstreetmap.org/pipermail/legal-talk/2019-December/008829.html)
- **Copernicus Sentinel terms.**
  - EU law (Reg. 377/2014; Delegated Reg. 1159/2013) grants "free, full and open access" with no warranty, allowing reproduction, distribution, communication to the public, and adaptation.
  - Distributors must inform recipients of the source: "Copernicus Sentinel data [Year]", or for adapted data "Contains modified Copernicus Sentinel data [Year]".
  - — [Copernicus Sentinel data licence](https://ads.atmosphere.copernicus.eu/licences/ec-sentinel); [Sentinel Data Legal Notice](https://sentinel.esa.int/documents/247904/690755/Sentinel_Data_Legal_Notice)
  - A USGS store page labels Sentinel-2 as "Public Domain". This conflicts with the official notice, which requires attribution. — [search result summary of USGS page](https://usgsstore@usgs.gov/media/files/sentinel-2-terms-and-conditions)

### Inferences
- **The merged shapefile is ODbL.** It contains OSM roads, and its "model-added" layer was produced by differencing against OSM.
  - Release it under ODbL with "© OpenStreetMap contributors" and "Contains modified Copernicus Sentinel data 20XX" attribution.
  - If MS roads are used for confidence or validation, add Microsoft attribution.
- **Raw probability rasters can carry a more permissive licence,** provided they are produced without OSM: model inference on S2 only. The catch is that OSM was used as training labels.
  - Whether a model trained on OSM labels makes its outputs derivative is legally unsettled. I found no OSMF guideline on ML training in this pass.
  - The conservative choice is ODbL for everything vector, while noting that the user's HF repo is private for now (per project memory).
- **Uploading model roads into OSM itself** would fall under the OSM Import/Automated Edits guidelines and require community consultation (talk-np). Meta's experience shows that bypassing this causes reverts.

### Gaps
- I did not retrieve an OSMF statement on whether ML models trained on OSM labels, or their predictions, are Derivative Databases.
- Not legal advice. The community guidelines are non-binding.

## 6. Reported precision of newly added roads and how it was measured

### Takeaway
The only explicit precision number for "roads missing from OSM" is Microsoft's ≥95%, re-measured after a final classifier, with an undisclosed method and sample. Meta relied on 100% human acceptance in RapiD and published only IoU (0.355). Academic ground-truth studies (Engert et al.) measure recall of OSM, not precision of ML additions. Our pipeline will need its own stratified human-review protocol.

### Cited Findings
- **Microsoft.** Missing-OSM roads were passed through a final classifier, then "precision was remeasured and confirmed at 95%" before release. The blog does not mention human review; the README says "after conflation, cutting, filtering and QC, 95% precision". Raw model precision was lower: pixel 85.24%, APLS 87.53%. — [Bing blog](https://blogs.bing.com/maps/2022-12/Bing-Maps-is-bringing-new-roads); [README](https://github.com/microsoft/RoadDetections)
- **Meta.**
  - Only mapper-accepted features are uploaded. The published metric is mean IoU of 0.355 (vs 0.218 for the DeepGlobe-trained model) on test cities including Las Vegas, Paris and Shanghai. No precision or recall figures.
  - Accuracy was high in Thailand but "dropped sharply elsewhere" before global OSM-based training. Expert-corrected outputs were fed back as training data.
  - — [Meta AI blog](https://ai.meta.com/blog/mapping-roads-through-deep-learning-and-weakly-supervised-training/); [OSM wiki: AI-Assisted Road Tracing](https://wiki.openstreetmap.org/wiki/AI-Assisted_Road_Tracing)
- **Completeness measurement (Barrington-Leigh & Millard-Ball 2017).** Human visual counting of missing edges at 8,370 random points against imagery, with multilevel regression for country estimates. This is a reusable protocol for estimating recall of OSM. — [PLOS ONE](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0180698)
- **Engert et al. 2024.** Human volunteers digitised all roads in 1.42M 1-km² plots to establish true road length and compared it with OSM and GRIP (3.0–6.6× more roads). — [Nature](https://www.nature.com/articles/s41586-024-07303-5.pdf)

### Inferences
**Review protocol for added roads (adapting MS's and Barrington-Leigh's protocols)**
- Draw a random, stratified sample of *model-only* segments, stratified by district type (OSM-rich vs sparse), confidence bin and length bin.
- Have reviewers label each segment against high-resolution imagery (Esri/Maxar/Bing basemaps) as road, track/path, or false positive (riverbed, terrace edge, canal, landslide scar).
- Report:
  - **Precision of additions by confidence bin.** Choose the release threshold that achieves the target, e.g. ≥90%, a realistic goal at 10 m vs MS's 95% at 1 m.
  - **Length-weighted precision,** not just count-weighted.
- Separately estimate recall using random 1-km² plots in a few hold-out districts, following Engert et al. or Barrington-Leigh & Millard-Ball. This connects to the project's practice of asking about hold-out districts before training.

**Reporting conventions (from project memory)**
- Report precision with uncertainty: binomial CI from the sample size.
- Follow the project's verdict rule (a "better" claim only when the difference exceeds the seed std on both splits) when comparing model variants.

### Gaps
- How Microsoft measured its 95% (human vs automated, sample size, regions) is undisclosed.
- No published precision for ML-added roads in Nepal, South Asia or mountainous terrain specifically.
- No public precision figures for MapWithAI suggestions before human review, i.e. what fraction mappers rejected.
