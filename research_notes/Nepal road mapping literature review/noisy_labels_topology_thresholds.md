# Learning road segmentation from incomplete/noisy OSM labels: omission noise, topology losses, thresholds, and evaluation against incomplete references

Scope note: the notes cover (a) omission-noise / PU training, (b) topology losses and graph post-processing at coarse resolution, (c) threshold choice and calibration, (d) evaluation against incomplete references. Each section ends with inferences tied to our findings: clDice gave no gain; 124/130 runs picked threshold 0.7 (the top of the grid); predicted road length is 2–4x OSM; val F1 < test F1 in 35/130 runs.
Provenance tags: **[read]** means the primary text was read in this session (PDF/HTML). **[snippet]** means the claim comes from a search-result abstract or summary only. **[known, not re-verified]** means a standard reference cited from background knowledge with its canonical URL. Its URL and general claim are reliable, but no numbers from it are quoted here.

---

## (a) Training with omission noise / positive-unlabeled labels

### Takeaway
Treating "not in OSM" as "not road" is the main failure mode. The best-supported fixes are cheap loss-level changes: (1) an asymmetric noise model in the loss, as in Mnih & Hinton, which doubled to 2.5x recall at 0.9 precision; (2) soft-bootstrapped losses, as in Henry et al., which recovered full performance when half of each image's labels were deleted, where plain BCE collapsed to 0 IoU; (3) restricting or down-weighting the loss on negatives far from mapped roads. PU learning and self-training are principled extensions. We found no evidence specific to 10 m roads for them.

### Cited Findings
**Classic omission-noise loss: Mnih & Hinton (2012) [read]**
- Mnih, V. & Hinton, G. E. "Learning to Label Aerial Images from Noisy Data," ICML 2012. The paper names two noise types: *omission noise*, where an object present in the image is missing from the map, and *registration noise*, where the map is misaligned. They state that a classifier trained on omission-noisy data "will be penalized for correctly predicting the value of 1 for pixels affected by omission noise. This will cause a classifier to be less confident and potentially increase the false negative rate." — [Mnih & Hinton 2012](https://www.cs.toronto.edu/~vmnih/docs/noisy_maps.pdf)
- Their asymmetric Bernoulli noise (ABN) model uses θ0 = p(observed=1 | true=0) and θ1 = p(observed=0 | true=1), with θ0 ≪ θ1. They used **θ0 = 0.001, θ1 = 0.05**. The gradient becomes p(m=1 | m̃, s) − m̂ instead of m̃ − m̂, so "the neural network gets penalized less for making a confident but incorrect prediction." — [Mnih & Hinton 2012](https://www.cs.toronto.edu/~vmnih/docs/noisy_maps.pdf)
- A translational variant (TABN) adds local label shifts up to t_max pixels, with θt = p(no shift) = 0.85. — [Mnih & Hinton 2012](https://www.cs.toronto.edu/~vmnih/docs/noisy_maps.pdf)
- Results, 1.2 m imagery, URBAN1 (48 km² test) and URBAN2 (~250 km² train, centerlines often >5 m off):
  - Trained on URBAN1, ABN gave "a clear improvement in both precision and recall." Networks trained with ABN "tend to be much more confident in their predictions."
  - Trained on poorly registered URBAN2, the noise-free model reached recall ≈0.3 at precision 0.9. ABN doubled that, and TABN reached ≈0.75 (2.5x). A post-processing net trained on TABN outputs reached 0.8 recall at 0.9 precision. — [Mnih & Hinton 2012](https://www.cs.toronto.edu/~vmnih/docs/noisy_maps.pdf)
- Caveat from the same paper: on a poorly registered test set, ABN lost to the baseline at low recall. "The noise model allows ABN … to make more confident predictions, which lowers precision on parts where the ground truth is misaligned." In other words, a noise-robust model can look worse when scored against a noisy reference. — [Mnih & Hinton 2012](https://www.cs.toronto.edu/~vmnih/docs/noisy_maps.pdf)

**Bootstrapped losses: Henry, Fraundorfer & Vig (ICPR 2020) [read]**
- "Aerial Road Segmentation in the Presence of Topological Label Noise." The authors train Dense-U-Net-121 on Massachusetts (MA) and DeepGlobe (DG) and compare BCE, Dice, IoU, Hard/Soft-Bootstrapped BCE, and a new Soft-Bootstrapped Dice (DICE SB) with β = 0.7. The bootstrapped target mixes the label with the model's own prediction (β·y + (1−β)·p̂), following Reed et al. — [Henry et al. 2020](https://elib.dlr.de/136343/1/Henry_et_al_Aerial_Road_Segmentation_Topological_Label_Noise.pdf)
- On the real (noisy) benchmarks the gains were small: +1.14% IoU on MA and +0.86% on DG for DICE SB. The authors attribute this to the test sets "also [being] noisy." — [Henry et al. 2020](https://elib.dlr.de/136343/1/Henry_et_al_Aerial_Road_Segmentation_Topological_Label_Noise.pdf)
- Synthetic omission (Table III, IoU on MA / DG):
  - No noise, BCE: 57.12 / 65.13.
  - Ablation1 (several small regions deleted): BCE 56.09 / 65.47; DICE SB 57.67 / 67.04.
  - **Ablation2 (half of each image's labels deleted): BCE 0.00 / 0.03 ("training fails"); BCE SB 38.34 / 45.90; DICE SB 57.11 / 64.41**, which matches the clean-label models.
  - Shift4 (whole image shifted 7 px): BCE 4.18 / 34.28; DICE SB 23.24 / 42.58.
  - Small random shifts plus noise-aware loss improved DG from 65.13 to 68.03, which the authors suggest is a form of augmentation. — [Henry et al. 2020](https://elib.dlr.de/136343/1/Henry_et_al_Aerial_Road_Segmentation_Topological_Label_Noise.pdf)
- They also note that fixed-width rasterisation of variable-width roads is itself a noise source ("over-simplification of the labels when … variable-thickness objects are annotated with fixed-thickness lines"). — [Henry et al. 2020](https://elib.dlr.de/136343/1/Henry_et_al_Aerial_Road_Segmentation_Topological_Label_Noise.pdf)

**Loss masking / local supervision (recent, remote sensing)**
- Positive-Guided Local Supervision (Remote Sensing, 2026) restricts the loss to patches around reliably labeled road pixels. The authors argue that map-derived labels contain "missing road segments, coordinate offsets, and inaccurate road widths" and that global losses treat all pixels uniformly. **[snippet]** — [MDPI Remote Sensing 18(10):1589](https://www.mdpi.com/2072-4292/18/10/1589)
- Object-centric patch sampling for "false-negative supervision" (Remote Sensing, 2026) is motivated by unlabeled objects being "implicitly treated as negative examples during training." **[snippet]** — [MDPI Remote Sensing 18(16):2844](https://www.mdpi.com/2072-4292/18/16/2844)

**OSM as weak labels at scale / at Sentinel-2 resolution**
- Kaiser et al. (2017) showed that CNNs trained on OSM-derived labels for buildings and roads perform well despite the noise. This is cited by Sentinel-2 road work as a reason to use OSM labels. **[snippet via citing paper]** — [ISPRS Annals 2021, fine-grained road maps from Sentinel-2](https://isprs-annals.copernicus.org/articles/V-3-2021/9/2021/isprs-annals-V-3-2021-9-2021.pdf); original: [Kaiser et al., TGRS 2017, arXiv:1707.06879](https://arxiv.org/abs/1707.06879) **[known, not re-verified]**
- Large-scale weakly supervised pretraining on OSM roads: accuracy rises with the amount of weak data and with road density in training areas. **[snippet]** — [Semantic Scholar: Large-scale Weakly Supervised Learning for Road Extraction](https://www.semanticscholar.org/paper/Large-scale-Weakly-Supervised-Learning-for-Road-Meng-Di/64b0240f33ab22f2e511885362d9156627085d89)
- Sentinel-2 OSM-trained road detection: large and medium roads are detected reliably, narrow and unpaved roads are not. **[snippet]** — [Remote Sensing 13:3135](https://mdpi-res.com/d_attachment/remotesensing/remotesensing-13-03135/article_deploy/remotesensing-13-03135-v2.pdf?version=1628593007)
- Time-series road detection in low-resolution imagery: a U-Net variant extracts "hardly visible" roads with higher precision than a U-Net, "but also finds roads where no labels exist." **[snippet]** — [arXiv:1912.05026](https://arxiv.org/html/1912.05026)

**Evidence that remote-area OSM omission is large (sets the size of the "false negative" problem)**
- Engert et al., "Ghost roads and the destruction of Asia-Pacific tropical forests," Nature 629 (2024). Volunteers hand-mapped roads from high-resolution imagery (~7,000 hours) and found 1.37 million km of roads in the sample plots. "Ghost roads," meaning roads missing from OSM and GRIP, were **3–6.6x the length of all mapped roads**. A publisher correction exists (10.1038/s41586-024-07535-5); I did not check it. **[snippet]** — [Nature](https://www.nature.com/articles/s41586-024-07303-5.pdf); [Univ. Sydney release](https://www.sydney.edu.au/news-opinion/news/2024/04/16/ghost-roads-south-east-asia-speed-deforestation-indonesia.html)
- Sloan et al. (2024), *Remote Sensing* 16(5):839, ~5 m effective imagery in PNG, Indonesia and Malaysia, hand-labelled (not OSM):
  - Road-class F1 was 72% (U-Net) to 81% (ResNet-34). No post-processing was applied.
  - They cite Engert et al.: visually digitised roads were ~3x the OSM length.
  - ResNet models produced "more broken or thin road predictions," which the authors say partly explains their higher F1. Pixel F1 can reward fragmented output. **[read]** — [Sloan et al. 2024](https://mdpi.com/2072-4292/16/5/839)
- Laurance (press quote): road-mapping studies "regularly find up to 13 times more road length than reported in government or road databases." **[snippet]**, opinion — [JCU media release](https://www.jcu.edu.au/news/releases/2024/march/ai-reveals-secret-roads-endangering-the-worlds-rainforests)

**General noisy-label / PU methods (background)**
- PU learning under "selected completely at random" (SCAR): a classifier trained on labeled vs unlabeled data estimates p(s=1|x) = c·p(y=1|x), where c is the label frequency. It ranks examples correctly but is miscalibrated by the constant c. — [Elkan & Noto, KDD 2008](https://cseweb.ucsd.edu/~elkan/posonly.pdf) **[known, not re-verified]**
- Non-negative PU risk (nnPU) corrects the unlabeled-as-negative risk using a class prior π and clips the negative risk to prevent overfitting with flexible models. — [Kiryo et al., NeurIPS 2017, arXiv:1703.00593](https://arxiv.org/abs/1703.00593) **[known, not re-verified]**
- PU survey covering SCAR vs SAR (selected-at-random) assumptions. SAR is the relevant case for OSM, where labeling depends on road class and region. — [Bekker & Davis 2020, arXiv:1811.04820](https://arxiv.org/abs/1811.04820) **[known, not re-verified]**
- Co-teaching: two networks each pick small-loss samples for the other. — [Han et al., NeurIPS 2018, arXiv:1804.06872](https://arxiv.org/abs/1804.06872) **[known, not re-verified]**. Bootstrapping: [Reed et al. 2014, arXiv:1412.6596](https://arxiv.org/abs/1412.6596) (used by Henry et al.).
- In PU cell detection, unlabeled and labeled samples come from the same images, which biases the standard PU estimates. The same issue applies to dense segmentation. **[snippet]** — [arXiv:2302.08050](https://arxiv.org/pdf/2302.08050)

### Inferences
- Our setting is SAR, not SCAR. OSM omission in Bajhang is concentrated on tracks, unpaved and new roads in remote valleys, so a single θ1 or label frequency c underestimates omission for minor roads. Options: per-district θ1, or a per-pixel weight that grows with distance from mapped roads. Mnih & Hinton's θ1 = 0.05 suits urban 1.2 m data. Engert's 3–6.6x figure implies that in remote Asia-Pacific forests OSM holds ~13–25% of true road length (1/(1+3) to 1/(1+6.6)), i.e. θ1 ≈ 0.75–0.87. **This value is our derivation, not from the paper, and Engert covers forests, not Himalayan hills.**
- Cheapest experiments, ranked:
  1. ABN loss: replace the BCE target with the posterior under θ0/θ1. One line of code.
  2. Soft-bootstrapped Dice/BCE with β ≈ 0.7.
  3. Negative-loss masking: ignore or down-weight negatives within N px of high-confidence predictions, or in tiles whose OSM density is far below a settlement/DEM-based expectation.
  4. Self-training: pseudo-label high-confidence predictions in hold-out districts, with a manual audit gate.
- The Henry et al. Ablation2 result (BCE collapses when half the positives are missing; DICE SB recovers) is the closest controlled analogue to remote Nepal. Run the same test ourselves: delete 50% of OSM roads in a well-mapped district, then measure recovery of the deleted roads per loss. This gives a clean benchmark that does not depend on incomplete references.

### Gaps
- I found no paper that applies PU learning (nnPU and similar) specifically to road segmentation from OSM at 10 m. The closest are the remote-sensing PU dissertation ([UOregon](https://scholarsbank.uoregon.edu/xmlui/handle/1794/27649)) and hyperspectral PU ([arXiv:2308.15081](https://arxiv.org/pdf/2308.15081)), both **[snippet]**.
- No direct study of label width (1 vs 3 vs 5 px) for 10 m roads was found in this session.
- I could not read the full Engert text (Nature returned 503), so per-country ratios and the correction are unverified.

---

## (b) Topology/connectivity losses and graph post-processing at coarse resolution

### Takeaway
clDice's published road gains are modest and come from 1 m imagery (Massachusetts). In our regime, roads 1–3 px wide on 3 px labels, the soft skeleton of a label is roughly the label itself, so clDice adds little beyond Dice. Its "topology precision" term also penalises predicted road skeleton that OSM lacks, which reinforces the omission noise. Topology is better handled by recall-oriented skeleton losses, orientation/connectivity auxiliary tasks, or explicit graph post-processing (gap bridging, vectorisation, length filters), the route the Sentinel-2 Amazon road map took.

### Cited Findings
**clDice (Shit et al., CVPR 2021) [read]**
- "clDice – A Novel Topology-Preserving Loss Function for Tubular Structure Segmentation," CVPR 2021, arXiv:2003.07311. Massachusetts Roads, Table 1:
  - U-Net, soft-Dice: Dice 76.23, clDice 86.83, β0 error 0.491, β1 error 1.256.
  - U-Net, soft-clDice α=0.5: Dice 76.45, clDice 88.17, β0 0.375, β1 0.953.
  - FCN: Dice rises 64.84 → 65.77–67.42 depending on α. Topology metrics improve more than Dice; topology metrics were computed on 64×64 patches. — [clDice arXiv v7](https://arxiv.org/html/2003.07311v7)
- The number of soft-skeleton iterations k "has to be greater than or equal to the maximum observed radius." They used k = 5–25. α is dataset-specific and must be tuned. Gains were smallest on some datasets, and the soft skeleton is an approximation. — [clDice arXiv v7](https://arxiv.org/html/2003.07311v7)
- Reported weaknesses from later work:
  - clDice "still favors thicker vessels over thinner vessels." A 1–2 px centreline offset is harmless for structures over 4 px wide but sharply lowers clDice for structures a few px wide. **[snippet]** — [Smooth clDice tech report (EPITA 2025)](https://www.lrde.epita.fr/dload-new/techreps/2025-01-14.techrep.oscar-morand.pdf)
  - clDice inherits Dice's "lack of robustness with respect to noisy annotations." **[snippet]** — [CLGeoDice (ACM)](https://dl.acm.org/doi/full/10.1145/3795892.3795903); [Annotator variability, arXiv:2508.10797](https://arxiv.org/pdf/2508.10797)
- Skeleton Recall Loss (Kirchhoff et al., ECCV 2024) uses only the recall side of a tubed skeleton, at lower compute. It reportedly beats clDice on most of five thin-structure datasets, and its authors note clDice is costly for multi-class use. **[snippet]**; the PDF exceeded the fetch size limit — [ECCV 2024 PDF](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/09904.pdf)
- Centerline cross-entropy loss (MICCAI 2024) reports gains in both DSC and clDice. **[snippet]** — [MICCAI 2024](https://papers.miccai.org/miccai-2024/paper/1081_paper.pdf)

**Other topology-aware training (background)**
- Orientation plus segmentation joint learning, with a connectivity-refinement stage trained on corrupted inputs (SpaceNet, DeepGlobe; APLS reported). — [Batra et al., CVPR 2019](https://openaccess.thecvf.com/content_CVPR_2019/papers/Batra_Improved_Road_Connectivity_by_Joint_Learning_of_Orientation_and_Segmentation_CVPR_2019_paper.pdf) **[known, not re-verified; fetch blocked (403), no numbers quoted]**
- Persistent-homology (Betti) loss. — [Hu et al., NeurIPS 2019, arXiv:1906.05404](https://arxiv.org/abs/1906.05404). Perceptual/topology loss for delineation. — [Mosinska et al., CVPR 2018, arXiv:1712.02190](https://arxiv.org/abs/1712.02190) **[known, not re-verified]**
- Mnih & Hinton's post-processing net, trained on base-model predictions, "tends to fill in short gaps in the predicted road network as well as remove spurious bits of road." It added recall at fixed precision (TABN 0.75 → TABN-P 0.8 at precision 0.9). **[read]** — [Mnih & Hinton 2012](https://www.cs.toronto.edu/~vmnih/docs/noisy_maps.pdf)

**Graph post-processing at 10 m (Sentinel-2 Amazon roads, Botelho et al. 2022) [read]**
- *Remote Sensing* 14(15):3625. U-Net on Sentinel-2 10 m, with labels from a Landsat-based hand-digitised Amazon Road Dataset that has known omissions. Soft Dice loss replaced cross-entropy; LeakyReLU; dropout 0.3. — [Botelho et al. 2022](https://www.mdpi.com/2072-4292/14/15/3625/html)
- Post-AI pipeline:
  1. **Probability threshold 0.2**, set empirically.
  2. Water mask with a 200 m buffer to remove river false positives.
  3. Morphological closing with a **rotated 10×1 px line element** to bridge gaps; line snapping for gaps under 100 m.
  4. Skeletonise, then vectorise (GRASS).
  5. Delete segments **under 1 km**, segments on chip borders or within 100 m of scene edges, and segments in areas with **under 10 km of road per 100 km²**. — [Botelho et al. 2022](https://www.mdpi.com/2072-4292/14/15/3625/html)
- Accuracy: test pixel P 71.7%, R 65.6%, F1 68.4%; validation P 72.2%, R 61.1%, F1 65.5%. The authors say accuracy "is underestimated" because the reference lacks roads the model detects, but they give no audit numbers. The map totals 3.46 million km (2020), against a 534,000 km reference for a ~22% smaller area. The two are not directly comparable. — [Botelho et al. 2022](https://www.mdpi.com/2072-4292/14/15/3625/html); [Imazon summary](https://imazon.org.br/artigos/mapping-roads-in-the-brazilian-amazon-with-artificial-intelligence-and-sentinel-2)
- Remaining failures: fragmented and disconnected segments that need human editing, roads under vegetation, and roads spectrally similar to pasture or bare soil. — [Botelho et al. 2022](https://www.mdpi.com/2072-4292/14/15/3625/html)

**Graph extraction and metrics (background)**
- APLS (Average Path Length Similarity), the SpaceNet road metric, compares shortest-path lengths between node pairs in the proposal and reference graphs. — [Van Etten et al. 2018, arXiv:1807.01232](https://arxiv.org/abs/1807.01232) **[known, not re-verified]**
- Graph-native extractors: Sat2Graph (graph-tensor encoding), [He et al., ECCV 2020, arXiv:2007.09547](https://arxiv.org/abs/2007.09547); RNGDet (transformer graph detection), [Xu et al. 2022, arXiv:2202.07824](https://arxiv.org/abs/2202.07824). Both are designed for sub-metre imagery. **[known, not re-verified]**

### Inferences
- **Why clDice did not help us.**
  1. At 10 m with 3 px labels, the skeleton of a label is a 1 px line inside a 3 px band, so clDice's Tsens term ≈ recall of labelled centrelines, which Dice already rewards.
  2. Its Tprec term (predicted skeleton inside the label mask) explicitly **penalises skeletons of unmapped real roads**, so under omission noise it pushes against gap-filling.
  3. The published road gain is small even on clean 1 m data (+0.2 Dice for U-Net), and the gain is in topology metrics that we did not measure.
  4. Weight 1.0 is above the α range tuned in the paper (0.1–0.5).

  If we retry, use a recall-only skeleton loss (Skeleton Recall), or clDice with the Tprec term masked to near-OSM areas. Evaluate with a topology metric (APLS or connected-component counts), not pixel F1.
- **Topology at 10 m is likely won in post-processing.** Botelho's line closing, skeletonising, length and density filters are directly portable. Add DEM and slope constraints for Nepal. A minimum segment length and dangling-spur pruning should raise added-road precision, which is our goal metric.
- Orientation-auxiliary training (Batra) is plausible at 10 m because orientation is defined along a 1 px line. We found no evidence at 10–30 m.

### Gaps
- I found no paper that evaluates clDice, Betti, or orientation losses on 10–30 m imagery where roads are 1–3 px wide. This remains an open question.
- I did not obtain APLS or IoU numbers for Batra et al. 2019 (fetch blocked) or Skeleton Recall (PDF too large).

---

## (c) Choosing thresholds and calibrating probabilities

### Takeaway
When the evaluation reference is incomplete, the threshold that maximises F1 against OSM is biased **upward**: every true but unmapped road scores as a false positive, so suppressing low-confidence (often unmapped) roads raises measured precision. Our 124/130 choices of 0.7 most likely reflect this, plus the grid cap; the true optimum may lie above 0.7. Thresholds should be chosen against a precision target estimated from an audited sample, not against OSM F1.

### Cited Findings
- Omission noise in training makes the classifier "less confident and potentially increase[s] the false negative rate." A noise-aware loss makes it "much more confident." Training-label noise therefore shifts the whole score distribution, and with it the operating threshold. — [Mnih & Hinton 2012](https://www.cs.toronto.edu/~vmnih/docs/noisy_maps.pdf) **[read]**
- Under SCAR, unlabeled-as-negative training yields scores scaled by the label frequency c (p(s=1|x) = c·p(y=1|x)). Ranking is preserved, but the calibrated true-class threshold is 0.5·c on the learned score. — [Elkan & Noto 2008](https://cseweb.ucsd.edu/~elkan/posonly.pdf) **[known, not re-verified]**
- The Sentinel-2 Amazon road model (soft Dice loss, labels with omissions) used a **0.2** threshold. A lower threshold plus downstream geometric filtering was preferred to a high threshold. — [Botelho et al. 2022](https://www.mdpi.com/2072-4292/14/15/3625/html) **[read]**
- Against a poorly registered or incomplete test reference, the more confident noise-robust model looked worse at low recall. Measured precision depends on reference quality. — [Mnih & Hinton 2012](https://www.cs.toronto.edu/~vmnih/docs/noisy_maps.pdf) **[read]**
- Modern deep nets are often miscalibrated. Temperature scaling on held-out data is the standard post-hoc fix. — [Guo et al., ICML 2017, arXiv:1706.04599](https://arxiv.org/abs/1706.04599) **[known, not re-verified]**

### Inferences
- **Two forces act in opposite directions in our setup.** Training omission (SCAR-like) **lowers** scores on true roads, which by itself favours a lower threshold against the true map. Evaluating against an incomplete OSM test reference **raises** the threshold that maximises measured F1, because predictions on unmapped roads cost precision but recover no recall. Our runs chose the highest threshold, so the evaluation bias dominates. It is also partly an artefact: an optimum at the grid edge means the grid is clipped. Extend it to 0.9 and report the full PR curve.
- Dice-type losses produce sharply bimodal outputs, so the 0.3–0.7 range may change predictions very little. Check the score histogram. If most mass sits near 0 and 1, the "threshold choice" is mostly noise. Botelho's 0.2 with soft Dice is consistent with this. *(The bimodality claim is common practitioner knowledge, not verified in a source this session.)*
- **Recommended procedure:**
  1. Calibrate with temperature scaling on a hold-out district, against audited labels rather than OSM.
  2. Choose the threshold that meets a target **added-road precision**, e.g. ≥0.8, estimated by auditing a stratified sample of predicted-not-in-OSM segments at each candidate threshold.
  3. Apply thresholds at the segment level (mean probability along a vectorised segment, plus length) rather than per pixel. Pixel thresholds mainly trim road width, not road existence.
- Expect the per-district optimum to differ (SAR omission). Validating on tiles from the training district (val F1 < test F1 in 35/130 runs) carries the same reference bias. Use a separate district with an audited reference.

### Gaps
- I found no paper that directly shows "models pick high thresholds when negatives are contaminated" for segmentation. The argument above is derived from the PU and noisy-reference literature plus our own data.
- I found no published calibration study (ECE, reliability diagrams) for OSM-trained road segmenters.

---

## (d) Evaluating against incomplete references

### Takeaway
Use buffered length-based metrics (Wiedemann completeness/correctness/quality). Treat OSM-based correctness as a **lower bound** on precision and OSM-based completeness as recall on *mapped* road types only. Estimate true added-road precision with a **stratified random audit** of predicted segments missing from OSM, using design-based estimators with confidence intervals, and report the corrected figure. Synthetic-deletion tests, which remove known OSM roads and measure recovery, give a clean recall estimate.

### Cited Findings
- Mnih & Hinton follow "the standard evaluation protocol for road detection … precision/recall plots (Wiedemann et al., 1998)." They use a buffer: a predicted pixel is correct if a true road pixel lies within ρ pixels, and vice versa for recall. They used **ρ = 3 px** at 1.2 m. — [Mnih & Hinton 2012](https://www.cs.toronto.edu/~vmnih/docs/noisy_maps.pdf) **[read]**
- Henry et al. report Correctness, Completeness and Quality alongside IoU and F1. They found that loss improvements were hard to see "because the test sets are also noisy." They also identified a "blank area" problem in DeepGlobe: 13% of pixels sit in unannotated regions, but almost none fall in the official test set. — [Henry et al. 2020](https://elib.dlr.de/136343/1/Henry_et_al_Aerial_Road_Segmentation_Topological_Label_Noise.pdf) **[read]**
- Botelho et al. state that their accuracy (P 71.7%, R 65.6%) is underestimated because of reference omissions, but they did not recompute it with a corrected reference. This is a common gap in the literature. — [Botelho et al. 2022](https://www.mdpi.com/2072-4292/14/15/3625/html) **[read]**
- Engert et al. show the reference itself can miss 75–87% of road length in remote tropical regions (ghost roads 3–6.6x mapped length), so OSM-scored "false positives" may mostly be real roads. — [Nature 2024](https://www.nature.com/articles/s41586-024-07303-5.pdf) **[snippet]**
- Pixel F1 can reward broken or thin predictions. Sloan et al. attribute part of their ResNet F1 advantage to such outputs. — [Sloan et al. 2024](https://mdpi.com/2072-4292/16/5/839) **[read]**
- Good-practice accuracy assessment for maps uses stratified random sampling and stratum-weighted estimators of user's accuracy (precision) and producer's accuracy (recall), with confidence intervals. — [Olofsson et al. 2014, Remote Sensing of Environment 148:42–57](https://doi.org/10.1016/j.rse.2014.02.015) **[known, not re-verified]**
- Wiedemann completeness = matched reference length / total reference length; correctness = matched extracted length / total extracted length; quality = matched / (extracted + unmatched reference), all within a buffer. — Wiedemann, Heipke, Mayer & Jamet 1998, "Empirical evaluation of automatically extracted road axes" (in *Empirical Evaluation Techniques in Computer Vision*, IEEE CS Press). Cited as the standard by [Mnih & Hinton 2012](https://www.cs.toronto.edu/~vmnih/docs/noisy_maps.pdf).
- APLS and TOPO measure graph connectivity rather than pixel overlap. — [Van Etten et al. 2018](https://arxiv.org/abs/1807.01232) **[known, not re-verified]**

### Inferences
- **Precision estimator for gap-fill output.**
  - Split the predicted road length L into L_match (within a buffer of OSM) and L_new (not in OSM).
  - Audit a stratified random sample of L_new segments against high-resolution imagery. Strata: probability bin × segment length × district × slope.
  - Estimate p_new, the fraction of L_new that is real road.
  - True precision ≈ (L_match·p_match + L_new·p_new) / L, where p_match ≈ 1 or is spot-checked.
  - For gap-filling, report p_new itself: it is the precision of *added* roads.
  - Note: ~100–200 audited segments per stratum give roughly ±7–10 pp 95% confidence intervals for a proportion near 0.5. This is standard binomial arithmetic, not taken from a cited source.
- **Recall estimator without a complete reference.** In well-mapped districts, delete a random 30–50% of OSM roads from the *training* labels (or use held-out OSM), then measure buffered completeness on the deleted set only. This mirrors Henry et al.'s Ablation experiments and gives a recall estimate on mapped road types without unmapped-road confounding.
- **Reconciling "2–4x OSM length."** Engert reports ghost roads at 3–6.6x OSM length in comparable remote terrain, so a 2–4x prediction is plausible and not automatically over-prediction. Only an audit can tell. Expect a mixture: real tracks and footpaths (decide whether footpaths count), river banks and terrace edges, and field boundaries.
- **Val/test inconsistency.** Val F1 < test F1 in 35/130 runs fits metrics dominated by how complete each split's reference is. Rank models on an audited hold-out district, or on the synthetic-deletion recall plus audited precision. Report buffered length metrics (ρ = 1–2 px at 10 m) and a connectivity metric alongside pixel F1.

### Gaps
- I found no published OSM-road study that reports audit-corrected precision with sampling confidence intervals. Botelho and Sloan only assert underestimation, so this procedure would be a contribution.
- I could not verify Wiedemann 1998 or Olofsson 2014 text directly in this session. The definitions are standard.
- I found no study on buffer size choice at 10 m. We infer ρ = 1–2 px (10–20 m) because OSM positional error in remote areas is often of this order, but this is not sourced.
