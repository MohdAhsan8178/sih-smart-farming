# Dataset Provenance Specification

orig_folder is the provenance key. One folder = one capture source. Do not mix sources into a single subfolder.

---

## 1. Provenance Mapping

| orig_folder | Provenance & Device Characteristics |
| :--- | :--- |
| `hands` | WhatsApp-recompressed, 3120×4160, EXIF stripped |
| `feet_shoes`, `pavement`, `walls`, `soil_field`, `green_noncrop` | Field capture, Galaxy A52, 4624×3468 |
| `soil` | Public soil-type dataset (5 soil type subdirectories) |
| `sky` | Public dataset |

Rule: orig_folder is the provenance key. One folder = one capture source. Do not mix sources into a single subfolder.
Future web-sourced weed images will go into a separate `green_noncrop_web/` directory, never into `green_noncrop/`.

---

## 2. EXIF Orientation Findings

- **Smartphone Field Captures**: 1,063 of 1,154 newly shot images carry non-standard EXIF orientation tags (`Tag 6` rotate 90 CW, `Tag 8` rotate 270 CW, `Tag 3` rotate 180).
  - `feet_shoes`: 224 / 224 have EXIF (99 tag 6, 67 tag 8, 58 tag 3).
  - `pavement`: 253 / 253 have EXIF (250 tag 6, 3 tag 1).
  - `walls`: 114 / 114 have EXIF (114 tag 6).
  - `soil_field`: 284 / 284 have EXIF (279 tag 6, 5 tag 1).
  - `green_noncrop`: 214 / 214 have EXIF (194 tag 6, 20 tag 1).
- **WhatsApp Transfer**: `hands` contains 0 / 65 images with EXIF tags. WhatsApp strips metadata during compression and pre-rotates the pixel raster into vertical 3120×4160.

---

## 3. F2 Architectural Note: Dedup vs. Dataset Orientation Discrepancy

- `train/dedup.py:28` loads images using `PIL.Image.open()` without calling `PIL.ImageOps.exif_transpose()`. Consequently, perceptual hashing is calculated on the raw un-rotated camera buffer.
- `train/dataset.py:110` loads images using OpenCV (`cv2.imread()`), which parses EXIF metadata and applies orientation correction automatically.
- Images with orientation tags 6, 8, or 3 are perceptual-hashed in landscape but trained in portrait.
- dedup cannot detect rotation-differing duplicates (measured self-distance ~32 vs threshold 5). None were present in the September 2026 ingest. Not verified safe — verified absent.

---

## 4. D1 Class Imbalance Remediation & Prior Adjustment Interaction

- **Decision**: Sqrt-inverse-frequency class weighting is used in training loss:
  $$w_c = \sqrt{\frac{N_{\text{total}}}{N_{\text{classes}} \cdot N_c}}$$
  normalized such that $\text{mean}(w) = 1.0$.
- **Arithmetic & Dynamic Range (Manifest vs Training Split Provenance)**:
  - **Full Manifest (`splits/all_images.csv`, 30,039 images)**: Counts range from $N_{\text{max}} = 3,178$ (`rice__blast`) down to $N_{\text{min}} = 224$ (`wheat__healthy`), yielding a raw imbalance ratio of $\frac{3178}{224} = 14.1875 \approx 14.19:1$, with $\sqrt{14.1875} \approx 3.77:1$. This reflects total harvested inventory across all partitions.
  - **Training Partition (`splits/train.csv`, 16,526 images)**: Counts range from $N_{\text{max}} = 1,535$ (`rice__normal`) down to $N_{\text{min}} = 102$ (`wheat__brown_rust`), yielding a raw imbalance ratio of $\frac{1535}{102} = 15.0490 \approx 15.05:1$, with $\sqrt{15.0490} \approx 3.88:1$.
  - **Canonical Status**: Training loss weights $w_c = \sqrt{\frac{N_{\text{total}}}{N_{\text{classes}} \cdot N_c}}$ are canonically derived from `splits/train.csv` ($15.05:1$ raw, $3.88:1$ sqrt dynamic range). Loss weights must reflect the empirical batch sampling distribution encountered by the optimizer during gradient descent; computing loss weights against the full manifest would incorrectly contaminate training penalties with holdout proportions from validation, in-distribution test, and cross-domain test splits.
  - As noted in `core/rejection.py`, post-hoc logit prior adjustment parameters (`log_priors`, `tau_prior`) must be re-calibrated in Step 15 against the weighted model.

---

## 5. Open-Set vs. Outlier-Exposure Roles & Calibration Governance

Per `core/rejection.py:116-118` and `docs/ULTIMATE_IMPLEMENTATION_PLAN_1.md:442`, `openset_holdout/` (174 images carved from `not_crop`) cannot calibrate `TAU_ENERGY` because it represents outlier-exposure data, which is in-distribution for the trained model's rejection head. Both sets are preserved with strictly separated roles:

1. **`data/raw/openset/` (and `data/packaged_min/openset/`) [5,255 images]**:
   - **Role**: Fits `TAU_ENERGY` in Step 15 via `core.rejection.fit_energy_threshold(id_logits, openset_logits, CROP_COLS, tpr=0.95)`.
   - **Status**: True Out-of-Distribution (OOD). Categories are disjoint from the 29-class training taxonomy and disjoint from `not_crop`.
   - **Composition**:
     - 3,955 images are plant-disease-like (near-OOD): `hasan_openset` (584 files: sheath blight, leaf scald, narrow brown spot), `plantwild_unmatched_wheat` (799 files: head scab, loose smut, stem rust, black chaff), and `other_crop_diseases` (2,572 files: apple, tomato, bell pepper, blueberry, etc.).
     - 1,300 images are weeds (`broadleaf_weeds`).
     - 6 of the 7 categories originally declared in `splits/openset_categories.csv` (`brick`, `dtd_textures`, `farm_machinery`, `irrigation_pipe`, `plastic_mulch`, `straw_mulch`) remain empty placeholder directories.
   - **Known Limitation**: A threshold fitted predominantly on near-OOD (unseen crop diseases and weeds) may exhibit different rejection characteristics on far-OOD inputs (e.g. agricultural machinery, masonry, synthetic textures). Documented as an intentional calibration constraint; no additional image collection is to be conducted at this stage.

2. **`data/raw/openset_holdout/` (and `data/packaged_min/openset_holdout/`) [174 images]**:
   - **Role**: Evaluates `not_crop` outlier-exposure generalisation only.
   - **Constraint**: **Never used to fit a rejection threshold (`TAU_ENERGY`).**
   - **Categories**: Shares categories directly with training `not_crop` (`hands`: 10, `feet_shoes`: 34, `pavement`: 38, `walls`: 17, `soil`: 43, `green_noncrop`: 32).

---

## 6. V3 Cross-Dataset Audit, Duplicate Scrapes, and Source Provenance

During the V3 expansion audit across 72,395 image hashes, cross-dataset perceptual hash deduplication was conducted using **dhash** (difference hash, 64-bit) with a Hamming distance threshold $\le 4$ and a 2.0% class-level duplication rejection threshold. This revealed significant scraping, uncredited re-uploading, and cross-dataset contamination in several candidate datasets:

- **Philippines Rice Diseases (Source 3)**:
  - `bacterial_leaf_streak`: 98/99 (99.0%) dhash duplicates of `paddy_doctor` -> entire dataset rejected for all 29 taxonomy classes.
  - `sheath_rot`: 45/91 (49.5%) duplicates of `Bacterialblight` from existing datasets -> dropped from openset.
  - `narrow_brown_spot`: 46/98 (46.9%) duplicates, mostly `original_leaffolder` -> dropped from openset.
  - `sheath_blight`: 7/98 (7.1%) duplicates across multiple training classes -> dropped from openset.
  - *Clean near-OOD classes retained*: `bakanae` (100 images, 0 duplicates), `rice_false_smut` (99 images, 0 duplicates), `ragged_stunt_virus` (100 images, 0 duplicates) passed with 0% overlap and are routed strictly to `data/raw/openset/`.
- **Rice Mendeley (Source 1, Mendeley `hx6f852hw4/2`)**:
  - `Rice Hispa`: 186/215 (86.5%) duplicates of `rice_hasan` -> excluded from training pool (`rice__hispa` stays at 2 verified sources).
  - `Healthy Rice Leaf`: 125/157 (79.6%) duplicates of `rice_hasan` -> excluded from training pool.
  - *Genuine classes accepted*: `Bacterial Leaf Blight` (180 images, 100% clean), `Brown Spot` (266 images, 1 duplicate removed), `Leaf Blast` (300 images, 5 duplicates removed).
- **Kushagra Wheat (Source 7)**:
  - `Mildew`: 454 duplicates vs `plantwild` (139) and `wheat_small` (322) -> 690 clean images remain; capped at exactly 600 unique images (seed 42) into `wheat__powdery_mildew`.
- **BanglaRiceLeaf (Source 4)**:
  - Authentic, verified source collected at Bangladesh Rice Research Institute (BRRI), Gazipur.
  - Correct DOI: Harvard Dataverse `doi:10.7910/DVN/XAOBYW` (resolving Elsevier PII mismatch).
  - 0% duplication against all existing project images. Capped at 600 images/class (seed 42) across BLS, BLB, Leaf Blast, and Normal (500). Sheath Blight (416 clean) routed to openset.
- **SugarcaneLD-BD (Source 8)**:
  - RedRot: 222 images ingested (2 duplicates removed). Breaks single-source lock on `sugarcane__red_rot` (1 -> 2 sources).
  - Healthy: 194 images at 224×224 ingested. Weak third source; documented as low resolution, but adds genuine field capture diversity.
  - EyeSpot (71), RingSpot (83), RedLeafSpot (43) routed to openset.

- **Known Held-Out Deviation (`rice__blast`)**:
  - `rice__blast` holds out `dhan_shomadhan` (255 images) as the smallest available source. Although `dhan_shomadhan` contains field-background images, blast retains 4 diverse sources in training (`paddy_doctor`, `rice_sethy`, `banglariceleaf`, `rice_mendeley` totaling 3,238 train images). Documented as an intentional governance deviation/limitation of the held-out set for `rice__blast`.

---

## 7. Model B (Sticky-Trap Pest Patch Classifier) Provenance & Governance

### 7.1 Dataset Catalog & Licences

| Dataset Name | Primary Identifier | Licence | Modality & Scope | Role in Model B |
|---|---|---|---|---|
| **Wageningen 4TU** | [doi:10.4121/uuid:8b8ba63a-1010-4de7-a7fb-6f9e3baf128e](https://doi.org/10.4121/uuid:8b8ba63a-1010-4de7-a7fb-6f9e3baf128e) | CC BY 4.0 | 284 high-res yellow cards (5184×3456); 5,591 whiteflies, 1,312 *Macrolophus*, 510 *Nesidiocoris*, 7 thrips (Pascal VOC XML). | Target `small_pale_winged` (WF) and `larger_insect` (MR/NC) crops, plus clean card `debris`. |
| **PST (Zenodo)** | [zenodo.org/records/7801239](https://zenodo.org/records/7801239) | CC BY 4.0 | 28 ultra-high-res yellow chromotropic cards (4288×2848); 17,005 point-annotated whitefly centroids (*B. tabaci*, *T. vaporariorum*). | Target `small_pale_winged` crops and clean glue `debris`. |
| **GinJinn2 (BGBM)** | [doi:10.34656/41pk-rn18.1](https://doi.org/10.34656/41pk-rn18.1) | CC0 1.0 | 120 yellow sticky cards (COCO format); 4,913 bounding boxes (Whitefly, *Macrolophus*, *Nesidiocoris*). | Verified 100% duplicate subset of Wageningen 4TU. Absorbed via 4TU to avoid double-counting. |
| **Ong & Høye (Figshare)** | [doi:10.6084/m9.figshare.23617383.v2](https://doi.org/10.6084/m9.figshare.23617383.v2) | CC BY 4.0 | 8,680 beetle images (*S. oryzae*, *T. castaneum*) across DSLR, Webcam, and Smartphone + 348 `Other_objects-samples`. | Non-target by-catch in `larger_insect` providing multi-device degradation exposure. `Other_objects` in `debris`. |

### 7.2 Perceptual Hash (dhash) Deduplication & Cross-Dataset Leakage Audit

1. **Cross-Dataset Contamination**:
   - Automated filename and metadata audit confirmed that **all 120 images in GinJinn2 are direct duplicates of Wageningen 4TU** (images 1000.jpg through 1119.jpg).
   - Ingestion was routed directly from the master Wageningen 4TU XML files to eliminate inter-dataset cross-leakage.
2. **Crop-Level Deduplication**:
   - 64-bit difference hashing (`imagehash.dhash(pil_patch, hash_size=8)`) was executed across all extracted crops with a strict Hamming distance threshold ($\le 4$).
   - Total raw crops extracted: 20,627 whitefly crops, 3,622 larger insect crops, 1,761 debris crops.
   - Total unique crops retained after deduplication: **7,590 crops** (`small_pale_winged`: 3,000; `larger_insect`: 3,000; `debris`: 1,590).
   - Split partitions:
     * `train`: 5,314 crops (70%)
     * `val`: 1,138 crops (15%)
     * `test_clean`: 948 crops (DSLR & high-res cards)
     * `test_degraded`: 190 crops (Webcam & Smartphone sensors)

### 7.3 Modeling Assumptions & ESP32-CAM Augmentation Pipeline

To bridge the substantial domain shift between high-resolution European greenhouse DSLRs and the in-field OV2640 sensor on the ESP32-CAM handheld/station node, training employs an aggressive physics-based degradation transform:
- **Footprint Downscaling**: Downscale-then-upscale (`scale_range=(0.25, 0.60)`, $p=0.6$) to simulate the true 6-pixel insect footprint at nominal trap distance.
- **Hardware JPEG Artefacts**: `ImageCompression(quality_range=(15, 60), p=0.7)` matching the low-bitrate DCT quantization of the OV2640 hardware JPEG engine.
- **Motion & Wind Smear**: `OneOf([MotionBlur(blur_limit=(3, 7)), Defocus(radius=(1, 3)), GaussianBlur(blur_limit=(3, 5))], p=0.5)`.
- **CMOS Sensor Noise**: `ISONoise(color_shift=(0.02, 0.08), intensity=(0.1, 0.4))` and `GaussNoise(std_range=(0.05, 0.20))` with white-balance hue jitter ($\le \pm 0.08$).
- **Glue Glare & Occlusion**: `CoarseDropout(num_holes=(1, 4), size=(4, 12), fill=255)` to simulate specular glue reflection and dust speckling.

### 7.4 Three Known Unfixable Gaps

1. **Sugarcane Woolly Aphid (*Ceratovacuna lanigera*) Wax Morphology**:
   - Ground reality: *C. lanigera* presents as white cottony flocculent wax secretions rather than discrete insect bodies.
   - Dataset status: Zero public sticky-trap datasets contain this morphology.
   - Expected behavior: Segmented as irregular dark/pale blobs by watershed; classified as `debris` or `small_pale_winged`.
   - Resolution: Requires physical trap image harvesting from infested Indian sugarcane fields.
2. **Soft-Bodied Aphids & Thrips (*Rhopalosiphum padi*, *Sitobion avenae*, *Anaphothrips obscurus*)**:
   - Ground reality: Soft-bodied, elongate, matte bodies with cornicles or fringed wings.
   - Dataset status: Unlabelled in public European trap datasets (only 7 thrips in 4TU; zero labelled aphids in WUR, PST, GinJinn2).
   - Expected behavior: Detected and counted in **total blob density** and daily interval rate by deterministic watershed (`core/trap_segmentation.py`), but unclassified into a dedicated pest taxon by Model B.
   - Operational impact: Wheat aphid and thrips rely on relative rate-of-change trend alerting (`TrapCountHistory`) on the total blob count, not on a quantitative per-species classifier threshold.
3. **Weathered Glue & High-Variance Field Debris Gap**:
   - Ground reality: Real Indian yellow sticky cards exposed to open agricultural fields accumulate dust films, pollen crust, water spots, dried foliage fibers, and fungal spores.
   - Dataset status: The v4 sanitization enforced strict flatness ($S \ge 95, B < 75, \sigma < 6.0$, zero blobs $\ge 6$ px) to prevent label contamination from unannotated insects. While clean, this debris class represents pristine uniform yellow adhesive, not weathered field cards.
   - Expected behavior: The trivial variance baseline ($\sigma$-only decision tree) separates debris from insects with a threshold of $\sigma \approx 2.87$, scoring 0.5594 / 0.5869 Macro-F1. Because the model relies heavily on low variance to identify debris, weathered non-insect textures with $\sigma > 4.0$ will likely be misclassified as insect classes, inflating pest counts.
   - Operational impact: In-field deployments must treat CNN pest proportions as secondary to deterministic watershed blob density and rely on trend alerting rather than absolute counts.

### 7.5 Model Performance & Honest Baseline Audit

> [!WARNING]
> **Mandatory Performance Caveat**:
> Reported accuracy measures benchmark performance on group-isolated trap cards and cross-source European benchmarks; it predicts nothing about Indian field recall.

> [!CAUTION]
> **INVALIDATION NOTICE (CARD-LEVEL LEAKAGE & CLASS-IMBALANCE AUDIT)**:
> The previously reported **76.79%** clean accuracy is **STRUCK AND INVALIDATED** due to card-level data leakage.
> Furthermore, the intermediate **97.11%** raw accuracy is **STRUCK AND INVALIDATED** because it was an artifact of severe class imbalance (85.6% whitefly in test). Raw accuracy is permanently disqualified as a headline metric for Model B.
> Primary evaluation metrics are **Macro-F1**, **Balanced Accuracy** (unweighted mean of per-class recalls), and per-class recall tables.

- **Trivial Standard Deviation ($\sigma$-Only) Baseline**:
  - Model: Depth-2 decision tree trained strictly on crop grayscale standard deviation ($\sigma$).
  - **In-Distribution Macro-F1**: **0.5594** (Balanced Acc: **58.51%**)
  - **Cross-Card Macro-F1**: **0.5869** (Balanced Acc: **66.06%**)
  - Debris Recall: **98.17%** (In-Dist) / **98.18%** (Cross-Card) using threshold $\sigma \approx 2.87$.
  - Insect Discrimination Recall: **0.00%** on `larger_insect` (both whiteflies and larger insects share the variance range $\sigma \in [5, 30]$).
  - **Empirical Interpretation**: Debris separation is trivialized by the mathematical flatness of the sanitization filter ($\sigma < 6.0$). A benchmark score of 0.9911 or 0.9735 reflects the combination of trivial debris separation and genuine CNN morphological discrimination between whiteflies and larger insects.

- **Disciplined In-Distribution Evaluation (Group-Isolated Cards & Specimens — 2,991 crops)**:
  - Dataset: PST + 200 Wageningen 4TU cards + Ong & Høye (`RPYellow` only). Zero card/specimen overlap.
  - **Macro-F1**: **0.9921**
  - **Balanced Accuracy**: **99.52%**
  - Per-Class Recall: `small_pale_winged`: **99.40%** (1,992 / 2,004), `larger_insect`: **99.52%** (416 / 418), `debris`: **99.65%** (567 / 569).
  - In-Distribution `small_pale_winged` $\to$ `larger_insect` error rate: **0.10%** (2 / 2,004) — **PASS ($\le 5.0\%$)**

- **Final Cross-Card Generalization Benchmark (84 Fully Held-Out Wageningen 4TU Cards — 2,107 crops) [HEADLINE]**:
  - Dataset: 84 complete Wageningen 4TU cards held out entirely from training and validation pools.
  - **Macro-F1 (HEADLINE)**: **0.9861** (vs. 0.5869 for $\sigma$-baseline)
  - **Balanced Accuracy**: **98.61%**
  - Confusion Matrix (rows = true, cols = predicted):
    * `small_pale_winged`: 934 true, 7 misclassified as `larger_insect`, 7 misclassified as `debris`
    * `larger_insect`: 13 misclassified as `small_pale_winged`, 541 true, 2 misclassified as `debris`
    * `debris`: 0 misclassified as `small_pale_winged`, 0 misclassified as `larger_insect`, 603 true
  - Per-Class Recall:
    * `small_pale_winged`: **98.52%** (934 / 948)
    * `larger_insect`: **97.30%** (541 / 556) — *the morphology-bearing number*
    * `debris`: **100.00%** (603 / 603)
  - Operational ETL Leakage (`small_pale_winged` $\to$ `larger_insect`): **0.74%** (7 / 948) — **PASS [ceiling 5.0%]**

- **Post-Hoc Calibration & Temperature Honesty Note**:
  - Fitted Temperature: $T_{cal} = \mathbf{0.9997}$ (fitted via LBFGS on validation negative log-likelihood).
  - **Honest Note on "Calibration"**: $T_{cal} = 0.9997$ indicates that temperature scaling found no adjustment worth making ($T \approx 1.0$). The raw logits from the MobileNetV3-Small backbone were already well-scaled on the group-isolated validation split. Do NOT describe the model as "calibrated" on that basis — the scalar simply indicates that empirical post-hoc temperature scaling left the network probabilities essentially unadjusted.

- **Numerically Stable Energy-Based Out-of-Distribution (OOD) Rejection (579 Pure Non-Target Samples)**:
  - Zero plain yellow glue tiles. Contains exclusively verified non-targets: thrips on yellow glue (`TH`), incidental non-whitefly insects, card printed fiducials/grid markers, and agricultural pest wax.
  - Numerically stable energy formulation: $E(x) = -T_{cal} \cdot \text{logsumexp}(z / T_{cal})$.
  - Fitted Energy Threshold: $\tau_{energy} = \mathbf{-3.8061}$ (at 95% in-distribution validation TPR).
  - OOD Rejection on hard non-targets: **80.31%** (465 / 579 rejected with energy $> \tau_{energy}$).
  - Confidence Floor: $\tau_{conf} = 0.60$. Blobs with $\max P(y|x) < \tau_{conf}$ or $E(x) > \tau_{energy}$ abstain and emit `UNCERTAIN_NON_TARGET`.

### 7.6 Advisory Wire Contract & Claim Discipline

All Model B telemetry surfaced to farmers or downstream edge storage enforces strict provenance tags:
```json
{
  "pest": {
    "total_blobs_counted": 142,
    "primary_count_source": "deterministic_watershed",
    "card_saturated": false,
    "monitoring_window_days": 3.0,
    "daily_rate": 47.33,
    "morphological_distribution": {
      "small_pale_winged": {"count": 104, "fraction": 0.7324},
      "larger_insect": {"count": 26, "fraction": 0.1831},
      "debris": {"count": 12, "fraction": 0.0845}
    },
    "verification_status": "RECALLED_UNVERIFIED",
    "classification_source": "CROSS_DOMAIN_PRETRAINED",
    "provenance_disclaimer": "Morphological proportions derived from European sticky-trap CNN. Total blob count is primary. Accuracy reflects in-distribution benchmark only and does not predict Indian field recall.",
    "known_gap_warning": "Sugarcane woolly aphid (C. lanigera) wax morphology and soft-bodied aphids/thrips are not represented in training classes. They are counted in total blobs by watershed, unclassified by the CNN."
  }
}
```

---

## 8. Training Crop vs. Edge 9-Tile Grid Domain Shift (Model A)

### 8.1 Architectural Discrepancy
- **Training Input Pipeline (`train/transforms.py`)**:
  - Training images are sourced from full-resolution smartphone captures (typically 3000×4000 to 3456×4624).
  - The pipeline applies `RandomCrop(height=320, width=320)` (or random resized scale `[0.7, 1.0]`) centered arbitrarily on leaf surfaces, followed by bilinear resize to $224 \times 224 \times 3$.
- **Edge Inference Pipeline (`edge/tiler.py`, `configs/train_config.py`)**:
  - The handheld pod camera captures frames at $1920 \times 1080$ (RGB).
  - The frame is partitioned into a **fixed $3 \times 3$ grid of 9 tiles** of size $320 \times 320$ with $20\%$ overlap (`TILE_GRID = 3`, `N_TILES = 9`, `TILE_OVERLAP = 0.20`).
  - Each of the 9 tiles is resized to $224 \times 224 \times 3$ and packed into an engine batch of 9 (`ENGINE_BATCH = 9`) for TensorRT inference.

### 8.2 Operational Domain Shift & Failure Modes
1. **Lesion Centering vs. Boundary Clipping**:
   - Training crops predominantly frame lesions centrally or near-centrally with surrounding leaf context.
   - Fixed spatial tiles regularly slice lesions along tile boundaries, presenting incomplete morphology (e.g. half a blast lesion or partial streak).
2. **Peripheral Non-Vegetation Ingestion**:
   - In fixed $3 \times 3$ tiling, edge and corner tiles frequently capture background clutter (soil, feet/shoes, horizon, sky, operator fingers) rather than pure foliage.
3. **Mitigations Implemented in Edge Pipeline**:
   - **Vegetation Fraction Gating**: `edge/tiler.py` filters each tile through an ExG mask (`TILE_MIN_VEG_FRACTION = 0.40`), discarding any tile containing $< 40\%$ green foliage before classification.
   - **Outlier Exposure Rejection**: The 29th class `not_crop` (trained on soil, hands, shoes, sky, pavement) explicitly catches peripheral background tiles.
   - **Spatial Aggregation**: `edge/storage.py` and `core/aggregate.py` enforce multi-tile consensus (`CELL_K = 2` out of `CELL_N = 3` agreeing tiles) before asserting a disease verdict.

### 8.3 Audited Performance Governance: Headline vs. Generalization Collapse
Every citation of Model A's in-distribution performance must accompany the cross-source reality:

| Evaluation Split | Total Images | Leaked Train Duplicates | Top-1 Accuracy | Macro-F1 | Empirical Diagnosis |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **In-Distribution (`test_indist` Original)** | 3,281 | 1,248 pHash (38.04%) | **96.56%** (96.04% ONNX) | **94.85%** (94.54% ONNX) | Optimistic; contains cross-group duplicate leakage. |
| **In-Distribution (`test_indist` pHash-Cleaned)** | 2,033 | 0 pHash candidates | **95.08%** (-1.48 pts) | **94.08%** (-0.77 pts) | Aggressive filter (~40% false-positive rate on non-duplicates). |
| **In-Distribution (`test_indist` SSIM-Cleaned)** | 2,606 | 675 SSIM-confirmed (20.57%) | **95.97%** (-0.59 pts) | **94.78%** (-0.07 pts) | Duplicate removal benchmark; confirms duplicate leakage barely inflates in-distribution test scores (-0.07 pts F1), but says nothing about generalization across sources. |
| **Validation Set (`val` Original)** | 3,320 | 1,349 pHash (40.63%) | **94.28%** | **91.32%** | Original calibration split ($T_{cal} = 0.5970$, $\tau_{energy} = -2.8529$). |
| **Validation Set (`val` pHash-Cleaned)** | 1,971 | 0 pHash candidates | **93.10%** | **90.99%** | Intermediate calibration ($T_{cal} = 0.6100$, $\tau_{energy} = -2.7424$). |
| **Validation Set (`val` SSIM-Cleaned)** | 2,616 | 704 SSIM-confirmed (21.20%) | **93.85%** | **91.12%** | Authoritative calibration ($T_{cal} = \mathbf{0.6162}$, $\tau_{energy} = \mathbf{-2.7957}$). |
| **Cross-Source Held-Out (`test_sourceheldout`)** | 1,571 | 0 (Unseen cameras) | **32.08%** (33.93% ONNX) | **37.40%** (39.71% ONNX) | **CRITICAL COLLAPSE (-57.45 pts macro-F1)**. |

> [!WARNING]
> **57.45 Percentage-Point Generalization Collapse (Model A)**:
> Testing Model A on completely unseen cameras/geographic sources for the exact same 9 disease classes results in a catastrophic drop from **94.85%** to **37.40%** Macro-F1 (32.08% top-1).
> Three classes suffer near-total collapse due to background shortcut learning:
> - `rice__brown_spot`: **1.50%** recall (131/133 missed)
> - `rice__blast`: **7.45%** recall (236/255 missed)
> - `rice__bacterial_leaf_blight`: **11.67%** recall (159/180 missed)
> In total, 6 of the 9 evaluated disease classes fail to generalize across sources. In-distribution duplicate removal via SSIM demonstrates that duplicate leakage barely inflates in-distribution scores, but it does not prove genuine invariant morphology or protect against cross-source failure. The headline figure of 94.8% / 96.5% reflects dataset-specific memorization of source capture conditions, not robust pathology.




---

## 9. Track 2 V4 Expansion: Public Mendeley Audit, Foreground-SSIM Rice Verification & Rebuilt LOSO Matrix

Track 2 audited three public CC BY 4.0 Mendeley datasets on Kaggle CPU (`mohdahsan8178/aegis-track-2-mendeley-ingest-and-dedup`, `elapsed_seconds = 13917.14`) and built the clean V4 dataset (`mohdahsan8178/aegis-track-2-build-v4-dataset`, `elapsed_seconds = 642.01`; archive `/kaggle/working/v4_additions.tar` = `1,093,591,040` bytes across `5,249` verified images).

### 9.1 Audited Public Mendeley Sources & Verified Licences
1. **`sugarcane_7class`** (`7fbnxcbnhp`, v2, DOI `10.17632/7fbnxcbnhp.2`, [Mendeley URL](https://data.mendeley.com/datasets/7fbnxcbnhp/2)):
   - **Licence**: `CC BY 4.0` (`Creative Commons Attribution 4.0 International`, `http://creativecommons.org/licenses/by/4.0`).
   - **Volume & Audit**: `3,358` readable images across `7` folders (`0` unreadable; `0` matches vs. all `34,677` V3 images; all `7/7` subfolders `PASS`).
2. **`sugarcane_assam`** (`x98kpjvxxg`, v2, DOI `10.17632/x98kpjvxxg.2`, [Mendeley URL](https://data.mendeley.com/datasets/x98kpjvxxg/2)):
   - **Licence**: `CC BY 4.0` (`Creative Commons Attribution 4.0 International`, `http://creativecommons.org/licenses/by/4.0`).
   - **Volume & Confirmed Scrape Rates (`FAIL_GT_2PCT`)**: `5,769` readable images across `9` folders (`0` unreadable). Deliverable 1 4-orientation EXIF-transposed pHash ($\le 6$) + $256 \times 256$ grayscale 4-rot SSIM ($\ge 0.80$) confirmed heavy repackaging of V3 images in `3` subfolders:
     - `Healthy`: **`679 / 679` (`100.00%`)** matching V3 (`sugarcane_daphal:381`, `sugarcane_thite:298`).
     - `Yellow Leaf Disease`: **`581 / 678` (`85.6932%`)** matching V3 (`sugarcane_daphal:487`, `sugarcane_thite:94`).
     - `Mosaic`: **`114 / 611` (`18.6579%`)** matching V3 (`sugarcane_daphal:114`).
3. **`rice_rifat_full`** (`vwv3nry3wr`, v1, DOI `10.17632/vwv3nry3wr.1`, [Mendeley URL](https://data.mendeley.com/datasets/vwv3nry3wr/1)):
   - **Licence**: `CC BY 4.0` (`Creative Commons Attribution 4.0 International`, `http://creativecommons.org/licenses/by/4.0`).
   - **Volume & Provenance**: `21,305` readable images (`2,769` across `8` `Original Dataset` subfolders + `18,536` across `11` `Augmented Dataset` subfolders; `0` unreadable). `Original Dataset/Rice Leaffolder` matched V3 `rice_rifat` **`247 / 247` (`100.00%`)**, confirming `vwv3nry3wr` as the upstream source of V3's `rice_pest_rifat`.

### 9.2 White-Background False-Positive Resolution (`rice_rifat_full` Foreground-Cropped SSIM)
Deliverable 1 global $256 \times 256$ SSIM flagged `2,957` candidate pairs involving the `3` approved `rice_rifat_full/Original Dataset/` folders (`Healthy`, `Rice Blast`, `Rice Tungro`) against V3 or among those `3` folders, largely because thin rice leaf blades sit on shared pure-white studio backgrounds. Re-verifying all `2,957` pairs with `crop_nonwhite_foreground` (`white_thresh = 235`, `pad_frac = 0.05`, 4-rot $256 \times 256$ grayscale SSIM $\ge 0.80$):

| Match Type | Pairs Re-Checked | True FG Confirmed (`fg_ssim >= 0.80`) | White-BG False Positives (`global >= 0.80, fg < 0.80`) |
|---|---:|---:|---:|
| `vs_existing` (vs V3) | 335 | 29 | 306 |
| `internal_same_folder` | 1,041 | 159 | 882 |
| `internal_cross_folder` | 1,581 | 125 | 1,456 |
| **Total** | **2,957** | **313** | **2,644** |

### 9.3 Explicit V4 Ingestion Decisions (`35` Audited Subfolders: `10` Ingested, `25` Rejected)

#### Ingested Subfolders (`10` subfolders -> `5,399` candidate images, `150` dropped, `5,249` retained, `5,058` unique clusters)
| Dataset | Subfolder | Target Class | Target `source_dataset` | Raw Images | Dropped (Reason Breakdown) | Retained Images | Retained Clusters |
|---|---|---|---|---:|---|---:|---:|
| `rice_rifat_full` | `Rice Dataset/Rice Dataset/Original Dataset/Healthy` | `rice__normal` | `rice_rifat` | 603 | 49 (`fg_internal_cross_folder`: 48, `fg_vs_existing`: 4) | 554 | 547 |
| `rice_rifat_full` | `Rice Dataset/Rice Dataset/Original Dataset/Rice Blast` | `rice__blast` | `rice_rifat` | 696 | 78 (`fg_internal_cross_folder`: 69, `fg_vs_existing`: 18) | 618 | 592 |
| `rice_rifat_full` | `Rice Dataset/Rice Dataset/Original Dataset/Rice Tungro` | `rice__tungro` | `rice_rifat` | 239 | 19 (`fg_internal_cross_folder`: 18, `fg_vs_existing`: 5) | 220 | 220 |
| `sugarcane_7class` | `Diseases/Diseases/BrownRust` | `sugarcane__rust` | `sugarcane_7class` | 509 | 1 (`internal_cross_folder`: 1) | 508 | 508 |
| `sugarcane_7class` | `Diseases/Diseases/YellowLeaf` | `sugarcane__yellow_leaf` | `sugarcane_7class` | 523 | 1 (`internal_cross_folder`: 1) | 522 | 517 |
| `sugarcane_7class` | `Dried Leaves/Dried Leaves` | `sugarcane__dried_leaf` | `sugarcane_7class` | 473 | 1 (`internal_cross_folder`: 1) | 472 | 460 |
| `sugarcane_7class` | `Healthy Leaves/Healthy Leaves` | `sugarcane__healthy` | `sugarcane_7class` | 456 | 1 (`internal_cross_folder`: 1) | 455 | 454 |
| `sugarcane_assam` | `Grassy Shoot` | `sugarcane__grassy_shoot` | `sugarcane_assam` | 611 | 0 | 611 | 493 |
| `sugarcane_assam` | `Pokkah Boeng` | `sugarcane__pokkah_boeng` | `sugarcane_assam` | 611 | 0 | 611 | 589 |
| `sugarcane_assam` | `Red Rot` | `sugarcane__red_rot` | `sugarcane_assam` | 678 | 0 | 678 | 678 |
| **Total** | **10 subfolders** | **10 classes** | **3 sources** | **5,399** | **150** | **5,249** | **5,058** |

#### Rejected / Excluded Subfolders (`25` subfolders, zero silent drops)
| Dataset | Subfolder | Images | Rejection Reason Code |
|---|---|---:|---|
| `sugarcane_7class` | `Diseases/Diseases/Mawa` | 433 | `OUT_OF_29_TAXONOMY` |
| `sugarcane_7class` | `Diseases/Diseases/Mites` | 363 | `OUT_OF_29_TAXONOMY` |
| `sugarcane_7class` | `Diseases/Diseases/RedSpot` | 601 | `OUT_OF_29_TAXONOMY` |
| `sugarcane_assam` | `Healthy` | 679 | `SCRAPE_GT_2PCT` |
| `sugarcane_assam` | `Mosaic` | 611 | `SCRAPE_GT_2PCT` |
| `sugarcane_assam` | `Yellow Leaf Disease` | 678 | `SCRAPE_GT_2PCT` |
| `sugarcane_assam` | `Red Leaf Spot` | 611 | `OUT_OF_29_TAXONOMY` |
| `sugarcane_assam` | `Ring Spot` | 679 | `OUT_OF_29_TAXONOMY` |
| `sugarcane_assam` | `Wilt` | 611 | `OUT_OF_29_TAXONOMY` |
| `rice_rifat_full` | `Rice Dataset/Rice Dataset/Original Dataset/Rice Leaffolder` | 247 | `ALREADY_IN_V3` |
| `rice_rifat_full` | `Rice Dataset/Rice Dataset/Original Dataset/Insect` | 281 | `OUT_OF_29_TAXONOMY` |
| `rice_rifat_full` | `Rice Dataset/Rice Dataset/Original Dataset/Leaf Scald` | 421 | `OUT_OF_29_TAXONOMY` |
| `rice_rifat_full` | `Rice Dataset/Rice Dataset/Original Dataset/Rice` | 16 | `OUT_OF_29_TAXONOMY` |
| `rice_rifat_full` | `Rice Dataset/Rice Dataset/Original Dataset/Rice Stripes` | 266 | `OUT_OF_29_TAXONOMY` |
| `rice_rifat_full` | `Rice Dataset/Rice Dataset/Augmented Dataset/Part-1/After Augmentation/Healthy` | 3,000 | `PRE_AUGMENTED` |
| `rice_rifat_full` | `Rice Dataset/Rice Dataset/Augmented Dataset/Part-1/After Augmentation/Insect` | 2,084 | `PRE_AUGMENTED` |
| `rice_rifat_full` | `Rice Dataset/Rice Dataset/Augmented Dataset/Part-1/After Augmentation/Leaf scald` | 1,759 | `PRE_AUGMENTED` |
| `rice_rifat_full` | `Rice Dataset/Rice Dataset/Augmented Dataset/Part-1/After Augmentation/Rice Blast` | 2,138 | `PRE_AUGMENTED` |
| `rice_rifat_full` | `Rice Dataset/Rice Dataset/Augmented Dataset/Part-1/After Augmentation/Rice Leaffolder` | 1,658 | `PRE_AUGMENTED` |
| `rice_rifat_full` | `Rice Dataset/Rice Dataset/Augmented Dataset/Part-1/After Augmentation/Rice Stripes` | 1,818 | `PRE_AUGMENTED` |
| `rice_rifat_full` | `Rice Dataset/Rice Dataset/Augmented Dataset/Part-1/After Augmentation/Rice Tungro` | 1,784 | `PRE_AUGMENTED` |
| `rice_rifat_full` | `Rice Dataset/Rice Dataset/Augmented Dataset/Part-1/After Augmentation/rice` | 128 | `PRE_AUGMENTED` |
| `rice_rifat_full` | `Rice Dataset/Rice Dataset/Augmented Dataset/Part-2/After Augmentation/Healthy` | 995 | `PRE_AUGMENTED` |
| `rice_rifat_full` | `Rice Dataset/Rice Dataset/Augmented Dataset/Part-2/After Augmentation/Leaf scald` | 860 | `PRE_AUGMENTED` |
| `rice_rifat_full` | `Rice Dataset/Rice Dataset/Augmented Dataset/Part-2/After Augmentation/Rice Blast` | 2,312 | `PRE_AUGMENTED` |

### 9.4 Unified V4 L6 Matrix (`20` `LOSO_TESTABLE` vs `9` `UNTESTED`) & Strict L2 LOSO Folds
Combining V3 clean rows (`33,942` rows across `26,324` clusters after dropping V3's `195` conflicting clusters / `735` rows) with clean Track 2 rows (`5,249` rows across `5,058` clusters) produces **`39,191` rows across `31,382` clusters** (`0` conflicting clusters). Adding `sugarcane_7class`, `sugarcane_assam`, and `rice_rifat` increases `LOSO_TESTABLE` classes from `17` (V3) to **`20` (V4)** and lowers `UNTESTED` classes from `12` to **`9`**.

| Class Name | Raw Images | Unique Clusters | Sources | LOSO Status | Per-Source Breakdown `source:raw(clusters)` |
|---|---:|---:|---:|---|---|
| `rice__normal` | 2,973 | 2,838 | 4 | `LOSO_TESTABLE` | `paddy_doctor:1764(1747), rice_rifat:554(547), banglariceleaf:500(390), rice_hasan:155(154)` |
| `rice__bacterial_leaf_blight` | 2,842 | 1,399 | 4 | `LOSO_TESTABLE` | `rice_sethy:1584(150), banglariceleaf:600(600), paddy_doctor:479(470), rice_mendeley:179(179)` |
| `rice__bacterial_leaf_streak` | 980 | 974 | 2 | `LOSO_TESTABLE` | `banglariceleaf:600(599), paddy_doctor:380(375)` |
| `rice__bacterial_panicle_blight` | 337 | 334 | 1 | `UNTESTED` | `paddy_doctor:337(334)` |
| `rice__blast` | 4,934 | 3,578 | 6 | `LOSO_TESTABLE` | `paddy_doctor:1738(1726), rice_sethy:1440(160), rice_rifat:618(592), banglariceleaf:600(600), rice_mendeley:299(262), dhan_shomadhan:239(238)` |
| `rice__brown_spot` | 2,960 | 1,524 | 4 | `LOSO_TESTABLE` | `rice_sethy:1600(202), paddy_doctor:965(949), rice_mendeley:266(244), dhan_shomadhan:129(129)` |
| `rice__downy_mildew` | 620 | 615 | 1 | `UNTESTED` | `paddy_doctor:620(615)` |
| `rice__tungro` | 2,797 | 1,789 | 4 | `LOSO_TESTABLE` | `rice_sethy:1308(318), paddy_doctor:1088(1077), rice_rifat:220(220), dhan_shomadhan:181(174)` |
| `rice__hispa` | 1,788 | 1,768 | 2 | `LOSO_TESTABLE` | `paddy_doctor:1594(1579), rice_hasan:194(189)` |
| `rice__leaf_roller` | 246 | 226 | 1 | `UNTESTED` | `rice_rifat:246(226)` |
| `rice__yellow_stem_borer` | 1,442 | 1,429 | 1 | `UNTESTED` | `paddy_doctor:1442(1429)` |
| `sugarcane__healthy` | 1,588 | 1,498 | 4 | `LOSO_TESTABLE` | `sugarcane_daphal:522(472), sugarcane_7class:455(454), sugarcane_thite:417(378), sugarcane_ld_bd:194(194)` |
| `sugarcane__dried_leaf` | 776 | 610 | 2 | `LOSO_TESTABLE` | `sugarcane_7class:472(460), sugarcane_thite:304(150)` |
| `sugarcane__mosaic` | 1,032 | 763 | 2 | `LOSO_TESTABLE` | `sugarcane_thite:570(387), sugarcane_daphal:462(376)` |
| `sugarcane__red_rot` | 1,418 | 1,413 | 3 | `LOSO_TESTABLE` | `sugarcane_assam:678(678), sugarcane_daphal:518(513), sugarcane_ld_bd:222(222)` |
| `sugarcane__rust` | 1,251 | 1,114 | 3 | `LOSO_TESTABLE` | `sugarcane_daphal:514(444), sugarcane_7class:508(508), sugarcane_thite:229(162)` |
| `sugarcane__yellow_leaf` | 2,146 | 1,616 | 3 | `LOSO_TESTABLE` | `sugarcane_thite:1119(605), sugarcane_7class:522(517), sugarcane_daphal:505(494)` |
| `sugarcane__smut` | 175 | 152 | 1 | `UNTESTED` | `sugarcane_thite:175(152)` |
| `sugarcane__pokkah_boeng` | 798 | 774 | 2 | `LOSO_TESTABLE` | `sugarcane_assam:611(589), sugarcane_thite:187(185)` |
| `sugarcane__grassy_shoot` | 957 | 839 | 2 | `LOSO_TESTABLE` | `sugarcane_assam:611(493), sugarcane_thite:346(346)` |
| `sugarcane__brown_spot` | 1,693 | 1,076 | 1 | `UNTESTED` | `sugarcane_thite:1693(1076)` |
| `sugarcane__banded_chlorosis` | 364 | 220 | 1 | `UNTESTED` | `sugarcane_thite:364(220)` |
| `sugarcane__sett_rot` | 652 | 642 | 1 | `UNTESTED` | `sugarcane_thite:652(642)` |
| `wheat__healthy` | 224 | 223 | 2 | `LOSO_TESTABLE` | `wheat_small:122(122), wheat_mendeley:102(101)` |
| `wheat__yellow_rust` | 799 | 759 | 3 | `LOSO_TESTABLE` | `plantwild:353(314), wheat_small:239(239), wheat_mendeley:207(206)` |
| `wheat__brown_rust` | 254 | 248 | 2 | `LOSO_TESTABLE` | `wheat_small:128(128), plantwild:126(120)` |
| `wheat__septoria` | 677 | 640 | 3 | `LOSO_TESTABLE` | `wheat_small:349(349), plantwild:231(194), wheat_mendeley:97(97)` |
| `wheat__powdery_mildew` | 1,032 | 942 | 3 | `LOSO_TESTABLE` | `kushagra_wheat:600(531), plantwild:271(251), wheat_small:161(161)` |
| `not_crop` | 1,436 | 1,379 | 1 | `UNTESTED` | `not_crop:1436(1379)` |
| **Total (`29` classes)** | **39,191** | **31,382** | **—** | **20 / 9** | — |

- **Strict V4 L2 LOSO Folds (`artifacts/audit/track2_v4/v4_folds/`)**: `16` testable sources packed into **`2` folds** (`60 / 60` `(class, source)` pairs tested exactly once; all 5 hard isolation assertions passed; cross-source cluster `[18876]` dropped from train/val):
  - **Fold 0**: `train = 19,231` (`17,339` clusters), `val = 2,108` (`1,927` clusters), `test_loso = 17,851` (`12,116` clusters); held-out sources: `banglariceleaf, dhan_shomadhan, kushagra_wheat, rice_hasan, rice_mendeley, rice_sethy, sugarcane_7class, sugarcane_assam, sugarcane_daphal, wheat_small`.
  - **Fold 1**: `train = 17,227` (`12,144` clusters), `val = 2,058` (`1,350` clusters), `test_loso = 14,375` (`13,194` clusters); held-out sources: `paddy_doctor, plantwild, rice_rifat, sugarcane_ld_bd, sugarcane_thite, wheat_mendeley`.
