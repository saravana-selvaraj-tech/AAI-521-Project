# AI-Powered Smart Road Intelligence and Traffic Safety Monitoring System

An integrated computer-vision project that explores road-scene understanding, semantic segmentation, object detection, video tracking and traffic-safety analysis.

The project is a modular academic prototype demonstrating how visual information from road images and video can be processed into scene, object and motion information. It is not a certified driver-assistance or traffic-control system.

## Project objectives

- Prepare and validate road-scene image, mask and video datasets.
- Build image-level classification and pixel-level semantic segmentation baselines.
- Investigate augmentation and transfer-learning approaches to improve model performance.
- Develop object detection, localisation and counting workflows.
- Process video to track road users and analyse their trajectories.
- Explore interpretable traffic-safety indicators using detections and motion information.
- Evaluate the implemented components and document their performance and limitations.

## Project overview

The implemented demonstration workflow is:

1. Validate datasets and annotations.
2. Prepare images, masks, metadata and train/validation/test splits.
3. Train and evaluate image classification and segmentation models.
4. Run road-user detection and export per-frame records.
5. Track objects in video, generate movement indicators and evaluate where annotations are available.

The component relationships are documented in [architecture.md](architecture.md). This README focuses on understanding the project, preparing the environment, running the notebooks and interpreting their outputs.

## Repository structure

The following reflects the project layout. CamVid assets and generated artefacts are stored in the repository; VisDrone data is downloaded separately and ignored by Git.

```text
AAI-521-Project/
├── LICENSE
├── README.md
├── architecture.md
├── requirements.txt
├── common_schema.json
├── road_intelligence/
│   ├── __init__.py
│   ├── paths.py
│   ├── runtime.py
│   ├── segmentation_evaluation.py
│   ├── object_detection.py
│   ├── tracking.py
│   ├── visdrone_benchmark.py
│   ├── visdrone_training.py
│   └── traffic_analytics.py
├── datasets/
│   ├── camvid/
│   │   ├── images/
│   │   ├── masks/
│   │   ├── bluechannel/
│   │   ├── label_colors.txt
│   │   ├── preprocessed/
│   │   │   ├── active_classes.csv
│   │   │   ├── all_source_classes.csv
│   │   │   ├── augmentation_config.json
│   │   │   ├── camvid_preprocessed_metadata.csv
│   │   │   ├── train_metadata.csv
│   │   │   ├── validation_metadata.csv
│   │   │   └── test_metadata.csv
│   │   ├── models/
│   │   └── outputs/
│   └── visdrone/                 # External DET/MOT validation data; not versioned
├── tests/
└── notebooks/
    ├── 01_dataset_exploration.ipynb
    ├── 02_data_preprocessing.ipynb
    ├── 03_data_augmentation.ipynb
    ├── 04_baseline_cnn.ipynb
    ├── 05_baseline_segmentation_cnn.ipynb
    ├── 06_improved_segmentation_unet_resnet18.ipynb
    ├── 07_resnet18_transfer_learning.ipynb
    ├── 08a_segmentation_evaluation.ipynb
    ├── 08b_object_detection.ipynb
    ├── 08c_visdrone_detector_training.ipynb
    ├── 09a_multi_object_tracking.ipynb
    └── 09b_traffic_movement_analytics.ipynb
```

Notebooks 08a–09b separate segmentation evaluation, detection, tracking, and movement analytics; Notebook 08c adds reproducible VisDrone DET fine-tuning. Their shared implementations live in `road_intelligence/`, and generated files connect the stages without relying on notebook kernel state. CamVid assets are included; VisDrone train and validation data are external and excluded from version control.

## Datasets and data conventions

### CamVid

CamVid is the primary dataset for the implemented image-based workflows. It contains road-scene images and pixel-level semantic annotations. The source images inspected for this project are typically 960 × 720 pixels.

The main locations are:

| Path | Purpose |
|---|---|
| `datasets/camvid/images/` | Road-scene images |
| `datasets/camvid/masks/` | Original colour-coded semantic masks |
| `datasets/camvid/bluechannel/` | Converted class-index mask representation used by segmentation workflows |
| `datasets/camvid/label_colors.txt` | Source label colour information |
| `datasets/camvid/preprocessed/` | Metadata, active class list and augmentation configuration |
| `datasets/camvid/models/` | Saved model checkpoints |
| `datasets/camvid/outputs/` | Generated metrics, mappings and validation artefacts |

### Detection and tracking inputs

Notebook 08a writes segmentation metrics and per-frame context. Notebook 08b consumes that context and exports a demo video, detection CSV and per-frame JSONL into `datasets/camvid/outputs/object_intelligence/`. Notebook 09a consumes the video and detections and writes track observations to `datasets/camvid/outputs/traffic_movement/`; Notebook 09b reads those tracks and exports movement indicators and integrated records. For another sequence, configure the video and detector CSV paths; optional ground-truth CSV rows must include `track_id`. Frames are zero-based, and boxes use pixel-space `x1,y1,x2,y2` coordinates.

The shared frame-record contract is in `common_schema.json`. Optional regions are named image-space polygons. A calibrated image-to-ground-plane homography is required to interpret speed in metres per second; otherwise speed is reported in pixels per second. Proximity and direction-change results are screening indicators, not validated risk alerts.

### VisDrone validation benchmarks

The detection and tracking notebooks can evaluate the public VisDrone validation splits when they are downloaded locally:

| Split | Expected contents | Current coverage |
|---|---|---|
| VisDrone2019-DET-val | `images/` and `annotations/` | 548 labeled images |
| VisDrone2019-MOT-val | `sequences/` and `annotations/` | 7 sequences, 2,846 frames |

Place the extracted validation folders under `datasets/visdrone/`, or set `VISDRONE_DET_ROOT` and `VISDRONE_MOT_ROOT` to their respective split directories. To fine-tune, download the DET training Parquet shards and set `VISDRONE_TRAIN_PARQUET_DIR`; Notebook 08c converts the 6,471 training records into a deterministic 90/10 train/internal-validation split. It does not use public DET validation images for training or model selection. Dense-frame evaluation allows up to 1,000 detections per image to avoid the default 300-detection cap observed in this dataset. Set `VISDRONE_DET_WEIGHTS` to the selected `best.pt` to use the fine-tuned model in Notebooks 08b and 09a; otherwise they retain the pretrained YOLO11n default. Categories are mapped into the smaller project vocabulary, and the calculations are transparent project diagnostics—not official VisDrone challenge scores. HOTA is not computed.

Latest local baseline run: DET mapped AP@0.5 `0.0886`, count MAE `9.16` per image/class, and inference throughput `47.18` images/s on Apple MPS. MOT mapped MOTA `0.1437`, IDF1 `0.2346`, precision `0.7897`, recall `0.1964`, 42 identity switches, and mean footpoint error `8.58 px`; the full seven-sequence run processed 2,846 frames. These are diagnostics from the COCO-pretrained detector and IoU tracker, not official challenge scores. Low recall on small aerial objects is a major limitation.

The [official VisDrone repository](https://github.com/VisDrone/VisDrone-Dataset) links the source archives and cites the AISKYEYE dataset authors. The dataset is distributed under [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/); use it for non-commercial research, retain attribution, and do not add the downloaded archives or images to source control. The `datasets/visdrone/` path is ignored by Git.

### Metadata and split files

The preprocessing workflow creates a master metadata file and three split-specific files:

- `camvid_preprocessed_metadata.csv`: master metadata for the CamVid records, including the split assignment.
- `train_metadata.csv`: training records.
- `validation_metadata.csv`: validation records.
- `test_metadata.csv`: held-out test records.
- `active_classes.csv`: the 29 active semantic classes used for image-level class-presence labels and downstream model configuration.
- `augmentation_config.json`: shared image size, batch size, seed and augmentation settings used by the CNN workflow.

The master metadata contains 701 records. The sequence-based classification split used in the baseline CNN is:

| Split | Images | Sequence allocation |
|---|---:|---|
| Training | 406 | Two sequences |
| Validation | 171 | One sequence |
| Testing | 124 | One sequence |
| **Total** | **701** | Four independent sequences |

Splitting at the sequence level avoids placing frames from the same sequence in more than one split, reducing temporal data leakage. It also means the test set represents one unseen sequence only. Class support can be highly imbalanced between splits; this limitation is important when interpreting per-class metrics.

### Original RGB masks, Bluechannel masks and ignored pixels

The original masks are colour-coded RGB annotations. The Bluechannel representation is a converted label representation consumed by segmentation workflows. They are not interchangeable: use the mask format and class-ID mapping expected by the specific notebook.

- The conversion maps recognised source colours to class IDs.
- `255` is reserved for void/ignored pixels in the segmentation target.
- Unknown source colours must not be silently assigned to an arbitrary class.
- Ignored pixels must be excluded from segmentation loss and evaluation metrics.

The mask validation and conversion process identified unmapped RGB colour values. The conversion workflow therefore does not produce a valid Bluechannel mask for every source record. In particular, `Seq05VD_f02610` is the known excluded record: it has an original image/mask record but was skipped during Bluechannel conversion because the mask contained colours outside the defined mapping. The resulting Bluechannel set has 700 valid pairs. This is a known data limitation, not a reason to fabricate a label mask.

### Image-level class presence

For the multi-label CNN, each image is represented by 29 binary class-presence targets derived from its annotations. The preprocessing workflow uses a minimum-pixel threshold when deciding whether a class is present in an image. The initial threshold discussed for this project is 20 pixels. Small objects below this threshold may not be represented as positive image-level labels. If this threshold or class mapping changes, regenerate the metadata and record the change before comparing experiments.

## Environment and execution

### Runtime

The notebooks support local execution (including VS Code) and Google Colab. Python 3.10 or newer is recommended. Install the project dependencies from the repository root:

```bash
python -m pip install -r requirements.txt
```

Open the repository folder in VS Code and select the Python environment where these packages were installed, or launch JupyterLab with `python -m jupyter lab`. A CUDA GPU is recommended for training. Apple Silicon uses PyTorch's MPS backend when available; CPU remains supported for preprocessing and smaller inference tasks.

The setup cells discover the project root from the notebook's current directory and its parents. To specify it explicitly, set `AAI521_PROJECT_ROOT` to the directory containing `datasets/` and `notebooks/`:

```bash
export AAI521_PROJECT_ROOT="/path/to/AAI-521-Project"
```

If automatic discovery cannot find the project in VS Code, set `os.environ["AAI521_PROJECT_ROOT"]` in a code cell before the notebook's path-setup cell. When launching JupyterLab from a terminal, the `export` command above sets it for the notebook kernel. Google Colab Drive mounting is conditional: it is attempted only when the Colab module is available and Drive is not already mounted. In Colab, place the repository under `MyDrive/AAI-521/project` or set the environment variable in the notebook.

The `requirements.txt` covers the regular notebook runtime. TPU support is optional and requires the Colab-compatible `torch-xla` package; install it only in a supported TPU runtime. Pretrained model weights may be downloaded the first time a training or detection notebook runs.

### Execution order

Run the notebooks in numerical order for the full CamVid end-to-end demonstration:

| Order | Notebook | Purpose | Main dependency / output |
|---:|---|---|---|
| 1 | [01_dataset_exploration.ipynb](notebooks/01_dataset_exploration.ipynb) | Inspect images, masks, dimensions, class colours and data integrity | Raw CamVid images, masks and label definitions |
| 2 | [02_data_preprocessing.ipynb](notebooks/02_data_preprocessing.ipynb) | Validate image-mask records, create converted labels and metadata, and establish dataset splits | Generates metadata and preprocessing artefacts used downstream |
| 3 | [03_data_augmentation.ipynb](notebooks/03_data_augmentation.ipynb) | Define and inspect training-time augmentation and save shared configuration | Uses preprocessed metadata; produces/updates augmentation configuration |
| 4 | [04_baseline_cnn.ipynb](notebooks/04_baseline_cnn.ipynb) | Train and evaluate a multi-label CNN for image-level class presence | Uses split metadata, active classes and augmentation configuration |
| 5 | [05_baseline_segmentation_cnn.ipynb](notebooks/05_baseline_segmentation_cnn.ipynb) | Establish a baseline pixel-level semantic segmentation workflow | Uses image/Bluechannel mask pairs and class-ID conventions |
| 6 | [06_improved_segmentation_unet_resnet18.ipynb](notebooks/06_improved_segmentation_unet_resnet18.ipynb) | Explore an improved segmentation model using a U-Net decoder and ResNet18 encoder | Uses the sequence-based 700-pair segmentation split |
| 7 | [07_resnet18_transfer_learning.ipynb](notebooks/07_resnet18_transfer_learning.ipynb) | Investigate ResNet18-based transfer learning for the image-level classification task | Uses the prepared image-level metadata and class labels |
| 8a | [08a_segmentation_evaluation.ipynb](notebooks/08a_segmentation_evaluation.ipynb) | Evaluate the best improved U-Net/ResNet-18 checkpoint; export metrics and frame context | Requires CamVid masks and Notebook 06's saved checkpoint |
| 8b | [08b_object_detection.ipynb](notebooks/08b_object_detection.ipynb) | Detect road users; export counts, demo video and common-schema records; evaluate DET validation when present | Run after 08a; uses the fine-tuned model when `VISDRONE_DET_WEIGHTS` is set |
| 8c | [08c_visdrone_detector_training.ipynb](notebooks/08c_visdrone_detector_training.ipynb) | Convert VisDrone DET training data, fine-tune YOLO11n, and evaluate the held-out public DET validation split | Requires training Parquet shards and pretrained YOLO11n weights; writes data and checkpoints to the external cache |
| 9a | [09a_multi_object_tracking.ipynb](notebooks/09a_multi_object_tracking.ipynb) | Track the CamVid demo and evaluate the labeled VisDrone-MOT validation sequences | Run after 08b; uses `VISDRONE_DET_WEIGHTS` when set and needs the external MOT split |
| 9b | [09b_traffic_movement_analytics.ipynb](notebooks/09b_traffic_movement_analytics.ipynb) | Export movement/safety-screening indicators and integrated records | Run after 09a |

Notebooks 4 and 5 are separate modelling tasks: image-level multi-label classification and baseline pixel-level semantic segmentation. Notebook 6 trains the improved U-Net/ResNet-18 checkpoint used by Notebook 08a; Notebook 7 explores transfer learning. Run notebooks 1–7 in order, then 08a. For the VisDrone-trained detector, run 08c, set `VISDRONE_DET_WEIGHTS` to its checkpoint, then run 08b, 09a, and 09b. Training can take substantial time; use a supported accelerator where available.

**Important:** Notebooks 01–07 train or inspect the CamVid models; use existing checkpoints for downstream evaluation when available. Notebook 08c trains only on the VisDrone DET train split and evaluates on the public DET validation split after training. Notebooks 08a–09b run the CamVid stages and mapped-category diagnostics when external VisDrone validation splits are present. Do not label those diagnostics as official challenge scores.

## Implemented notebook guide

### 01 — Dataset exploration

**File:** `notebooks/01_dataset_exploration.ipynb`

This notebook establishes what is available in the raw CamVid data before preprocessing. It inspects representative images and masks, image dimensions, mask modes and unique RGB colours, and checks whether image/mask records can be paired consistently.

**How to read the results:** Review the sample visualisations together with the tabular integrity and colour summaries. Unknown colours or missing pairs require investigation before conversion or training. A mask that looks plausible visually can still contain colour values that are not represented in the mapping.

**Expected outcome:** A clear understanding of the source data, its annotation representation and any records requiring special handling.

### 02 — Data preprocessing

**File:** `notebooks/02_data_preprocessing.ipynb`

This notebook prepares the CamVid assets for modelling. It validates the source records, analyses annotation colours, maps recognised mask colours to class IDs, handles void/unknown pixels, derives image-level class-presence labels and writes the master and split-specific metadata.

The preprocessing outputs used by later notebooks are stored under `datasets/camvid/preprocessed/`. Related validation artefacts and class mappings are stored under `datasets/camvid/outputs/`.

**How to read the results:**

- Confirm that image and mask paths exist and that dimensions are compatible.
- Review unknown RGB colour reports and the number of ignored pixels.
- Confirm that the split counts reconcile with the master metadata.
- Distinguish the 701 source metadata records from the 700 valid Bluechannel segmentation pairs.
- Check that the active class list and class mapping are consistent with downstream model output dimensions.

Do not manually edit generated metadata to hide missing or invalid records. Correct the source or mapping decision in the preprocessing workflow and regenerate the outputs instead.

### 03 — Data augmentation

**File:** `notebooks/03_data_augmentation.ipynb`

This notebook defines and visualises transformations intended to increase training-data diversity. The shared configuration is saved in `datasets/camvid/preprocessed/augmentation_config.json`.

The committed configuration records:

| Setting | Value |
|---|---:|
| Random seed | 42 |
| Image size | 224 × 224 |
| Batch size | 32 |
| Horizontal flip probability | 0.50 |
| Brightness | 0.15 |
| Contrast | 0.15 |
| Saturation | 0.10 |
| Rotation | ±3 degrees |
| Translation | Up to 2% in each direction |
| Scale | 0.98–1.02 |
| Gaussian blur probability | 0.15 |
| Evaluation augmentation | Disabled |

The transformations are intended for training data. Evaluation/test data should not receive random augmentation. For segmentation, geometric transforms must be applied identically to the image and mask, and categorical masks must use nearest-neighbour interpolation so that new invalid class IDs are not introduced.

**How to read the results:** Compare original and transformed samples. Check that road-scene semantics remain plausible and that objects/labels remain aligned. Augmentation quality should ultimately be judged by validation performance, not by the number of transformations applied.

### 04 — Baseline CNN

**File:** `notebooks/04_baseline_cnn.ipynb`

This notebook builds a CNN for **multi-label image classification**. It predicts which of the 29 active classes are present in a road-scene image. It does not produce pixel-level segmentation masks.

The notebook loads the train, validation and test metadata, validates image paths and class columns, analyses class imbalance, defines and trains a CNN, saves the best checkpoint, and evaluates predictions on the held-out test split.

**Recorded configuration and preprocessing:**

- Random seed: 42.
- Device: CUDA when available, otherwise CPU.
- Input size: 224 × 224.
- Source image resize: 224 × 168, followed by 28-pixel padding at the top and bottom.
- Padding colour: `(124, 116, 104)`.
- Training augmentations: horizontal flip, colour jitter, small affine transformation and occasional Gaussian blur.
- Data-loader workers: 2 (reduce to 0 if the runtime has worker/process issues).
- Maximum epochs: 30.
- Early-stopping patience: 5.
- Best checkpoint: `datasets/camvid/models/baseline_cnn_best.pth`.

The notebook uses the augmentation configuration and active class list generated by the preceding notebooks. Confirm these files exist before starting training.

**Outputs and interpretation:**

The current repository includes:

- `datasets/camvid/outputs/baseline_cnn_overall_metrics.csv`
- `datasets/camvid/outputs/baseline_cnn_per_class_metrics.csv`
- `datasets/camvid/models/baseline_cnn_best.pth`

The recorded test metrics include micro precision, recall and F1, macro precision, recall and F1, test loss and exact-match accuracy. The committed reference run reports micro F1 of approximately 0.830 and macro F1 of approximately 0.484. Exact-match accuracy is 0.0, meaning none of the test images had every one of the 29 labels predicted exactly correctly. This is a strict metric in a multi-label task and should be read alongside per-class and micro/macro metrics.

Per-class results must be interpreted using positive and negative support. Some classes have no positive examples in the 124-image test split, so precision/recall or Average Precision may be undefined or uninformative for those classes. Other classes have very small support. In addition, the baseline run has classes for which recall is zero, showing that the model does not identify all classes effectively. The high micro score should therefore not be treated as uniformly strong performance across all 29 classes.

The sequence-based split is useful for avoiding sequence leakage, but the test set is only one unseen sequence. Results are an initial baseline, not a claim of broad real-world generalisation.

### 05 — Baseline segmentation CNN

**File:** `notebooks/05_baseline_segmentation_cnn.ipynb`

This notebook establishes the initial pixel-level semantic segmentation workflow. Unlike Notebook 04, its output is a class label for each pixel in the image.

The data pipeline uses image tensors with three channels and integer target masks. A validated batch example has image shape `[8, 3, 224, 224]`, logits shape `[8, 29, 224, 224]`, and target/prediction shapes `[8, 224, 224]`.

**Important interpretation points:**

- The 29 output channels represent the configured semantic classes.
- Target masks contain class IDs, not RGB colour triplets.
- The ignore label `255` must be excluded from loss and metric calculations.
- A successful forward pass verifies tensor compatibility; it does not prove that segmentation quality is good.
- Inspect input, ground-truth mask and predicted mask together.
- Use per-class IoU and mean IoU (mIoU), with the averaging and ignored-pixel handling stated explicitly. Small and infrequent classes can perform much worse than the aggregate score suggests.

The valid Bluechannel image-mask set has 700 pairs. The excluded `Seq05VD_f02610` record should not be counted as a valid converted-mask pair.

### 06 — Improved segmentation with U-Net and ResNet18

**File:** `notebooks/06_improved_segmentation_unet_resnet18.ipynb`

This notebook explores a stronger semantic segmentation architecture using a ResNet18 encoder with a U-Net-style decoder. It reuses the validated 700-image sequence-based segmentation split and the established class mapping.

The configuration in the notebook includes:

| Parameter | Value |
|---|---:|
| Seed | 42 |
| Image size | 320 × 240 (width × height) |
| Classes | 29 |
| Ignore index | 255 |
| Batch size | 8 |
| Data-loader workers | 2 |
| Maximum epochs | 40 |
| Early-stopping patience | 7 |
| Encoder learning rate | 0.0001 |
| Decoder learning rate | 0.001 |
| Weight decay | 0.0001 |
| Dice loss weight | 1.0 |
| Class-weight power | 0.5 |
| Class-weight bounds | 0.5–5.0 |

The configured best-checkpoint path is `datasets/camvid/models/improved_unet_resnet18/best_unet_resnet18.pth`.

**How to interpret results:** Compare this experiment with the baseline segmentation model using the same test split, class mapping, ignore-label treatment and metric definitions. Inspect per-class IoU and qualitative overlays, not only aggregate mIoU. The architecture and configuration alone do not establish that the improved model outperforms the baseline; use the actual completed training and evaluation outputs to make that conclusion.

### 07 — ResNet18 transfer learning

**File:** `notebooks/07_resnet18_transfer_learning.ipynb`

This notebook explores transfer learning using a ResNet18-based model for road-scene image classification. It should be interpreted as an image-level classification experiment and compared with Notebook 04 using the same sequence-based train/validation/test split and the same 29 class definitions.

When executing or reviewing this notebook, record the pretrained weight source, input normalisation, frozen/fine-tuned layers, optimiser and learning rates, stopping criterion, checkpoint path and evaluation metrics from its configuration and outputs. Compare micro and macro metrics and per-class support; do not claim improvement from training loss alone.

### 08a — CamVid segmentation evaluation

**File:** `notebooks/08a_segmentation_evaluation.ipynb`

Evaluates Notebook 06's best U-Net/ResNet-18 checkpoint on the sequence-held-out CamVid test frames. It uses the checkpoint's own source-label mapping, 320 × 240 input size, and ImageNet normalization, then writes aggregate and per-class metrics, qualitative overlays, and per-frame segmentation context for Notebook 08b.

### 08b — Road-user detection

**File:** `notebooks/08b_object_detection.ipynb`

Runs pretrained YOLO11n road-user detection (or the fine-tuned checkpoint selected by `VISDRONE_DET_WEIGHTS`) and the saved scene classifier on the CamVid demo frames. It exports detections, counts, annotated frames/video and JSONL records matching `common_schema.json`. When VisDrone DET validation data is available, the notebook evaluates the full 548-image split with a mapped-category AP@0.5 diagnostic and count MAE. This is not the official evaluator. CamVid provides semantic masks rather than instance boxes, so no CamVid detection mAP or instance-count MAE is claimed.

### 08c — VisDrone detector training

**File:** `notebooks/08c_visdrone_detector_training.ipynb`

Converts the VisDrone DET train Parquet shards into YOLO-format labels, maps supported VisDrone categories to the six project classes, and creates a seeded 90/10 train/internal-validation split. It fine-tunes pretrained YOLO11n, then evaluates the selected checkpoint on all 548 public DET validation images and writes metrics under `datasets/camvid/outputs/object_intelligence/`. The public split is not used for training or checkpoint selection. Training data, cache files, and model weights stay outside version control.

### 09a — Multi-object tracking

**File:** `notebooks/09a_multi_object_tracking.ipynb`

Consumes the video and detection CSV from 08b, associates detections into tracks, estimates trajectories, and reports demo artifacts. With VisDrone-MOT validation present, it also evaluates all seven labeled sequences using mapped-category MOTA, IDF1, precision/recall, identity switches, and matched footpoint error. These are project diagnostics, not official VisDrone toolkit scores. An image-to-ground-plane homography is required for physical speed units.

### 09b — Traffic-movement analytics

**File:** `notebooks/09b_traffic_movement_analytics.ipynb`

Consumes the CamVid demo tracks from 09a and exports proximity pairs, abrupt heading changes, optional polygon-region occupancy/transitions and integrated frame records. These indicators are research-screening signals, not validated collision or safety alerts.

## Reading model outputs and evaluation results

Use metrics that match the task:

| Task | Useful metrics | Interpretation |
|---|---|---|
| Multi-label image classification | Micro/macro precision, recall and F1; per-class Average Precision; exact-match accuracy | Class-presence prediction quality across images |
| Semantic segmentation | Per-class IoU, mIoU, Dice | Pixel-level overlap between predicted and reference regions |
| Object detection | AP, per-class precision and recall when annotations are available | Object localisation and classification; use the official evaluator for benchmark claims |
| Object counting | MAE when instance-level reference counts are available | Difference between predicted and reference counts |
| Multi-object tracking | MOTA, IDF1, precision/recall, ID switches and footpoint error | Frame-matched tracking baseline; use the official evaluator for benchmark claims |
| Runtime | FPS, latency | Processing throughput and responsiveness |

For classification, micro metrics aggregate decisions across labels and are influenced by frequent classes. Macro metrics average across classes and reveal whether rare classes are being neglected. Exact-match accuracy is especially strict for a 29-label prediction because every label for an image must be correct.

For segmentation, mIoU can conceal weak results on small classes. Always inspect per-class metrics and qualitative examples. State whether ignored pixels and absent classes are excluded from metric averaging.

Learning curves should be read together: decreasing training loss with increasing validation loss can indicate overfitting; high, flat losses can indicate underfitting or a data/label/optimisation problem. Use validation data for model selection and reserve the test split for final evaluation.

## Remaining data and evaluation limitations

The VisDrone validation splits use a project-specific mapped-category protocol; these results are not official VisDrone toolkit scores. UA-DETRAC is not included or evaluated. Camera calibration, physical distance validation, and risk ground truth are also unavailable, so movement indicators remain in image space and are not validated safety predictions. Do not present synthetic tests or the CamVid demo as benchmark results.

The generated proximity and direction-change indicators are not validated conflict predictions. Camera-motion compensation, calibrated physical distances, broader sequence evaluation and domain-shift testing remain needed before drawing operational conclusions.

## Reproducibility checklist

Before running a notebook:

- [ ] Confirm the project root and dataset paths.
- [ ] Confirm the required metadata and mask files exist.
- [ ] Run the preceding data-preparation notebooks when their outputs are missing or stale.
- [ ] Check the active class list and mask encoding expected by the model.
- [ ] Review missing records, unknown colours and ignored-pixel counts.
- [ ] Confirm the runtime has sufficient memory and select GPU where appropriate.
- [ ] Record configuration changes and library versions.

After running a notebook:

- [ ] Confirm that training or evaluation completed without errors.
- [ ] Inspect learning curves and sample predictions.
- [ ] Confirm the checkpoint and metric files were written to the expected locations.
- [ ] Record test sample counts and metric definitions.
- [ ] Review per-class results and class support before drawing conclusions.

## Constraints and limitations

- CamVid is a finite dataset; results may not generalise to different roads, regions, cameras, weather or traffic conditions.
- The sequence-based split reduces temporal leakage but leaves only one sequence in the test set.
- Class imbalance and absent classes in a split can make some per-class metrics undefined or misleading.
- The Bluechannel conversion excludes one known record because of unmapped annotation colours.
- The 20-pixel image-level presence threshold can omit very small objects.
- Training time and feasible batch size depend on the available GPU and memory.
- Video tracking can be affected by occlusion, camera movement, frame gaps and missed detections.
- Distance and speed estimation require calibration and suitable geometric assumptions.
- This is an academic prototype; model outputs are not operational safety instructions.

## Contribution and documentation

- Keep notebook filenames and numbering consistent with the repository.
- Keep configuration values in clearly identified notebook cells.
- Preserve the established split and class mapping when comparing experiments.
- Do not silently change label encoding, ignore-index handling or metric definitions.
- Save important metrics and checkpoints under the existing `datasets/camvid/` structure or document any agreed change.
- Update this README when notebooks, data paths, configurations or outputs change.
- Maintain the system-level component description separately in [architecture.md](architecture.md).

