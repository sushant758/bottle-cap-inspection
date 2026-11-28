# Datasets

Every dataset below was downloaded and audited before any training. No dataset is redistributed in this repository. **Licenses were not verified one by one**: check the license on each dataset page before reusing the data.

## How the datasets were audited

1. Count images per split and **unique source images**. Roboflow exports contain augmented copies of the same photo; the source name is the part of the file name before `.rf.`. Some "1000 image" datasets had about 100 real images.
2. Check classes, boxes per image, polygon vs box labels, empty label files.
3. Look at random samples with the boxes drawn on them (class names and label quality).
4. Apply a rule written **before** looking at the last candidates: classes must match the task (cap present / absent / defect), at least **100 unique training images**, at least **30 boxes per class**, labels visibly correct.

## Used

### 1. Bottle detection: `conv`
- Source: Roboflow Universe, `tpicbxaiproject/bottle-detection-conveyor`, **version 16**.
- Classes: `bottle` (1 class).
- Raw export: train 3492 files (**1017 unique**), valid 388 files (380 unique), test empty. 588 training images have empty label files; they are real background frames, so they were **kept as negatives**.
- Processing: one copy per source image for training (1017). The 380 unique validation images were shuffled (seed 42) and split 50 / 50 into **val 190** and **test 190**, because the original test split was empty.
- Content: a real conveyor with metal rollers, clear plastic (PET) bottles, plain brown paper background. Caps are not visible.
- Weak points: one factory and one background. The val / test frames come from the same video(s) as training, so scores are optimistic.

### 2. Defect detection: `coke_defect`
- Source: Roboflow Universe, `machinevisionfinalproject/coke-bottle-defects-detection-fy8mp`, **version 1**.
- Classes (in order): `Cap-Defect`, `Filling-Defect`, `Label-Defect`, `Wrong-Product`, `cap`, `coca`, `filled`, `label`.
- Raw export: train 452 files (**144 unique**), val 37 (36 unique), test 23 (23 unique). About 5.3 boxes per image.
- Processing: polygon labels converted to bounding boxes (min / max of the polygon points). No other change.
- Content: hand-held or table photos of branded bottles (Coke, Sprite, Fanta), **not a conveyor**.
- Assumption: the lowercase classes (`cap`, `coca`, `filled`, `label`) are the normal parts and the capitalised ones are defects. This matches the per-class results but was not confirmed in the dataset documentation.
- Leakage check on source images: 3 shared between train and val, 1 between train and test, none between val and test.

### 3. Cap-state classification: Kaggle `bottle-cap`
- Source: Kaggle, `uzairahmad1434/bottle-cap` (folder `bottle cap.v3i.yolo26`, YOLO format).
- Classes: `Capped bottle`, `UnCapped bottle`. Labels are one box per whole bottle.
- Sizes: train 266 (125 capped / 141 uncapped), val 72 (33 / 39), test 38 (25 / 13). All images are unique.
- Content: home photos on floors, sofas and tables, several bottle brands, cap colours blue / red / green. Not a conveyor.
- Two crop versions were built from the boxes:
  - **Full-bottle crops** (10% padding): the classifier stayed at about 0.55 accuracy, equal to the majority baseline (0.542). The crops are about 2.3 times taller than wide and the validation centre-crop removed the cap.
  - **Square top-of-bottle crops** (cap and neck, resized to 224 x 224): this fixed the problem. The crop uses `side = min(max(box_w, 0.30 * box_h) * 1.2, image_w, image_h)`, starting `0.15 * side` above the top of the box and centred horizontally (`models/cap_crop.py`).

### 4. Demo video: no training data
- The final demo uses a COCO-pretrained YOLO model (`yolo11x.pt`, trained by Ultralytics on COCO) and a hand-written rule. No dataset was used to train it.
- The demo clip: 23 s, 25 fps, one capping machine, clear glass bottles, black caps. **Source and credit: to be added by the author.**

## Rejected

| Dataset (Roboflow Universe) | What it contains | Why it was rejected |
|---|---|---|
| `unipolar-automation-ltd/bottle-cap-detection-2` | `Loose_cap`, `No_Caps`, `With_cap`; 369 train files | Only **123 unique** images, heavy augmentation (inverted colours, noise, grayscale), `With_cap` has just 90 training boxes, one sampled label looked wrong (a green cap ring labelled `No_Caps`) |
| `sweetlove/bottle_cap_detection-c5von` (v1) | `Foreignobject`, `Rust`, `Scratch`, `indentation`; polygons | Cap **surface** defects, wrong task; only **27 unique** training images |
| `project-jxzvy/bottle-cap-iuzcs` (v1) | `Broken Cap`, `Good Cap`, `Loose Cap`, `No Cap` | Only **11 unique** training images (32 files) |
| `palmy/cap-bottle-eata8` (v1) and `tanmay-k2cjq/cap-bottle-eata8-nhxyr` (v1) | `Blue`, `Green`, `Milk`, `Red` (cap colours) | The two are **identical copies** (same source images and counts); colour classes only; **34 unique** images |
| `sukachathum/detecting-cap-bottle` (v3) | `damaged_cap`, `good_cap`, `no_cap` | Same bottle on the same grey background in almost every image; `no_cap` has only **4** training images |
| `test-9ogdi/combined-bottle-and-cap-bottle` (v2) | Loose caps photographed from above | Class names were Roboflow metadata text, the classes describe cap colour or type, not present / absent, one sampled box covered the whole image |

## Considered but not used

- Wine bottling dataset on Mendeley Data: bottles in boxes, not on a conveyor.
- MVTec AD (bottle category): top-down view; it would not transfer to a side view of a conveyor. Anomaly detection (PatchCore) was an optional idea and was never built.

## If you reuse this

- Read the license of every source page above.
- Re-count unique source images before trusting any image count.
- Expect a **domain gap** if your camera, bottles or background differ from these datasets. That is exactly what happened with the demo video (see `limitations.md`).