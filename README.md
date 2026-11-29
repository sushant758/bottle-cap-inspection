# Bottle Cap Inspection and Counting

Detects bottles on a capping machine, marks each one **NO CAP** (red) or **CAP** (green) with a confidence value, and counts every bottle that crosses a line after the capping station.

Built end to end in Kaggle notebooks (free GPU, no local GPU).

![Demo](results/demo.gif)

*23 s clip of one capping machine, processed offline. Video credit: https://youtu.be/9ejPpJFH6W8?si=W3cKLhJO2I9uuaHG

---

## Summary

This repository is a **learning project and a demo, not a production inspection system**.

- I trained three models on public datasets (bottle detector, defect detector, cap-state classifier). They work on their own test splits, **but they did not transfer to the demo video** (clear glass bottles, black caps, a cluttered close-up). Nothing useful was detected with them.
- The **final demo video uses a different approach**: a COCO-pretrained YOLO detector for the bottles, plus a **hand-written rule** that looks for a solid black cap blob on top of each bottle. The cap / no-cap decision in the video is **rule based, not a trained model**.
- The rule and its thresholds were tuned by hand on this one fixed-camera clip. There is **no held-out evaluation** of the rule, and **no ground-truth comparison of the counts** (one 23 s clip, roughly four capping cycles).

I kept the failed attempt and its analysis in the repo on purpose, because the domain-gap lesson is the most useful part of the project.

## What the demo does

```
video frame
   |
   v
YOLO11x (COCO, classes: bottle + vase) --> ByteTrack (one ID per bottle)
   |
   v
cap rule: solid black blob, cap-sized, on top of the bottle
          (needs 3 positive frames, then the bottle stays green)
   |
   v
box + label  "NO CAP 62%" (red)  /  "CAP 71%" (green)
   |
   v
vertical counting line: bottle counted when its centre moves from the right to the left of the line
boxes are hidden once a bottle has crossed (the tightening-wheel area is intentionally not analysed)
   |
   v
annotated H.264 video + crossing_events.csv
```

Details worth knowing:

- **The percentage on each box is the bottle detector's smoothed confidence, not the probability of the cap state.** With the small `yolo11n` model it averaged around 50% on this clip, so the notebook uses `yolo11x` at 960 px.
- **Position prior:** bottles whose centre is right of 60% of the frame width can never be labelled CAP, because caps are only fitted left of that point on this machine. This is a fixed-camera setting (`CAP_ZONE_MAX_FRAC`), not something the model learned.
- **Counting line:** drawn from two picked points, then made perfectly vertical with the same length. Edit `RAW_P1` / `RAW_P2` in the config to move it.
- If the tracker loses a bottle's ID right at the line, that bottle can be missed or counted twice. This was not measured.

## The models I trained (experiments)

All three are YOLO11 nano models, trained in `notebooks/02-training.ipynb`. Every training run was preceded by a small pre-check (mini-run, decision rules written before looking at the results).

| Model | Data | Result | Notes |
|---|---|---|---|
| Bottle detector (`bottle_best.pt`), 1 class | Roboflow *bottle-detection-conveyor* (1017 unique train images) | Mini-run val mAP50 0.982 (10 epochs, 25% of the data). Final run: 50 epochs, see the notebook output for the full-run and test metrics | Single factory, plain brown background, **plastic** bottles. Optimistic score |
| Defect detector (`defect_best.pt`), 8 classes | Roboflow *coke-bottle-defects-detection* (144 unique train images, 37 val, 23 test) | **Test mAP50 0.917**, mAP50-95 0.798, precision 0.911, recall 0.872 | Per class test AP50: Cap-Defect **0.67** (only 7 test instances), Filling-Defect 0.88, Label-Defect 0.86, Wrong-Product 1.00, cap 1.00, coca 1.00, filled 0.92, label 1.00 |
| Cap-state classifier (`cap_cls_best.pt`), capped / uncapped | Kaggle *bottle-cap* (266 train, 72 val, 38 test crops) | Test accuracy **1.00** (38 crops). Stress test: dark 1.00, blur 1.00, shift/zoom 0.974 | Home photos of a few bottle brands. See the caveat below |

Caveats that matter:

- **Tiny validation and test sets.** A score of 1.0 on 38 crops is not evidence of a robust model. The same bottles appear at different angles, so near-duplicates across splits are likely.
- **Defect detector leakage check:** 3 source images are shared between train and val, 1 between train and test. Small, but the test score is still optimistic.
- **`Wrong-Product` (AP 1.00) is brand based.** The model learned Coke / Sprite / Fanta cues; it does not understand "wrong product" in general.
- **All images come from one room / one table** per dataset, with different cameras and backgrounds between datasets.
- The cap-state classifier first scored about **0.55, which equals the majority-class baseline (0.542)**. The cause was my own crop: tall bottle crops (height/width about 2.3) lost the cap to the validation centre-crop. Cropping a square around the cap and neck fixed it (test accuracy 1.0). The crop function is in `models/cap_crop.py`.

## Why the trained models failed on the demo video

My best explanation (not proven by a controlled test): domain gap. The training data was plastic PET bottles on a plain background, or branded bottles on a desk, or home photos with coloured caps. The demo is a close-up of a capping machine with clear glass bottles, black caps, metal rods in front, and bottle bodies cut off by the frame. The detector found nothing useful, so I switched approach instead of pretending it worked.

The honest fix would be to label about 50 frames of the target line and fine-tune a two-class detector (`no_cap`, `cap`). I decided against that for this project because of the labelling time, and used a pretrained detector plus a rule instead.

## Datasets

I audited every dataset by counting **unique source images** (Roboflow exports contain augmented copies that inflate the counts about 3x).

| Dataset | Used for | Decision |
|---|---|---|
| [bottle-detection-conveyor](https://universe.roboflow.com/tpicbxaiproject/bottle-detection-conveyor) (v16) | Bottle detector | Used. One copy per source image kept |
| [coke-bottle-defects-detection](https://universe.roboflow.com/machinevisionfinalproject/coke-bottle-defects-detection-fy8mp) (v1) | Defect detector | Used. Polygons converted to boxes |
| [bottle-cap (Kaggle)](https://www.kaggle.com/datasets/uzairahmad1434/bottle-cap) | Cap-state classifier | Used. Crops built from the original boxes |
| [bottle-cap-detection-2](https://universe.roboflow.com/unipolar-automation-ltd/bottle-cap-detection-2) | Cap state | Rejected: 123 unique images, shaky labels |
| [bottle_cap_detection](https://universe.roboflow.com/sweetlove/bottle_cap_detection-c5von) | Cap surface defects | Rejected: wrong task, 27 unique images |
| [bottle-cap-iuzcs](https://universe.roboflow.com/project-jxzvy/bottle-cap-iuzcs) | Cap defects | Rejected: 11 unique images |
| [cap-bottle-eata8](https://universe.roboflow.com/palmy/cap-bottle-eata8) and its copy [cap-bottle-eata8-nhxyr](https://universe.roboflow.com/tanmay-k2cjq/cap-bottle-eata8-nhxyr) | Cap colour | Rejected: duplicates, colour classes only, 34 unique images |
| [detecting-cap-bottle](https://universe.roboflow.com/sukachathum/detecting-cap-bottle) | Cap state | Rejected: one scene, only 4 `no_cap` training images |
| [combined-bottle-and-cap-bottle](https://universe.roboflow.com/test-9ogdi/combined-bottle-and-cap-bottle) | Cap state | Rejected: loose caps from the top, unusable class names |

No dataset is redistributed in this repository. Check each dataset's own license before reusing it.

## Limitations

- Demo accuracy is **not measured**: one clip, no manual ground truth, no precision or recall for the cap rule or the counting.
- The cap rule and its thresholds (`DARK_V`, blob size and shape tests, 3-frame vote, 60% position prior) were tuned by hand on this camera angle and lighting. A different video would need re-tuning.
- Black caps only. A white or coloured cap would not be found by the rule.
- Works with a fixed camera and a fixed counting line.
- The trained models are not used in the final video and are not validated on any real production line.
- Offline processing on a Kaggle GPU. No real-time claim is made and no FPS was benchmarked.
- The bottle detector (COCO) is not trained for transparent glass, so confidence is modest and detections can flicker.

## Repository structure

```
notebooks/
  01-data.ipynb        download, audit and prepare the datasets
  02-training.ipynb    bottle detector, defect detector, cap classifier (three Kaggle notebooks merged)
  03-demo.ipynb        final video: detection, cap / no-cap, line counting
models/                trained weights (experiments, not used in the demo video)
results/               demo gif, crossing_events.csv, training curves
docs/                  extra notes
```

## How to run

The notebooks are exports of Kaggle notebooks and use `/kaggle/input/...` paths. They are meant to be read and re-run on Kaggle, not as a local "Run All".

1. **01-data**: Internet ON. Add a Kaggle secret named `ROBOFLOW_API_KEY`. Add the Kaggle dataset `uzairahmad1434/bottle-cap` as input. Produces `bottle_project_data.zip`; upload it as a Kaggle dataset.
2. **02-training**: GPU. Add that dataset as input.
3. **03-demo**: GPU recommended, Internet ON (downloads `yolo11x.pt`). Add your own video as input and edit the config at the top of the first cell: `RAW_P1`, `RAW_P2` (line points), `MODEL`, `IMGSZ`, `DET_CONF`, `CAP_ZONE_MAX_FRAC`, `MAX_SECONDS`.

Python packages are listed in `requirements.txt`. The notebooks were run on Kaggle with Python 3.13 and Ultralytics 8.4.220.

## What I learned

- **Audit data before training.** Counting unique source images showed that some "1000-image" datasets had about 100 real images.
- **A model at the baseline is a data or pipeline bug, not a tuning problem.** The 0.55 classifier was my crop, not the model size.
- **Write the decision rules before you see the results**, then follow them.
- **Public datasets rarely transfer to a new camera.** Test on the target footage first, and be willing to change approach.
- **Small rules need testing too.** My first cap rule (count dark pixels) was fooled by a black cable; a stricter blob rule had no false positives on the frames I checked.

## Possible next steps

- Label about 50 frames of the target line and fine-tune a `no_cap` / `cap` detector to replace the rule.
- Measure counting accuracy against manual counts on more videos.
- More robust tracking at the line (recover from ID switches).
- Export to ONNX and benchmark real-time speed.

## License and credits

- Code in this repository: MIT, see `LICENSE`.
- Detection and tracking use [Ultralytics YOLO](https://github.com/ultralytics/ultralytics), which is released under AGPL-3.0 (a separate commercial license exists). Check their terms before commercial use.
- Datasets belong to their authors under their own licenses (links above).
- Demo video: credit and source **to be added**. The video is not included in the repository unless I have the right to share it.
