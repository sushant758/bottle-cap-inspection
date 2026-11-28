# Limitations

This is a learning project and a demo. Read this file before you trust any number or claim from the repository.

## 1. What is and is not claimed

| Claim | Status |
|---|---|
| Three models were trained and scored on their own test splits | True (numbers in the README) |
| The trained models detect bottles / caps in the demo video | **False.** They did not transfer to it |
| The demo video shows CAP / NO CAP labels and a count | True, produced by a **pretrained detector plus a hand-written rule** |
| The cap / no-cap rule is accurate | **Not measured** |
| The count in the demo video is correct | **Not measured** against a manual count |
| The system works on a real production line | **No**, never tested on one |
| Real-time performance | **No claim.** Processing was offline and no FPS benchmark was run |

## 2. Demo pipeline

- **The cap decision is rule based.** A bottle is CAP when a solid, cap-sized black blob is found on top of it in at least 3 frames; after that it stays green. Thresholds (`DARK_V`, blob width / height / shape tests, 3-frame vote, 60% position prior) were tuned by hand on this one clip, using a handful of frames and hand-measured boxes.
- **Black caps only.** A white, coloured or transparent cap would not be found.
- **Position prior.** Bottles whose centre is right of 60% of the frame width can never be labelled CAP. This encodes where the capping station is on this machine and this camera angle. It is configuration, not learning, and it must be re-set for another camera.
- **Possible early green.** A black cap still held by the machine arm just above an uncapped bottle could be read as that bottle's cap. This was not checked frame by frame.
- **The latch cannot undo mistakes.** Once a bottle is green it stays green. A wrong vote, or a track ID that switches to another bottle, keeps the wrong colour.
- **The percentage on a box is the bottle detector's confidence**, smoothed over the track. It is not the probability that the cap state is right. With the small `yolo11n` model it averaged around 50% on this clip, so the notebook uses `yolo11x` at 960 px; the effect of that change was not measured.
- **The detector is COCO, not trained for transparent glass.** Confidence is modest and boxes can flicker or merge when bottles touch. `vase` is accepted as a bottle class because clear glass bottles are sometimes called that.
- **Counting** uses the track ID and the bottle's box centre crossing a vertical line (right to left). If the tracker loses a bottle's ID near the line, that bottle can be missed or counted twice. This was not measured.
- **Boxes disappear after a bottle crosses the line.** This is on purpose: the area with the tightening wheels confused the detector, so it is not analysed.
- **Fixed camera and fixed line.** A moving camera, another angle or another resolution needs new line points and possibly new thresholds (pixel sizes are scaled from a 720p design).

## 3. Trained models (experiments, not used in the demo video)

- **Bottle detector:** trained on one conveyor with plastic bottles and a plain brown background. Validation and test frames come from the same footage, so the score is optimistic. The full-run test metrics are only in the notebook output.
- **Defect detector:** 144 unique training images, test set of 23 images. `Cap-Defect` is the weakest class (test AP50 0.67 on 7 instances, too few to be reliable). `Wrong-Product` (AP50 1.00) is learned from brand appearance (Coke, Sprite, Fanta), so it is not a general "wrong product" detector. 3 source images overlap between train and val, 1 between train and test.
- **Cap-state classifier:** test accuracy 1.0 on only **38** crops, and the same bottles appear at different angles, so near-duplicates across splits are likely. Stress tests (darker, blurred, shifted / zoomed crops) were mild. It was trained on home photos with coloured caps and was never evaluated on crops from a conveyor video.
- Training used a single seed; no repeated runs, no confidence intervals.

## 4. Data

- Every dataset comes from a different camera, room and bottle type. None of them contains the capping machine of the demo.
- Several datasets had far fewer real images than their size suggested (augmented copies). Counts were corrected by counting unique source images; the audit is in `docs/datasets.md`.
- Dataset licenses were not individually verified.

## 5. Evaluation gaps

- No ground-truth count for the demo clip (23 s, roughly four capping cycles, so a count of a few bottles is a tiny sample).
- No precision / recall for the cap rule.
- No cross-video test: everything about the demo was tuned and judged on one clip.
- Test sets are small (23 and 38 images for the two supervised tests), so the differences between configurations in the mini-runs (a few percent) are inside the noise.

## 6. Reproducibility

- The notebooks are Kaggle exports and use `/kaggle/input/...` paths. `02-training.ipynb` was merged from three separate Kaggle notebooks, each with different input datasets, so it is a record of the work and not a single "Run All" script.
- Roboflow dataset versions (v16, v1) are pinned in the notebooks, but Roboflow or Kaggle can change or remove datasets.
- Training on a GPU is not bit-for-bit repeatable; scores can differ slightly on a re-run.

## 7. Legal and ethical

- Ultralytics YOLO is released under AGPL-3.0 (a commercial license exists). Check the terms before commercial use.
- Datasets and the demo video belong to their authors. The demo video is not included unless the author has the right to share it.
- Do not use this project for safety-critical or real quality-control decisions.

## 8. What would make it a real system

1. Label about 50 frames of the target line and fine-tune a `no_cap` / `cap` detector, replacing the rule.
2. Hold out whole videos for testing, and compare counts with manual counts.
3. Make the tracking more robust at the counting line.
4. Benchmark speed on the target hardware (ONNX / TensorRT).
5. Test on footage from the real line, with the real bottles, caps and lighting.