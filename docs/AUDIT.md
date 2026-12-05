# Audit of MicroDet 0.1 (commit a27d366)

Severity: **C** critical (results wrong or model unusable), **H** high, **M** medium.

## Baseline measured on the untouched code

`runs/microdet_drone/weights/best.ckpt`, legacy `eval_model` on every 7th image of the dataset (192 images,
all of them also training images), conf 0.35:

| metric | min_box=8 | min_box=0 |
| --- | --- | --- |
| precision | 0.0054 % | 0.0054 % |
| recall | 0.148 % | 0.148 % |
| detections per image | 95.8 | 97.3 |
| largest predicted box side | 14 px | 14 px |

The checkpoint records `epoch=39`, `best_metric=4.35e-07`. It does not detect people.

## Findings

| # | Sev | Issue | Where (legacy path) | Root cause | Fix | Verified by |
|---|-----|-------|---------------------|------------|-----|-------------|
| 1 | C | Boxes capped at 14 px | `assigners/center_assigner.py`, `model/loss/criterion.py`, `model/postprocess.py` | LTRB targets in pixels, clamped to `reg_max=7`; no stride scaling | distances in stride units, `reg_max=16` | `test_box_encoding_round_trip_per_stride` |
| 2 | C | IoU loss gave no gradient | `criterion.py`, `loss/dfl.py` | decoding under `torch.no_grad()` | differentiable decoding | `test_every_loss_part_produces_gradients` |
| 3 | C | ImageNet pretraining never loaded (0/330 tensors) | `backbone/shufflenetv2.py` | different parameter names, `strict=False`, errors swallowed | key remap, strict load | `test_imagenet_weights_fill_the_whole_backbone` |
| 4 | C | Inference preprocessing differs from training | `infer/run_infer.py` | ImageNet normalisation omitted | single shared pipeline stored with the model | `test_onnx_export_matches_pytorch`, predictor code path |
| 5 | C | Validation set = training set | `microdet.toml` | same images and annotations | explicit splits; loader rejects shared images | `test_train_and_val_must_not_share_images` |
| 6 | C | "mAP" was precision x recall | `train/validate.py` | proxy metric | pycocotools; threshold metrics reported separately | `test_coco_ap_is_not_precision_times_recall` |
| 7 | H | Multi-class impossible | dataset, criterion, postprocess | label forced to 0, class dim 1, class ids dropped | contiguous mapping throughout | `test_multiclass_category_mapping`, `test_train_resume_and_validate` |
| 8 | H | Loss over-normalised and unweighted | `criterion.py` | mean reduction then divided by positives again | normalise by summed target quality | gradient tests |
| 9 | H | Every level assigned every object | `center_assigner.py` | radius 4 x stride on all levels | task-aligned assigner (centre sampling kept as option) | gradient tests; training run |
| 10 | H | Silent weight mismatch | `train.py`, `run_infer.py` | `strict=False` | strict everywhere | `test_checkpoint_loading_is_strict_and_safe` |
| 11 | H | Implicit auto-resume | `train.py` | picked up `last.ckpt` unasked | resume only when requested; refuses to overwrite | `test_train_resume_and_validate` |
| 12 | M | 8 px minimum box at inference | config, `postprocess.py` | default filter | default 0 | `test_nms_keeps_classes_and_small_boxes` |
| 13 | M | Class-agnostic NMS, hardcoded "person" | postprocess, `run_infer.py` | single-class assumption | class-aware NMS, names stored in checkpoint | same |
| 14 | M | Category filter worked by accident | `train.py` | `class_names` read from the wrong table, default `["drone"]` matched nothing, which selected all | mapping from annotation categories | dataset tests |
| 15 | M | Packaging discovered `tmp*`; bytecode committed; three model builders (`microdet.py`, `model_wrapper.py`, `train.py` parsing) | repo | stale layout | `src/microdet`, one builder | clean wheel install |

## Data audit (`src/data/dataset`)

* 1,341 images, 4,549 boxes, one category (`human`), 1 negative image. No missing or corrupt files, no invalid boxes.
* 7 groups of byte-identical images.
* Many files are consecutive frames of the same scene; a random image split would leak.
* **Licensing risk:** a visual sample shows watermarks from commercial stock agencies (Shutterstock, Adobe Stock,
  Dreamstime). No licence or provenance file exists. Until the rights are established, do not redistribute the
  dataset or publish weights trained on it. It is already in Git history; nothing was removed or rewritten.

## Not audited

Dependency vulnerability scan; performance profiling of the training loop beyond a short sample.
