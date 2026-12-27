# Released-checkpoint reproducibility record

This document describes the retrained checkpoints currently published at
[`khuhm/DAGG`](https://huggingface.co/khuhm/DAGG). They are not the unavailable
historical paper/challenge-submission checkpoint pair.

> The public code and release documentation are being updated. Results obtained
> with the currently released checkpoints may differ from those reported in the
> paper.

## Checkpoint-specific splits

The public `train.py` default of 2,692/300 with seed 42 does not describe either
released checkpoint. The actual partition was recovered from the Stage 1 run
manifest and the Stage 2 frozen-input manifest, then checked against the
authoritative `MICCAI_challenge_dataset.json` membership rather than filename
prefixes.

| Checkpoint | Training | Internal validation | Selection |
|---|---:|---:|---|
| Stage 1, epoch 85 / step 14,365 | 2,693 | 299 | Maximum internal fixed-crop positive-union case-macro Dice |
| Stage 2, epoch 53 / step 1,431 | 2,693 | 299 | Minimum internal validation loss |

The two stages used identical case partitions. Both lists are unique and
disjoint; their 2,992-case union equals the authoritative Challenge training
pool. Neither list overlaps the authoritative 200-case Challenge validation
pool or its original 50-case subset.

- [`splits/stage1_epoch0085.json`](../splits/stage1_epoch0085.json)
- [`splits/stage2_epoch0053.json`](../splits/stage2_epoch0053.json)

The original validation set contains 50 cases and is an exact subset of the
expanded 200-case set. They therefore contain 200, not 250, distinct scans.

## Official-validation usage

The source records support the following conclusions for both the original 50
and expanded 200 (including their overlap):

| Purpose | Stage 1 | Stage 2 |
|---|---|---|
| Gradient training or fine-tuning | No; only the 2,693-case internal-training list was sampled | No; the production loop loaded `internal_train` only |
| Checkpoint selection | No; selection was internal positive-union Dice | No; selection was 299-case internal validation loss |
| Early stopping | No; Stage 1 completed its fixed 100 epochs | No; automatic early stopping was disabled and the run stopped at an explicit epoch boundary after epoch 103 |
| Threshold selection | No; sigmoid probability `>=0.5` was fixed and recorded as not tuned | No; raw-logit `>=0.5` was frozen after a predeclared seven-point sweep on the 299 internal cases; no official sweep was run |
| Other hyperparameter/model decisions | Records label official scores `diagnostic_only`; no record links them to a decision | The frozen config labels official validation `final_evaluation_only`; no record links it to a decision |

Stage 1 did compute expanded-200 diagnostic metrics during its training run.
That is evaluation, not checkpoint selection: the immutable run manifest names
the internal metric as the only selection metric and the checkpoint is epoch
85 even though training continued through epoch 100. Stage 2 official inference
and the original-50/expanded-200 comparison occurred only after the epoch-53
checkpoint and internal threshold were frozen.

The records directly establish data-loader membership and automated selection
behavior. As with any artifact audit, they cannot independently prove that a
person never viewed a diagnostic before making an undocumented decision. The
author-provided study context states that Challenge validation was reserved for
inference/evaluation, and no conflicting record was found.

Supporting immutable record identities:

- Stage 1 `run_manifest.json`, config digest
  `e5f1f80d9a96aea0ae5203ef09c1dae5dbb5c7598156fea48db856ddc83f34c6`.
- Stage 2 `FROZEN_INPUT_MANIFEST.json`, digest
  `57e2251b559d49804a9d373c2826cff0873d60dce9ba97939395557ad1da0d6f`.
- Authoritative Challenge manifest SHA-256
  `3a66087608d5d0177a30c0238845a7e53518fcd82f8f41283a7d14fc02b37e6a`.
- Original-50 case-ID digest
  `3b7f972a8c67a9a6b200181bc9596c41447e54e24f2aac6281135539c4b4c216`;
  membership was verified as an exact subset of the Challenge 200.

## Native Stage 1 workflow

`stage1_native.py` is a self-contained publication copy of the implementation
used for native inference with the released Stage 1 checkpoint. It does not use
the historical nnU-Net inference workflow.

The input contract is a 3-D NIfTI CT in source H/W/D array order and HU units.
The recorded ReX source orientation is L/P/S; the script rejects a different
orientation instead of silently reorienting it. It constructs a centered
physical grid at world Z/Y/X spacing 1.0/0.7/0.7 mm, saves the model array as
D/H/W (target native axes 2/0/1), and linearly resamples with -1000 HU fill.
It clips to `[-1000,378]` and applies
`(HU - (-551.0087749977248)) / 304.0960789528615`.

Those statistics are the exact case-balanced mean and population standard
deviation of clipped lesion-union voxels over all 2,992 official Challenge
training-pool cases. Ground truth was used once to estimate the fixed constants,
not to normalize an inference CT. Challenge validation was excluded.

Inference uses a 256x416x416 D/H/W window, symmetric air padding, 50% overlap,
Gaussian blending with sigma scale 0.125, window batch 2, CUDA BF16 model
execution, FP32 sigmoid/accumulation, no TTA, and probability `>=0.5`. There is
no component filtering or other Stage 1 postprocessing. The binary saved-grid
mask is restored once with nearest-neighbor affine resampling to the input H/W/D
shape and written as uint8 with the input affine, qform, and sform.

```bash
python -m pip install -r requirements-stage1.txt
python stage1_native.py \
  --input /path/to/native_ct.nii.gz \
  --checkpoint /path/to/stage1/model.pth \
  --config configs/stage1.json \
  --output /path/to/stage1_union.nii.gz \
  --device cuda
```

Use `python stage1_native.py --geometry-check` for the CPU synthetic geometry
check. Real inference is GPU-oriented; the recorded window batch used about
46 GiB of allocated GPU memory on representative scans.

## Candidate extraction for Stage 2

Stage 2 requires candidates derived from the native Stage 1 binary mask:

1. `scipy.ndimage.label` with its default 3-D structure (6-connectivity).
2. Retain every component; no minimum-voxel or probability filter. Empty Stage
   1 masks produce zero candidates.
3. Center a crop on each component bounding box. Each axis is the larger of
   1.3 times the component extent and the physical minimum
   56.25x56.25x48.0 mm in native H/W/D order. Zero-pad beyond image bounds.
4. Crop the CT, component, and TotalSegmentator labels 10--14 on identical
   native bounds. Lobe fractions are ordered LUL, LLL, RUL, RML, RLL; relative
   coordinates are the crop-center offset from the combined-lung-box center,
   divided by lung-box size.
5. Resample crops to 0.703125/0.703125/1.0 mm H/W/D spacing (linear CT,
   nearest-neighbor labels). Clip CT to `[-999,205]`, normalize with
   `(-549.9546508789062,312.59503173828125)`, and crop/pad the Stage 2 tensor to
   48x80x80 D/H/W.

The released Stage 2 run used all 26,778 training and 3,138 internal-validation
candidates from this frozen pipeline. Ground-truth overlap created training
labels but did not create proposal boxes. Validation/inference proposal geometry
uses only Stage 1 output, CT geometry, and anatomy. End-to-end inference selects
Stage 2 raw logits `>=0.5` and unions the corresponding whole native Stage 1
components per finding.
