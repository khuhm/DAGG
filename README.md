# DAGG: Decoupled Anatomically-Guided Grounding

Official code for **DAGG (Decoupled Anatomically-Guided Grounding)**, a
two-stage free-text finding-grounding pipeline for 3-D chest CT.

> The public code and release documentation are being updated. Results obtained
> with the currently released checkpoints may differ from those reported in the
> paper.

The retrained checkpoint pair is available at
[`khuhm/DAGG`](https://huggingface.co/khuhm/DAGG). These released checkpoints
are not the unavailable historical paper/challenge-submission checkpoints.

## Native Stage 1 inference

The released Stage 1 checkpoint is a native ResEnc6 model, not the historical
nnU-Net model described by earlier versions of this README. Install the pinned
runtime dependencies and run it directly on an L/P/S native CT NIfTI in HU:

```bash
python -m pip install -r requirements-stage1.txt
python stage1_native.py \
  --input /path/to/native_ct.nii.gz \
  --checkpoint /path/to/stage1/model.pth \
  --config configs/stage1.json \
  --output /path/to/stage1_union.nii.gz \
  --device cuda
```

The output is a binary uint8 NIfTI restored to the input CT shape and affine.
Run `python stage1_native.py --help` for CLI syntax or
`python stage1_native.py --geometry-check` for a CPU synthetic geometry check.

## Stage 2

Stage 2 scores 6-connected components from the Stage 1 native binary mask
against ordered 2,560-dimensional Qwen3-Embedding-4B finding embeddings. It also
uses TotalSegmentator lung-lobe labels. The existing scripts remain available:

```bash
python generate_lesion_crops_parallel.py
python preprocess_ct.py
python process_embeddings.py
python train.py
python inference.py
```

These historical scripts require their path constants to be configured for a
local dataset. The exact candidate-generation settings used by the released
Stage 2 checkpoint, including native component reconstruction, are documented
in [`docs/reproducibility.md`](docs/reproducibility.md).

## Released-checkpoint records

- [`configs/stage1.json`](configs/stage1.json): complete native Stage 1 contract.
- [`splits/stage1_epoch0085.json`](splits/stage1_epoch0085.json): Stage 1 case IDs.
- [`splits/stage2_epoch0053.json`](splits/stage2_epoch0053.json): Stage 2 case IDs.
- [`docs/reproducibility.md`](docs/reproducibility.md): split recovery,
  official-validation usage, preprocessing, inference, and candidate extraction.

Both released checkpoints used the same 2,693-case training and 299-case
internal-validation partition of the 2,992-case official Challenge training
pool. The public `train.py` 2,692/300 default does not describe these weights.

## License

MIT. Third-party datasets, frameworks, and model weights retain their own
licenses. This research code is not a medical device.
