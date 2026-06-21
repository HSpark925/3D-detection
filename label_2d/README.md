# label_2d — CPU-only 2D labeling toolkit

The no-GPU label-handling slice of `detection_2d`. Everything here runs on a
plain CPU node: dataset assembly, review-bundle building, the offline review
web tool, and label/video rendering. No PyTorch, Ultralytics, SAM, or
open-vocabulary detectors are required.

> Anything that needs a GPU — model training (`train.py`, `finetune_er.py`),
> model inference / video prediction, ONNX export, the auto-labeling detectors
> (`auto_label_frames.py`, `multimodel_autolabel.py`), and the SAM-tracking
> "Train 2D" review server (`review_server.py`) — was intentionally left in
> `detection_2d` and not migrated here.

## Setup

```bash
python -m pip install -r requirements.txt
```

## Layout

```
configs/                   18-class YOLO data.yaml definitions (640 / 960)
autolabel/                 dataset assembly + rendering (CPU)
labeling_server/           review-bundle build + apply (CPU; no SAM server)
```

## Dataset assembly (`autolabel/`)

| Script | What it does |
| --- | --- |
| `merge_datasets.py` | Symlink-merge several YOLO datasets into one, with per-source prefixes and a combined `data.yaml`. |
| `build_er_finetune.py` | Build an Experience-Replay mix (new verified data + sampled prior train + all prior val) via symlinks. |
| `prepare_replay_finetune.py` | Turn an auto-label run's `accepted.jsonl` into top-1 pseudo labels + an 18-class replay dataset. |
| `render_label_video.py` | Render accepted pseudo-labels over a frame directory as an MP4. |
| `render_multiview_autolabel_video.py` | Render multi-camera auto-label JSON outputs as one review MP4. |
| `car_frames_video.py` | Make an MP4 of every train frame containing a car (class 1), boxes drawn. |

## Review pipeline (`labeling_server/`)

The review workflow is fully offline — `build_review_tool.py` emits a
self-contained HTML page you open in a browser; the SAM-assisted tracking
backend was **not** migrated (it needs a GPU).

| Script | What it does |
| --- | --- |
| `build_review_tool.py` | Build a self-contained offline HTML tool to review auto-label frames (keep/discard, per-box edit, draw boxes). Exports `review_decisions.json`. |
| `build_mcity_review.py` | Build a review bundle from a YOLO-format dataset (`images/{train,val}` + labels). |
| `precompute_duplicates.py` | Find byte-identical duplicate frames in a bundle and write `duplicates.json` for the UI. |
| `upgrade_bundle_resolution.py` | Re-point a bundle's `frames/` symlinks at higher-resolution source images (labels are normalised, so no relabel). |
| `apply_review.py` | Turn `review_decisions.json` + an auto-label run's `accepted.jsonl` into a verified train/val YOLO dataset. |
| `apply_review_bundle.py` | Apply review edits back onto an **already-saved** dataset (a bundle built by `build_mcity_review.py`). Writes a fresh dataset (`--out`) or overwrites labels in place (`--in-place`). |

## Typical flow

```bash
# 1. Build a review bundle from a dataset (or from an auto-label run)
python labeling_server/build_mcity_review.py \
  --data /fs/scratch/PAS2119/year_5_data/mcity_2d \
  --out  autolabel_runs/mcity_2d_review

# 2. Dedupe + build the offline review HTML
python labeling_server/precompute_duplicates.py --bundle autolabel_runs/mcity_2d_review
python labeling_server/build_review_tool.py --run autolabel_runs/mcity_2d_review

# 3. Open autolabel_runs/mcity_2d_review/review/index.html, review, export review_decisions.json

# 4. Apply decisions -> verified YOLO dataset
python labeling_server/apply_review.py \
  --run autolabel_runs/mcity_2d_review \
  --decisions review_decisions.json \
  --out autolabel_runs/mcity_2d_review/verified

# 5. (optional) Merge / build replay mixes for training elsewhere
python autolabel/merge_datasets.py --source keep:.../verified --source mcity640:.../final_2d --out .../mcity_2d
```

### Editing a previously-saved dataset (prev groups' final-2D labels)

```bash
# load the saved dataset into a review bundle
python labeling_server/build_mcity_review.py --data /path/to/final_2d --out autolabel_runs/final_2d_review
python labeling_server/build_review_tool.py --run autolabel_runs/final_2d_review

# edit in the browser, export review_decisions.json into the bundle dir, then:
# non-destructive (new dataset):
python labeling_server/apply_review_bundle.py \
  --bundle autolabel_runs/final_2d_review --data /path/to/final_2d --out /path/to/final_2d_reviewed
# or overwrite the original dataset's labels in place:
python labeling_server/apply_review_bundle.py \
  --bundle autolabel_runs/final_2d_review --data /path/to/final_2d --in-place
```

The class map (`configs/data_640.yaml`) is the default `--class-yaml` for every
script that needs one.
