# Final Guide: Sim-Real Co-Training for PointPillars with Custom Objects

## 1. Goal

Apply the sim-real co-training idea from the paper to a **3D detector**, especially **PointPillars / OpenPCDet-style training**, while keeping the detector's normal **epoch-based training loop**.

The paper's main training idea is:

```text
Train using both real-world data and simulation data.
Control the ratio between real and sim during training.
```

The paper formulates this as:

```text
L_total = alpha * L_sim + (1 - alpha) * L_real
```

where:

```text
alpha = probability / weight of simulation data
1 - alpha = probability / weight of real data
```

In the original paper, this is closer to **batch-level sampling / step-based training**.

For PointPillars, we want to approximate the same idea while still using epoch-based training.

---

## 2. Core Problem: Epoch-Based Training vs Ratio-Based Sampling

A classical epoch means:

```text
1 epoch = every sample in the training dataset is visited once
```

If we simply concatenate real and simulation data:

```text
train_dataset = real_dataset + sim_dataset
```

then the effective training ratio is controlled by raw dataset size.

Example:

```text
N_real = 1,000
N_sim  = 50,000
```

Raw concatenation gives:

```text
real fraction = 1,000 / 51,000 ≈ 2%
sim fraction  = 50,000 / 51,000 ≈ 98%
```

With:

```text
batch_size = 8
```

Expected real samples per batch:

```text
8 * 0.02 = 0.16 real samples per batch
```

Probability that a batch has zero real samples:

```text
0.98^8 ≈ 85%
```

So most batches will contain no real data.

This is bad if the final deployment target is the real LiDAR domain.

---

## 3. Recommended Adaptation for PointPillars

Use **Option 2: repeat real data while co-training with simulation data**.

Instead of changing the whole training loop into step-based sampling, create an effective epoch dataset like:

```text
mixed_dataset = repeated_real_dataset + sim_dataset
```

This lets the training loop remain epoch-based, but the real/sim ratio becomes controlled.

---

## 4. Recommended First Ratio

Start with:

```text
30% real
70% simulation
```

This corresponds to:

```text
real : sim = 3 : 7
≈ 1 : 2.33
```

This is between:

```text
1 : 2  -> 33% real / 67% sim
1 : 3  -> 25% real / 75% sim
```

So 30/70 is a reasonable first setting.

Recommended first run:

```text
target ratio = 30% real / 70% sim
batch_size = 8
epochs = 80
validation = real-only validation
checkpoint = best real validation AP
```

---

## 5. Why Batch Size 8 Helps

With:

```text
batch_size = 8
real fraction = 0.30
sim fraction = 0.70
```

Expected batch composition:

```text
real = 8 * 0.30 = 2.4 samples
sim  = 8 * 0.70 = 5.6 samples
```

Probability of zero real samples in a batch:

```text
0.70^8 ≈ 5.8%
```

So about:

```text
94.2% of batches contain at least one real sample
```

This is much better than raw concatenation.

---

## 6. Repeat Factor Formula

Let:

```text
N_real = number of real frames
N_sim  = number of simulation frames
K      = real repeat factor
```

To target:

```text
p_real = 0.30
p_sim  = 0.70
```

use:

```python
K = ceil((0.30 / 0.70) * N_sim / N_real)
```

General formula:

```python
K = ceil((target_real_fraction / target_sim_fraction) * N_sim / N_real)
```

where:

```python
target_sim_fraction = 1.0 - target_real_fraction
```

Example:

```text
N_real = 1,000
N_sim  = 50,000
target_real_fraction = 0.30
```

Then:

```python
K = ceil((0.30 / 0.70) * 50000 / 1000)
K = ceil(21.43)
K = 22
```

Effective dataset:

```text
real_effective = 22 * 1,000 = 22,000
sim_effective  = 50,000
total_effective = 72,000
```

Actual real fraction:

```text
22,000 / 72,000 ≈ 30.6%
```

---

## 7. Dataset Wrapper Design

Implement a wrapper dataset that repeats real data and appends simulation data.

```python
import math
from torch.utils.data import Dataset


class MixedRealSimDataset(Dataset):
    def __init__(
        self,
        real_dataset,
        sim_dataset,
        real_repeat=1,
        sim_repeat=1,
        add_domain_flag=True,
    ):
        self.real_dataset = real_dataset
        self.sim_dataset = sim_dataset

        self.real_repeat = real_repeat
        self.sim_repeat = sim_repeat
        self.add_domain_flag = add_domain_flag

        self.num_real = len(real_dataset)
        self.num_sim = len(sim_dataset)

        self.real_effective_len = self.num_real * self.real_repeat
        self.sim_effective_len = self.num_sim * self.sim_repeat

        self.total_len = self.real_effective_len + self.sim_effective_len

    def __len__(self):
        return self.total_len

    def __getitem__(self, idx):
        if idx < self.real_effective_len:
            real_idx = idx % self.num_real
            data_dict = self.real_dataset[real_idx]

            if self.add_domain_flag:
                data_dict["domain"] = "real"
                data_dict["is_sim"] = False

            return data_dict

        sim_idx = (idx - self.real_effective_len) % self.num_sim
        data_dict = self.sim_dataset[sim_idx]

        if self.add_domain_flag:
            data_dict["domain"] = "sim"
            data_dict["is_sim"] = True

        return data_dict


def compute_real_repeat_for_target_ratio(
    num_real,
    num_sim,
    target_real_fraction=0.30,
):
    assert num_real > 0
    assert num_sim > 0
    assert 0.0 < target_real_fraction < 1.0

    target_sim_fraction = 1.0 - target_real_fraction

    real_repeat = math.ceil(
        (target_real_fraction / target_sim_fraction)
        * num_sim
        / num_real
    )

    return max(real_repeat, 1)
```

Example usage:

```python
target_real_fraction = 0.30

real_repeat = compute_real_repeat_for_target_ratio(
    num_real=len(real_dataset),
    num_sim=len(sim_dataset),
    target_real_fraction=target_real_fraction,
)

mixed_dataset = MixedRealSimDataset(
    real_dataset=real_dataset,
    sim_dataset=sim_dataset,
    real_repeat=real_repeat,
    sim_repeat=1,
    add_domain_flag=True,
)

train_loader = DataLoader(
    mixed_dataset,
    batch_size=8,
    shuffle=True,
    num_workers=NUM_WORKERS,
    collate_fn=collate_fn,
)
```

---

## 8. Important Warning: Epoch Size Increases

Repeating real data increases the effective dataset size.

Example:

```text
N_real = 1,000
N_sim  = 50,000
real_repeat = 22
batch_size = 8
```

Effective dataset size:

```text
22,000 + 50,000 = 72,000
```

Iterations per epoch:

```text
72,000 / 8 = 9,000 iterations per epoch
```

Real-only training would have:

```text
1,000 / 8 = 125 iterations per epoch
```

So:

```text
80 epochs on the mixed dataset
```

is much more training than:

```text
80 epochs on real-only data
```

Monitor:

```text
training time
real validation AP
overfitting
learning-rate schedule behavior
```

If training becomes too long, consider:

```text
downsampling sim
limiting max sim samples per epoch
reducing epochs
using a smaller effective mixed dataset
```

But note: limiting samples per epoch makes the setup closer to step-based sampling.

---

## 9. Validation Rule

Use:

```text
train = repeated real + sim
val   = real only
test  = real only
```

Do **not** choose checkpoints using mixed real+sim validation.

The deployment domain is real LiDAR, so checkpoint selection should be:

```text
best real validation AP
```

Do not select based on:

```text
lowest training loss
best sim AP
mixed validation AP
```

---

## 10. Suggested Experiment Plan

Run these configurations:

### Experiment A: Pretrained + Real-Only

Purpose:

```text
baseline for how much the pretrained detector adapts using only real data
```

Setup:

```text
init = pretrained PointPillars
train = real only
val = real only
```

---

### Experiment B: Pretrained + Sim-Real Co-Training

Purpose:

```text
main experiment
test whether simulation improves real-domain AP
```

Setup:

```text
init = pretrained PointPillars
train = 30% real / 70% sim
batch_size = 8
epochs = 80
val = real only
```

---

### Experiment C: Scratch + Sim-Real Co-Training

Purpose:

```text
ablation
test whether pretrained initialization matters
```

Setup:

```text
init = random / scratch
train = 30% real / 70% sim
batch_size = 8
epochs = 80
val = real only
```

---

### Optional Ratio Sweep

After the first run, compare:

```text
50% real / 50% sim
30% real / 70% sim
20% real / 80% sim
```

Suggested order:

```text
1. 30% real / 70% sim
2. 50% real / 50% sim
3. 20% real / 80% sim
```

Pick the best using:

```text
real validation AP
```

---

## 11. Expected Ranking

Most likely:

```text
Pretrained + sim-real co-training
>
Pretrained + real-only fine-tuning
>
Scratch + sim-real co-training
>
Scratch + real-only training
```

But this must be verified using:

```text
real validation AP
```

not training loss.

---

## 12. Should Training Start from Scratch or Pretrained?

Recommended:

```text
Use pretrained PointPillars first.
```

Do not start from scratch first unless:

```text
real + sim dataset is very large
compute is enough
you need scratch as an ablation
pretrained domain is completely incompatible
```

Reason:

3D detectors are data-hungry. A pretrained PointPillars model already learned useful LiDAR / BEV features:

```text
point feature encoding
pillar feature extraction
BEV spatial features
basic objectness priors
basic localization priors
```

So the best practical first setup is:

```text
pretrained PointPillars
+ new custom detection head if needed
+ sim-real co-training
```

---

## 13. What to Load from the Pretrained Model

For PointPillars, load these if compatible:

```text
VFE / PillarVFE
PillarScatter / MapToBEV
Backbone2D / BEV encoder conv layers
shared convolution layers
```

These parts learn general features and are usually useful.

---

## 14. What to Train from Scratch for Custom Objects

For custom object classes, train the detection head from scratch.

In the architecture diagram:

```text
PointPillars:
Backbone3D:
    VFE
Backbone2D:
    PillarScatter
    Encoder conv2d
DenseHead:
    RPN Head
```

For custom classes, reinitialize:

```text
DenseHead / RPN Head
```

Specifically, in OpenPCDet-style naming:

```text
dense_head.conv_cls
dense_head.conv_box
dense_head.conv_dir_cls
```

These correspond to:

```text
classification head
box regression head
direction classification head
```

Reason:

These layers depend on:

```text
number of classes
anchor sizes
anchor rotations
box code size
class-specific output channels
```

If the pretrained model is from KITTI, it may have:

```text
Car / Pedestrian / Cyclist
```

But your target may have:

```text
Car / TrafficSign / Barricade / CustomObject
```

The old detection head is not compatible with the new class/anchor setup.

---

## 15. Practical Checkpoint Loading Rule

Use:

```text
strict = False
```

Expected behavior:

```text
loaded:
    vfe.*
    map_to_bev.*
    backbone_2d.*

skipped / reinitialized:
    dense_head.conv_cls.*
    dense_head.conv_box.*
    dense_head.conv_dir_cls.*
```

If the framework throws shape mismatch errors, remove head keys manually before loading.

Example:

```python
def remove_detection_head_keys(checkpoint_state_dict):
    remove_prefixes = [
        "dense_head.conv_cls",
        "dense_head.conv_box",
        "dense_head.conv_dir_cls",
    ]

    new_state_dict = {}
    for k, v in checkpoint_state_dict.items():
        if any(k.startswith(prefix) for prefix in remove_prefixes):
            continue
        new_state_dict[k] = v

    return new_state_dict
```

Then load:

```python
model.load_state_dict(filtered_state_dict, strict=False)
```

---

## 16. Learning Rate Recommendation

For pretrained co-training:

```text
use smaller LR than scratch
start with 0.1x to 0.3x of scratch LR
```

Example:

```text
scratch LR = 0.003
pretrained fine-tune LR = 0.0003 to 0.001
```

Reason:

```text
large LR can destroy useful pretrained features
```

If the codebase supports parameter groups:

```text
backbone LR = small
head LR = larger
```

Example:

```text
backbone LR = 0.0003
head LR = 0.001
```

If separate LR groups are inconvenient, use one smaller fine-tuning LR.

---

## 17. What Is RoI Head?

RoI Head means:

```text
Region of Interest Head
```

It is a second-stage refinement module in two-stage detectors.

General two-stage detection logic:

```text
first stage:
    propose rough boxes

second stage:
    RoI Head refines each proposed box
```

In 2D detection, this is like Faster R-CNN:

```text
RPN proposes boxes
RoI Head refines boxes
```

In 3D detection:

```text
DenseHead / Proposal Layer proposes 3D boxes
RoI Head extracts features around each proposed 3D box
RoI Head refines classification and box regression
```

Common models that use RoI Head:

```text
PointRCNN
PV-RCNN
STD
some SECOND + RCNN-style models
```

Basic PointPillars is usually one-stage and does **not** use RoI Head.

For normal PointPillars custom class training:

```text
RoI Head = not relevant
DenseHead / RPN Head = relevant
```

---

## 18. Which Parts Matter in the Diagram?

For the diagram:

```text
PointPillar / PIXOR / CenterPoint
```

Main PointPillars path:

```text
VFE
-> Pass / no 3D backbone
-> PillarScatter
-> Encoder conv2d / Backbone2D
-> DenseHead / RPN Head
```

For custom objects:

```text
load pretrained:
    VFE
    PillarScatter
    Backbone2D

train from scratch:
    DenseHead / RPN Head
```

Ignore:

```text
Point Head
RoI Head
```

unless your selected architecture explicitly includes them.

---

## 19. Bad Signs During Training

Watch for:

```text
real validation AP drops while training/sim loss improves
classification AP improves but localization AP drops
large gap between train AP and real validation AP
real objects are detected but boxes are poorly localized
unstable loss after loading pretrained checkpoint
many missing/unexpected checkpoint keys from wrong modules
```

If sim dominates too much:

```text
30/70 -> 50/50
20/80 -> 30/70
```

If real overfits too much:

```text
50/50 -> 30/70
30/70 -> 20/80
```

If head mismatch causes issues:

```text
make sure dense_head conv layers are reinitialized
make sure class names and anchor configs match target dataset
```

---

## 20. Final Recommended First Run

Use this configuration first:

```text
model = PointPillars
init = pretrained checkpoint
load = VFE + PillarScatter + Backbone2D
reinitialize = DenseHead / RPN Head

target_ratio = 30% real / 70% sim
batch_size = 8
epochs = 80

train = repeated real + sim
val = real only
test = real only

checkpoint selection = best real validation AP
LR = 0.1x to 0.3x of scratch LR
```

This is the cleanest practical adaptation of the paper's sim-real co-training idea to an epoch-based PointPillars detector.

---

## 21. Short Coding Checklist

### Dataset

```text
[ ] Build real_dataset
[ ] Build sim_dataset
[ ] Compute real_repeat using 30/70 formula
[ ] Wrap with MixedRealSimDataset
[ ] Use batch_size = 8
[ ] Shuffle training data
```

### Model

```text
[ ] Build PointPillars with target custom classes
[ ] Load pretrained checkpoint with strict=False
[ ] Skip / remove dense_head.conv_cls
[ ] Skip / remove dense_head.conv_box
[ ] Skip / remove dense_head.conv_dir_cls
[ ] Confirm new dense head output shape matches target classes / anchors
```

### Training

```text
[ ] Train with repeated-real + sim dataset
[ ] Use smaller LR for pretrained fine-tuning
[ ] Monitor real validation AP
[ ] Save best checkpoint by real validation AP
```

### Evaluation

```text
[ ] Validate on real-only validation set
[ ] Test on real-only test set
[ ] Compare with pretrained real-only baseline
[ ] Optionally compare with scratch co-training ablation
```

---

## 22. Bottom Line

Do **not** simply concatenate real and sim.

Do this:

```text
pretrained PointPillars
+ scratch DenseHead/RPN Head for custom objects
+ repeated real data to target 30% real / 70% sim
+ batch size 8
+ epoch-based training
+ real-only validation
```

This preserves the existing PointPillars training style while approximating the co-training ratio idea from the paper.
