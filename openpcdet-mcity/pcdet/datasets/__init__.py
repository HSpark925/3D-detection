import math

import numpy as np
import torch
from functools import partial
from torch.utils.data import DataLoader, Sampler
from torch.utils.data import DistributedSampler as _DistributedSampler

from pcdet.utils import common_utils

from .dataset import DatasetTemplate
from .kitti.kitti_dataset import KittiDataset
from .nuscenes.nuscenes_dataset import NuScenesDataset
from .waymo.waymo_dataset import WaymoDataset
from .pandaset.pandaset_dataset import PandasetDataset
from .lyft.lyft_dataset import LyftDataset
from .once.once_dataset import ONCEDataset
from .custom.custom_dataset import CustomDataset
# from .argo2.argo2_dataset import Argo2Dataset  # requires av2 (numpy<1.24 incompatible)

__all__ = {
    'DatasetTemplate': DatasetTemplate,
    'KittiDataset': KittiDataset,
    'NuScenesDataset': NuScenesDataset,
    'WaymoDataset': WaymoDataset,
    'PandasetDataset': PandasetDataset,
    'LyftDataset': LyftDataset,
    'ONCEDataset': ONCEDataset,
    'CustomDataset': CustomDataset,
}


class DistributedSampler(_DistributedSampler):

    def __init__(self, dataset, num_replicas=None, rank=None, shuffle=True):
        super().__init__(dataset, num_replicas=num_replicas, rank=rank)
        self.shuffle = shuffle

    def __iter__(self):
        if self.shuffle:
            g = torch.Generator()
            g.manual_seed(self.epoch)
            indices = torch.randperm(len(self.dataset), generator=g).tolist()
        else:
            indices = torch.arange(len(self.dataset)).tolist()

        indices += indices[:(self.total_size - len(indices))]
        assert len(indices) == self.total_size

        indices = indices[self.rank:self.total_size:self.num_replicas]
        assert len(indices) == self.num_samples

        return iter(indices)


class DistributedClassAwareWeightedSampler(Sampler):
    """
    Distributed sampler that up/down-samples frames based on per-frame
    weights derived from object-level class balance targets.

    Each frame i gets weight:
        w_i = eps + sum_c [ n_i_c * (target_c / N_c) ]
    where n_i_c  = #objects of class c in frame i,
          N_c    = total #objects of class c across the dataset,
          target_c = target fraction for class c (sums to 1).

    With replacement sampling ensures every frame can appear, rare-class
    frames are over-sampled, dominant-class frames are under-sampled.
    """

    def __init__(self, weights: np.ndarray, num_samples: int,
                 num_replicas: int, rank: int, seed: int = 0):
        self.weights = torch.tensor(weights, dtype=torch.float64)
        self.num_samples = num_samples          # total draws across all GPUs
        self.num_replicas = num_replicas
        self.rank = rank
        self.seed = seed
        self.epoch = 0
        self.num_samples_per_replica = int(math.ceil(num_samples / num_replicas))
        self.total_size = self.num_samples_per_replica * num_replicas

    def __iter__(self):
        g = torch.Generator()
        g.manual_seed(self.seed + self.epoch)
        indices = torch.multinomial(
            self.weights, self.total_size, replacement=True, generator=g
        ).tolist()
        indices = indices[self.rank:self.total_size:self.num_replicas]
        return iter(indices)

    def __len__(self):
        return self.num_samples_per_replica

    def set_epoch(self, epoch: int):
        self.epoch = epoch


def _compute_class_aware_weights(dataset, target_dist: dict,
                                  class_names: list, logger=None) -> np.ndarray:
    """
    Compute per-frame sampling weights so that the expected object-level
    class distribution across sampled batches matches target_dist.

    Returns unnormalised weights (torch.multinomial normalises internally).
    """
    total_per_class = {c: 0 for c in class_names}
    frame_counts = []

    for info in dataset.custom_infos:
        names = list(info.get('annos', {}).get('name', []))
        fc = {c: names.count(c) for c in class_names}
        frame_counts.append(fc)
        for c in class_names:
            total_per_class[c] += fc[c]

    if logger:
        logger.info('[WeightedSampler] Dataset object counts: %s', total_per_class)

    eps = 1e-8
    weights = np.zeros(len(frame_counts), dtype=np.float64)
    for i, fc in enumerate(frame_counts):
        w = eps
        for c in class_names:
            if total_per_class[c] > 0 and target_dist.get(c, 0) > 0:
                w += fc[c] * target_dist[c] / total_per_class[c]
        weights[i] = w

    # Log expected effective distribution
    if logger:
        w_sum = weights.sum()
        expected_obj = {c: sum(frame_counts[i][c] * weights[i]
                               for i in range(len(weights))) / w_sum
                        for c in class_names}
        exp_total = sum(expected_obj.values()) + eps
        logger.info('[WeightedSampler] Expected effective object distribution:')
        for c in class_names:
            logger.info('  %-14s  expected=%5.1f%%  target=%5.1f%%',
                        c, 100 * expected_obj[c] / exp_total,
                        100 * target_dist.get(c, 0))

    return weights


def build_dataloader(dataset_cfg, class_names, batch_size, dist, root_path=None, workers=4, seed=None,
                     logger=None, training=True, merge_all_iters_to_one_epoch=False, total_epochs=0):

    dataset = __all__[dataset_cfg.DATASET](
        dataset_cfg=dataset_cfg,
        class_names=class_names,
        root_path=root_path,
        training=training,
        logger=logger,
    )

    if merge_all_iters_to_one_epoch:
        assert hasattr(dataset, 'merge_all_iters_to_one_epoch')
        dataset.merge_all_iters_to_one_epoch(merge=True, epochs=total_epochs)

    ws_cfg = dataset_cfg.get('WEIGHTED_SAMPLING', None)
    use_weighted = (training and ws_cfg is not None
                    and ws_cfg.get('ENABLED', False)
                    and hasattr(dataset, 'custom_infos'))

    if use_weighted:
        target_dist = {k: float(v) for k, v in ws_cfg['TARGET_DIST'].items()}
        weights = _compute_class_aware_weights(dataset, target_dist, class_names, logger)
        n_samples = ws_cfg.get('NUM_SAMPLES_PER_EPOCH', None) or len(dataset)
        if dist:
            rank, world_size = common_utils.get_dist_info()
            sampler = DistributedClassAwareWeightedSampler(
                weights, n_samples, world_size, rank, seed=seed or 0)
        else:
            sampler = torch.utils.data.WeightedRandomSampler(
                weights.tolist(), n_samples, replacement=True)
    elif dist:
        if training:
            sampler = torch.utils.data.distributed.DistributedSampler(dataset)
        else:
            rank, world_size = common_utils.get_dist_info()
            sampler = DistributedSampler(dataset, world_size, rank, shuffle=False)
    else:
        sampler = None

    dataloader = DataLoader(
        dataset, batch_size=batch_size, pin_memory=True, num_workers=workers,
        shuffle=(sampler is None) and training, collate_fn=dataset.collate_batch,
        drop_last=False, sampler=sampler, timeout=0,
        worker_init_fn=partial(common_utils.worker_init_fn, seed=seed),
    )

    return dataset, dataloader, sampler
