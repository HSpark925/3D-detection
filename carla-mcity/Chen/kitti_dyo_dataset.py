import copy
import pickle
from pathlib import Path

import numpy as np
import torch

from ...ops.roiaware_pool3d import roiaware_pool3d_utils
from ..dataset import DatasetTemplate
from ..kitti import kitti_utils
from ...ops.iou3d_nms import iou3d_nms_utils
from ...utils import box_utils, calibration_kitti, common_utils, object3d_kitti


class KittiDyoDataset(DatasetTemplate):
    """
    Unified dataset for mixed KITTI-style and LiDAR-label-style samples.

    Rule:
    - frame_id <= FRAME_ID_THRESHOLD: parse as KITTI camera labels and convert to LiDAR boxes.
    - frame_id > FRAME_ID_THRESHOLD: parse label_2 as LiDAR boxes directly.
    """

    SUPPORTED_KITTI_CLASSES = {'Car', 'Pedestrian', 'Cyclist', 'TrafficBarrel'}

    def __init__(self, dataset_cfg, class_names, training=True, root_path=None, logger=None):
        super().__init__(
            dataset_cfg=dataset_cfg, class_names=class_names, training=training, root_path=root_path, logger=logger
        )
        self.split = self.dataset_cfg.DATA_SPLIT[self.mode]
        self.frame_id_threshold = int(self.dataset_cfg.get('FRAME_ID_THRESHOLD', 7480))
        self.map_class_to_kitti = self.dataset_cfg.get('MAP_CLASS_TO_KITTI', {})
        self.normalize_intensity_after_threshold = bool(
            self.dataset_cfg.get('NORMALIZE_INTENSITY_AFTER_THRESHOLD', True)
        )
        self.intensity_col = int(self.dataset_cfg.get('INTENSITY_COL', 3))
        self.intensity_eps = float(self.dataset_cfg.get('INTENSITY_EPS', 1e-8))

        split_dir = self.root_path / 'ImageSets' / f'{self.split}.txt'
        self.sample_id_list = [x.strip() for x in open(split_dir).readlines()] if split_dir.exists() else []

        self.root_split_path = self.root_path / ('training' if self.split != 'test' else 'testing')
        self.has_label = (self.root_split_path / 'label_2').exists()

    def __len__(self):
        if self._merge_all_iters_to_one_epoch:
            return len(self.sample_id_list) * self.total_epochs
        return len(self.sample_id_list)

    def _frame_id_int(self, sample_idx):
        try:
            return int(sample_idx)
        except (TypeError, ValueError):
            return -1

    def _calib_exists(self, sample_idx):
        calib_file = self.root_split_path / 'calib' / f'{sample_idx}.txt'
        return calib_file.exists()

    def _use_lidar_style_label(self, sample_idx):
        # Treat high frame_id or missing calib as LiDAR-style labels.
        frame_id_int = self._frame_id_int(sample_idx)
        return frame_id_int > self.frame_id_threshold or not self._calib_exists(sample_idx)

    def _normalize_intensity_inplace(self, points):
        if points.ndim != 2 or points.shape[0] == 0:
            return points
        if self.intensity_col < 0 or self.intensity_col >= points.shape[1]:
            return points

        intensity = points[:, self.intensity_col]
        min_i = float(np.min(intensity))
        max_i = float(np.max(intensity))

        if max_i - min_i <= self.intensity_eps:
            points[:, self.intensity_col] = 0.0
        else:
            points[:, self.intensity_col] = (intensity - min_i) / (max_i - min_i)

        points[:, self.intensity_col] = np.clip(points[:, self.intensity_col], 0.0, 1.0)
        return points

    def get_lidar(self, sample_idx):
        lidar_file = self.root_split_path / 'velodyne' / f'{sample_idx}.bin'
        assert lidar_file.exists(), f'Missing lidar file: {lidar_file}'
        points = np.fromfile(str(lidar_file), dtype=np.float32).reshape(-1, 4)
        if self.normalize_intensity_after_threshold and self._use_lidar_style_label(sample_idx):
            points = self._normalize_intensity_inplace(points)
        return points

    def get_image(self, sample_idx):
        from skimage import io

        img_file = self.root_split_path / 'image_2' / f'{sample_idx}.png'
        assert img_file.exists(), f'Missing image file: {img_file}'
        image = io.imread(img_file).astype(np.float32)
        image /= 255.0
        return image

    def get_image_shape(self, sample_idx):
        from skimage import io

        img_file = self.root_split_path / 'image_2' / f'{sample_idx}.png'
        assert img_file.exists(), f'Missing image file: {img_file}'
        return np.array(io.imread(img_file).shape[:2], dtype=np.int32)

    def get_calib(self, sample_idx):
        calib_file = self.root_split_path / 'calib' / f'{sample_idx}.txt'
        assert calib_file.exists(), f'Missing calib file: {calib_file}'
        return calibration_kitti.Calibration(calib_file)

    def get_road_plane(self, sample_idx):
        plane_file = self.root_split_path / 'planes' / f'{sample_idx}.txt'
        if not plane_file.exists():
            return None

        with open(plane_file, 'r') as f:
            lines = f.readlines()
        lines = [float(i) for i in lines[3].split()]
        plane = np.asarray(lines)

        if plane[1] > 0:
            plane = -plane

        norm = np.linalg.norm(plane[0:3])
        plane = plane / norm
        return plane

    @staticmethod
    def get_fov_flag(pts_rect, img_shape, calib):
        pts_img, pts_rect_depth = calib.rect_to_img(pts_rect)
        val_flag_1 = np.logical_and(pts_img[:, 0] >= 0, pts_img[:, 0] < img_shape[1])
        val_flag_2 = np.logical_and(pts_img[:, 1] >= 0, pts_img[:, 1] < img_shape[0])
        val_flag_merge = np.logical_and(val_flag_1, val_flag_2)
        pts_valid_flag = np.logical_and(val_flag_merge, pts_rect_depth >= 0)
        return pts_valid_flag

    def _parse_kitti_camera_label(self, sample_idx, calib):
        label_file = self.root_split_path / 'label_2' / f'{sample_idx}.txt'
        if not label_file.exists():
            return None

        obj_list = object3d_kitti.get_objects_from_label(label_file)
        obj_list = [obj for obj in obj_list if obj.cls_type != 'DontCare']
        if len(obj_list) == 0:
            return {
                'name': np.array([], dtype=object),
                'gt_boxes_lidar': np.zeros((0, 7), dtype=np.float32)
            }

        annos = {
            'name': np.array([obj.cls_type for obj in obj_list]),
            'bbox': np.concatenate([obj.box2d.reshape(1, 4) for obj in obj_list], axis=0),
            'dimensions': np.array([[obj.l, obj.h, obj.w] for obj in obj_list]),
            'location': np.concatenate([obj.loc.reshape(1, 3) for obj in obj_list], axis=0),
            'rotation_y': np.array([obj.ry for obj in obj_list]),
            'score': np.array([obj.score for obj in obj_list]),
            'difficulty': np.array([obj.level for obj in obj_list], np.int32)
        }

        gt_boxes_camera = np.concatenate(
            [annos['location'], annos['dimensions'], annos['rotation_y'][..., np.newaxis]], axis=1
        ).astype(np.float32)
        annos['gt_boxes_lidar'] = box_utils.boxes3d_kitti_camera_to_lidar(gt_boxes_camera, calib)
        return annos

    def _parse_lidar_style_label(self, sample_idx):
        label_file = self.root_split_path / 'label_2' / f'{sample_idx}.txt'
        if not label_file.exists():
            return None

        gt_names = []
        gt_boxes = []
        with open(label_file, 'r') as f:
            lines = f.readlines()

        for line in lines:
            parts = line.strip().split(' ')
            if len(parts) < 15:
                continue
            name = parts[0]
            # Label file stores dimensions in KITTI h, w, l order.
            h, w, l = float(parts[8]), float(parts[9]), float(parts[10])
            x, y, z = float(parts[11]), float(parts[12]), float(parts[13])
            heading = float(parts[14])
            gt_names.append(name)
            gt_boxes.append([x, y, z, l, w, h, heading])

        if len(gt_boxes) == 0:
            return {
                'name': np.array([], dtype=object),
                'gt_boxes_lidar': np.zeros((0, 7), dtype=np.float32)
            }

        return {
            'name': np.array(gt_names),
            'gt_boxes_lidar': np.array(gt_boxes, dtype=np.float32)
        }

    def _build_eval_gt_annos(self):
        gt_annos = []
        mode_flags = []

        for sample_idx in self.sample_id_list:
            use_lidar_style = self._use_lidar_style_label(sample_idx)
            if use_lidar_style:
                annos = self._parse_lidar_style_label(sample_idx)
                mode_flags.append('dyo')
            else:
                calib = self.get_calib(sample_idx)
                annos = self._parse_kitti_camera_label(sample_idx, calib)
                mode_flags.append('kitti')

            if annos is None:
                annos = {'name': np.array([], dtype=object), 'gt_boxes_lidar': np.zeros((0, 7), dtype=np.float32)}

            gt_annos.append(annos)

        return gt_annos, mode_flags

    def __getitem__(self, index):
        if self._merge_all_iters_to_one_epoch:
            index = index % len(self.sample_id_list)

        sample_idx = self.sample_id_list[index]
        use_lidar_style = self._use_lidar_style_label(sample_idx)
        get_item_list = self.dataset_cfg.get('GET_ITEM_LIST', ['points'])

        input_dict = {'frame_id': sample_idx}

        if self._calib_exists(sample_idx):
            calib = self.get_calib(sample_idx)
            input_dict['calib'] = calib
        else:
            calib = None

        # Labels are unified to LiDAR boxes before calling prepare_data.
        if self.has_label:
            if use_lidar_style:
                annos = self._parse_lidar_style_label(sample_idx)
            else:
                annos = self._parse_kitti_camera_label(sample_idx, calib)

            if annos is not None:
                annos = common_utils.drop_info_with_name(annos, name='DontCare') if 'name' in annos else annos
                input_dict.update({'gt_names': annos['name'], 'gt_boxes': annos['gt_boxes_lidar']})

            if not use_lidar_style and calib is not None:
                road_plane = self.get_road_plane(sample_idx)
                if road_plane is not None:
                    input_dict['road_plane'] = road_plane

        if 'points' in get_item_list:
            points = self.get_lidar(sample_idx)
            if not use_lidar_style and calib is not None and self.dataset_cfg.get('FOV_POINTS_ONLY', False):
                img_shape = self.get_image_shape(sample_idx)
                pts_rect = calib.lidar_to_rect(points[:, 0:3])
                fov_flag = self.get_fov_flag(pts_rect, img_shape, calib)
                points = points[fov_flag]
            input_dict['points'] = points

        if 'images' in get_item_list and calib is not None:
            input_dict['images'] = self.get_image(sample_idx)

        if 'calib_matricies' in get_item_list and calib is not None:
            input_dict['trans_lidar_to_cam'], input_dict['trans_cam_to_img'] = kitti_utils.calib_to_matricies(calib)

        data_dict = self.prepare_data(data_dict=input_dict)
        data_dict['source_domain'] = 'dyo' if use_lidar_style else 'kitti'
        if calib is not None and 'image_shape' not in data_dict:
            data_dict['image_shape'] = self.get_image_shape(sample_idx)
        return data_dict

    def _eval_kitti_subset(self, det_annos, gt_annos, class_names):
        
        from ..kitti.kitti_object_eval_python import eval as kitti_eval

        if len(gt_annos) == 0:
            return 'No KITTI subset samples\n', {}

        eval_det_annos = copy.deepcopy(det_annos)
        map_name = {name: self.map_class_to_kitti.get(name, name) for name in class_names}
        kitti_utils.transform_annotations_to_kitti_format(eval_det_annos, map_name_to_kitti=map_name)

        mapped_classes = [map_name[x] for x in class_names if map_name[x] in self.SUPPORTED_KITTI_CLASSES]
        if len(mapped_classes) == 0:
            return 'KITTI subset skipped: no KITTI-compatible classes in CLASS_NAMES\n', {}

        ap_result_str, ap_dict = kitti_eval.get_official_eval_result(
            gt_annos=gt_annos, dt_annos=eval_det_annos, current_classes=mapped_classes
        )
        return ap_result_str, ap_dict

    def _eval_dyo_subset(self, det_annos, gt_annos, class_names):
        from ..kitti.kitti_object_eval_python import eval as kitti_eval
        if len(gt_annos) == 0:
            return 'No DYO subset samples\n', {}

        eval_det_annos = copy.deepcopy(det_annos)
        eval_gt_annos = copy.deepcopy(gt_annos)
        map_name = {name: self.map_class_to_kitti.get(name, name) for name in class_names}

        kitti_utils.transform_annotations_to_kitti_format(eval_det_annos, map_name_to_kitti=map_name)
        kitti_utils.transform_annotations_to_kitti_format(
            eval_gt_annos,
            map_name_to_kitti=map_name,
            info_with_fakelidar=self.dataset_cfg.get('INFO_WITH_FAKELIDAR', False)
        )

        mapped_classes = [map_name[x] for x in class_names if map_name[x] in self.SUPPORTED_KITTI_CLASSES]
        if len(mapped_classes) == 0:
            return 'DYO subset skipped: no KITTI-compatible mapped classes in CLASS_NAMES\n', {}

        ap_result_str, ap_dict = kitti_eval.get_official_eval_result(
            gt_annos=eval_gt_annos, dt_annos=eval_det_annos, current_classes=mapped_classes
        )
        return ap_result_str, ap_dict

    def _compute_iou_matrix(self, det_boxes, gt_boxes):
        if det_boxes.shape[0] == 0 or gt_boxes.shape[0] == 0:
            return np.zeros((det_boxes.shape[0], gt_boxes.shape[0]), dtype=np.float32)

        if torch.cuda.is_available():
            det_tensor = torch.from_numpy(det_boxes).float().cuda()
            gt_tensor = torch.from_numpy(gt_boxes).float().cuda()
            iou_mat = iou3d_nms_utils.boxes_iou3d_gpu(det_tensor, gt_tensor).cpu().numpy()
        else:
            # CPU fallback uses BEV IoU to avoid CUDA dependency during eval.
            iou_mat = iou3d_nms_utils.boxes_bev_iou_cpu(det_boxes, gt_boxes)
        return iou_mat.astype(np.float32)

    @staticmethod
    def _ap_r40(recalls, precisions):
        if len(recalls) == 0:
            return 0.0

        ap_samples = []
        for r in np.linspace(1.0 / 40.0, 1.0, 40):
            valid = precisions[recalls >= r]
            ap_samples.append(valid.max() if valid.size > 0 else 0.0)
        return float(np.mean(ap_samples) * 100.0)

    def _eval_single_extra_class(self, det_annos, gt_annos, class_name, iou_thresh):
        per_sample = []
        total_gt = 0

        for sample_idx, (dt_anno, gt_anno) in enumerate(zip(det_annos, gt_annos)):
            gt_mask = (gt_anno['name'] == class_name) if gt_anno['name'].size > 0 else np.array([], dtype=bool)
            dt_mask = (dt_anno['name'] == class_name) if dt_anno['name'].size > 0 else np.array([], dtype=bool)

            gt_boxes = gt_anno['gt_boxes_lidar'][gt_mask] if gt_mask.size > 0 else np.zeros((0, 7), dtype=np.float32)
            dt_boxes = dt_anno['boxes_lidar'][dt_mask] if dt_mask.size > 0 else np.zeros((0, 7), dtype=np.float32)
            dt_scores = dt_anno['score'][dt_mask] if dt_mask.size > 0 else np.zeros((0,), dtype=np.float32)

            total_gt += int(gt_boxes.shape[0])
            iou_mat = self._compute_iou_matrix(dt_boxes.astype(np.float32), gt_boxes.astype(np.float32))
            per_sample.append({
                'iou': iou_mat,
                'scores': dt_scores.astype(np.float32),
                'gt_used': np.zeros(gt_boxes.shape[0], dtype=bool)
            })

        if total_gt == 0:
            return 0.0

        all_dets = []
        for s_idx, sample in enumerate(per_sample):
            for d_idx, score in enumerate(sample['scores']):
                all_dets.append((float(score), s_idx, d_idx))

        if len(all_dets) == 0:
            return 0.0

        all_dets.sort(key=lambda x: x[0], reverse=True)
        tp = np.zeros(len(all_dets), dtype=np.float32)
        fp = np.zeros(len(all_dets), dtype=np.float32)

        for i, (_, s_idx, d_idx) in enumerate(all_dets):
            sample = per_sample[s_idx]
            iou_row = sample['iou'][d_idx] if sample['iou'].shape[1] > 0 else np.zeros((0,), dtype=np.float32)

            if iou_row.size == 0:
                fp[i] = 1.0
                continue

            max_gt_idx = int(np.argmax(iou_row))
            max_iou = float(iou_row[max_gt_idx])
            if max_iou >= iou_thresh and not sample['gt_used'][max_gt_idx]:
                tp[i] = 1.0
                sample['gt_used'][max_gt_idx] = True
            else:
                fp[i] = 1.0

        tp_cum = np.cumsum(tp)
        fp_cum = np.cumsum(fp)
        recalls = tp_cum / max(float(total_gt), 1e-6)
        precisions = tp_cum / np.maximum(tp_cum + fp_cum, 1e-6)

        return self._ap_r40(recalls, precisions)

    def _eval_dyo_extra_classes(self, det_annos, gt_annos, class_names):
        extra_classes = [x for x in class_names if x not in self.SUPPORTED_KITTI_CLASSES]
        if len(extra_classes) == 0:
            return 'No extra DYO classes to evaluate\n', {}

        iou_thresh = float(self.dataset_cfg.get('DYO_EXTRA_EVAL_IOU_THRESH', 0.5))
        result_lines = [f'Extra DYO classes AP_R40 @ IoU={iou_thresh:.2f}']
        result_dict = {}

        for cls_name in extra_classes:
            ap_r40 = self._eval_single_extra_class(det_annos, gt_annos, cls_name, iou_thresh)
            result_lines.append(f'{cls_name} AP_R40: {ap_r40:.4f}')
            result_dict[f'{cls_name}_AP_R40'] = ap_r40

        return '\n'.join(result_lines) + '\n', result_dict

    def evaluation(self, det_annos, class_names, **kwargs):
        if not self.has_label:
            return 'No ground-truth boxes for evaluation', {}

        gt_annos, mode_flags = self._build_eval_gt_annos()

        kitti_indices = [i for i, m in enumerate(mode_flags) if m == 'kitti']
        dyo_indices = [i for i, m in enumerate(mode_flags) if m == 'dyo']

        kitti_det = [det_annos[i] for i in kitti_indices]
        kitti_gt = [gt_annos[i] for i in kitti_indices]
        dyo_det = [det_annos[i] for i in dyo_indices]
        dyo_gt = [gt_annos[i] for i in dyo_indices]

        kitti_str, kitti_dict = self._eval_kitti_subset(kitti_det, kitti_gt, class_names)
        dyo_str, dyo_dict = self._eval_dyo_subset(dyo_det, dyo_gt, class_names)
        dyo_extra_str, dyo_extra_dict = self._eval_dyo_extra_classes(dyo_det, dyo_gt, class_names)

        prefixed_kitti = {f'kitti/{k}': v for k, v in kitti_dict.items()}
        prefixed_dyo = {f'dyo/{k}': v for k, v in dyo_dict.items()}
        prefixed_dyo_extra = {f'dyo_extra/{k}': v for k, v in dyo_extra_dict.items()}

        result_str = '========== KITTI subset ==========' + '\n' + kitti_str
        result_str += '\n========== DYO subset ==========' + '\n' + dyo_str
        result_str += '\n========== DYO extra classes ==========' + '\n' + dyo_extra_str
        return result_str, {**prefixed_kitti, **prefixed_dyo, **prefixed_dyo_extra}

    def set_split(self, split):
        self.split = split
        split_dir = self.root_path / 'ImageSets' / f'{self.split}.txt'
        self.sample_id_list = [x.strip() for x in open(split_dir).readlines()] if split_dir.exists() else []
        self.root_split_path = self.root_path / ('training' if self.split != 'test' else 'testing')
        self.has_label = (self.root_split_path / 'label_2').exists()

    def get_infos(self, num_workers=4, has_label=True, sample_id_list=None):
        import concurrent.futures as futures

        def process_single_scene(sample_idx):
            info = {
                'point_cloud': {
                    'num_features': 4,
                    'lidar_idx': sample_idx
                }
            }

            if (self.root_split_path / 'image_2' / f'{sample_idx}.png').exists():
                info['image'] = {'image_shape': self.get_image_shape(sample_idx)}

            if has_label and self.has_label:
                use_lidar_style = self._use_lidar_style_label(sample_idx)
                if use_lidar_style:
                    annos = self._parse_lidar_style_label(sample_idx)
                else:
                    calib = self.get_calib(sample_idx)
                    annos = self._parse_kitti_camera_label(sample_idx, calib)

                if annos is None:
                    annos = {'name': np.array([], dtype=object), 'gt_boxes_lidar': np.zeros((0, 7), dtype=np.float32)}

                difficulty = annos.get('difficulty', None)
                if difficulty is None:
                    difficulty = np.zeros(annos['name'].shape[0], dtype=np.int32)

                info['annos'] = {
                    'name': annos['name'],
                    'gt_boxes_lidar': annos['gt_boxes_lidar'],
                    'difficulty': difficulty
                }

            return info

        sample_id_list = sample_id_list if sample_id_list is not None else self.sample_id_list
        with futures.ThreadPoolExecutor(num_workers) as executor:
            infos = executor.map(process_single_scene, sample_id_list)
        return list(infos)

    def create_groundtruth_database(self, info_path=None, used_classes=None, split='train'):
        import torch

        database_save_path = Path(self.root_path) / ('gt_database' if split == 'train' else ('gt_database_%s' % split))
        db_info_save_path = Path(self.root_path) / ('kitti_dbinfos_%s.pkl' % split)

        database_save_path.mkdir(parents=True, exist_ok=True)
        all_db_infos = {}
        if used_classes is not None:
            all_db_infos = {x: [] for x in used_classes}

        with open(info_path, 'rb') as f:
            infos = pickle.load(f)

        for k in range(len(infos)):
            info = infos[k]
            sample_idx = info['point_cloud']['lidar_idx']
            points = self.get_lidar(sample_idx)
            annos = info.get('annos', None)
            if annos is None:
                continue

            names = annos['name']
            gt_boxes = annos['gt_boxes_lidar']
            difficulties = annos.get('difficulty', np.zeros(gt_boxes.shape[0], dtype=np.int32))
            if gt_boxes.shape[0] == 0:
                continue

            point_indices = roiaware_pool3d_utils.points_in_boxes_cpu(
                torch.from_numpy(points[:, 0:3]), torch.from_numpy(gt_boxes)
            ).numpy()

            for i in range(gt_boxes.shape[0]):
                filename = '%s_%s_%d.bin' % (sample_idx, names[i], i)
                filepath = database_save_path / filename
                gt_points = points[point_indices[i] > 0]
                gt_points[:, :3] -= gt_boxes[i, :3]
                with open(filepath, 'wb') as f:
                    gt_points.tofile(f)

                if (used_classes is None) or names[i] in used_classes:
                    db_path = str(filepath.relative_to(self.root_path))
                    db_info = {
                        'name': names[i],
                        'path': db_path,
                        'image_idx': sample_idx,
                        'gt_idx': i,
                        'box3d_lidar': gt_boxes[i],
                        'num_points_in_gt': gt_points.shape[0],
                        'difficulty': int(difficulties[i])
                    }
                    if names[i] in all_db_infos:
                        all_db_infos[names[i]].append(db_info)
                    else:
                        all_db_infos[names[i]] = [db_info]

        for k, v in all_db_infos.items():
            print('Database %s: %d' % (k, len(v)))

        with open(db_info_save_path, 'wb') as f:
            pickle.dump(all_db_infos, f)


def create_kitti_dyo_infos(dataset_cfg, class_names, data_path, save_path, workers=4):
    dataset = KittiDyoDataset(dataset_cfg=dataset_cfg, class_names=class_names, root_path=data_path, training=False)
    train_split, val_split = 'train', 'val'

    train_filename = save_path / ('kitti_infos_%s.pkl' % train_split)
    val_filename = save_path / ('kitti_infos_%s.pkl' % val_split)
    trainval_filename = save_path / 'kitti_infos_trainval.pkl'
    test_filename = save_path / 'kitti_infos_test.pkl'

    print('---------------Start to generate DYO data infos---------------')

    dataset.set_split(train_split)
    infos_train = dataset.get_infos(num_workers=workers, has_label=True)
    with open(train_filename, 'wb') as f:
        pickle.dump(infos_train, f)
    print('DYO info train file is saved to %s' % train_filename)

    dataset.set_split(val_split)
    infos_val = dataset.get_infos(num_workers=workers, has_label=True)
    with open(val_filename, 'wb') as f:
        pickle.dump(infos_val, f)
    print('DYO info val file is saved to %s' % val_filename)

    with open(trainval_filename, 'wb') as f:
        pickle.dump(infos_train + infos_val, f)
    print('DYO info trainval file is saved to %s' % trainval_filename)

    dataset.set_split('test')
    infos_test = dataset.get_infos(num_workers=workers, has_label=False)
    with open(test_filename, 'wb') as f:
        pickle.dump(infos_test, f)
    print('DYO info test file is saved to %s' % test_filename)

    print('---------------Start create groundtruth database---------------')
    dataset.set_split(train_split)
    dataset.create_groundtruth_database(train_filename, used_classes=class_names, split=train_split)

    print('---------------Data preparation Done---------------')


if __name__ == '__main__':
    import sys
    if sys.argv.__len__() > 1 and sys.argv[1] == 'create_kitti_dyo_infos':
        import yaml
        from easydict import EasyDict

        dataset_cfg = EasyDict(yaml.safe_load(open(sys.argv[2])))
        ROOT_DIR = (Path(__file__).resolve().parent / '../../../').resolve()
        create_kitti_dyo_infos(
            dataset_cfg=dataset_cfg,
            class_names=['Car', 'Pedestrian', 'Cyclist', 'TrafficBarrel'],
            data_path=ROOT_DIR / 'data' / 'kitti_dyo',
            save_path=ROOT_DIR / 'data' / 'kitti_dyo'
        )