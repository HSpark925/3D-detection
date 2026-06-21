#!/usr/bin/env python3
"""
CARLA Multi-Class Dynamic Data Collection
==========================================
클래스 비율: Barrel 70%  |  Pedestrian 15%  |  Car 15%

출력 구조 (OpenPCDet CustomDataset 호환):
    <out_root>/
        velodyne/   *.bin   (float32 x y z intensity, N×4)
        labels/     *.txt   (name h w l x y z yaw  — ego/LiDAR 프레임)
        ImageSets/  train.txt / val.txt

사용법:
    python collect_carla_barrels.py \
        --out_root /fs/scratch/PAS2119/integin1212/carla_data \
        --host localhost --port 2000 \
        --repeats 10
"""

import argparse
import math
import random
import sys
import time
from pathlib import Path

import numpy as np

try:
    import carla
except ImportError:
    sys.exit(
        "[ERROR] carla 패키지를 찾을 수 없습니다.\n"
        "  export PYTHONPATH=$PYTHONPATH:/opt/carla/PythonAPI/carla/dist/carla-*.egg"
    )

# ══════════════════════════════════════════════════════════════════
# 오브젝트 크기 (h, w, l)  — normalize_barrel_labels.py 와 통일
# ══════════════════════════════════════════════════════════════════
OBJ_SIZE = {
    "Barrel":     (1.20, 0.80, 0.80),   # h, w, l  ← 실제 McCity 트래픽 배럴 (normalize_barrel_labels.py 기준)
    "Pedestrian": (1.77, 0.60, 0.60),
    "Car":        (1.50, 1.85, 4.50),
}

# ══════════════════════════════════════════════════════════════════
# 포인트 threshold (custom_dataset.py 의 get_infos() 와 동일 기준)
# ══════════════════════════════════════════════════════════════════
MIN_POINTS_PER_CLASS = {
    "Barrel":     30,   # < 15m
    "Pedestrian": 15,
    "Car":        30,
}
# Tiered point threshold for Barrel:
#   < 15m  : 30 pts  (MIN_POINTS_PER_CLASS["Barrel"])
#   15-20m : 15 pts  (FAR_BARREL_MIN_PTS)
#   20-30m :  8 pts  (VERY_FAR_BARREL_MIN_PTS)
FAR_BARREL_DIST         = 15.0
FAR_BARREL_MIN_PTS      = 15
VERY_FAR_BARREL_DIST    = 20.0
VERY_FAR_BARREL_MIN_PTS = 8

# 목표 저장 프레임 수 / 시나리오 최대 시도 횟수
DEFAULT_TARGET_FRAMES = 20_000
DEFAULT_MAX_ATTEMPTS  = 50_000   # 안전 상한 (이 수를 넘으면 종료)

# ══════════════════════════════════════════════════════════════════
# 고정 배럴 설치 위치 (사용자 제공, x/y만 유효 — z는 맵에서 획득)
# 형식: [(x, y, yaw_deg), ...]  ← 같은 site 의 배럴들을 묶음
# ══════════════════════════════════════════════════════════════════
FIXED_BARREL_SITES = [
    # site 0
    [(58.441,  15.570, -177.02),
     (44.862,  11.645,   -3.74)],
    # site 1
    [(96.111, -93.209,  158.91),
     (100.127, -82.821,  158.91)],
    # site 2
    [(98.386, -46.268, -175.85),
     (97.916, -40.537, -175.85)],
    # site 3a (하단 절반: y=-24 ~ y=28)
    [(140.575, -24.602,   88.74),
     (140.100,  28.000,   88.74)],
    # site 3b (상단 절반: y=28 ~ y=81)
    [(140.100,  28.000,  -84.00),
     (139.845,  80.928,  -84.00)],
]

# ══════════════════════════════════════════════════════════════════
# LiDAR 파라미터
# ══════════════════════════════════════════════════════════════════
LIDAR_CFG = {
    "channels":           64,
    "range":              80.0,
    "points_per_second":  1_300_000,
    "rotation_frequency": 20.0,  # 20Hz = 0.05s per full 360° (sensor_tick=0.05s)
    "upper_fov":          15.0,
    "lower_fov":         -25.0,
    "z_offset":           2.01,  # real McCity Ouster 장착 높이에 맞춤 → barrel z_center = -2.01+0.60 = -1.41
}

EGO_BP      = "vehicle.lincoln.mkz_2020"
DRIVE_SPEED = 5.0     # m/s
MAX_SAVE_DIST = 40.0  # far-range (25–40 m) 샘플 확보

# Blueprint 검색 순서 (버전별 이름 차이 대응)
# trafficcone01 (W=0.88m, H=1.13m) is closest to real barrel (W=0.8m, H=1.2m).
# trafficcone02 (W=0.39m) was previously used but too thin for mid-range LiDAR hits.
BARREL_BP_NAMES = [
    "static.prop.trafficcone01",   # W=0.88m H=1.13m — closest to real barrel
    "static.prop.barrel",           # W=0.47m H=0.81m — fallback
    "static.prop.trafficcone02",    # W=0.39m — last resort only
]

# ══════════════════════════════════════════════════════════════════
# 시나리오 정의
# ══════════════════════════════════════════════════════════════════
#  type          : "frontal" | "lateral" | "cluster"
#  obj_class     : "Barrel" | "Pedestrian" | "Car"
#  approach_dist : ego 출발~오브젝트 거리 (m)
#  lateral_offset: 오브젝트의 ego 경로 대비 측방 오프셋 (m)
#  num_objects   : 오브젝트 개수 (cluster 전용)
#  use_fixed_site: True → FIXED_BARREL_SITES 사용, False → 동적 생성
#  weight        : 시나리오 선택 가중치 (비율 제어)
# ══════════════════════════════════════════════════════════════════
SCENARIOS = [
    # ── Barrel ~55% ──────────────────────────────────────────────
    # approach_dist=45 → MAX_SAVE_DIST=40m 에서 far-range 프레임 충분히 확보
    {"obj_class": "Barrel", "type": "frontal",  "approach_dist": 45, "lateral_offset": 0,   "num_objects": 1, "use_fixed_site": True,  "weight": 10},
    {"obj_class": "Barrel", "type": "lateral",  "approach_dist": 45, "lateral_offset": 2,   "num_objects": 1, "use_fixed_site": True,  "weight": 10},
    {"obj_class": "Barrel", "type": "lateral",  "approach_dist": 45, "lateral_offset": 5,   "num_objects": 1, "use_fixed_site": True,  "weight": 8},
    {"obj_class": "Barrel", "type": "lateral",  "approach_dist": 45, "lateral_offset": 10,  "num_objects": 1, "use_fixed_site": True,  "weight": 6},
    {"obj_class": "Barrel", "type": "cluster",  "approach_dist": 45, "lateral_offset": 2,   "num_objects": 3, "use_fixed_site": False, "weight": 8},
    {"obj_class": "Barrel", "type": "cluster",  "approach_dist": 45, "lateral_offset": 2,   "num_objects": 5, "use_fixed_site": False, "weight": 6},
    # ── Single barrel mid-range (10–25m) ─────────────────────────
    # Dynamic single barrel — no fixed site, ego approaches from 30m.
    # Distance bias keeps 10-25m region well represented.
    {"obj_class": "Barrel", "type": "frontal", "approach_dist": 30, "lateral_offset": 0, "num_objects": 1, "use_fixed_site": False, "weight": 14},
    {"obj_class": "Barrel", "type": "frontal", "approach_dist": 30, "lateral_offset": 2, "num_objects": 1, "use_fixed_site": False, "weight": 12},
    {"obj_class": "Barrel", "type": "frontal", "approach_dist": 30, "lateral_offset": 4, "num_objects": 1, "use_fixed_site": False, "weight": 10},
    {"obj_class": "Barrel", "type": "frontal", "approach_dist": 30, "lateral_offset": 6, "num_objects": 1, "use_fixed_site": False, "weight": 8},
    # ── Pedestrian ~12% ──────────────────────────────────────────
    {"obj_class": "Pedestrian", "type": "frontal", "approach_dist": 40, "lateral_offset": 0,  "num_objects": 1, "use_fixed_site": False, "weight": 5},
    {"obj_class": "Pedestrian", "type": "lateral", "approach_dist": 40, "lateral_offset": 2,  "num_objects": 1, "use_fixed_site": False, "weight": 4},
    {"obj_class": "Pedestrian", "type": "lateral", "approach_dist": 40, "lateral_offset": 5,  "num_objects": 1, "use_fixed_site": False, "weight": 3},
    {"obj_class": "Pedestrian", "type": "cluster", "approach_dist": 40, "lateral_offset": 2,  "num_objects": 3, "use_fixed_site": False, "weight": 3},
    # ── Car ~12% ─────────────────────────────────────────────────
    {"obj_class": "Car", "type": "frontal", "approach_dist": 50, "lateral_offset": 0,  "num_objects": 1, "use_fixed_site": False, "weight": 5},
    {"obj_class": "Car", "type": "lateral", "approach_dist": 50, "lateral_offset": 3,  "num_objects": 1, "use_fixed_site": False, "weight": 4},
    {"obj_class": "Car", "type": "lateral", "approach_dist": 50, "lateral_offset": 8,  "num_objects": 1, "use_fixed_site": False, "weight": 3},
    {"obj_class": "Car", "type": "cluster", "approach_dist": 50, "lateral_offset": 3,  "num_objects": 2, "use_fixed_site": False, "weight": 3},
    # ── Empty scene ~21% ─────────────────────────────────────────
    # 오브젝트 없는 프레임: false positive 억제용
    {"obj_class": "Empty", "type": "frontal",  "approach_dist": 40, "lateral_offset": 0,  "num_objects": 0, "use_fixed_site": False, "weight": 8},
    {"obj_class": "Empty", "type": "lateral",  "approach_dist": 40, "lateral_offset": 5,  "num_objects": 0, "use_fixed_site": False, "weight": 7},
    {"obj_class": "Empty", "type": "frontal",  "approach_dist": 40, "lateral_offset": 0,  "num_objects": 0, "use_fixed_site": False, "weight": 6},
]

# 최소 보장 프레임 수
MIN_CLASS_COUNTS = {
    "Pedestrian": 10,
    "Car": 10,
}


# ══════════════════════════════════════════════════════════════════
# 좌표 변환 유틸리티
# ══════════════════════════════════════════════════════════════════

def transform_world_to_ego(world_loc: "carla.Location",
                            ego_tf: "carla.Transform") -> np.ndarray:
    """
    월드 위치 → ego/LiDAR 프레임
    CARLA (Y-right, 왼손) → LiDAR standard (Y-left, 오른손)  ⇒  Y 부호 반전
    """
    M = np.array(ego_tf.get_inverse_matrix()).reshape(4, 4)
    pw = np.array([world_loc.x, world_loc.y, world_loc.z, 1.0])
    pe = M @ pw
    return np.array([ pe[0], -pe[1], pe[2] ], dtype=np.float32)


def heading_world_to_ego(obj_yaw_deg: float, ego_yaw_deg: float) -> float:
    """월드 yaw(deg) → ego 프레임 yaw(rad), Y-flip 적용"""
    rel = math.radians(obj_yaw_deg - ego_yaw_deg)
    rel = -rel   # Y 반전에 따른 yaw 부호 반전
    while rel >  math.pi: rel -= 2 * math.pi
    while rel < -math.pi: rel += 2 * math.pi
    return rel


def lidar_to_numpy(data: "carla.LidarMeasurement") -> np.ndarray:
    """CARLA LiDAR raw → float32 [N,4] (x, y_left, z, intensity)"""
    pts = np.frombuffer(data.raw_data, dtype=np.float32).reshape(-1, 4).copy()
    pts[:, 1] = -pts[:, 1]                        # Y 반전
    pts = pts[np.linalg.norm(pts[:, :3], axis=1) > 0.5]  # 자기 자신 제거
    return pts


def dist2d(a: "carla.Location", b: "carla.Location") -> float:
    return math.hypot(a.x - b.x, a.y - b.y)


def ground_z(world: "carla.World", x: float, y: float,
             fallback_z: float = 0.3) -> float:
    """맵에서 해당 (x,y) 의 지면 z 좌표를 가져옴"""
    wp = world.get_map().get_waypoint(
        carla.Location(x=x, y=y, z=0.0),
        project_to_road=False,
        lane_type=carla.LaneType.Any
    )
    return wp.transform.location.z if wp else fallback_z


# ══════════════════════════════════════════════════════════════════
# 수집 클래스
# ══════════════════════════════════════════════════════════════════

class CarlaCollector:
    def __init__(self, host, port, out_root: Path, val_ratio: float, seed: int,
                 clear: bool = False):
        self.out_root  = out_root
        self.val_ratio = val_ratio
        self.rng = random.Random(seed)

        if clear and out_root.exists():
            import shutil
            print(f"[INFO] 기존 데이터 삭제 중: {out_root}")
            shutil.rmtree(out_root)
            print(f"[INFO] 삭제 완료")

        for d in ["velodyne", "labels", "ImageSets"]:
            (out_root / d).mkdir(parents=True, exist_ok=True)

        print(f"[INFO] CARLA 연결 중 {host}:{port} ...")
        self.client = carla.Client(host, port)
        self.client.set_timeout(20.0)
        self.world  = self.client.get_world()
        self.bp_lib = self.world.get_blueprint_library()
        self._set_sync(True)

        self.ego          = None
        self.lidar        = None
        self.obj_actors   = []          # 현재 시나리오의 오브젝트들
        self._lidar_buf   = None
        self._empty_saved_this_run = 0  # Empty run당 저장 카운터
        self._obj_saved_this_run   = 0  # 오브젝트 시나리오 run당 저장 카운터

        # ── 누적 모드: 기존 프레임 로드 ──────────────────────────────
        existing_ids = self._load_existing_ids()
        self.sample_ids        = existing_ids[:]
        # frame_cnt = 기존 최대 ID + 1 (덮어쓰기 방지)
        if existing_ids:
            self.frame_cnt = max(int(sid) for sid in existing_ids) + 1
            print(f"[INFO] 누적 모드: 기존 {len(existing_ids)}개 프레임 로드, "
                  f"다음 frame_id={self.frame_cnt:06d}")
        else:
            self.frame_cnt = 0
        self.class_frame_counts = {}   # 클래스별 저장 프레임 수 (이번 수집분만)
        print("[INFO] 연결 완료")

    def _load_existing_ids(self):
        """기존 velodyne/*.bin 파일에서 frame ID 목록 반환."""
        vel_dir = self.out_root / "velodyne"
        if not vel_dir.exists():
            return []
        ids = []
        for f in vel_dir.glob("*.bin"):
            try:
                int(f.stem)   # 숫자 ID만 포함 (sim_ 등 prefix 있는 건 제외)
                ids.append(f.stem)
            except ValueError:
                pass
        return sorted(ids)

    # ── CARLA 설정 ───────────────────────────────────────────────

    def _set_sync(self, on: bool):
        s = self.world.get_settings()
        s.synchronous_mode    = on
        s.fixed_delta_seconds = 0.05   # 20 FPS
        self.world.apply_settings(s)

    # ── Blueprint 헬퍼 ──────────────────────────────────────────

    def _bp_barrel(self):
        for name in BARREL_BP_NAMES:
            bp = self.bp_lib.find(name)
            if bp:
                return bp
        bps = list(self.bp_lib.filter("static.prop.*"))
        for bp in bps:
            if "barrel" in bp.id or "cone" in bp.id:
                return bp
        ids = [b.id for b in bps]
        raise RuntimeError(f"배럴 blueprint 없음. 사용 가능: {ids}")

    def _bp_pedestrian(self):
        bps = list(self.bp_lib.filter("walker.pedestrian.*"))
        if not bps:
            raise RuntimeError("walker.pedestrian.* blueprint 없음")
        return self.rng.choice(bps)

    def _bp_car(self):
        # ego 와 다른 차량 중 4-wheel 차량 선택
        bps = [b for b in self.bp_lib.filter("vehicle.*")
               if int(b.get_attribute("number_of_wheels").as_int()) == 4
               and b.id != EGO_BP]
        if not bps:
            bps = list(self.bp_lib.filter("vehicle.*"))
        return self.rng.choice(bps)

    # ── Actor 생성 / 파괴 ────────────────────────────────────────

    def _spawn_ego(self, tf: "carla.Transform"):
        bp = self.bp_lib.find(EGO_BP) or self.bp_lib.filter("vehicle.*")[0]

        # 시작 위치가 주변 actor/차선과 겹칠 수 있으므로
        # 같은 방향으로 조금씩 뒤로 물러나며 여러 번 시도한다.
        yaw_rad = math.radians(tf.rotation.yaw)
        candidates = [tf]
        for i in range(1, 8):
            back = 3.0 * i
            candidates.append(
                carla.Transform(
                    carla.Location(
                        x=tf.location.x - back * math.cos(yaw_rad),
                        y=tf.location.y - back * math.sin(yaw_rad),
                        z=tf.location.z,
                    ),
                    carla.Rotation(yaw=tf.rotation.yaw)
                )
            )

        self.ego = None
        for cand in candidates:
            self.ego = self.world.try_spawn_actor(bp, cand)
            if self.ego:
                tf = cand
                break

        if not self.ego:
            raise RuntimeError(
                f"ego 스폰 실패: collision. 시작 위치 ({tf.location.x:.1f}, {tf.location.y:.1f}) 주변이 막혀 있습니다."
            )

        lb = self.bp_lib.find("sensor.lidar.ray_cast")
        lb.set_attribute("channels",           str(LIDAR_CFG["channels"]))
        lb.set_attribute("range",              str(LIDAR_CFG["range"]))
        lb.set_attribute("points_per_second",  str(LIDAR_CFG["points_per_second"]))
        lb.set_attribute("rotation_frequency", str(LIDAR_CFG["rotation_frequency"]))
        lb.set_attribute("upper_fov",          str(LIDAR_CFG["upper_fov"]))
        lb.set_attribute("lower_fov",          str(LIDAR_CFG["lower_fov"]))

        lidar_tf = carla.Transform(carla.Location(z=LIDAR_CFG["z_offset"]))
        self.lidar = self.world.spawn_actor(lb, lidar_tf, attach_to=self.ego)
        self.lidar.listen(lambda d: setattr(self, "_lidar_buf", d))
        print(f"  [ego] 스폰: ({tf.location.x:.1f}, {tf.location.y:.1f})")

    def _spawn_objects(self, obj_class: str,
                       world_positions: list) -> list:
        """
        world_positions: [(x, y, z, yaw_deg), ...]
        반환: 생성된 actor 목록
        """
        actors = []
        _barrel_size_printed = False
        for (x, y, z, yaw_deg) in world_positions:
            tf = carla.Transform(
                carla.Location(x=x, y=y, z=z),
                carla.Rotation(yaw=yaw_deg)
            )
            actor = None
            if obj_class == "Barrel":
                bp = self._bp_barrel()
                actor = self.world.try_spawn_actor(bp, tf)
                # Print actual mesh size once per scenario to diagnose prop geometry
                if actor and not _barrel_size_printed:
                    bb = actor.bounding_box.extent
                    print(f"  [Barrel prop] id={bp.id}  "
                          f"W={bb.y*2:.2f}m  H={bb.z*2:.2f}m  L={bb.x*2:.2f}m")
                    _barrel_size_printed = True
            elif obj_class == "Pedestrian":
                actor = self.world.try_spawn_actor(self._bp_pedestrian(), tf)
            elif obj_class == "Car":
                actor = self.world.try_spawn_actor(self._bp_car(), tf)

            if actor:
                actors.append(actor)
                print(f"  [{obj_class}] 스폰: ({x:.1f}, {y:.1f})")
            else:
                print(f"  [WARN] {obj_class} 스폰 실패: ({x:.1f}, {y:.1f})")

        self.obj_actors = actors
        return actors

    def _scenarios_for_class(self, obj_class: str) -> list:
        return [s for s in SCENARIOS if s["obj_class"] == obj_class]

    def _sample_scenario_for_class(self, obj_class: str) -> dict:
        pool = self._scenarios_for_class(obj_class)
        if not pool:
            raise RuntimeError(f"{obj_class} 시나리오가 없습니다")
        weights = [s.get("weight", 1) for s in pool]
        return self.rng.choices(pool, weights=weights, k=1)[0]

    def _destroy_all(self):
        if self.lidar:
            self.lidar.stop()
            self.lidar.destroy()
            self.lidar = None
        if self.ego:
            self.ego.destroy()
            self.ego = None
        for a in self.obj_actors:
            try: a.destroy()
            except: pass
        self.obj_actors = []
        self._lidar_buf = None

    # ── 위치 생성 헬퍼 ──────────────────────────────────────────

    def _make_world_positions(self, scenario: dict,
                               origin: "carla.Transform") -> list:
        """
        시나리오 타입에 따라 오브젝트 월드 좌표 목록 생성.
        origin = ego 출발 위치 (forward = heading 방향).
        """
        ox  = origin.location.x
        oy  = origin.location.y
        hdg = math.radians(origin.rotation.yaw)   # ego forward

        def to_world(fwd, lat):
            wx = ox + fwd * math.cos(hdg) - lat * math.sin(hdg)
            wy = oy + fwd * math.sin(hdg) + lat * math.cos(hdg)
            gz = ground_z(self.world, wx, wy)
            return wx, wy, gz

        s   = scenario
        fd  = s["approach_dist"]
        lat = s["lateral_offset"]
        yaw_deg = origin.rotation.yaw  # 오브젝트도 ego 방향과 같은 yaw

        positions = []
        if s["type"] == "frontal":
            wx, wy, gz = to_world(fd, 0.0)
            positions.append((wx, wy, gz, yaw_deg))

        elif s["type"] == "lateral":
            wx, wy, gz = to_world(fd, -lat)   # CARLA Y-right 이므로 부호 주의
            positions.append((wx, wy, gz, yaw_deg))

        elif s["type"] == "cluster":
            n       = s["num_objects"]
            spacing = 3.0 if s["obj_class"] == "Barrel" else 5.0
            for i in range(n):
                f = fd + (i - n // 2) * spacing
                wx, wy, gz = to_world(f, -lat)
                positions.append((wx, wy, gz, yaw_deg))

        return positions

    def _fixed_site_to_positions(self, site: list, spacing: float = 1.0) -> list:
        """
        FIXED_BARREL_SITES 한 항목 [(x,y,yaw), (x,y,yaw)] →
        두 점 사이를 spacing(m) 간격으로 보간한 배럴 위치 리스트.
        """
        (x0, y0, yaw0), (x1, y1, yaw1) = site[0], site[1]
        dx, dy = x1 - x0, y1 - y0
        total = math.hypot(dx, dy)
        n = max(1, int(round(total / spacing)))
        out = []
        for i in range(n + 1):
            t = i / n
            x = x0 + t * dx
            y = y0 + t * dy
            yaw_deg = yaw0 + t * (yaw1 - yaw0)
            gz = ground_z(self.world, x, y)
            out.append((x, y, gz, yaw_deg))
        return out

    def _ego_start_near(self, obj_positions: list,
                         approach_dist: float) -> "carla.Transform":
        """
        오브젝트 중심에서 approach_dist 뒤쪽 ego 시작 위치를 맵 waypoint 에 스냅.
        """
        cx = sum(p[0] for p in obj_positions) / len(obj_positions)
        cy = sum(p[1] for p in obj_positions) / len(obj_positions)
        cz = sum(p[2] for p in obj_positions) / len(obj_positions)

        # ego 가 오브젝트 쪽으로 향하도록 yaw 계산 (임의 접근 방향)
        angle = self.rng.uniform(0, 2 * math.pi)
        sx = cx - approach_dist * math.cos(angle)
        sy = cy - approach_dist * math.sin(angle)

        yaw_deg = math.degrees(math.atan2(cy - sy, cx - sx))

        wp = self.world.get_map().get_waypoint(
            carla.Location(x=sx, y=sy, z=cz),
            project_to_road=True,
            lane_type=carla.LaneType.Driving
        )
        if wp:
            tf = wp.transform
            tf.rotation.yaw = yaw_deg
            return tf

        return carla.Transform(
            carla.Location(x=sx, y=sy, z=cz + 0.3),
            carla.Rotation(yaw=yaw_deg)
        )

    def _ego_start_from_spawn_points(self, obj_positions: list,
                                     spawn_points: list,
                                     approach_dist: float) -> "carla.Transform":
        """
        맵의 실제 spawn point 중에서 오브젝트 중심과 거리가 적당한 위치를 골라 ego 시작 위치로 사용.
        collision 가능성이 가장 낮다.
        """
        cx = sum(p[0] for p in obj_positions) / len(obj_positions)
        cy = sum(p[1] for p in obj_positions) / len(obj_positions)
        cz = sum(p[2] for p in obj_positions) / len(obj_positions)

        candidates = []
        for sp in spawn_points:
            d = math.hypot(sp.location.x - cx, sp.location.y - cy)
            if d < 8.0:
                continue
            candidates.append((abs(d - approach_dist), d, sp))

        if candidates:
            _, _, sp = min(candidates, key=lambda x: (x[0], x[1]))
            yaw_deg = math.degrees(math.atan2(cy - sp.location.y, cx - sp.location.x))
            tf = carla.Transform(
                carla.Location(x=sp.location.x, y=sp.location.y, z=sp.location.z + 0.3),
                carla.Rotation(yaw=yaw_deg),
            )
            return tf

        return self._ego_start_near(obj_positions, approach_dist)

    # ── 포인트 in-box 카운트 (numpy only, 외부 의존 없음) ──────────

    @staticmethod
    def _count_pts_in_box(pts_xyz: np.ndarray, cx, cy, cz, l, w, h, yaw) -> int:
        """ego 프레임 기준 회전 bbox 안의 포인트 수를 반환."""
        dx = pts_xyz[:, 0] - cx
        dy = pts_xyz[:, 1] - cy
        dz = pts_xyz[:, 2] - cz
        cos_y = math.cos(-yaw)
        sin_y = math.sin(-yaw)
        x_rot =  dx * cos_y - dy * sin_y
        y_rot =  dx * sin_y + dy * cos_y
        mask = (np.abs(x_rot) <= l / 2.0) & \
               (np.abs(y_rot) <= w / 2.0) & \
               (np.abs(dz)    <= h / 2.0)
        return int(mask.sum())

    # ── 프레임 저장 ──────────────────────────────────────────────

    def _try_save_empty(self, max_per_run: int = 80) -> bool:
        """Empty scene: 오브젝트 없는 프레임 저장 (빈 라벨 파일).
        run당 max_per_run 프레임으로 제한해 Barrel 시나리오와 비율을 맞춤.
        """
        if self._lidar_buf is None:
            return False
        if self._empty_saved_this_run >= max_per_run:
            return False
        pts = lidar_to_numpy(self._lidar_buf)
        if len(pts) < 100:
            return False
        sid = f"{self.frame_cnt:06d}"
        pts.astype(np.float32).tofile(self.out_root / "velodyne" / f"{sid}.bin")
        (self.out_root / "labels" / f"{sid}.txt").write_text("")
        self.sample_ids.append(sid)
        self.frame_cnt += 1
        self._empty_saved_this_run += 1
        self.class_frame_counts["Empty"] = self.class_frame_counts.get("Empty", 0) + 1
        return True

    MAX_FRAMES_PER_OBJ_RUN = 120  # run당 상한 — ego가 막혀 60s 내내 저장되는 것 방지

    def _try_save(self, obj_class: str) -> bool:
        if self._lidar_buf is None or not self.obj_actors:
            return False
        if self._obj_saved_this_run >= self.MAX_FRAMES_PER_OBJ_RUN:
            return False

        ego_tf  = self.ego.get_transform()
        ego_loc = ego_tf.location
        h, w, l = OBJ_SIZE[obj_class]

        pts = lidar_to_numpy(self._lidar_buf)
        if len(pts) < 100:
            return False

        # ── 오브젝트별 threshold 체크 후 통과한 것만 label에 포함 ──
        label_list = []
        for actor in self.obj_actors:
            wloc = actor.get_transform().location
            d2d  = dist2d(ego_loc, wloc)
            if d2d > MAX_SAVE_DIST:
                continue

            # x,y: world→ego 프레임 변환 (LiDAR가 ego 바로 위이므로 x,y 동일)
            # z:   모든 오브젝트는 지면 → LiDAR 센서 기준 고정값
            #      cz = -z_offset + h/2  (McCity world z≈-275m 이므로 pos[2] 미사용)
            pos  = transform_world_to_ego(wloc, ego_tf)
            yaw  = heading_world_to_ego(
                actor.get_transform().rotation.yaw,
                ego_tf.rotation.yaw
            )
            cx, cy = float(pos[0]), float(pos[1])
            cz = -LIDAR_CFG["z_offset"] + h / 2.0

            # Tiered point threshold for Barrel
            req = MIN_POINTS_PER_CLASS.get(obj_class, 0)
            if obj_class == "Barrel":
                if d2d >= VERY_FAR_BARREL_DIST:
                    req = min(req, VERY_FAR_BARREL_MIN_PTS)   # 20-30m: 8 pts
                elif d2d >= FAR_BARREL_DIST:
                    req = min(req, FAR_BARREL_MIN_PTS)         # 15-20m: 15 pts

            if self._count_pts_in_box(pts[:, :3], cx, cy, cz, l, w, h, yaw) < req:
                continue

            label_list.append((cx, cy, cz, yaw))

        # 유효 오브젝트가 하나도 없으면 저장 안 함
        if not label_list:
            return False

        # ── 거리 기반 저장 확률 (20–40m 구간 오버샘플링) ────────────
        # 근거리(<10m)는 이미 충분히 표현됨 → 확률적으로 스킵해 20-40m 비율 높임
        if obj_class == "Barrel":
            closest = min(
                dist2d(ego_loc, a.get_transform().location)
                for a in self.obj_actors
            )
            if closest < 5.0:
                accept_prob = 0.10
            elif closest < 10.0:
                accept_prob = 0.25
            elif closest < 20.0:
                accept_prob = 0.60
            else:
                accept_prob = 1.00   # 20-40m: 전부 저장
            if self.rng.random() > accept_prob:
                return False

        sid = f"{self.frame_cnt:06d}"
        pts.astype(np.float32).tofile(self.out_root / "velodyne" / f"{sid}.bin")

        lines = []
        for (x, y, z, yaw) in label_list:
            lines.append(f"{obj_class} {h:.4f} {w:.4f} {l:.4f} "
                         f"{x:.4f} {y:.4f} {z:.4f} {yaw:.4f}")
        (self.out_root / "labels" / f"{sid}.txt").write_text("\n".join(lines) + "\n")

        self.sample_ids.append(sid)
        self.frame_cnt += 1
        self._obj_saved_this_run += 1
        self.class_frame_counts[obj_class] = self.class_frame_counts.get(obj_class, 0) + 1
        return True

    # ── 주행 제어 ────────────────────────────────────────────────

    def _steer_toward(self, target: "carla.Location"):
        ego_tf = self.ego.get_transform()
        dx = target.x - ego_tf.location.x
        dy = target.y - ego_tf.location.y
        t_yaw = math.degrees(math.atan2(dy, dx))
        diff  = t_yaw - ego_tf.rotation.yaw
        while diff >  180: diff -= 360
        while diff < -180: diff += 360
        steer = max(-1.0, min(1.0, diff / 45.0))
        self.ego.apply_control(
            carla.VehicleControl(throttle=0.45, steer=steer, brake=0.0)
        )

    def _brake(self, ticks=20):
        for _ in range(ticks):
            self.ego.apply_control(carla.VehicleControl(throttle=0.0, brake=1.0))
            self.world.tick()

    # ── 시나리오 실행 ────────────────────────────────────────────

    def run_scenario(self, scenario: dict, spawn_points: list):
        obj_class = scenario["obj_class"]
        print(f"\n[RUN] class={obj_class}  type={scenario['type']}"
              f"  lat={scenario['lateral_offset']}m  n={scenario['num_objects']}")

        # ── Empty scene: 오브젝트 스폰 없이 일정 거리 주행하며 저장 ──
        if obj_class == "Empty":
            self._empty_saved_this_run = 0  # run당 카운터 초기화
            sp = self.rng.choice(spawn_points)
            ego_start = carla.Transform(
                carla.Location(x=sp.location.x, y=sp.location.y, z=sp.location.z + 0.3),
                sp.rotation,
            )
            try:
                self._spawn_ego(ego_start)
            except RuntimeError as e:
                print(f"  [SKIP] ego 스폰 실패: {e}")
                self._destroy_all()
                return
            for _ in range(15):
                self.world.tick()
            # 목적지: 현재 방향으로 50m 전진
            hdg = math.radians(self.ego.get_transform().rotation.yaw)
            tgt = carla.Location(
                x=ego_start.location.x + 50 * math.cos(hdg),
                y=ego_start.location.y + 50 * math.sin(hdg),
                z=ego_start.location.z,
            )
            saved_before = len(self.sample_ids)
            deadline = time.time() + 30.0
            while time.time() < deadline:
                self.world.tick()
                self._steer_toward(tgt)
                self._try_save_empty()
                if dist2d(self.ego.get_transform().location, tgt) < 2.0:
                    break
            saved = len(self.sample_ids) - saved_before
            print(f"  → 저장 프레임(empty): {saved}")
            self._brake()
            self._destroy_all()
            return

        self._obj_saved_this_run = 0  # run당 카운터 초기화
        # 오브젝트 위치 결정
        if scenario["use_fixed_site"] and obj_class == "Barrel":
            site = self.rng.choice(FIXED_BARREL_SITES)
            obj_positions = self._fixed_site_to_positions(site)
        else:
            sp   = self.rng.choice(spawn_points)
            obj_positions = self._make_world_positions(scenario, sp)

        if not obj_positions:
            print("  [SKIP] 오브젝트 위치 생성 실패")
            return

        # ego 시작 위치: 가능하면 실제 spawn point 사용
        ego_tf = self._ego_start_from_spawn_points(
            obj_positions,
            spawn_points,
            scenario["approach_dist"],
        )

        try:
            self._spawn_ego(ego_tf)
        except RuntimeError as e:
            print(f"  [SKIP] ego 스폰 실패: {e}")
            self._destroy_all()
            return
        self._spawn_objects(obj_class, obj_positions)

        # warm-up
        for _ in range(15):
            self.world.tick()

        # target = centroid of SPAWNED actors (not obj_positions[0])
        # obj_positions[0] may point to a position where spawn failed (e.g. site 3a
        # barrels at y=-24 fail, only y=3+ spawn), causing ego to drive away from
        # the actual barrels and save 0 frames.
        if self.obj_actors:
            act_locs = [a.get_transform().location for a in self.obj_actors]
            target_loc = carla.Location(
                x=sum(l.x for l in act_locs) / len(act_locs),
                y=sum(l.y for l in act_locs) / len(act_locs),
                z=act_locs[0].z,
            )
        else:
            target_loc = carla.Location(
                x=obj_positions[0][0],
                y=obj_positions[0][1],
                z=obj_positions[0][2],
            )

        saved_before = len(self.sample_ids)
        deadline     = time.time() + 60.0
        passed       = False

        while time.time() < deadline:
            self.world.tick()
            ego_loc = self.ego.get_transform().location

            self._steer_toward(target_loc)
            self._try_save(obj_class)

            remaining = dist2d(ego_loc, target_loc)

            if remaining < 1.5 and not passed:
                passed = True
                # 통과 후 10 m 더 주행
                hdg = math.radians(self.ego.get_transform().rotation.yaw)
                beyond = carla.Location(
                    x=ego_loc.x + 10 * math.cos(hdg),
                    y=ego_loc.y + 10 * math.sin(hdg),
                    z=ego_loc.z,
                )
                t_end = time.time() + 10
                while time.time() < t_end:
                    self.world.tick()
                    self._steer_toward(beyond)
                    self._try_save(obj_class)
                    if dist2d(self.ego.get_transform().location, beyond) < 1.5:
                        break
                break

        saved = len(self.sample_ids) - saved_before
        print(f"  → 저장 프레임: {saved}")

        self._brake()
        self._destroy_all()

    # ── 전체 수집 ────────────────────────────────────────────────

    def run_all(self, target_frames: int = DEFAULT_TARGET_FRAMES,
                max_attempts: int = DEFAULT_MAX_ATTEMPTS):
        spawn_points = self.world.get_map().get_spawn_points()
        print(f"[INFO] 스폰 포인트: {len(spawn_points)}개")
        print(f"[INFO] 목표 프레임: {target_frames}  /  최대 시도: {max_attempts}")
        print(f"[INFO] 포인트 threshold: {MIN_POINTS_PER_CLASS}  "
              f"(Barrel >={FAR_BARREL_DIST}m → {FAR_BARREL_MIN_PTS}pts, "
              f">={VERY_FAR_BARREL_DIST}m → {VERY_FAR_BARREL_MIN_PTS}pts)")

        # 가중치 기반 시나리오 풀
        pool      = []
        weights   = []
        for s in SCENARIOS:
            pool.append(s)
            weights.append(s.get("weight", 1))

        attempts = 0
        consecutive_errors = 0
        MAX_CONSECUTIVE_ERRORS = 10   # 연속 오류 이 수 초과 시 CARLA 서버 문제로 판단하고 중단

        try:
            while len(self.sample_ids) < target_frames and attempts < max_attempts:
                scen = self.rng.choices(pool, weights=weights, k=1)[0]
                attempts += 1
                saved_before = len(self.sample_ids)
                print(f"\n[시도 {attempts}  저장 {len(self.sample_ids)}/{target_frames}]", end="")

                try:
                    self.run_scenario(scen, spawn_points)
                    consecutive_errors = 0   # 성공하면 리셋
                except KeyboardInterrupt:
                    raise   # Ctrl+C 는 위로 전파
                except Exception as e:
                    consecutive_errors += 1
                    print(f"\n  [WARN] 시나리오 오류 (건너뜀 {consecutive_errors}/{MAX_CONSECUTIVE_ERRORS}): {e}")
                    try:
                        self._destroy_all()   # 죽은 actor 정리
                    except Exception:
                        pass
                    if consecutive_errors >= MAX_CONSECUTIVE_ERRORS:
                        print(f"\n[ERROR] 연속 오류 {MAX_CONSECUTIVE_ERRORS}회 → CARLA 서버 문제, 중단")
                        break

                gained = len(self.sample_ids) - saved_before
                print(f"  [누적] {len(self.sample_ids)} frames (+{gained})")

        except KeyboardInterrupt:
            print("\n[INFO] 중단 (Ctrl+C)")
            self._write_imagesets()
            self._print_summary()
            return
        finally:
            self._destroy_all()
            self._set_sync(False)

        # ── MIN_CLASS_COUNTS 보충 루프 ────────────────────────────
        for cls, min_n in MIN_CLASS_COUNTS.items():
            if cls not in MIN_CLASS_COUNTS:
                continue
            current = self.class_frame_counts.get(cls, 0)
            if current >= min_n:
                continue
            print(f"\n[INFO] {cls} 프레임 부족: {current}/{min_n} → 보충 시나리오 실행")
            cls_pool    = [s for s in SCENARIOS if s["obj_class"] == cls]
            cls_weights = [s.get("weight", 1) for s in cls_pool]
            fill_attempts = 0
            MAX_FILL = min_n * 10   # 무한루프 방지
            try:
                self._set_sync(True)
                while self.class_frame_counts.get(cls, 0) < min_n and fill_attempts < MAX_FILL:
                    scen = self.rng.choices(cls_pool, weights=cls_weights, k=1)[0]
                    fill_attempts += 1
                    try:
                        self.run_scenario(scen, spawn_points)
                    except KeyboardInterrupt:
                        raise
                    except Exception as e:
                        print(f"  [WARN] 보충 시나리오 오류: {e}")
                        try: self._destroy_all()
                        except: pass
                print(f"  → {cls} 보충 완료: {self.class_frame_counts.get(cls, 0)} 프레임")
            except KeyboardInterrupt:
                print("\n[INFO] 보충 중 중단")
                break
            finally:
                self._destroy_all()
                self._set_sync(False)

        saved = len(self.sample_ids)
        if saved < target_frames:
            print(f"\n[WARN] 목표 {target_frames}에 미달: {saved} 프레임 저장 "
                  f"(시도 {attempts}/{max_attempts} 소진)")
        else:
            print(f"\n[INFO] 목표 달성: {saved} 프레임 저장 (시도 {attempts}회)")

        self._write_imagesets()
        self._print_summary()

    def _write_imagesets(self):
        ids = self.sample_ids[:]
        self.rng.shuffle(ids)
        n_v = max(1, int(len(ids) * self.val_ratio))
        val   = ids[:n_v]
        train = ids[n_v:]
        (self.out_root / "ImageSets" / "train.txt").write_text("\n".join(train) + "\n")
        (self.out_root / "ImageSets" / "val.txt").write_text("\n".join(val)   + "\n")
        print(f"\n[DONE] train={len(train)}  val={len(val)}  total={len(ids)}")
        print(f"       저장 위치: {self.out_root}")

    def _print_summary(self):
        # 클래스별 프레임 수 집계 (라벨 파일 첫 단어 기준)
        counts = {}
        for sid in self.sample_ids:
            lbl = (self.out_root / "labels" / f"{sid}.txt").read_text().strip()
            if lbl:
                cls = lbl.split()[0]
                counts[cls] = counts.get(cls, 0) + 1
        print("\n[SUMMARY] 클래스별 프레임:")
        total = sum(counts.values()) or 1
        for cls, n in sorted(counts.items()):
            print(f"  {cls:12s}: {n:5d}  ({100*n/total:.1f}%)")


# ══════════════════════════════════════════════════════════════════
# CLI
# ══════════════════════════════════════════════════════════════════

def main():
    p = argparse.ArgumentParser(description="CARLA 멀티 클래스 LiDAR 데이터 수집")
    p.add_argument("--host",          default="localhost")
    p.add_argument("--port",          default=2000, type=int)
    p.add_argument("--out_root",      required=True, type=Path,
                   help="저장 루트 (예: /fs/scratch/PAS2119/integin1212/carla_data)")
    p.add_argument("--val_ratio",     default=0.15, type=float)
    p.add_argument("--target_frames", default=DEFAULT_TARGET_FRAMES, type=int,
                   help=f"저장 목표 프레임 수 (기본: {DEFAULT_TARGET_FRAMES})")
    p.add_argument("--max_attempts",  default=DEFAULT_MAX_ATTEMPTS,  type=int,
                   help=f"시나리오 최대 시도 횟수 상한 (기본: {DEFAULT_MAX_ATTEMPTS})")
    p.add_argument("--clear",         action="store_true",
                   help="수집 시작 전 out_root 의 기존 데이터를 모두 삭제")
    p.add_argument("--seed",          default=42, type=int)
    args = p.parse_args()

    collector = CarlaCollector(
        host=args.host,
        port=args.port,
        out_root=args.out_root,
        val_ratio=args.val_ratio,
        seed=args.seed,
        clear=args.clear,
    )
    collector.run_all(
        target_frames=args.target_frames,
        max_attempts=args.max_attempts,
    )


if __name__ == "__main__":
    main()
