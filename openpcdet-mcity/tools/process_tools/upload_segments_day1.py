import os
import glob
from segments import SegmentsClient

API_KEY = "7068c7b63c1e5a73324b1d625a3afc7416772a3e"
client = SegmentsClient(API_KEY)

dataset_name = "integin1212/test"
sequence_name = "day1_city_sequence"

DATA_DIR = "/fs/scratch/PAS2119/year_5_mcity_data/day_1/city/points"

pcd_files = sorted(glob.glob(os.path.join(DATA_DIR, "*.pcd")))

if not pcd_files:
    raise FileNotFoundError(f"[{DATA_DIR}] 경로에서 .pcd 파일을 찾을 수 없습니다.")

print(f"총 {len(pcd_files)}개의 포인트 클라우드 파일을 찾았습니다.")

frames = []

for idx, file_path in enumerate(pcd_files):
    filename = os.path.basename(file_path)
    print(f"[{idx + 1}/{len(pcd_files)}] 업로드 중: {filename}...")

    with open(file_path, "rb") as f:
        asset = client.upload_asset(f, filename)

    frame_data = {
        "pcd": {"url": asset.url, "type": "pcd"},
        "name": f"frame_{os.path.splitext(filename)[0]}",
        "timestamp": str(1532402927647951 + (idx * 100000)),
        "ego_pose": {
            "position": {"x": 0.0, "y": 0.0, "z": 0.0},
            "heading": {"qx": 0.0, "qy": 0.0, "qz": 0.0, "qw": 1.0},
        },
        "default_z": -1.0,
    }
    frames.append(frame_data)

attributes = {"frames": frames}

print("\n샘플 등록 중...")
try:
    sample = client.add_sample(dataset_name, sequence_name, attributes)
    print(f"완료! 샘플명: {sample.name}")
except Exception as e:
    print(f"오류: {e}")
