#!/usr/bin/env python3
"""
CARLA에서 배럴 prop 목록을 조회하고 실제 크기(bounding box)를 측정합니다.
수집 시작 전에 한 번 실행해서 어떤 prop을 써야 할지 결정하세요.

Usage:
    conda activate carla0912
    PYTHONPATH=/users/PAS2119/integin1212/carla_mcity/CARLA_0.9.12/PythonAPI/carla/dist/carla-0.9.12-py3.7-linux-x86_64.egg \
    python tools/process_tools/check_barrel_props.py
"""
import sys
import time

CARLA_EGG = ("/users/PAS2119/integin1212/carla_mcity/CARLA_0.9.12/"
             "PythonAPI/carla/dist/carla-0.9.12-py3.7-linux-x86_64.egg")
sys.path.insert(0, CARLA_EGG)
import carla

TARGET_W = 0.80   # real barrel width (m)
TARGET_H = 1.20   # real barrel height (m)

def main():
    client = carla.Client("localhost", 2000)
    client.set_timeout(10.0)
    world  = client.get_world()
    bp_lib = world.get_blueprint_library()

    # ── 배럴/콘/실린더 계열 prop 전체 조회 ─────────────────────────
    keywords = ["barrel", "cone", "cylinder", "trash", "drum", "bollard",
                "barrier", "bale", "plantpot"]
    candidates = []
    for bp in bp_lib.filter("static.prop.*"):
        if any(k in bp.id for k in keywords):
            candidates.append(bp)

    print(f"관련 prop 총 {len(candidates)}개 발견\n")

    # ── 각 prop을 임시 스폰해서 bounding box 측정 ──────────────────
    spawn_loc = carla.Location(x=0, y=0, z=10)   # 허공에 스폰 (충돌 방지)
    spawn_tf  = carla.Transform(spawn_loc)

    results = []
    for bp in candidates:
        try:
            actor = world.try_spawn_actor(bp, spawn_tf)
            if actor is None:
                results.append((bp.id, None, None, None))
                continue
            world.tick()
            time.sleep(0.05)
            bb = actor.bounding_box
            ext = bb.extent           # half-extents (x, y, z)
            w = ext.y * 2             # y = width (left-right)
            l = ext.x * 2             # x = length (forward-back)
            h = ext.z * 2             # z = height
            actor.destroy()
            world.tick()
            results.append((bp.id, w, h, l))
        except Exception as e:
            results.append((bp.id, None, None, None))

    # ── 결과 출력 ─────────────────────────────────────────────────
    print(f"{'Blueprint':<45}  {'W(m)':>6}  {'H(m)':>6}  {'L(m)':>6}  {'Fit':>6}")
    print("-" * 75)
    for name, w, h, l in sorted(results, key=lambda x: -(x[1] or 0)):
        if w is None:
            print(f"{name:<45}  {'(spawn fail)':>22}")
            continue
        fit = "✅" if (TARGET_W*0.6 < w < TARGET_W*1.6 and
                       TARGET_H*0.6 < h < TARGET_H*1.6) else ""
        print(f"{name:<45}  {w:>6.2f}  {h:>6.2f}  {l:>6.2f}  {fit:>6}")

    print(f"\n목표 크기: W={TARGET_W}m  H={TARGET_H}m")
    best = [(n, w, h, l) for n, w, h, l in results
            if w and TARGET_W*0.6 < w < TARGET_W*1.6
            and TARGET_H*0.6 < h < TARGET_H*1.6]
    if best:
        print(f"\n추천 prop (크기 일치):")
        for n, w, h, l in best:
            print(f"  {n}  W={w:.2f} H={h:.2f}")
    else:
        print("\n✅ 조건을 만족하는 prop 없음 → scaling 필요")

if __name__ == "__main__":
    main()
