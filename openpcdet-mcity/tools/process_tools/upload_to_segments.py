"""
Upload local PCD files to Segments.ai as a 3D LiDAR sequence sample.

Usage:
    pip install segments-ai
    python upload_to_segments.py \
        --api_key YOUR_API_KEY \
        --dataset integin1212/test \
        --pcd_dir /fs/scratch/PAS2119/year_5_mcity_data/day_1/city/points \
        --sample_name day1_city_sequence \
        --max_frames 50
"""
import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--api_key',     required=True)
    parser.add_argument('--dataset',     default='integin1212/test')
    parser.add_argument('--pcd_dir',     required=True)
    parser.add_argument('--sample_name', default='day1_city_sequence')
    parser.add_argument('--max_frames',  type=int, default=None)
    args = parser.parse_args()

    from segments import SegmentsClient
    client = SegmentsClient(args.api_key)

    pcd_dir = Path(args.pcd_dir)
    pcd_files = sorted(pcd_dir.glob('*.pcd'))
    if args.max_frames:
        pcd_files = pcd_files[:args.max_frames]

    print(f'Uploading {len(pcd_files)} PCD files to {args.dataset}...')

    frames = []
    for i, pcd_path in enumerate(pcd_files):
        print(f'  [{i+1}/{len(pcd_files)}] {pcd_path.name}', end='\r')

        # upload asset → get URL
        with open(pcd_path, 'rb') as f:
            asset = client.upload_asset(args.dataset, f, pcd_path.name)
        url = asset.url

        frames.append({
            'pcd': {'url': url, 'type': 'pcd'},
            'name': pcd_path.stem,
        })

    print(f'\nCreating sample "{args.sample_name}"...')
    attributes = {'frames': frames}
    sample = client.add_sample(args.dataset, args.sample_name, attributes)
    print(f'Done! Sample UUID: {sample.uuid}')
    print(f'View at: https://segments.ai/{args.dataset}/samples/{sample.uuid}')


if __name__ == '__main__':
    main()
