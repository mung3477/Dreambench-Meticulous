#!/usr/bin/env python3
"""Create a bounded shared candidate pool for MetMag/DINOv2 offline Flow-DPO."""
import argparse
import hashlib
import json
from pathlib import Path


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def select_training_rows(manifest, count):
    rows = [json.loads(line) for line in manifest.read_text().splitlines() if line.strip()]
    selected = [row for row in rows if row.get('split') == 'train'][:count]
    if len(selected) != count:
        raise ValueError(f'Wanted {count} train rows, found {len(selected)}')
    ids = [row.get('id') for row in selected]
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate IDs in selected train rows')
    return selected


def candidate_record(row, index, image, reference, seed_stream_order, provenance):
    return {'id': row['id'], 'subject_id': row['subject_id'], 'split': 'train',
            'prompt': row['prompt'], 'original_reference': str(reference),
            'candidate_index': index, 'candidate_id': f"{row['id']}::candidate_{index}",
            'image': str(image), 'seed_stream_order': seed_stream_order,
            'provenance': provenance}


def generate(args):
    import torch
    from diffusers import Flux2KleinPipeline
    from PIL import Image

    rows = select_training_rows(args.manifest, args.count)
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.mkdir(parents=True)
    (args.output / 'candidates').mkdir()
    records = []
    for row_index, row in enumerate(rows):
        parts = row['id'].split('/')
        if len(parts) != 3 or any(not p or p in ('.', '..') for p in parts):
            raise ValueError(f"Invalid example ID: {row['id']}")
        category, asin, variation = parts
        reference = Path(row['original_reference']).resolve(strict=True)
        original_dir = args.samples / 'original' / f'raw_meta_{category}' / asin
        original_image = (original_dir / f'{variation}.jpg').resolve(strict=True)
        copied_reference = (original_dir / 'reference.jpg').resolve(strict=True)
        if sha256(reference) != sha256(copied_reference):
            raise ValueError(f'Original rung reference differs from manifest reference: {row["id"]}')
        if not row.get('prompt'):
            raise ValueError(f'Missing prompt: {row["id"]}')
        for candidate_index in range(4):
            directory = args.output / 'candidates' / f'candidate_{candidate_index}' / f'raw_meta_{category}' / asin
            directory.mkdir(parents=True, exist_ok=True)
            image_path = directory / f'{variation}_candidate_{candidate_index}.png'
            ref_path = directory / 'reference.jpg'
            if not ref_path.exists():
                ref_path.symlink_to(reference)
            if candidate_index == 0:
                image_path.symlink_to(original_image)
                provenance = {'kind': 'existing_original_rung', 'source': str(original_image),
                              'legacy_rng_seed': 12, 'per_image_rng_offset_known': False}
                stream_order = None
            else:
                provenance = {'kind': 'new_sample', 'generator_seed': args.seed,
                              'generator_policy': 'single_continuous_generator_no_per_image_reseed'}
                stream_order = row_index * 3 + candidate_index - 1
            records.append(candidate_record(row, candidate_index, image_path, reference,
                                            stream_order, provenance))

    settings = {'manifest': str(args.manifest.resolve()), 'split': 'train', 'examples': len(rows),
                'candidates_per_example': 4, 'candidate_zero': 'existing original rung',
                'new_candidates_per_example': 3, 'generator_seed': args.seed,
                'generator': 'one torch.Generator per full ordered sampling pass; no reseeding',
                'order': 'manifest train-row order, then candidate index 1,2,3',
                'model': str(args.model.resolve()), 'steps': 4, 'guidance_scale': 1.0,
                'width': 1024, 'height': 1024, 'dtype': 'bfloat16'}
    (args.output / 'run_info.json').write_text(json.dumps(settings, indent=2) + '\n')
    (args.output / 'selected.json').write_text(json.dumps(rows, indent=2, ensure_ascii=False) + '\n')
    (args.output / 'candidates.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in records))
    eval_pairs = []
    for record in records:
        category, asin, _ = record['id'].split('/')
        eval_pairs.append({'ref_image': record['original_reference'], 'sdg_image': record['image'],
                           'sample_key': record['candidate_id'], 'category': f'raw_meta_{category}',
                           'asin': asin, 'rubric_key': f'raw_meta_{category}/{asin}'})
    (args.output / 'metmag_eval_pairs.json').write_text(json.dumps(eval_pairs, indent=2) + '\n')
    (args.output / 'README.md').write_text(
        'Shared four-candidate pool for the 16-row MetMag/DINOv2 offline DPO feasibility pilot. '
        'Candidate 0 reuses the existing original rung; candidates 1-3 are new samples from one continuous '
        'seed-12 generator stream in manifest order. See run_info.json and candidates.jsonl for provenance.\n')
    print('Loading FLUX.2 Klein', flush=True)
    pipe = Flux2KleinPipeline.from_pretrained(str(args.model), torch_dtype=torch.bfloat16,
                                               local_files_only=True).to('cuda')
    generator = torch.Generator(device='cuda').manual_seed(args.seed)
    for record in records:
        if record['candidate_index'] == 0:
            continue
        print(f"START {record['seed_stream_order'] + 1}/{len(rows) * 3} {record['candidate_id']}", flush=True)
        with Image.open(record['original_reference']) as ref:
            ref = ref.convert('RGB')
        with torch.inference_mode():
            image = pipe(image=ref, prompt=record['prompt'], guidance_scale=1.0,
                         num_inference_steps=4, width=1024, height=1024,
                         generator=generator).images[0]
        image.save(record['image'])
        print(f"OK {record['seed_stream_order'] + 1}/{len(rows) * 3} {record['candidate_id']}", flush=True)
    print('ALL DONE', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--samples', type=Path, required=True, help='Root containing the original rung')
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--count', type=int, default=16)
    parser.add_argument('--seed', type=int, default=12)
    args = parser.parse_args()
    if args.count < 1:
        parser.error('--count must be positive')
    generate(args)


if __name__ == '__main__':
    main()
