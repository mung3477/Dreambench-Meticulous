#!/usr/bin/env python3
"""Generate matched held-out FLUX.2 Klein samples from a fixed manifest."""
import argparse
import json
import shutil
from pathlib import Path

import torch
from diffusers import Flux2KleinPipeline
from PIL import Image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--lora', type=Path, default=None, help='Omit to generate with the base model')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=12)
    parser.add_argument('--split', choices=['val', 'test'], default='test')
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.manifest.read_text().splitlines()]
    rows = [row for row in rows if row['split'] == args.split]
    expected = {'val': 47, 'test': 50}[args.split]
    if len(rows) != expected or len({row['id'] for row in rows}) != expected:
        raise ValueError(f'Expected exactly {expected} unique {args.split} examples')
    for row in rows:
        if len(row['id'].split('/')) != 3 or not Path(row['original_reference']).is_file():
            raise ValueError(f"Invalid input: {row['id']}")
    args.output.mkdir(parents=True, exist_ok=False)
    settings = {'manifest': str(args.manifest.resolve()), 'model': str(args.model.resolve()),
                'lora': str(args.lora.resolve()) if args.lora else None, 'split': args.split, 'count': len(rows),
                'seed_per_item': args.seed, 'steps': 4, 'guidance_scale': 1.0,
                'width': 1024, 'height': 1024, 'dtype': 'bfloat16',
                'reference_preprocessing': 'PIL RGB; pipeline default preprocessing'}
    (args.output / 'run_info.json').write_text(json.dumps(settings, indent=2) + '\n')
    (args.output / 'README.md').write_text('Held-out generation. Settings and source paths are in run_info.json; item inputs are in selected.json.\n')
    (args.output / 'selected.json').write_text(json.dumps(rows, indent=2, ensure_ascii=False) + '\n')
    print('Loading model' + (' and LoRA' if args.lora else ' (base)'), flush=True)
    pipe = Flux2KleinPipeline.from_pretrained(str(args.model), torch_dtype=torch.bfloat16, local_files_only=True)
    if args.lora:
        pipe.load_lora_weights(str(args.lora.parent), weight_name=args.lora.name)
    pipe.to('cuda')
    for index, row in enumerate(rows, 1):
        category, asin, variation = row['id'].split('/')
        target = args.output / 'images' / f'raw_meta_{category}' / asin
        target.mkdir(parents=True, exist_ok=True)
        print(f'START {index}/{len(rows)} {row["id"]}', flush=True)
        with Image.open(row['original_reference']) as ref:
            image = ref.convert('RGB')
        generator = torch.Generator(device='cuda').manual_seed(args.seed)
        with torch.inference_mode():
            result = pipe(image=image, prompt=row['prompt'], guidance_scale=1.0,
                          num_inference_steps=4, width=1024, height=1024,
                          generator=generator).images[0]
        result.save(target / f'{variation}.png')
        if not (target / 'reference.jpg').exists():
            shutil.copyfile(row['original_reference'], target / 'reference.jpg')
        (target / f'{variation}.txt').write_text(row['prompt'] + '\n')
        print(f'OK {index}/{len(rows)} {row["id"]}', flush=True)
    print('ALL DONE', flush=True)


if __name__ == '__main__':
    main()
