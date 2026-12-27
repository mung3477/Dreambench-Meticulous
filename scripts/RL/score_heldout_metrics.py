#!/usr/bin/env python3
"""Score scale318 held-out DPO images with CLIP and LAION-Aesthetics v2."""
import argparse
import hashlib
import json
import os
from pathlib import Path


class AestheticHead:
    @staticmethod
    def build(torch):
        import torch.nn as nn

        class MLP(nn.Module):
            def __init__(self):
                super().__init__()
                self.layers = nn.Sequential(
                    nn.Linear(768, 1024), nn.Dropout(0.2),
                    nn.Linear(1024, 128), nn.Dropout(0.2),
                    nn.Linear(128, 64), nn.Dropout(0.1),
                    nn.Linear(64, 16), nn.Linear(16, 1),
                )

            def forward(self, x):
                return self.layers(x)

        return MLP()


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def read_candidates(path, expected_count):
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if len(rows) != expected_count or len({row['candidate_id'] for row in rows}) != expected_count:
        raise ValueError(f'Expected {expected_count} unique held-out images, got {len(rows)}')
    for row in rows:
        if row.get('split') != 'test' or not Path(row['image']).is_file():
            raise ValueError(f"Invalid or missing test image: {row.get('candidate_id')}")
    return rows


def score(args):
    import torch
    from PIL import Image
    from transformers import CLIPModel, CLIPProcessor

    torch.set_grad_enabled(False)
    device = torch.device(args.device)
    model = CLIPModel.from_pretrained(args.clip_model, local_files_only=True).to(device).eval()
    processor = CLIPProcessor.from_pretrained(args.clip_model, local_files_only=True)
    aesthetic = AestheticHead.build(torch).to(device).eval()
    weights = torch.load(args.aesthetic_checkpoint, map_location='cpu', weights_only=True)
    aesthetic.load_state_dict(weights, strict=True)
    rows = read_candidates(args.candidates, args.expected_count)
    results = {}
    for offset in range(0, len(rows), args.batch_size):
        batch = rows[offset:offset + args.batch_size]
        images = []
        try:
            for row in batch:
                with Image.open(row['image']) as image:
                    images.append(image.convert('RGB').copy())
            inputs = processor(text=[row['prompt'] for row in batch], images=images,
                               return_tensors='pt', padding=True, truncation=True).to(device)
            outputs = model(**inputs)
            clip_cosine = (outputs.image_embeds.float() * outputs.text_embeds.float()).sum(-1)
            aesthetic_score = aesthetic(outputs.image_embeds.float()).flatten()
            for row, clip_value, aesthetic_value in zip(batch, clip_cosine, aesthetic_score, strict=True):
                results[row['candidate_id']] = {
                    'sample_id': row['sample_id'], 'reward': row['reward'],
                    'checkpoint_step': row['checkpoint_step'], 'image': row['image'],
                    'clip_text_image_cosine': float(clip_value.cpu()),
                    'laion_aesthetics_v2': float(aesthetic_value.cpu()),
                    'image_sha256': sha256(row['image']),
                }
        finally:
            for image in images:
                image.close()
        print(f'Scored CLIP + LAION {min(offset + len(batch), len(rows))}/{len(rows)}', flush=True)

    groups = {}
    for row in rows:
        result = results[row['candidate_id']]
        key = f"{row['reward']}_step_{row['checkpoint_step']}"
        groups.setdefault(key, []).append(result)
    summary = {}
    for key, values in sorted(groups.items()):
        summary[key] = {
            'count': len(values),
            'clip_text_image_cosine_mean': sum(x['clip_text_image_cosine'] for x in values) / len(values),
            'laion_aesthetics_v2_mean': sum(x['laion_aesthetics_v2'] for x in values) / len(values),
        }
    payload = {
        'dataset': 'scale318 held-out test', 'count': len(results),
        'clip_model': 'openai/clip-vit-large-patch14',
        'clip_model_sha256': sha256(Path(args.clip_model) / 'model.safetensors'),
        'aesthetic_model': 'LAION-Aesthetics v2 AVA+logos L/14 linearMSE',
        'aesthetic_checkpoint_sha256': sha256(args.aesthetic_checkpoint),
        'clip_score_definition': 'cosine similarity between normalized CLIP ViT-L/14 prompt and image embeddings',
        'by_candidate_id': results, 'summary': summary,
    }
    temporary = args.output.with_suffix(args.output.suffix + '.tmp')
    temporary.write_text(json.dumps(payload, indent=2) + '\n')
    os.replace(temporary, args.output)
    print(f'Wrote {len(results)} metric rows to {args.output}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidates', type=Path, required=True)
    parser.add_argument('--clip-model', type=Path, required=True)
    parser.add_argument('--aesthetic-checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--expected-count', type=int, default=400)
    args = parser.parse_args()
    if args.batch_size < 1 or args.expected_count < 1 or not args.clip_model.is_dir() or not args.aesthetic_checkpoint.is_file():
        parser.error('invalid batch size or missing local model assets')
    score(args)


if __name__ == '__main__':
    main()
