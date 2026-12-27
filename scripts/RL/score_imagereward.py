#!/usr/bin/env python3
"""Score a candidate JSONL with the official local ImageReward checkpoint."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path


def content_sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def score_key(record, model_sha, image_hash):
    payload = '\0'.join((record['candidate_id'], record['prompt'], image_hash, model_sha))
    return hashlib.sha256(payload.encode()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidates', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--med-config', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    if not args.checkpoint.is_file() or not args.med_config.is_file():
        raise FileNotFoundError('ImageReward checkpoint and med_config must exist locally')
    records = [json.loads(line) for line in args.candidates.read_text().splitlines() if line.strip()]
    if not records or len({r['candidate_id'] for r in records}) != len(records):
        raise ValueError('Candidate list is empty or has duplicate candidate IDs')
    model_sha = content_sha256(args.checkpoint)
    image_hashes = {r['candidate_id']: content_sha256(Path(r['image']).resolve(strict=True)) for r in records}
    cache_keys = {r['candidate_id']: score_key(r, model_sha, image_hashes[r['candidate_id']]) for r in records}
    try:
        old = json.loads(args.output.read_text()) if args.output.exists() else {}
    except (json.JSONDecodeError, OSError):
        old = {}
    scores = old.get('scores', {}) if old.get('model_sha256') == model_sha else {}

    import torch
    import ImageReward as RM

    print(f'Loading ImageReward from {args.checkpoint}', flush=True)
    model = RM.load(str(args.checkpoint), device=args.device,
                    download_root=str(args.checkpoint.parent), med_config=str(args.med_config))
    for index, record in enumerate(records, 1):
        key = cache_keys[record['candidate_id']]
        if key in scores:
            continue
        image = Path(record['image']).resolve(strict=True)
        print(f'START {index}/{len(records)} {record["candidate_id"]}', flush=True)
        with torch.inference_mode():
            value = float(model.score(record['prompt'], str(image)))
        if not math.isfinite(value):
            raise ValueError(f'Non-finite ImageReward score: {record["candidate_id"]}')
        scores[key] = value
        record['score_cache_key'] = key
        score_by_id = {r['candidate_id']: {'score': scores.get(cache_keys[r['candidate_id']]),
                                           'cache_key': cache_keys[r['candidate_id']],
                                           'image_sha256': image_hashes[r['candidate_id']]}
                       for r in records if cache_keys[r['candidate_id']] in scores}
        payload = {'model': 'THUDM/ImageReward', 'model_sha256': model_sha,
                   'scores': scores, 'by_candidate_id': score_by_id}
        temp = args.output.with_suffix(args.output.suffix + '.tmp')
        temp.write_text(json.dumps(payload, indent=2) + '\n')
        os.replace(temp, args.output)
        print(f'OK {index}/{len(records)} {record["candidate_id"]} score={value:.6f}', flush=True)
    print('ALL DONE', flush=True)


if __name__ == '__main__':
    main()
