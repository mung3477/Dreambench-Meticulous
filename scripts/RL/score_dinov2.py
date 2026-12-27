#!/usr/bin/env python3
"""Score candidate/reference pairs with DINOv2 CLS-token cosine similarity."""
import argparse
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path


MODEL_ID = 'facebook/dinov2-base'
PREPROCESSING = 'AutoImageProcessor default; RGB; CLS token; L2-normalized cosine; float32'


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def candidate_key(record, model_sha, processor_sha, image_sha, ref_sha, transformers_version):
    material = '\0'.join((record['candidate_id'], image_sha, ref_sha,
                           MODEL_ID, model_sha, processor_sha, PREPROCESSING,
                           transformers_version))
    return hashlib.sha256(material.encode()).hexdigest()


def score_shard(device, records, batch_size, model_sha, processor_sha, transformers_version):
    import torch
    import torch.nn.functional as F
    from PIL import Image
    from transformers import AutoImageProcessor, AutoModel

    torch.cuda.set_device(device)
    model = AutoModel.from_pretrained(MODEL_ID, local_files_only=True).to(f'cuda:{device}').eval()
    processor = AutoImageProcessor.from_pretrained(MODEL_ID, local_files_only=True)
    results = {}
    for offset in range(0, len(records), batch_size):
        chunk = records[offset:offset + batch_size]
        images = []
        for row in chunk:
            for path_key in ('original_reference', 'image'):
                with Image.open(row[path_key]) as image:
                    images.append(image.convert('RGB').copy())
        inputs = processor(images=images, return_tensors='pt').to(f'cuda:{device}')
        with torch.inference_mode():
            features = model(**inputs).last_hidden_state[:, 0, :]
            features = F.normalize(features.float(), p=2, dim=-1)
            scores = (features[0::2] * features[1::2]).sum(dim=-1).cpu().tolist()
        for row, score in zip(chunk, scores, strict=True):
            image_path = Path(row['image']).resolve(strict=True)
            reference_path = Path(row['original_reference']).resolve(strict=True)
            image_sha, ref_sha = sha256(image_path), sha256(reference_path)
            key = candidate_key(row, model_sha, processor_sha, image_sha, ref_sha,
                                transformers_version)
            results[row['candidate_id']] = {
                'score': float(score), 'cache_key': key,
                'image_sha256': image_sha, 'reference_sha256': ref_sha,
                'image': str(image_path), 'reference': str(reference_path),
            }
            print(f'GPU {device} scored {row["candidate_id"]}={score:.6f}', flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidates', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--gpus', type=int, nargs='+', default=[4, 5, 6, 7])
    parser.add_argument('--batch-size', type=int, default=8, help='candidate/reference pairs per GPU batch')
    args = parser.parse_args()
    if not args.gpus or args.batch_size < 1:
        parser.error('provide at least one GPU and a positive --batch-size')
    records = [json.loads(line) for line in args.candidates.read_text().splitlines() if line.strip()]
    if not records or len({r['candidate_id'] for r in records}) != len(records):
        raise ValueError('Candidate list is empty or contains duplicate candidate IDs')
    if any(not torch_path_exists(r.get('image')) or not torch_path_exists(r.get('original_reference')) for r in records):
        raise FileNotFoundError('A candidate image or original reference is missing')

    from huggingface_hub import try_to_load_from_cache
    import transformers
    weight = try_to_load_from_cache(MODEL_ID, 'model.safetensors')
    if not isinstance(weight, str) or not Path(weight).is_file():
        raise FileNotFoundError(f'{MODEL_ID} weights are not cached locally; refusing a download')
    processor_config = try_to_load_from_cache(MODEL_ID, 'preprocessor_config.json')
    if not isinstance(processor_config, str) or not Path(processor_config).is_file():
        raise FileNotFoundError(f'{MODEL_ID} image processor config is not cached locally; refusing a download')
    model_sha = sha256(weight)
    processor_sha = sha256(processor_config)
    transformers_version = transformers.__version__
    shards = [records[index::len(args.gpus)] for index in range(len(args.gpus))]
    jobs = [(gpu, shard, args.batch_size, model_sha, processor_sha, transformers_version)
            for gpu, shard in zip(args.gpus, shards, strict=True) if shard]
    print(f'Scoring {len(records)} candidate/reference pairs on GPUs {[job[0] for job in jobs]}', flush=True)
    context = mp.get_context('spawn')
    pool = context.Pool(processes=len(jobs))
    try:
        shard_results = pool.starmap(score_shard, jobs)
    except BaseException:
        pool.terminate()
        pool.join()
        raise
    else:
        pool.close()
        pool.join()
    by_id = {}
    for result in shard_results:
        overlap = by_id.keys() & result.keys()
        if overlap:
            raise ValueError(f'Duplicate score IDs across GPU shards: {sorted(overlap)}')
        by_id.update(result)
    if set(by_id) != {row['candidate_id'] for row in records}:
        raise RuntimeError('DINOv2 scoring did not return every candidate')
    payload = {'model': MODEL_ID, 'model_sha256': model_sha,
               'processor_config_sha256': processor_sha,
               'transformers_version': transformers_version,
               'preprocessing': PREPROCESSING, 'by_candidate_id': by_id}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + '.tmp')
    temporary.write_text(json.dumps(payload, indent=2) + '\n')
    os.replace(temporary, args.output)
    print(f'Wrote {len(by_id)} scores to {args.output}', flush=True)


def torch_path_exists(value):
    return isinstance(value, str) and Path(value).is_file()


if __name__ == '__main__':
    main()
