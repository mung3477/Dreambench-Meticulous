#!/usr/bin/env python3
"""Verify unperturbed ladder verdicts for human-identified occlusion cases."""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image
import post_verifier_fullpool_ladders as runner

pilot = runner.pilot
ROOT = Path(__file__).resolve().parents[3]


def prepare():
    include = json.loads((ROOT / 'scripts/evaluation/utils/net-correct-include.json').read_text())
    flagged = json.loads((ROOT / 'scripts/evaluation/log/occlusions.jsonl').read_text())
    chosen = [x for x in include if flagged.get(x) is True]
    keys = {runner.normalize_include_key(x): x for x in chosen}
    if len(keys) != len(chosen):
        raise ValueError('duplicate normalized keys')
    rubrics = pilot.crop_eval.load_all_rubrics(runner.DEFAULT_RUBRICS)
    detector = pilot.crop_eval.VLMDetector(cache_file=runner.DEFAULT_CACHE)
    tasks = []
    for rung, directory in runner.RUNG_DIRS.items():
        path = runner.DEFAULT_DIAGNOSTICS / directory / f'evaluation_results_{runner.METRIC_TAG}_stress-original.json'
        pairs = json.loads(path.read_text())['pair_details']
        selected = [p for p in pairs if p['sample_key'] in keys]
        if len(selected) != len(keys) or {p['sample_key'] for p in selected} != set(keys):
            raise ValueError(f'coverage mismatch: {path}')
        for pair in selected:
            prompt_path = Path(pair['sdg_image']).with_suffix('.txt')
            if not prompt_path.is_file():
                raise FileNotFoundError(prompt_path)
            prompt = prompt_path.read_text().strip()
            if not prompt:
                raise ValueError(f'empty prompt: {prompt_path}')
            rubric = rubrics.get(f"{pair['category']}/{pair['asin']}") or rubrics.get(pair['asin'])
            if not rubric or len(rubric) != len(pair['rubric_scores']):
                raise ValueError(f"rubric mismatch: {pair['sample_key']}")
            titles = [r['title'] for r in rubric]
            ref = detector.cache.get(detector.get_cache_key(pair['ref_image'], titles))
            sdg = detector.cache.get(detector.get_cache_key(pair['sdg_image'], titles))
            if ref is None or sdg is None:
                raise ValueError(f"missing detection cache: {pair['sample_key']}")
            for index, entry in enumerate(pair['rubric_scores']):
                ref_box = runner.matching_box(ref, entry['rubric_title'])
                sdg_box = runner.matching_box(sdg, entry['rubric_title'])
                missing = bool(entry.get('missing_in_sdg'))
                if not missing and sdg_box is None:
                    raise ValueError(f"missing variation box: {pair['sample_key']} {entry['rubric_title']}")
                for p in (pair['ref_image'], pair['sdg_image']):
                    if not Path(p).is_file():
                        raise FileNotFoundError(p)
                tasks.append(dict(rung=rung, condition='natural', sample_key=pair['sample_key'],
                                  rubric_index=index, pair=pair, entry=entry, prompt=prompt,
                                  prompt_path=str(prompt_path), source_file=str(path),
                                  ref_bbox=ref_box['bbox'] if ref_box else None,
                                  sdg_bbox=sdg_box['bbox'] if sdg_box else None, skipped=missing))
    return chosen, tasks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--preflight-only', action='store_true')
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--tensor-parallel-size', type=int, default=1)
    parser.add_argument('--gpu-memory-utilization', type=float, default=0.85)
    parser.add_argument('--model', default=('/dataset/kwon/model/Qwen3-VL-8B-Instruct'
                                            if Path('/dataset/kwon/model/Qwen3-VL-8B-Instruct').is_dir()
                                            else 'Qwen/Qwen3-VL-8B-Instruct'))
    args = parser.parse_args()
    chosen, tasks = prepare()
    print(f"Preflight: {len(chosen)} sequences, {len(tasks)} rubric rows, {sum(not t['skipped'] for t in tasks)} calls, {sum(t['skipped'] for t in tasks)} skips", flush=True)
    if args.preflight_only:
        return
    args.output_dir.mkdir(parents=True, exist_ok=False)
    (args.output_dir / 'README.md').write_text(
        'Unperturbed natural-occlusion overlap; real per-image generation prompts, three rungs. '
        'No synthetic occlusion. Inputs are ordered full generated image, reference crop, generated crop. '
        'The original crop-evaluation criteria are included; fidelity is scored from the generated crop only.\n'
    )
    (args.output_dir / 'include.json').write_text(json.dumps(chosen, indent=2) + '\n')
    visibility_policy = (ROOT / 'prompts/post_verifier_visibility.txt').read_text()
    crop_criteria = (ROOT / 'prompts/user_prompt_evaluate_with_crops.txt').read_text()
    policy = (
        'Apply the crop-evaluation criteria below to this single rubric item. The three image inputs are '
        'ordered: (1) full generated image for orientation/context only, (2) reference crop, '
        '(3) generated/evaluated crop. In the criteria, interpret "Reference Image (Image 1)" as the '
        'reference crop in input slot 2, and "Generated Image (Image 2)" as the generated crop in input '
        'slot 3; the full image is input slot 1 and is not evidence for the grade. Use the reference crop '
        'only to locate and understand the attribute. Assign the overall preservation status strictly from '
        'what is directly observable in the generated/evaluated crop; never use the full image to establish '
        'that details are present in the crop. The actual generation instruction may justify an occlusion '
        'only when it explicitly supports it. Use the five-level status definitions and criteria below, '
        'but use the JSON schema/findings requirements from the occlusion-verification policy, not the '
        'three-field JSON schema in the original crop prompt.\n\n'
        '=== Original crop-evaluation criteria ===\n' + crop_criteria +
        '\n\n=== Occlusion-verification policy and output schema ===\n' + visibility_policy
    )
    (args.output_dir / 'verifier_prompt.txt').write_text(policy)
    from vllm import LLM, SamplingParams
    llm = LLM(model=args.model, trust_remote_code=True, gpu_memory_utilization=args.gpu_memory_utilization,
              max_model_len=16384, tensor_parallel_size=args.tensor_parallel_size,
              limit_mm_per_prompt={'image': 3})
    sampling = SamplingParams(temperature=0, max_tokens=320)
    rows = []
    with (args.output_dir / 'verdicts.jsonl').open('w') as out:
        for start in range(0, len(tasks), args.batch_size):
            batch = tasks[start:start + args.batch_size]
            inputs, pending = [], []
            for task in batch:
                entry, pair = task['entry'], task['pair']
                record = {k: task[k] for k in ('rung', 'condition', 'sample_key', 'rubric_index', 'source_file', 'ref_bbox', 'sdg_bbox', 'prompt_path', 'prompt')}
                record.update(original=entry, reference_image=pair['ref_image'], variation_image=pair['sdg_image'])
                if task['skipped']:
                    record.update(skipped=True, skip_reason='missing_in_sdg; original score retained')
                    rows.append(record)
                    out.write(json.dumps(record, ensure_ascii=False) + '\n')
                    continue
                with Image.open(pair['ref_image']) as im:
                    ref = im.convert('RGB')
                with Image.open(pair['sdg_image']) as im:
                    sdg = im.convert('RGB')
                ref_bbox = runner.effective_ref_bbox(ref, task['ref_bbox'])
                ref_crop = pilot.crop_eval.extract_context_crop(ref, ref_bbox)
                sdg_crop = pilot.crop_eval.extract_context_crop(sdg, task['sdg_bbox'])
                context = (f"Actual generation instruction: {task['prompt']}\nRubric title: {entry['rubric_title']}\n"
                           f"First-stage textual status: {entry.get('status', '')}\nOriginal evidence: {entry.get('visual_evidence', '')}")
                prompt = (f'<|im_start|>user\n{policy}\n\n{context}\nFull generated image (context only): '
                          '<|vision_start|><|image_pad|><|vision_end|>\nReference crop: '
                          '<|vision_start|><|image_pad|><|vision_end|>\nGenerated/evaluated crop (score this crop): '
                          '<|vision_start|><|image_pad|><|vision_end|><|im_end|>\n<|im_start|>assistant\n')
                inputs.append({'prompt': prompt, 'multi_modal_data': {'image': [sdg, ref_crop, sdg_crop]}})
                pending.append((record, entry))
            if inputs:
                results = llm.generate(inputs, sampling_params=sampling, use_tqdm=False)
                if len(results) != len(pending):
                    raise ValueError('inference output count mismatch')
                for (record, entry), result in zip(pending, results):
                    record['raw_response'] = result.outputs[0].text
                    try:
                        record['verifier'] = pilot.parse_response(record['raw_response'], entry['scores']['ours'], entry.get('status', ''), entry['rubric_title'])
                    except (ValueError, TypeError, json.JSONDecodeError) as exc:
                        record['error'] = str(exc)
                    rows.append(record)
                    out.write(json.dumps(record, ensure_ascii=False) + '\n')
            out.flush()
            print(f'Processed {min(start + len(batch), len(tasks))}/{len(tasks)} rows', flush=True)
    if len(rows) != len(tasks) or len({(r['rung'], r['sample_key'], r['rubric_index']) for r in rows}) != len(tasks):
        raise ValueError('output coverage mismatch')
    maps = {m: runner._score_map(rows, m)['natural'] for m in ('raw', 'adjusted')}
    stats = Counter()
    for row in rows:
        if row.get('skipped'):
            stats['skipped'] += 1
        elif 'error' in row:
            stats['parse_failures'] += 1
        else:
            v = row['verifier']; old = row['original']['scores']['ours']; new = v['revised_score']
            stats['raised' if new > old else 'lowered' if new < old else 'unchanged'] += 1
            stats['uncertain'] += int(v['uncertain'])
            for finding in v['findings']:
                stats['finding_' + finding['verdict']] += 1
    summary = {'sequences': len(chosen), 'rows': len(rows), 'stats': dict(stats),
               'raw': runner.ladder_metrics(maps['raw']), 'adjusted': runner.ladder_metrics(maps['adjusted'])}
    (args.output_dir / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    (args.output_dir / 'score_maps.json').write_text(json.dumps(maps, indent=2) + '\n')
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
