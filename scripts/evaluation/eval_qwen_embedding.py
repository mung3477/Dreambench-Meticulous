#!/usr/bin/env python3
"""
eval_qwen_embedding.py

Evaluates the similarity between the reference image of a subject and the
subject-driven generated images using a Qwen embedding model.

Default evaluator: ``Qwen/Qwen3-VL-Embedding-8B`` (multimodal embedding model
that maps text / image / video inputs into a single dense vector space).
The metric is the cosine similarity between the L2-normalized embeddings of
the reference image and each generated image.

NOTE: ``Qwen/Qwen3-Embedding-8B`` is a *text-only* embedding model and cannot
embed images. Use the VL variant (``Qwen3-VL-Embedding-*``) for image-to-image
similarity.

The pipeline mirrors ``eval_clip.py``:
  1. discover subject directories under ``<samples_dir>/<model>/<category>/<subject>``
  2. resolve the reference image (local ``reference.*`` or ``<data_dir>/<category>/<subject>``)
  3. collect the generated images of each subject
  4. embed reference + generated images and compute the cosine similarity
  5. write ``{rating_dir}/{model}/qwen_embedding_results.json`` and log the summary
"""

import os
import sys
import json
import argparse
from datetime import datetime, timezone, timedelta
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils.qwen3_vl_embedding import Qwen3VLEmbedder

LOG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'log')
DEFAULT_MODEL_ID = 'Qwen/Qwen3-VL-Embedding-8B'
DEFAULT_INSTRUCTION = "Represent the user's input."

# Official Qwen3-VL-Embedding defaults (32x32 pixels per visual token)
IMAGE_FACTOR = 16 * 2
DEFAULT_MAX_PIXELS = 1800 * IMAGE_FACTOR * IMAGE_FACTOR
DEFAULT_MIN_PIXELS = 4 * IMAGE_FACTOR * IMAGE_FACTOR


def log_eval_summary(metric_name, model_name, num_images, overall_mean):
    kst = timezone(timedelta(hours=9))
    now_kst = datetime.now(kst).strftime('%Y-%m-%d %H:%M:%S KST')
    os.makedirs(LOG_DIR, exist_ok=True)

    filename_map = {
        'CLIP': 'clip_eval.log',
        'DINO': 'dino_eval.log',
        'DreamBench++': 'dreambench_plus_eval.log',
        'VIEScore': 'viescore_eval.log',
        'Qwen-Embedding': 'qwen_embedding_eval.log'
    }
    filename = filename_map.get(metric_name, f"{metric_name.lower()}_eval.log")
    log_path = os.path.join(LOG_DIR, filename)

    log_line = f"[{now_kst}] Metric: {metric_name:<12} | Model: {model_name} | Images: {num_images} | Avg Score: {overall_mean:.4f}\n"
    try:
        with open(log_path, 'a', encoding='utf-8') as f:
            f.write(log_line)
        combined_log_path = os.path.join(LOG_DIR, 'evaluation_summary.log')
        with open(combined_log_path, 'a', encoding='utf-8') as f:
            f.write(log_line)
        print(f"Logged evaluation summary to {log_path}")
    except Exception as e:
        print(f"Failed to write log entry: {e}")


def discover_subjects(samples_dir, model_filter=None, subject_filter=None, category_filter=None):
    if model_filter:
        if isinstance(model_filter, list):
            models = model_filter
        elif isinstance(model_filter, str):
            models = [sub_m for sub_m in model_filter.replace(',', ' ').split()]
        else:
            models = [model_filter]
    else:
        models = [d for d in os.listdir(samples_dir) if os.path.isdir(os.path.join(samples_dir, d)) and d not in ['deprecated']]

    subjects = []
    for m in models:
        m_dir = os.path.join(samples_dir, m)
        if not os.path.exists(m_dir):
            continue

        for name in sorted(os.listdir(m_dir)):
            p1 = os.path.join(m_dir, name)
            if not os.path.isdir(p1) or name == 'deprecated':
                continue

            subdirs = [d for d in os.listdir(p1) if os.path.isdir(os.path.join(p1, d)) and d != '.ipynb_checkpoints']
            if subdirs:
                # Category-nested structure (e.g. category/asin)
                for subname in sorted(subdirs):
                    p2 = os.path.join(p1, subname)
                    if category_filter and name != category_filter:
                        continue
                    if subject_filter and subname != subject_filter:
                        continue
                    subjects.append({
                        'model': m,
                        'category': name,
                        'subject': subname,
                        'full_path': p2
                    })
            else:
                # Flat structure (e.g. subject)
                if category_filter:
                    continue
                if subject_filter and name != subject_filter:
                    continue
                subjects.append({
                    'model': m,
                    'category': None,
                    'subject': name,
                    'full_path': p1
                })
    return subjects


def get_reference_path(subj_dir, category=None, subject=None, data_dir=None, remove_bg=False):
    if remove_bg:
        for name in ['reference_bg_removed.jpg', 'reference_bg_removed.png', 'ref_bg_removed.jpg', 'ref_bg_removed.png']:
            path = os.path.join(subj_dir, name)
            if os.path.exists(path):
                return path

    for name in ['reference.jpg', 'reference.png', 'ref.jpg', 'ref.png']:
        path = os.path.join(subj_dir, name)
        if os.path.exists(path):
            return path

    if data_dir:
        dirs_to_try = []
        if category:
            dirs_to_try.append(os.path.join(data_dir, category, subject))
        dirs_to_try.append(os.path.join(data_dir, subject))

        for d in dirs_to_try:
            if remove_bg:
                for name in ['reference_bg_removed.jpg', 'reference_bg_removed.png', 'ref_bg_removed.jpg', 'ref_bg_removed.png']:
                    path = os.path.join(d, name)
                    if os.path.exists(path):
                        return path
            for name in ['reference.jpg', 'reference.png', 'ref.jpg', 'ref.png']:
                path = os.path.join(d, name)
                if os.path.exists(path):
                    return path
    return None


def get_generated_images(subj_dir):
    images = []
    for f in os.listdir(subj_dir):
        path = os.path.join(subj_dir, f)
        if not os.path.isfile(path):
            continue
        ext = os.path.splitext(f)[1].lower()
        if ext not in ['.jpg', '.jpeg', '.png', '.webp']:
            continue
        fname = f.lower()
        if 'ref' in fname or 'gt' in fname or '_mask' in fname or '_noised' in fname or '_error' in fname:
            continue
        images.append(f)
    images.sort()
    return images


def assert_multimodal_model(model_id):
    """Qwen3-Embedding-* are text-only and cannot embed images."""
    lowered = model_id.lower()
    if 'qwen3-embedding' in lowered and 'vl' not in lowered:
        raise SystemExit(
            f"Error: '{model_id}' is a text-only embedding model and cannot embed images.\n"
            "Use the multimodal variant for image similarity, e.g. 'Qwen/Qwen3-VL-Embedding-8B'."
        )


def load_image(path):
    """Load an image as RGB (qwen_vl_utils also normalizes to RGB internally)."""
    with Image.open(path) as img:
        return img.convert('RGB')


def encode_images(embedder, image_paths, instruction, batch_size):
    """Embed a list of image paths with the Qwen3-VL embedding model.

    Returns (embeddings, valid_indices) where ``valid_indices`` holds the
    positions of the successfully embedded images within ``image_paths``.
    """
    embeddings = []
    valid_indices = []
    for i in range(0, len(image_paths), batch_size):
        chunk = image_paths[i:i + batch_size]
        inputs = []
        chunk_indices = []
        for offset, path in enumerate(chunk):
            try:
                img = load_image(path)
            except Exception as e:
                print(f"Error loading image {path}: {e}")
                continue
            inputs.append({'image': img, 'instruction': instruction})
            chunk_indices.append(i + offset)

        if not inputs:
            continue

        with torch.no_grad():
            emb = embedder.process(inputs)

        emb = emb.float().cpu()
        if emb.dim() == 1:
            emb = emb.unsqueeze(0)
        embeddings.append(emb)
        valid_indices.extend(chunk_indices)

    if not embeddings:
        return None, []
    return torch.cat(embeddings, dim=0), valid_indices


def truncate_embedding(emb, embedding_dim):
    """Matryoshka (MRL) style dimensionality reduction + renormalization."""
    if not embedding_dim or emb.shape[-1] <= embedding_dim:
        return emb
    emb = emb[..., :embedding_dim]
    return F.normalize(emb, p=2, dim=-1)


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate SDG subject consistency with a Qwen embedding model")
    parser.add_argument('--samples_dir', type=str, required=True, help="Directory containing target samples")
    parser.add_argument('--rating_dir', type=str, default=None, help="Directory to save evaluation ratings")
    parser.add_argument('--data_dir', type=str, default=None, help="Directory containing original reference images")
    parser.add_argument('--category', type=str, default=None, help="Process only a specific category folder")
    parser.add_argument('--subject', type=str, default=None, help="Process only a specific subject")
    parser.add_argument('--model', type=str, nargs='+', default=None, help="Process specific model name(s)")
    parser.add_argument('--remove_bg', type=str, default="False", help="Evaluate against background-removed reference image ('True' or 'False')")
    parser.add_argument('--skip_if_done', action='store_true', help="Skip evaluation if result is already in JSON")
    parser.add_argument('--model_id', type=str, default=DEFAULT_MODEL_ID, help="HuggingFace model ID of the Qwen embedding model")
    parser.add_argument('--instruction', type=str, default=DEFAULT_INSTRUCTION, help="Instruction prompt (applied to both reference and generated images)")
    parser.add_argument('--batch_size', type=int, default=8, help="Batch size for embedding inference")
    parser.add_argument('--dtype', type=str, default='bfloat16', choices=['bfloat16', 'float16', 'float32'], help="Model dtype")
    parser.add_argument('--max_pixels', type=int, default=DEFAULT_MAX_PIXELS, help="Max pixels per image (visual token budget)")
    parser.add_argument('--min_pixels', type=int, default=DEFAULT_MIN_PIXELS, help="Min pixels per image (visual token budget)")
    parser.add_argument('--embedding_dim', type=int, default=0, help="Truncate embeddings to this dimension (MRL). 0 = full dimension")
    return parser.parse_args()


def main():
    args = parse_args()
    remove_bg = args.remove_bg.lower() == 'true'
    assert_multimodal_model(args.model_id)

    if args.rating_dir:
        rating_dir = args.rating_dir
    elif '/samples/' in args.samples_dir:
        rating_dir = args.samples_dir.replace('/samples/', '/rating/')
    else:
        rating_dir = os.path.join(os.path.dirname(args.samples_dir.rstrip('/')), 'rating', os.path.basename(args.samples_dir.rstrip('/')))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype_map = {'bfloat16': torch.bfloat16, 'float16': torch.float16, 'float32': torch.float32}
    dtype = dtype_map[args.dtype] if device == 'cuda' else torch.float32

    # Determine models to evaluate
    if args.model is not None:
        models = []
        model_inputs = args.model if isinstance(args.model, list) else [args.model]
        for m in model_inputs:
            for sub_m in m.replace(',', ' ').split():
                models.append(sub_m)
    else:
        models = [d for d in os.listdir(args.samples_dir) if os.path.isdir(os.path.join(args.samples_dir, d)) and d not in ['deprecated']]

    models = sorted(list(set(models)))

    embedder_obj = None

    def get_embedder():
        nonlocal embedder_obj
        if embedder_obj is None:
            print(f"Loading Qwen embedding model '{args.model_id}' on {device} (dtype={dtype})...")
            embedder_obj = Qwen3VLEmbedder(
                model_name_or_path=args.model_id,
                min_pixels=args.min_pixels,
                max_pixels=args.max_pixels,
                default_instruction=args.instruction,
                dtype=dtype,
            )
        return embedder_obj

    for m in models:
        model_dir = os.path.join(args.samples_dir, m)
        if not os.path.exists(model_dir):
            continue

        print(f"\nEvaluating Qwen embedding for model subfolder: {m}")

        model_subjects = discover_subjects(args.samples_dir, model_filter=m, subject_filter=args.subject, category_filter=args.category)
        if not model_subjects:
            print(f"No subjects found for model {m}.")
            continue

        out_dir = os.path.join(rating_dir, m)
        os.makedirs(out_dir, exist_ok=True)
        results_file = os.path.join(out_dir, 'qwen_embedding_results.json')
        legacy_results_file = os.path.join(model_dir, 'qwen_embedding_results.json')

        # Load existing results if they exist
        results = {}
        target_file = results_file if os.path.exists(results_file) else legacy_results_file
        if os.path.exists(target_file):
            try:
                with open(target_file, 'r') as f:
                    results = json.load(f)
                if args.skip_if_done and 'overall_mean' in results:
                    overall_mean = results['overall_mean']
                    scores = [v for k, v in results.items() if k != 'overall_mean']
                    print(f"Model '{m}' Qwen embedding evaluation already completed (mean: {overall_mean:.4f}). Skipping.")
                    log_eval_summary("Qwen-Embedding", m, len(scores), overall_mean)
                    continue
            except Exception as e:
                print(f"Warning: Failed to load existing results file {target_file}: {e}")

        # Remove overall_mean if it exists in loaded dict to avoid polluting score lists
        results.pop('overall_mean', None)

        for s in tqdm(model_subjects, desc="Subjects"):
            subj_dir = s['full_path']
            ref_path = get_reference_path(subj_dir, category=s['category'], subject=s['subject'], data_dir=args.data_dir, remove_bg=remove_bg)
            if not ref_path:
                continue

            gen_images = get_generated_images(subj_dir)
            if not gen_images:
                continue

            # Skip images that are already scored (resume support)
            pending = []
            for img_name in gen_images:
                img_base = os.path.splitext(img_name)[0]
                if s['category']:
                    key = f"{s['category']}_{s['subject']}_{img_base}"
                else:
                    key = f"{s['subject']}_{img_base}"

                if key in results and args.skip_if_done:
                    continue
                pending.append((key, os.path.join(subj_dir, img_name)))

            if not pending:
                continue

            try:
                embedder = get_embedder()
                image_paths = [ref_path] + [p for _, p in pending]
                embeddings, valid_indices = encode_images(embedder, image_paths, args.instruction, args.batch_size)
            except Exception as e:
                print(f"Error embedding images for subject {s['subject']}: {e}")
                continue

            if embeddings is None:
                print(f"Error embedding images for subject {s['subject']}: no image could be loaded.")
                continue

            embeddings = truncate_embedding(embeddings, args.embedding_dim)
            row_of = {orig_idx: row for row, orig_idx in enumerate(valid_indices)}

            ref_row = row_of.get(0)
            if ref_row is None:
                print(f"Error embedding reference image {ref_path}: skipping subject {s['subject']}.")
                continue

            ref_embedding = embeddings[ref_row:ref_row + 1]
            for i, (key, img_path) in enumerate(pending):
                row = row_of.get(i + 1)
                if row is None:
                    continue
                similarity = F.cosine_similarity(ref_embedding, embeddings[row:row + 1]).item()
                results[key] = float(similarity)

        # Compute overall mean
        scores = [v for k, v in results.items() if k != 'overall_mean']
        if scores:
            overall_mean = sum(scores) / len(scores)
            results['overall_mean'] = overall_mean
            print(f"Model '{m}' overall mean Qwen embedding score: {overall_mean:.4f}")
            log_eval_summary("Qwen-Embedding", m, len(scores), overall_mean)

            # Save results
            try:
                with open(results_file, 'w') as f:
                    json.dump(results, f, indent=4)
                print(f"Saved Qwen embedding results to {results_file}")
            except Exception as e:
                print(f"Error saving results file: {e}")
        else:
            print(f"No Qwen embedding scores computed for model '{m}'.")


if __name__ == "__main__":
    main()
