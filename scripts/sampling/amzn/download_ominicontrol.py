import os
import sys
import json
import re
import shutil
import argparse
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm


def save_auxiliary_files(ref_image_path, gt_var_src_path, var_file, prompt, asin_out_dir):
    """Save reference image, GT variation image, and prompt txt file if missing."""
    os.makedirs(asin_out_dir, exist_ok=True)

    # 1. Save reference image if available
    ref_out_path = os.path.join(asin_out_dir, "reference.jpg")
    if os.path.exists(ref_image_path) and not os.path.exists(ref_out_path):
        shutil.copy(ref_image_path, ref_out_path)

    # Extract variation suffix and extension
    var_basename = os.path.basename(var_file)
    var_stem, ext = os.path.splitext(var_basename)
    if var_stem.lower().startswith("variation_"):
        suffix = var_stem[len("variation_"):]
    else:
        suffix = var_stem

    # 2. Save GT variation image
    gt_out_file_1 = f"gt_variation_{suffix}{ext}"
    gt_out_file_2 = f"GT_variation_{suffix}{ext}"
    gt_out_path_1 = os.path.join(asin_out_dir, gt_out_file_1)
    gt_out_path_2 = os.path.join(asin_out_dir, gt_out_file_2)
    if os.path.exists(gt_var_src_path) and not os.path.exists(gt_out_path_1) and not os.path.exists(gt_out_path_2):
        shutil.copy(gt_var_src_path, gt_out_path_1)

    # 3. Save SDG prompt text file
    txt_filename = f"variation_{suffix}.txt"
    txt_out_path = os.path.join(asin_out_dir, txt_filename)
    if not os.path.exists(txt_out_path):
        with open(txt_out_path, "w", encoding="utf-8") as f:
            f.write(prompt.strip() + "\n")


def build_download_tasks(data_dir, samples_dir, models, metadata_filename, category_filter, product_filter, skip_existing, save_aux):
    """Scan categories and metadata to construct list of download tasks and sync auxiliary files."""
    if category_filter:
        categories = [category_filter]
    else:
        categories = [d for d in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, d)) and d.startswith('raw_meta_')]
        categories.sort()

    tasks = []

    for category in categories:
        metadata_path = os.path.join(data_dir, category, metadata_filename)
        if not os.path.exists(metadata_path):
            fallback_meta = os.path.join(data_dir, category, 'metadata.json')
            if os.path.exists(fallback_meta):
                metadata_path = fallback_meta
            else:
                print(f"Warning: Neither {metadata_filename} nor metadata.json found in {category}. Skipping category.")
                continue

        with open(metadata_path, 'r', encoding='utf-8') as f:
            metadata = json.load(f)

        for item in metadata:
            asin = item['asin']
            if product_filter and asin != product_filter:
                continue

            ref_file = item.get('reference_file', '')
            ref_image_path = os.path.join(data_dir, category, ref_file) if ref_file else ''

            for variation in item.get('variation_files', []):
                var_file = variation['file']
                var_prompt = variation.get('prompt', '')
                gt_var_src_path = os.path.join(data_dir, category, var_file)

                # Parse variation index {n}
                var_basename = os.path.basename(var_file)
                match = re.search(r"variation_(\d+)", var_basename, re.IGNORECASE)
                if match:
                    var_n = match.group(1)
                else:
                    stem, _ = os.path.splitext(var_basename)
                    var_n = stem.replace("variation_", "")

                for model in models:
                    model_samples_dir = os.path.join(samples_dir, model)
                    asin_out_dir = os.path.join(model_samples_dir, category, asin)
                    out_path = os.path.join(asin_out_dir, f"variation_{var_n}.jpg")

                    if save_aux:
                        save_auxiliary_files(ref_image_path, gt_var_src_path, var_file, var_prompt, asin_out_dir)

                    if skip_existing and os.path.exists(out_path) and os.path.getsize(out_path) > 0:
                        continue

                    url = f"https://djyh0kmy7sx1t.cloudfront.net/jyjun/claude/reports/ominicontrol_amzn/viewer/full/{model}/{category}/{asin}/variation_{var_n}.jpg"

                    tasks.append({
                        'model': model,
                        'category': category,
                        'asin': asin,
                        'variation_n': var_n,
                        'url': url,
                        'out_path': out_path
                    })

    return tasks


def download_single_image(session, task, timeout=20):
    """Download a single image from CloudFront with streaming and atomic write."""
    url = task['url']
    out_path = task['out_path']
    tmp_path = f"{out_path}.tmp"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    try:
        resp = session.get(url, stream=True, timeout=timeout)
        if resp.status_code == 200:
            with open(tmp_path, 'wb') as f:
                for chunk in resp.iter_content(chunk_size=65536):
                    if chunk:
                        f.write(chunk)
            os.replace(tmp_path, out_path)
            return True, task, "Success"
        elif resp.status_code == 404:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
            return False, task, f"HTTP 404 Not Found: {url}"
        else:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
            return False, task, f"HTTP {resp.status_code}: {url}"
    except Exception as e:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        return False, task, str(e)


def create_session(max_retries=3):
    """Create a requests session with connection pooling and retries for transient HTTP errors."""
    session = requests.Session()
    retries = Retry(
        total=max_retries,
        backoff_factor=0.5,
        status_forcelist=[500, 502, 503, 504],
        raise_on_status=False
    )
    adapter = HTTPAdapter(max_retries=retries, pool_connections=32, pool_maxsize=32)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


def main():
    parser = argparse.ArgumentParser(description="Download ominicontrol and ominicontrol-cs1.3 benchmark samples for AMZN dataset")
    parser.add_argument('--data_dir', type=str, default='/root/Desktop/workspace/woosung/commercial-dreambench/assets/data/amzn', help="AMZN dataset directory")
    parser.add_argument('--metadata_filename', type=str, default='prompt-updated_metadata.json', help="Metadata filename to read (default: prompt-updated_metadata.json)")
    parser.add_argument('--samples_dir', type=str, default='/root/Desktop/workspace/woosung/commercial-dreambench/samples/amzn', help="Base directory for saving samples")
    parser.add_argument('--models', nargs='+', default=['ominicontrol-cs1.3', 'ominicontrol'], help="Models to download (default: ominicontrol ominicontrol-cs1.3)")
    parser.add_argument('--category', type=str, default=None, help="Process only a specific category folder (e.g. raw_meta_Appliances)")
    parser.add_argument('--product', type=str, default=None, help="Process only a specific product ASIN")
    parser.add_argument('--skip_existing', type=str, default="True", help="Skip existing files ('True' or 'False')")
    parser.add_argument('--save_auxiliary', type=str, default="True", help="Copy reference, GT, and prompt text files ('True' or 'False')")
    parser.add_argument('--num_workers', type=int, default=8, help="Number of concurrent download threads (default: 8)")
    parser.add_argument('--timeout', type=int, default=20, help="Socket timeout in seconds (default: 20)")
    parser.add_argument('--max_retries', type=int, default=3, help="Max retry attempts for transient server errors (default: 3)")

    args = parser.parse_args()

    skip_existing = args.skip_existing.lower() == 'true'
    save_aux = args.save_auxiliary.lower() == 'true'

    print(f"Scanning metadata from: {args.data_dir}")
    print(f"Target models: {args.models}")
    print(f"Output directory: {args.samples_dir}")

    tasks = build_download_tasks(
        data_dir=args.data_dir,
        samples_dir=args.samples_dir,
        models=args.models,
        metadata_filename=args.metadata_filename,
        category_filter=args.category,
        product_filter=args.product,
        skip_existing=skip_existing,
        save_aux=save_aux
    )

    if not tasks:
        print("No tasks found or all target images already downloaded.")
        return

    print(f"Found {len(tasks)} images to download across {len(args.models)} model(s).")
    print(f"Starting downloads using {args.num_workers} worker threads...")

    session = create_session(max_retries=args.max_retries)
    success_count = 0
    failed_tasks = []

    with ThreadPoolExecutor(max_workers=args.num_workers) as executor:
        futures = {executor.submit(download_single_image, session, task, args.timeout): task for task in tasks}
        pbar = tqdm(as_completed(futures), total=len(tasks), desc="Downloading images")
        for future in pbar:
            success, task, message = future.result()
            if success:
                success_count += 1
            else:
                failed_tasks.append((task, message))
            pbar.set_postfix(success=success_count, failed=len(failed_tasks))

    print(f"\nDownload finished: {success_count}/{len(tasks)} succeeded.")
    if failed_tasks:
        print(f"Encountered {len(failed_tasks)} failed downloads:")
        for task, err in failed_tasks[:20]:
            print(f"  [{task['model']}][{task['category']}][{task['asin']}][variation_{task['variation_n']}]: {err}")
        if len(failed_tasks) > 20:
            print(f"  ... and {len(failed_tasks) - 20} more.")


if __name__ == '__main__':
    main()

