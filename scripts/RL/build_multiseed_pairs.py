#!/usr/bin/env python3
"""Create separate MetMag and DINOv2 preference pairs from one scored pool."""
import argparse
import collections
import json
import math
from pathlib import Path


def finite_score(table, key, label):
    score = table.get(key)
    if isinstance(score, dict):
        score = score.get('score')
    if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score):
        raise ValueError(f'Missing/invalid {label} score for {key}')
    return float(score)


def build(records, metmag_scores, dinov2_scores):
    groups = collections.defaultdict(list)
    dinov2_by_id = dinov2_scores.get('by_candidate_id', dinov2_scores)
    for record in records:
        mm = finite_score(metmag_scores, record['candidate_id'], 'MetMag')
        dino = finite_score(dinov2_by_id, record['candidate_id'], 'DINOv2')
        groups[record['id']].append({**record, 'metmag_score': mm, 'dinov2_score': dino})

    pairs = {'metmag': [], 'dinov2': []}
    excluded = []
    for identifier, candidates in groups.items():
        if len(candidates) != 4 or {c['candidate_index'] for c in candidates} != {0, 1, 2, 3}:
            raise ValueError(f'{identifier}: expected candidate indices 0-3')
        for reward in ('metmag', 'dinov2'):
            score_key = f'{reward}_score'
            values = [candidate[score_key] for candidate in candidates]
            if values.count(max(values)) != 1 or values.count(min(values)) != 1:
                excluded.append({'id': identifier, 'reward': reward, 'reason': 'tied_extreme', 'scores': values})
                continue
            winner = max(candidates, key=lambda c: c[score_key])
            loser = min(candidates, key=lambda c: c[score_key])
            pairs[reward].append({'id': identifier, 'subject_id': winner['subject_id'], 'split': 'train',
                                  'prompt': winner['prompt'], 'original_reference': winner['original_reference'],
                                  'winner': {k: winner[k] for k in ('image', 'candidate_id', 'candidate_index', score_key, 'provenance')},
                                  'loser': {k: loser[k] for k in ('image', 'candidate_id', 'candidate_index', score_key, 'provenance')}})
    return pairs, excluded


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidates', type=Path, required=True)
    parser.add_argument('--metmag-scores', type=Path, required=True)
    parser.add_argument('--dinov2-scores', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    records = [json.loads(line) for line in args.candidates.read_text().splitlines() if line.strip()]
    pairs, excluded = build(records, *(json.loads(path.read_text()) for path in
                                      (args.metmag_scores, args.dinov2_scores)))
    args.output.mkdir(parents=True, exist_ok=False)
    for reward, rows in pairs.items():
        (args.output / f'{reward}_pairs.jsonl').write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows))
    (args.output / 'excluded.json').write_text(json.dumps(excluded, indent=2) + '\n')
    summary = {'candidate_examples': len({r['id'] for r in records}),
               'pairs': {k: len(v) for k, v in pairs.items()}, 'excluded_reward_extrema': len(excluded)}
    (args.output / 'audit.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
