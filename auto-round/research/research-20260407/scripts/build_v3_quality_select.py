#!/usr/bin/env python3
"""v3: Gradient-Quality Pruning (GQP) calibration set selection.

Given a scored cache (from build_gradient_direction_set.py), select the top-128
samples by quality from the predicted-best domain.

Usage:
    python build_v3_quality_select.py \
        --scored-cache data/qwen3_06b_v3_scored.jsonl \
        --out-file data/qwen3_06b_v3_selected_128.jsonl \
        --select-size 128
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scored-cache", required=True)
    parser.add_argument("--out-file", required=True)
    parser.add_argument("--select-size", type=int, default=128)
    parser.add_argument("--force-domain", default=None, help="Override auto domain selection")
    return parser.parse_args()


def load_scored(path: str) -> list[dict]:
    items = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def main():
    args = parse_args()
    
    scored = load_scored(args.scored_cache)
    print(f"Loaded {len(scored)} scored candidates")
    
    # Group by source
    by_domain = defaultdict(list)
    for item in scored:
        by_domain[item['source']].append(item)
    
    # Compute per-domain stats
    print("\n=== Per-domain statistics ===")
    domain_stats = {}
    for domain, items in sorted(by_domain.items()):
        strengths = [it['total_strength'] for it in items]
        qualities = [it['quality_score'] for it in items]
        losses = [it['loss'] for it in items]
        mean_strength = sum(strengths) / len(strengths)
        mean_quality = sum(qualities) / len(qualities)
        mean_loss = sum(losses) / len(losses)
        composite = mean_strength * mean_loss
        domain_stats[domain] = {
            'count': len(items),
            'mean_strength': mean_strength,
            'mean_quality': mean_quality,
            'mean_loss': mean_loss,
            'composite': composite,
        }
        print(f"  {domain:12s}: n={len(items):4d}, strength={mean_strength:.3f}, "
              f"quality={mean_quality:.3f}, loss={mean_loss:.3f}, composite={composite:.3f}")
    
    # Select best domain by composite score (strength × loss)
    if args.force_domain:
        best_domain = args.force_domain
        print(f"\nForced domain: {best_domain}")
    else:
        best_domain = max(domain_stats, key=lambda d: domain_stats[d]['composite'])
        print(f"\nAuto-selected domain: {best_domain} (composite={domain_stats[best_domain]['composite']:.3f})")
    
    # From best domain, sort by quality_score descending, take top select_size
    candidates = by_domain[best_domain]
    candidates.sort(key=lambda x: x['quality_score'], reverse=True)
    
    selected = candidates[:args.select_size]
    
    # If not enough from best domain, supplement from 2nd best
    if len(selected) < args.select_size:
        remaining = args.select_size - len(selected)
        print(f"  {best_domain} has only {len(candidates)} samples, need {remaining} more")
        # Get 2nd best domain
        sorted_domains = sorted(domain_stats.keys(), key=lambda d: domain_stats[d]['composite'], reverse=True)
        for next_domain in sorted_domains:
            if next_domain == best_domain:
                continue
            next_candidates = sorted(by_domain[next_domain], key=lambda x: x['quality_score'], reverse=True)
            take = min(remaining, len(next_candidates))
            selected.extend(next_candidates[:take])
            remaining -= take
            print(f"  Supplemented {take} from {next_domain}")
            if remaining <= 0:
                break
    
    print(f"\nSelected {len(selected)} samples:")
    from collections import Counter
    src_counts = Counter(s['source'] for s in selected)
    for src, cnt in src_counts.most_common():
        print(f"  {src}: {cnt} ({cnt/len(selected)*100:.1f}%)")
    
    # Write as JSONL in the format expected by pack_selected_calibration_set.py
    out_path = Path(args.out_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, 'w') as f:
        for item in selected:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')
    
    print(f"\nWritten to {out_path}")


if __name__ == "__main__":
    main()
