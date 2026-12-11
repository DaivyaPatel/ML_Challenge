import pandas as pd
import sys
import os

# Add parent directory to path to import common modules
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from src.common.data_loader import load_source_file, load_ground_truth

def run_stats():
    train_dir = "dataset/train"
    s1_path = os.path.join(train_dir, "train_source1.tsv")
    s2_path = os.path.join(train_dir, "train_source2.tsv")
    s3_path = os.path.join(train_dir, "train_source3.tsv")
    gt_path = os.path.join(train_dir, "train_ground_truth.tsv")
    
    print("Loading data...")
    try:
        s1 = load_source_file(s1_path)
        s2 = load_source_file(s2_path)
        s3 = load_source_file(s3_path)
        gt = load_ground_truth(gt_path)
    except FileNotFoundError as e:
        print(f"Error: {e}")
        print("Make sure the dataset is extracted into 'dataset/train' folder.")
        return

    print("\n--- Dataset Sizes ---")
    print(f"Source 1: {len(s1)} records")
    print(f"Source 2: {len(s2)} records")
    print(f"Source 3: {len(s3)} records")
    print(f"Ground Truth: {len(gt)} records")
    
    print("\n--- Matches Analysis ---")
    # Matches per S1
    gt['num_matches'] = gt['matched_entity_list'].apply(len)
    print("Matches per S1 entity (Distribution):")
    print(gt['num_matches'].value_counts().sort_index())
    
    # Fraction of singletons
    num_singletons = (gt['num_matches'] == 0).sum()
    print(f"\nSingletons (no matches): {num_singletons} ({num_singletons/len(gt)*100:.2f}%)")
    
    # S2 vs S3 split in ground truth
    all_matched_ids = [idx for sublist in gt['matched_entity_list'] for idx in sublist]
    s2_matches = sum(1 for idx in all_matched_ids if idx.startswith('S2-'))
    s3_matches = sum(1 for idx in all_matched_ids if idx.startswith('S3-'))
    
    print(f"\nTotal matched records across all S1 entities: {len(all_matched_ids)}")
    print(f"Source 2 matched records: {s2_matches}")
    print(f"Source 3 matched records: {s3_matches}")
    
    # CRITICAL CHECK: Does any S2/S3 record match >1 S1 entity?
    print("\n--- CRITICAL CHECK: Deduplication Valid? ---")
    from collections import Counter
    match_counter = Counter(all_matched_ids)
    
    duplicates = {k: v for k, v in match_counter.items() if v > 1}
    
    if len(duplicates) == 0:
        print("CONFIRMED: S1 is perfectly deduplicated relative to matches. Each S2/S3 record matches AT MOST ONE S1 entity.")
    else:
        print(f"REFUTED: Found {len(duplicates)} S2/S3 records that match MULTIPLE S1 entities!")
        # Print top 5 offenders
        print("Top offenders:", list(duplicates.items())[:5])

if __name__ == "__main__":
    run_stats()
