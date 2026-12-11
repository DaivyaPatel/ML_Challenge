import os
import sys
import pandas as pd
import numpy as np
import gc

# Add parent directory to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from src.common.data_loader import load_source_file, load_ground_truth
from src.common.text_normaliser import normalize_name

def generate_fast_blocking_pairs(s1, candidates, country):
    print(f"\n--- Processing Country: {country} ---")
    s1_sub = s1[s1['country'] == country].copy()
    cand_sub = candidates[candidates['country'] == country].copy()
    
    if len(s1_sub) == 0 or len(cand_sub) == 0:
        return pd.DataFrame()

    print("Normalizing names/addresses and extracting tokens...")
    # Combine name and address to get street numbers/ZIP codes which are HIGHLY discriminative
    s1_sub['text'] = s1_sub['business_name'].fillna('') + " " + s1_sub['business_address'].fillna('')
    cand_sub['text'] = cand_sub['business_name'].fillna('') + " " + cand_sub['business_address'].fillna('')
    
    s1_sub['tokens'] = s1_sub['text'].apply(lambda x: normalize_name(x).split())
    cand_sub['tokens'] = cand_sub['text'].apply(lambda x: normalize_name(x).split())

    print("Building Inverted Index (Exploding tokens)...")
    cand_exploded = cand_sub[['entity_id', 'tokens']].explode('tokens').dropna()
    s1_exploded = s1_sub[['entity_id', 'tokens']].explode('tokens').dropna()

    # Keep tokens that are either > 3 chars OR purely numeric (PIN codes, street numbers)
    cand_exploded = cand_exploded[cand_exploded['tokens'].str.len() > 3 | cand_exploded['tokens'].str.isnumeric()]
    s1_exploded = s1_exploded[s1_exploded['tokens'].str.len() > 3 | s1_exploded['tokens'].str.isnumeric()]
    
    print("Filtering out common words to prevent memory explosion...")
    token_counts = cand_exploded['tokens'].value_counts()
    
    # CRITICAL FIX: Limit frequency to < 300. 
    # Previously 5,000 generated 1.8 billion pairs!
    # By capping at 300, the absolute maximum pairs a single word can generate is tiny.
    rare_tokens = token_counts[token_counts < 300].index
    
    cand_exploded = cand_exploded[cand_exploded['tokens'].isin(rare_tokens)]
    s1_exploded = s1_exploded[s1_exploded['tokens'].isin(rare_tokens)]
    
    s1_exploded = s1_exploded.rename(columns={'entity_id': 'source1_entity_id', 'tokens': 'token'})
    cand_exploded = cand_exploded.rename(columns={'entity_id': 'candidate_entity_id', 'tokens': 'token'})

    print("Performing ultra-fast Hash Join on rare tokens & numbers...")
    merged = pd.merge(s1_exploded, cand_exploded, on='token', how='inner')
    
    print("Deduplicating pairs...")
    pairs = merged[['source1_entity_id', 'candidate_entity_id']].drop_duplicates()
    
    pairs['blocking_score'] = 1.0 
    
    del s1_exploded, cand_exploded, merged
    gc.collect()

    print(f"Generated {len(pairs)} highly-probable candidate pairs for {country}.")
    return pairs

def run_blocking(train=True):
    dataset_dir = "student_resource/dataset/train" if train else "student_resource/dataset/test"
    output_dir = "scores"
    os.makedirs(output_dir, exist_ok=True)
    
    print("Loading datasets (this may take a moment)...")
    s1 = load_source_file(os.path.join(dataset_dir, f"{'train' if train else 'test'}_source1.tsv"))
    s2 = load_source_file(os.path.join(dataset_dir, f"{'train' if train else 'test'}_source2.tsv"))
    s3 = load_source_file(os.path.join(dataset_dir, f"{'train' if train else 'test'}_source3.tsv"))
    
    candidates = pd.concat([s2, s3], ignore_index=True)
    countries = s1['country'].unique()
    
    all_pairs = []
    for country in countries:
        pairs_df = generate_fast_blocking_pairs(s1, candidates, country)
        all_pairs.append(pairs_df)
        
    final_candidates = pd.concat(all_pairs, ignore_index=True)
    
    out_file = os.path.join(output_dir, f"blocking_pairs_{'train' if train else 'test'}.parquet")
    print(f"\nSaving {len(final_candidates)} candidate pairs to {out_file}...")
    final_candidates.to_parquet(out_file, index=False)
    
    if train:
        print("\nCalculating Recall Ceiling on Ground Truth...")
        gt = load_ground_truth(os.path.join(dataset_dir, "train_ground_truth.tsv"))
        gt_exploded = gt.explode('matched_entity_list').rename(columns={'matched_entity_list': 'candidate_entity_id'})
        gt_exploded = gt_exploded[gt_exploded['candidate_entity_id'] != '']
        
        total_true_matches = len(gt_exploded)
        
        merged = pd.merge(gt_exploded, final_candidates, on=['source1_entity_id', 'candidate_entity_id'], how='inner')
        found_matches = len(merged)
        
        recall = found_matches / total_true_matches if total_true_matches > 0 else 0
        print(f"Found {found_matches} / {total_true_matches} true matches.")
        print(f"BLOCKING RECALL CEILING: {recall * 100:.2f}%")

if __name__ == "__main__":
    run_blocking(train=True)
