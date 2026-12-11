import numpy as np
import pandas as pd

def compute_f05_per_entity(true_matches, pred_matches):
    """
    Computes the F0.5 score for a single Source 1 entity.
    F_0.5 = (1.25 * Precision * Recall) / (0.25 * Precision + Recall)
    Precision is weighted 2x over recall.
    
    true_matches: list or set of true matching S2/S3 IDs
    pred_matches: list or set of predicted S2/S3 IDs
    """
    true_set = set(true_matches)
    pred_set = set(pred_matches)
    
    # Singleton logic
    if len(true_set) == 0:
        if len(pred_set) == 0:
            return 1.0
        else:
            return 0.0
            
    if len(pred_set) == 0:
        return 0.0
        
    tp = len(true_set.intersection(pred_set))
    fp = len(pred_set - true_set)
    fn = len(true_set - pred_set)
    
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    
    if precision == 0 and recall == 0:
        return 0.0
        
    f05 = (1.25 * precision * recall) / (0.25 * precision + recall)
    return f05

def evaluate_macro_f05(y_true_dict, y_pred_dict):
    """
    Computes the macro-averaged F0.5 score across all S1 entities.
    
    y_true_dict: dict mapping s1_id -> list/set of true matching IDs
    y_pred_dict: dict mapping s1_id -> list/set of predicted matching IDs
    """
    scores = []
    for s1_id, true_matches in y_true_dict.items():
        pred_matches = y_pred_dict.get(s1_id, [])
        score = compute_f05_per_entity(true_matches, pred_matches)
        scores.append(score)
        
    return np.mean(scores) if scores else 0.0

# Quick test against the example in the Problem Statement
if __name__ == "__main__":
    print("Testing against PRD Example...")
    # Ground truth says S1-00001 matches [S2-00047, S3-00812]
    # Model predicts S1-00001 matches [S2-00047, S2-00193, S3-00812]
    score = compute_f05_per_entity(["S2-00047", "S3-00812"], ["S2-00047", "S2-00193", "S3-00812"])
    print(f"Example Score: {score:.3f} (Expected: 0.714)")
