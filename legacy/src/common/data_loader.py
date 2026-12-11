import pandas as pd
import os

def load_source_file(file_path):
    """
    Loads a source TSV file using explicit tab separator as required.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")
    
    # Read with explicit tab separator
    df = pd.read_csv(file_path, sep="\t", dtype=str)
    return df

def load_ground_truth(file_path):
    """
    Loads the ground truth file and parses the comma-separated matched_entity_ids into lists.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")
        
    df = pd.read_csv(file_path, sep="\t", dtype=str)
    
    # Fill NaN with empty string for entities with no matches
    df['matched_entity_ids'] = df['matched_entity_ids'].fillna('')
    
    # Convert comma-separated string to a list of IDs
    df['matched_entity_list'] = df['matched_entity_ids'].apply(
        lambda x: x.split(',') if x else []
    )
    
    return df
