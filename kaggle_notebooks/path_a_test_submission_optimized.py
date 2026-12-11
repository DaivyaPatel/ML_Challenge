"""
============================================================
  PATH A — FAISS GPU-ACCELERATED SUBMISSION GENERATOR (OPTIMIZED)
  Amazon ML Challenge 2026
============================================================
"""

import os, sys, time, re, gc, subprocess
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd
import scipy.sparse as sp

print("=" * 65)
print("⚡ PATH A: FAISS GPU-ACCELERATED SUBMISSION GENERATOR (OPTIMIZED)")
print("=" * 65)
t_start = time.time()

# -------------------------------------------------------------
# STEP 0: DEPENDENCIES & GPU SETUP
# -------------------------------------------------------------
print("\n[0/5] Checking dependencies & GPU setup...")
subprocess.run(["pip", "install", "-q", "rapidfuzz", "xgboost"], check=False)
from rapidfuzz import distance, fuzz
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize
import xgboost as xgb

has_gpu_faiss = False
faiss_gpu_res = None
try:
    import faiss
    if hasattr(faiss, 'StandardGpuResources'):
        faiss_gpu_res = faiss.StandardGpuResources()
        faiss_gpu_res.setTempMemory(512 * 1024 * 1024)
        has_gpu_faiss = True
        print("✅ FAISS GPU index ACTIVE (GpuIndexFlatIP - zero OOM risk!)")
    else:
        print("✅ FAISS CPU available")
except ImportError:
    subprocess.run(["pip", "install", "-q", "faiss-gpu"], check=False)
    try:
        import faiss
        if hasattr(faiss, 'StandardGpuResources'):
            faiss_gpu_res = faiss.StandardGpuResources()
            faiss_gpu_res.setTempMemory(512 * 1024 * 1024)
            has_gpu_faiss = True
    except Exception as e:
        print("No FAISS GPU")

# -------------------------------------------------------------
# STEP 1: PATH DISCOVERY & MODEL LOAD
# -------------------------------------------------------------
OUTPUT_DIR = Path("output")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def find_file_safe(filename, search_dir="/kaggle/input"):
    if not os.path.exists(search_dir): return None
    for root, dirs, files in os.walk(search_dir):
        if filename in files:
            return Path(root) / filename
    return None

model_path = find_file_safe("path_a_xgb_optimized.json")
if not model_path:
    model_path = find_file_safe("path_a_xgb_optimized.json", search_dir=".")

if not model_path:
    print("⚠️ Model not found in Kaggle inputs! Downloading directly from GitHub...")
    import urllib.request
    try:
        url = "https://raw.githubusercontent.com/AryanPatani/Amazon_ML_Challenge_2026/main/path_a_xgb_optimized.json"
        urllib.request.urlretrieve(url, "path_a_xgb_optimized.json")
    except Exception:
        url = "https://raw.githubusercontent.com/AryanPatani/Amazon_ML_Challenge_2026/main/models/path_a_xgb_optimized.json"
        urllib.request.urlretrieve(url, "path_a_xgb_optimized.json")
    model_path = Path("path_a_xgb_optimized.json")

print(f"✅ Model: {model_path}")
clf = xgb.XGBClassifier(n_jobs=-1)
clf.load_model(str(model_path))
feature_cols = clf.feature_names_in_.tolist()

TEST_DIR_FILE = find_file_safe("test_source1.tsv")
if not TEST_DIR_FILE:
    TEST_DIR_FILE = find_file_safe("test_source1.tsv", search_dir=".")

if not TEST_DIR_FILE:
    raise FileNotFoundError("Could not find test_source1.tsv in Kaggle inputs!")

TEST_DIR = str(TEST_DIR_FILE.parent)

print(f"✅ Test data: {TEST_DIR}")

# -------------------------------------------------------------
# STEP 2: LOAD TEST DATA (SPLIT SOURCES)
# -------------------------------------------------------------
t0 = time.time()
s1_test = pd.read_csv(f"{TEST_DIR}/test_source1.tsv", sep="\t", dtype=str, keep_default_na=False)
s2_test = pd.read_csv(f"{TEST_DIR}/test_source2.tsv", sep="\t", dtype=str, keep_default_na=False).drop_duplicates(subset=["entity_id"])
s3_test = pd.read_csv(f"{TEST_DIR}/test_source3.tsv", sep="\t", dtype=str, keep_default_na=False).drop_duplicates(subset=["entity_id"])
print(f"Loaded in {time.time()-t0:.1f}s | S1:{len(s1_test):,} | S2:{len(s2_test):,} | S3:{len(s3_test):,}")

# -------------------------------------------------------------
# STEP 3: TEXT NORMALIZATION & FEATURE LOGIC
# -------------------------------------------------------------
LEGAL_TERMS = {
    "corp", "corporation", "inc", "incorporated", "ltd", "limited",
    "pvt", "private", "llc", "llp", "gmbh", "sa", "sarl", "co", "company"
}
ADDR_MAP = {"st": "street", "rd": "road", "ave": "avenue", "blvd": "boulevard", "dr": "drive"}

def clean_name(n):
    if not n: return ""
    tokens = re.sub(r"[^\w\s]", " ", str(n).lower()).split()
    return " ".join([t for t in tokens if t not in LEGAL_TERMS])

def clean_addr(a):
    if not a: return ""
    tokens = re.sub(r"[^\w\s]", " ", str(a).lower()).split()
    return " ".join([ADDR_MAP.get(t, t) for t in tokens])

def extract_pin(a):
    m = re.findall(r"\b\d{5,6}\b", str(a))
    return m[0] if m else ""

def get_3grams(text):
    return set(text[i:i+3] for i in range(len(text)-2)) if len(text) >= 3 else set()

def fast_compute_features(s1_records, cand_records, tfidf_sims):
    rows = []
    for (s1_id, n1, a1, p1), (cand_id, n2, a2, p2), sim_n in zip(s1_records, cand_records, tfidf_sims):
        t1, t2 = set(n1.split()), set(n2.split())
        g1, g2 = get_3grams(n1), get_3grams(n2)
        ag1, ag2 = get_3grams(a1), get_3grams(a2)
        at1, at2 = set(a1.split()), set(a2.split())
        n_tok1, n_tok2 = n1.split(), n2.split()
        acronym1 = "".join(w[0] for w in n_tok1 if w)
        acronym2 = "".join(w[0] for w in n_tok2 if w)
        nums1 = set(re.findall(r"\d+", n1))
        nums2 = set(re.findall(r"\d+", n2))
        jw_a = distance.JaroWinkler.similarity(a1, a2) if (a1 and a2) else 0.0
        rows.append({
            "acronym_match": int(bool(len(acronym1) >= 2 and len(acronym2) >= 2 and (acronym1 == acronym2 or acronym1 in n2 or acronym2 in n1))),
            "first_token_match": int(bool(n_tok1 and n_tok2 and n_tok1[0] == n_tok2[0])),
            "jaccard_addr_3g": len(ag1 & ag2) / max(len(ag1 | ag2), 1),
            "jaccard_addr_tok": len(at1 & at2) / max(len(at1 | at2), 1),
            "jaccard_name_3g": len(g1 & g2) / max(len(g1 | g2), 1),
            "jaccard_name_tok": len(t1 & t2) / max(len(t1 | t2), 1),
            "jw_addr": jw_a,
            "jw_name": distance.JaroWinkler.similarity(n1, n2) if (n1 and n2) else 0.0,
            "len_ratio_addr": min(len(a1), len(a2)) / max(len(a1), len(a2), 1),
            "len_ratio_name": min(len(n1), len(n2)) / max(len(n1), len(n2), 1),
            "lev_addr": distance.Levenshtein.normalized_similarity(a1, a2) if (a1 and a2) else 0.0,
            "lev_name": distance.Levenshtein.normalized_similarity(n1, n2) if (n1 and n2) else 0.0,
            "missing_addr": int(not a1 or not a2),
            "num_conflict": int(bool(nums1 and nums2 and not (nums1 & nums2))),
            "num_overlap": int(bool(nums1 and nums2 and (nums1 & nums2))),
            "pin_agree": int(bool(p1 and p2 and p1 == p2)),
            "pin_conflict": int(bool(p1 and p2 and p1 != p2)),
            "tfidf_sim_addr": jw_a,
            "tfidf_sim_name": float(sim_n),
            "ts_name": float(fuzz.token_set_ratio(n1, n2)) / 100.0 if (n1 and n2) else 0.0,
        })
    return pd.DataFrame(rows)

# -------------------------------------------------------------
# STEP 4: OPTIMIZED DUAL-SOURCE DUAL-SIGNAL INFERENCE
# -------------------------------------------------------------
# METHOD 3: ADAPTIVE THRESHOLD & SINGLETON GUARD
THRESHOLD = 0.40          
SINGLETON_GUARD = 0.35    
# METHOD 1: DUAL-SOURCE RETRIEVAL
TOP_K_PER_SOURCE = 8      
LSA_DIMS = 128
FAISS_BATCH = 65536

all_s1_ids = list(s1_test["entity_id"].values)
all_matched_pairs = []
final_candidates = defaultdict(list)

countries = [c for c in s1_test["country"].dropna().unique().tolist() if c]

def build_and_search_faiss(s1_vecs, cand_vecs):
    svd = TruncatedSVD(n_components=LSA_DIMS, random_state=42)
    cand_dense = normalize(svd.fit_transform(cand_vecs)).astype(np.float32)
    s1_dense = normalize(svd.transform(s1_vecs)).astype(np.float32)
    
    d = cand_dense.shape[1]
    cpu_index = faiss.IndexFlatIP(d)
    cpu_index.add(cand_dense)
    
    if has_gpu_faiss:
        faiss_index = faiss.index_cpu_to_gpu(faiss_gpu_res, 0, cpu_index)
        del cpu_index
    else:
        faiss_index = cpu_index
        
    all_D, all_I = [], []
    for i in range(0, len(s1_dense), FAISS_BATCH):
        batch = s1_dense[i:i + FAISS_BATCH]
        D_batch, I_batch = faiss_index.search(batch, min(TOP_K_PER_SOURCE, len(cand_dense)))
        all_D.append(D_batch)
        all_I.append(I_batch)
    
    return np.vstack(all_D), np.vstack(all_I)

for country in countries:
    t_c = time.time()
    print(f"\n---> Processing Partition: {country} <---")
    s1_c = s1_test[s1_test["country"] == country].copy().reset_index(drop=True)
    s2_c = s2_test[s2_test["country"] == country].copy().reset_index(drop=True)
    s3_c = s3_test[s3_test["country"] == country].copy().reset_index(drop=True)
    
    if len(s1_c) == 0: continue

    print("Normalizing text...")
    s1_c["name_clean"] = s1_c["business_name"].apply(clean_name)
    s1_c["addr_clean"] = s1_c["business_address"].apply(clean_addr)
    s1_c["pin"] = s1_c["business_address"].apply(extract_pin)
    s2_c["name_clean"] = s2_c["business_name"].apply(clean_name)
    s2_c["addr_clean"] = s2_c["business_address"].apply(clean_addr)
    s2_c["pin"] = s2_c["business_address"].apply(extract_pin)
    s3_c["name_clean"] = s3_c["business_name"].apply(clean_name)
    s3_c["addr_clean"] = s3_c["business_address"].apply(clean_addr)
    s3_c["pin"] = s3_c["business_address"].apply(extract_pin)

    # METHOD 2: DUAL-SIGNAL INDEXING (Name + Address Context)
    print("Building Name+Address context...")
    s1_c["search_text"] = s1_c["name_clean"] + " " + s1_c["addr_clean"]
    s2_c["search_text"] = s2_c["name_clean"] + " " + s2_c["addr_clean"]
    s3_c["search_text"] = s3_c["name_clean"] + " " + s3_c["addr_clean"]

    s1_records_full = list(zip(s1_c["entity_id"], s1_c["name_clean"], s1_c["addr_clean"], s1_c["pin"]))
    s2_records_full = list(zip(s2_c["entity_id"], s2_c["name_clean"], s2_c["addr_clean"], s2_c["pin"]))
    s3_records_full = list(zip(s3_c["entity_id"], s3_c["name_clean"], s3_c["addr_clean"], s3_c["pin"]))

    tfidf = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 3), min_df=2, max_df=0.05)
    
    # Fit TF-IDF on S2 and S3 search_text
    all_cand_text = pd.concat([s2_c["search_text"], s3_c["search_text"]], ignore_index=True)
    tfidf.fit(all_cand_text)
    s1_vecs = tfidf.transform(s1_c["search_text"])
    
    # Dual-Source Split Retrieval
    print(f"Retrieving Top-{TOP_K_PER_SOURCE} from S2...")
    s2_vecs = tfidf.transform(s2_c["search_text"])
    if len(s2_c) > 0:
        D2, I2 = build_and_search_faiss(s1_vecs, s2_vecs)
    else:
        D2, I2 = np.zeros((len(s1_c), 0)), np.zeros((len(s1_c), 0))
    
    print(f"Retrieving Top-{TOP_K_PER_SOURCE} from S3...")
    s3_vecs = tfidf.transform(s3_c["search_text"])
    if len(s3_c) > 0:
        D3, I3 = build_and_search_faiss(s1_vecs, s3_vecs)
    else:
        D3, I3 = np.zeros((len(s1_c), 0)), np.zeros((len(s1_c), 0))

    # Feature extraction & XGBoost scoring
    print("Extracting features & scoring pairs with Adaptive Guard...")
    SCORE_BATCH = 5000
    partition_matches = 0
    
    for i in range(0, len(s1_c), SCORE_BATCH):
        end_i = min(i + SCORE_BATCH, len(s1_c))
        batch_s1_records = []
        batch_cand_records = []
        batch_sims = []
        batch_meta = []
        
        entity_boundaries = []
        
        for local_i in range(i, end_i):
            s1_tup = s1_records_full[local_i]
            sid = s1_tup[0]
            start_len = len(batch_meta)
            
            # S2 candidates
            for k in range(min(TOP_K_PER_SOURCE, len(s2_records_full))):
                cand_idx = int(I2[local_i, k])
                sim = float(D2[local_i, k])
                if cand_idx >= 0 and cand_idx < len(s2_records_full):
                    c_tup = s2_records_full[cand_idx]
                    batch_s1_records.append(s1_tup)
                    batch_cand_records.append(c_tup)
                    batch_sims.append(sim)
                    batch_meta.append((sid, c_tup[0]))
                    final_candidates[sid].append(c_tup[0])
                
            # S3 candidates
            for k in range(min(TOP_K_PER_SOURCE, len(s3_records_full))):
                cand_idx = int(I3[local_i, k])
                sim = float(D3[local_i, k])
                if cand_idx >= 0 and cand_idx < len(s3_records_full):
                    c_tup = s3_records_full[cand_idx]
                    batch_s1_records.append(s1_tup)
                    batch_cand_records.append(c_tup)
                    batch_sims.append(sim)
                    batch_meta.append((sid, c_tup[0]))
                    final_candidates[sid].append(c_tup[0])
                
            end_len = len(batch_meta)
            entity_boundaries.append((sid, start_len, end_len))
            
        if not batch_s1_records:
            continue
            
        feats_df = fast_compute_features(batch_s1_records, batch_cand_records, batch_sims)
        X = feats_df[feature_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)
        scores = clf.predict_proba(X)[:, 1]
        
        # Adaptive Thresholding & Singleton Guard
        for sid, start, end in entity_boundaries:
            entity_scores = scores[start:end]
            entity_cids = [batch_meta[idx][1] for idx in range(start, end)]
            
            has_match = False
            for sc, cid in zip(entity_scores, entity_cids):
                if sc >= THRESHOLD:
                    all_matched_pairs.append((float(sc), sid, cid))
                    partition_matches += 1
                    has_match = True
            
            # Singleton Guard
            if not has_match and len(entity_scores) > 0:
                best_idx = np.argmax(entity_scores)
                best_score = entity_scores[best_idx]
                if best_score >= SINGLETON_GUARD:
                    all_matched_pairs.append((float(best_score), sid, entity_cids[best_idx]))
                    partition_matches += 1

# -------------------------------------------------------------
# STEP 5: GREEDY 1-TO-1 RESOLUTION & WRITE SUBMISSION FILES
# -------------------------------------------------------------
print("\n[4/5] Greedy 1-to-1 matching and writing TSVs...")

all_matched_pairs.sort(key=lambda x: -x[0])
assigned_cands = set()
resolved_matches = defaultdict(list)

for score, sid, cid in all_matched_pairs:
    if cid not in assigned_cands:
        assigned_cands.add(cid)
        resolved_matches[sid].append(cid)

match_rows = [{"source1_entity_id": sid, "matched_entity_ids": ",".join(resolved_matches.get(sid, []))} for sid in all_s1_ids]
match_df = pd.DataFrame(match_rows)
match_path = OUTPUT_DIR / "matching_results.tsv"
match_df.to_csv(match_path, sep="\t", index=False)
print(f"✅ matching_results.tsv: {len(match_df):,} rows")

cand_rows = [{"source1_entity_id": sid, "candidate_entity_ids": ",".join(list(dict.fromkeys(final_candidates.get(sid, []))))} for sid in all_s1_ids]
cand_df = pd.DataFrame(cand_rows)
cand_path = OUTPUT_DIR / "candidate_pairs.tsv"
cand_df.to_csv(cand_path, sep="\t", index=False)
print(f"✅ candidate_pairs.tsv: {len(cand_df):,} rows")
