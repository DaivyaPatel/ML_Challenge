import re
import unicodedata

def normalize_text_base(text):
    if not isinstance(text, str):
        return ""
    # Lowercase
    text = text.lower()
    # Unicode NFKD (Normalization Form Compatibility Decomposition)
    text = unicodedata.normalize('NFKD', text).encode('ascii', 'ignore').decode('utf-8')
    # Replace & with and
    text = text.replace('&', ' and ')
    # Strip punctuation (keep only alphanumeric and spaces)
    text = re.sub(r'[^a-z0-9\s]', ' ', text)
    # Extra whitespace removal
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def normalize_name(name):
    """
    Normalizes business names, expands/contracts legal suffixes.
    """
    text = normalize_text_base(name)
    
    # Dictionary of legal suffix standardizations
    suffix_map = {
        r'\bpvt\b': 'private',
        r'\bltd\b': 'limited',
        r'\bcorp\b': 'corporation',
        r'\binc\b': 'incorporated',
        r'\bco\b': 'company',
        r'\bllc\b': 'limited liability company'
    }
    
    for pattern, replacement in suffix_map.items():
        text = re.sub(pattern, replacement, text)
        
    # Extra whitespace removal just in case
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def normalize_address(address):
    """
    Normalizes addresses, standardizes abbreviations.
    """
    text = normalize_text_base(address)
    
    # Dictionary of address abbreviations
    address_map = {
        r'\brd\b': 'road',
        r'\bst\b': 'street',
        r'\bave\b': 'avenue',
        r'\bblvd\b': 'boulevard',
        r'\bdr\b': 'drive',
        r'\bln\b': 'lane',
        r'\bct\b': 'court',
        r'\bpl\b': 'place',
        r'\bsq\b': 'square',
        r'\bste\b': 'suite',
        r'\bapt\b': 'apartment',
        r'\brm\b': 'room',
        r'\bbldg\b': 'building'
    }
    
    for pattern, replacement in address_map.items():
        text = re.sub(pattern, replacement, text)
        
    text = re.sub(r'\s+', ' ', text).strip()
    return text
