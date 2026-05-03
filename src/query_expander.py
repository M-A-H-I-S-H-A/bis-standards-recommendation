"""
src/query_expander.py
---------------------
Rule-based query expansion for improved retrieval recall.
NO external APIs. Zero latency overhead.

Generates 2-3 simple semantic variations of the input query:
  1. Original query (always first)
  2. Cleaned / keyword-focused variant (strips first-person framing)
  3. Domain-enriched variant (expands abbreviations, adds IS code hints)

Usage:
    from src.query_expander import expand_query
    variants = expand_query("We manufacture OPC 33 grade cement")
    # ["We manufacture OPC 33 grade cement",
    #  "manufacture of OPC 33 grade cement",
    #  "Ordinary Portland Cement 33 grade IS 269 specification requirements"]
"""

from __future__ import annotations
import re

# ---------------------------------------------------------------------------
# Abbreviation → full form map  (domain-specific BIS/construction terms)
# ---------------------------------------------------------------------------
_ABBREV = {
    r"\bOPC\b":  "Ordinary Portland Cement",
    r"\bPPC\b":  "Portland Pozzolana Cement",
    r"\bcalcined\s+clay\b": "calcined clay pozzolana",
    r"\bsupersulphated\b":  "supersulphated cement slag gypsum",
    r"\bPSC\b":  "Portland Slag Cement",
    r"\bSRC\b":  "Sulphate Resisting Cement",
    r"\bWPC\b":  "White Portland Cement",
    r"\bHAC\b":  "High Alumina Cement",
    r"\bSSC\b":  "Supersulphated Cement",
    r"\bRCC\b":  "Reinforced Cement Concrete",
    r"\bPCC\b":  "Plain Cement Concrete",
    r"\bAAC\b":  "Autoclaved Aerated Concrete",
    r"\bACC\b":  "Asbestos Cement",
    r"\bTMT\b":  "Thermo-Mechanically Treated steel bars",
    r"\bGI\b":   "Galvanised Iron",
    r"\bMS\b":   "Mild Steel",
    r"\bHDPE\b": "High Density Polyethylene",
    r"\bGGBS\b": "Ground Granulated Blast Furnace Slag",
}

# Grade shortcuts → IS code hints
_GRADE_HINTS = {
    r"\b33\s*[Gg]rade\b": "IS 269",
    r"\b43\s*[Gg]rade\b": "IS 8112",
    r"\b53\s*[Gg]rade\b": "IS 12269",
    r"\bcalcined\s+clay\b":           "IS 1489 (Part 2): 1991",
    r"\bsupersulphated\b":            "IS 6909: 1990",
    r"\bslag.*gypsum.*clinker\b":     "IS 6909: 1990",
}

# Product keyword → IS code hint (for enriched variant)
_CATEGORY_HINTS = {
    "portland cement":     "IS 269",
    "slag cement":         "IS 455",
    "calcined clay":       "IS 1489 (Part 2): 1991",
    "pozzolana cement":    "IS 1489",
    "white cement":        "IS 8042",
    "masonry cement":      "IS 3466",
    "supersulphated cement": "IS 6909: 1990",
    "slag gypsum clinker":   "IS 6909: 1990",
    "aggregate":           "IS 383",
    "concrete pipe":       "IS 458",
    "concrete block":      "IS 2185",
    "asbestos cement":     "IS 459",
    "clay brick":          "IS 1077",
    "fly ash brick":       "IS 12894",
    "steel bar":           "IS 1786",
    "roofing":             "IS 459",
}

# Action verb synonyms: "manufacturing" → "production of" etc.
_VERB_SYNONYMS = [
    (r"\bmanufacturing\b",  "production of"),
    (r"\bmanufacture\b",    "production of"),
    (r"\bproducing\b",      "manufacture of"),
    (r"\bproduction\b",     "manufacturing of"),
    (r"\bmaking\b",         "manufacture of"),
    (r"\bsupplying\b",      "supply of"),
]


def _strip_first_person(query: str) -> str:
    """Remove 'We are a company manufacturing X' → 'manufacturing X'."""
    # Strip common first-person preambles
    cleaned = re.sub(
        r"(?i)^(we\s+(are\s+(a\s+)?(small\s+)?(company|enterprise|firm|manufacturer|factory|plant)\s+)?"
        r"(manufacture|produce|make|supply|specialise\s+in|are\s+into)|"
        r"our\s+(company|factory|plant|firm|enterprise)\s+(manufactures?|produces?|makes?|supplies?))\s+",
        "", query.strip()
    )
    # Strip trailing question ("Which BIS standard applies?")
    cleaned = re.sub(r"(?i)[.,]?\s*(which|what)\s+(bis\s+)?standard[s]?.*$", "", cleaned)
    return cleaned.strip() or query


def _expand_abbrevs(text: str) -> str:
    """Replace known abbreviations with full forms."""
    for pattern, full in _ABBREV.items():
        text = re.sub(pattern, full, text, flags=re.IGNORECASE)
    return text


def _add_is_hints(text: str) -> str:
    """Append relevant IS code hints based on grade/product keywords."""
    hints = []
    for pattern, code in _GRADE_HINTS.items():
        if re.search(pattern, text, flags=re.IGNORECASE):
            hints.append(code)
    text_lower = text.lower()
    for keyword, code in _CATEGORY_HINTS.items():
        if keyword in text_lower and code not in hints:
            hints.append(code)
    if hints:
        return text + " " + " ".join(hints) + " specification requirements"
    return text + " specification requirements"


def _verb_synonym(query: str) -> str:
    """Apply one verb synonym transformation to create a paraphrase."""
    for pattern, replacement in _VERB_SYNONYMS:
        m = re.search(pattern, query, flags=re.IGNORECASE)
        if m:
            return re.sub(pattern, replacement, query, count=1, flags=re.IGNORECASE)
    return ""


def expand_query(query: str) -> list[str]:
    """
    Generate up to 3 query variants from a single product description.

    Args:
        query: Original product description string.

    Returns:
        List of 1–3 unique query strings. Original is always first.
    """
    variants: list[str] = [query]
    seen = {query.strip().lower()}

    def _add(v: str) -> None:
        v = v.strip()
        if v and v.lower() not in seen:
            seen.add(v.lower())
            variants.append(v)

    # Variant 2: verb synonym paraphrase
    synonym_v = _verb_synonym(query)
    if synonym_v:
        _add(synonym_v)
    else:
        # fallback: strip first-person framing
        _add(_strip_first_person(query))

    # Variant 3: keyword/IS-code enriched version of cleaned query
    cleaned = _strip_first_person(query)
    expanded = _expand_abbrevs(cleaned)
    enriched = _add_is_hints(expanded)
    _add(enriched)

    return variants[:2]  # cap at 2
