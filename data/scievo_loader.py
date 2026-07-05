"""
scievo_loader.py
----------------
Loads and preprocesses the SciEvo dataset from HuggingFace (Ahren09/SciEvo).

Dataset subsets used:
    arxiv            – paper metadata (id, title, summary, published, ...)
    references       – per-paper citation list (arXivId → [citedPaper.paperId, ...])
    semantic_scholar – S2 metadata; used to map S2 paperId → arXivId

Outputs a clean unified DataFrame with columns:
    paper_id   : str   – normalised arXiv ID  (e.g. "2406.13705" or "cs/9301111")
    title      : str
    abstract   : str
    year       : int
    time       : float – continuous time  year + day_of_year/365
    text       : str   – title + abstract (for LDA)
    doc_idx    : int   – row index (aligned with theta rows)

Plus auxiliary structures:
    id_to_idx      : dict  paper_id → doc_idx
    citation_dict  : dict  paper_id → [cited_paper_id, ...]
    citation_matrix: dict  doc_idx  → set of cited doc_idx (only i→j where i>j)
"""

import re
import json
import logging
import numpy as np
import pandas as pd
from datetime import datetime
from datasets import load_dataset, enable_progress_bar
from tqdm import tqdm

enable_progress_bar()   # turn on HuggingFace's own download/processing bars

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
log = logging.getLogger(__name__)

DATASET_NAME = "Ahren09/SciEvo"


# ─────────────────────────────────────────────────────────────
# 1. ARXIV-ID NORMALISATION
# ─────────────────────────────────────────────────────────────

def normalise_arxiv_id(raw_id: str) -> str:
    """
    Normalise an arXiv identifier to a plain, versionless string.

    Handles all formats seen in SciEvo:
        "http://arxiv.org/abs/physics/9403001"   → "physics/9403001"
        "http://arxiv.org/abs/2509.06876v1"       → "2509.06876"
        "cs/9301111"                              → "cs/9301111"
        "2406.13705"                              → "2406.13705"
        "2406.16496v2"                            → "2406.16496"
    """
    if not raw_id or not isinstance(raw_id, str):
        return ""
    s = raw_id.strip()
    # strip URL prefix
    for prefix in ("https://arxiv.org/abs/", "http://arxiv.org/abs/"):
        if s.startswith(prefix):
            s = s[len(prefix):]
            break
    # strip version suffix  (vN at end)
    s = re.sub(r"v\d+$", "", s)
    return s.strip()


# ─────────────────────────────────────────────────────────────
# 2. LOAD RAW SUBSETS
# ─────────────────────────────────────────────────────────────

def load_scievo_raw():
    """
    Load arxiv, references, and semantic_scholar subsets from Ahren09/SciEvo.

    Returns:
        papers_arxiv : pd.DataFrame
        refs_df      : pd.DataFrame
        s2_df        : pd.DataFrame
    """
    log.info(f"Loading {DATASET_NAME} from HuggingFace …")

    log.info("  [1/3] arxiv subset …")
    ds_arxiv = load_dataset(DATASET_NAME, "arxiv", split="train")
    papers_arxiv = pd.DataFrame(
        tqdm(ds_arxiv, desc="  arxiv → DataFrame", total=len(ds_arxiv), unit="row")
    )
    log.info(f"        {len(papers_arxiv):,} rows loaded")

    log.info("  [2/3] references subset …")
    ds_refs = load_dataset(DATASET_NAME, "references", split="train")
    refs_df = pd.DataFrame(
        tqdm(ds_refs, desc="  refs  → DataFrame", total=len(ds_refs), unit="row")
    )
    log.info(f"        {len(refs_df):,} rows loaded")

    log.info("  [3/3] semantic_scholar subset …")
    ds_s2 = load_dataset(DATASET_NAME, "semantic_scholar", split="train")
    s2_df = pd.DataFrame(
        tqdm(ds_s2, desc="  s2    → DataFrame", total=len(ds_s2), unit="row")
    )
    log.info(f"        {len(s2_df):,} rows loaded")

    return papers_arxiv, refs_df, s2_df


# ─────────────────────────────────────────────────────────────
# 3. CONTINUOUS TIME PARSER
# ─────────────────────────────────────────────────────────────

def parse_continuous_time(date_str) -> float:
    """
    Convert publication date string → continuous float time.
    e.g. "2018-03-15T00:00:00Z" → 2018 + (74-1)/365  ≈ 2018.200

    Returns np.nan on failure.
    """
    if pd.isna(date_str) or str(date_str).strip() == "":
        return np.nan

    s = str(date_str).strip()

    for fmt in (
        "%Y-%m-%dT%H:%M:%SZ",
        "%Y-%m-%dT%H:%M:%S",
        "%Y-%m-%d",
        "%Y-%m",
        "%Y",
    ):
        try:
            dt = datetime.strptime(s[: len(fmt)], fmt)
            doy = dt.timetuple().tm_yday
            return dt.year + (doy - 1) / 365.0
        except ValueError:
            pass

    m = re.search(r"(\d{4})", s)
    if m:
        return float(m.group(1))
    return np.nan


# ─────────────────────────────────────────────────────────────
# 4. BUILD UNIFIED PAPER TABLE
# ─────────────────────────────────────────────────────────────

def build_paper_df(papers_arxiv: pd.DataFrame) -> pd.DataFrame:
    """
    Clean the arxiv subset into a tidy DataFrame.
    Column map:
        id        → paper_id   (normalised arXiv ID)
        summary   → abstract
        published → pub_date   (used for continuous time)
    """
    log.info("Building unified paper DataFrame …")

    df = papers_arxiv.copy()

    # Rename
    rename_map = {}
    if "id"        in df.columns: rename_map["id"]        = "paper_id"
    if "summary"   in df.columns: rename_map["summary"]   = "abstract"
    if "published" in df.columns: rename_map["published"] = "pub_date"
    df = df.rename(columns=rename_map)

    # Normalise arXiv IDs
    tqdm.pandas(desc="  normalising arXiv IDs")
    df["paper_id"] = df["paper_id"].progress_apply(normalise_arxiv_id)
    df = df[df["paper_id"] != ""].dropna(subset=["paper_id"])

    # Parse continuous time
    tqdm.pandas(desc="  parsing timestamps ")
    df["time"] = df["pub_date"].progress_apply(parse_continuous_time)
    df["year"] = df["time"].apply(lambda t: int(t) if not np.isnan(t) else np.nan)

    # Concatenated text for LDA
    df["text"] = (
        df["title"].fillna("") + " " + df["abstract"].fillna("")
    ).str.strip()

    # Sort by time
    df = df.sort_values("time").reset_index(drop=True)

    log.info(f"  Total papers: {len(df):,}")
    log.info(f"  Time range:   {df['time'].min():.2f} – {df['time'].max():.2f}")
    log.info(f"  Valid time:   {df['time'].notna().sum():,}")
    return df


# ─────────────────────────────────────────────────────────────
# 5. BUILD S2-paperId → arXivId LOOKUP
# ─────────────────────────────────────────────────────────────

def build_s2_to_arxiv_map(s2_df: pd.DataFrame) -> dict:
    """
    Build a dict: S2 paperId (40-char hex) → normalised arXivId.

    The semantic_scholar subset has two ways to find the arXiv ID:
      - column 'arXivId'   (direct)
      - column 'externalIds' (JSON string, key "ArXiv")
    """
    log.info("Building S2-paperId → arXivId map …")

    s2_map = {}   # paperId → arxiv_id
    mapped = 0

    pbar = tqdm(s2_df.iterrows(), total=len(s2_df),
                desc="  mapping S2 IDs", leave=True)
    for n, (_, row) in enumerate(pbar):
        paper_id = str(row.get("paperId", "")).strip()
        if not paper_id:
            continue

        arxiv_id = ""

        # Try direct column first
        direct = row.get("arXivId", "") or row.get("arxivId", "")
        if direct and str(direct).strip() not in ("", "None", "nan"):
            arxiv_id = normalise_arxiv_id(str(direct))

        # Fall back to externalIds JSON
        if not arxiv_id:
            ext = row.get("externalIds", "")
            if isinstance(ext, str) and ext.strip():
                try:
                    ext_dict = json.loads(ext)
                    arx = ext_dict.get("ArXiv") or ext_dict.get("arxiv")
                    if arx:
                        arxiv_id = normalise_arxiv_id(str(arx))
                except (json.JSONDecodeError, TypeError):
                    pass
            elif isinstance(ext, dict):
                arx = ext.get("ArXiv") or ext.get("arxiv")
                if arx:
                    arxiv_id = normalise_arxiv_id(str(arx))

        if paper_id and arxiv_id:
            s2_map[paper_id] = arxiv_id
            mapped += 1

        if n % 500 == 0:
            pbar.set_postfix(mapped=f"{mapped:,}")

    pbar.set_postfix(mapped=f"{mapped:,}")
    log.info(f"  S2 map entries: {len(s2_map):,}")
    return s2_map


# ─────────────────────────────────────────────────────────────
# 6. PARSE CITATIONS FROM references SUBSET
# ─────────────────────────────────────────────────────────────

def _parse_references_field(refs_raw):
    """
    Parse the 'references' field of a row in the references subset.

    The field is either:
      - a list of dicts   (already parsed by HF)
      - a JSON string     (needs json.loads)
      - None / NaN

    Each element looks like:
      {"citedPaper": {"paperId": "abc123...", ...}, "isInfluential": false}

    Returns list of S2 paperIds (may be empty).
    """
    if refs_raw is None or (isinstance(refs_raw, float) and np.isnan(refs_raw)):
        return []

    if isinstance(refs_raw, str):
        try:
            refs_raw = json.loads(refs_raw)
        except (json.JSONDecodeError, TypeError):
            return []

    if not isinstance(refs_raw, list):
        return []

    s2_ids = []
    for item in refs_raw:
        if not isinstance(item, dict):
            continue
        cited = item.get("citedPaper", {})
        if not isinstance(cited, dict):
            continue
        pid = cited.get("paperId", "")
        if pid and isinstance(pid, str) and pid.strip():
            s2_ids.append(pid.strip())

    return s2_ids


def build_citation_dict(refs_df: pd.DataFrame,
                        s2_to_arxiv: dict,
                        valid_arxiv_ids: set) -> tuple:
    """
    Build citation structures from the references subset.

    Workflow:
        citing arXivId  (from refs_df.arXivId)
          → cited S2 paperId  (from refs_df.references[*].citedPaper.paperId)
          → cited arXivId     (via s2_to_arxiv lookup)
          → keep if both are in valid_arxiv_ids

    Returns:
        citation_dict  : {citing_arxiv_id: [cited_arxiv_id, ...]}
        citation_pairs : [(citing_arxiv_id, cited_arxiv_id), ...]
    """
    log.info("Building citation dictionary …")

    citation_dict  = {}
    citation_pairs = []
    n_citing = 0   # papers in our corpus that have ≥1 resolved citation

    pbar = tqdm(refs_df.iterrows(), total=len(refs_df),
                desc="  resolving citations", leave=True)
    for n, (_, row) in enumerate(pbar):
        # Citing paper
        raw_citing = row.get("arXivId", "")
        citing_id  = normalise_arxiv_id(str(raw_citing)) if raw_citing else ""
        if not citing_id or citing_id not in valid_arxiv_ids:
            continue

        # Parse cited papers
        s2_ids = _parse_references_field(row.get("references"))

        valid_cited = []
        for s2_id in s2_ids:
            arxiv_cited = s2_to_arxiv.get(s2_id, "")
            if arxiv_cited and arxiv_cited in valid_arxiv_ids:
                valid_cited.append(arxiv_cited)

        if valid_cited:
            citation_dict[citing_id] = valid_cited
            for cited_id in valid_cited:
                citation_pairs.append((citing_id, cited_id))
            n_citing += 1

        if n % 500 == 0:
            pbar.set_postfix(
                citing=f"{n_citing:,}",
                pairs=f"{len(citation_pairs):,}",
            )

    pbar.set_postfix(
        citing=f"{n_citing:,}",
        pairs=f"{len(citation_pairs):,}",
    )
    log.info(f"  Papers with citations: {len(citation_dict):,}")
    log.info(f"  Total citation pairs:  {len(citation_pairs):,}")
    return citation_dict, citation_pairs


# ─────────────────────────────────────────────────────────────
# 7. FILTER, INDEX, CITATION MATRIX
# ─────────────────────────────────────────────────────────────

def filter_papers(df: pd.DataFrame,
                  min_abstract_len=50,
                  year_min=2000,
                  year_max=2024,
                  subject_tags=None) -> pd.DataFrame:
    tags = set(subject_tags) if subject_tags else set()
    log.info(
        f"Filtering papers (year {year_min}–{year_max}, "
        f"min abstract {min_abstract_len} chars"
        + (f", tags: {sorted(tags)}" if tags else ", no tag filter")
        + ") …"
    )
    n0 = len(df)

    # Tag filter — applied first so later counts are already scoped
    if tags:
        def _has_tag(paper_tags):
            if not isinstance(paper_tags, list):
                return False
            return any(t in tags for t in paper_tags)
        df = df[df["tags"].apply(_has_tag)]
        log.info(f"  After subject tag filter             : {len(df):,}  "
                 f"(removed {n0 - len(df):,})")

    df = df.dropna(subset=["time", "abstract"])
    log.info(f"  After dropping missing time/abstract : {len(df):,}  "
             f"(removed {n0 - len(df):,})")

    n1 = len(df)
    df = df[df["abstract"].str.len() >= min_abstract_len]
    log.info(f"  After min abstract length filter     : {len(df):,}  "
             f"(removed {n1 - len(df):,})")

    n2 = len(df)
    df = df[df["year"].between(year_min, year_max)]
    log.info(f"  After year range filter              : {len(df):,}  "
             f"(removed {n2 - len(df):,})")

    df = df.reset_index(drop=True)
    log.info(f"  ── Total removed: {n0 - len(df):,}  │  Final corpus: {len(df):,} papers")
    return df


def assign_indices(df: pd.DataFrame):
    df = df.reset_index(drop=True)
    df["doc_idx"] = df.index
    id_to_idx = dict(zip(df["paper_id"], df["doc_idx"]))
    return df, id_to_idx


def build_citation_matrix(citation_pairs, id_to_idx, n_docs):
    """
    Build dict  doc_idx → set{cited_doc_idx}
    Enforces temporal ordering: only keep i→j where i > j
    (citing paper must be later than cited paper, as sorted by time).
    """
    log.info("Building citation matrix …")
    matrix = {i: set() for i in range(n_docs)}
    kept = 0
    dropped_temporal = 0

    pbar = tqdm(citation_pairs, desc="  building matrix", leave=True)
    for n, (citing_id, cited_id) in enumerate(pbar):
        i = id_to_idx.get(citing_id)
        j = id_to_idx.get(cited_id)
        if i is not None and j is not None:
            if i > j:
                matrix[i].add(j)
                kept += 1
            else:
                dropped_temporal += 1

        if n % 500 == 0:
            pbar.set_postfix(kept=f"{kept:,}", dropped_time=f"{dropped_temporal:,}")

    pbar.set_postfix(kept=f"{kept:,}", dropped_time=f"{dropped_temporal:,}")
    log.info(f"  Citation links (i→j, i>j): {kept:,}  "
             f"(dropped non-causal: {dropped_temporal:,})")
    return matrix


# ─────────────────────────────────────────────────────────────
# 8. MASTER LOAD FUNCTION
# ─────────────────────────────────────────────────────────────

def load_scievo(year_min=2000, year_max=2024, min_abstract_len=50, subject_tags=None):
    """
    Full pipeline: download → clean → citations → indices.

    Returns:
        papers          : pd.DataFrame  (D rows, all columns + doc_idx)
        id_to_idx       : dict          paper_id → int index
        citation_dict   : dict          paper_id → [cited_paper_id, ...]
        citation_matrix : dict          doc_idx  → set of cited doc_idx
    """
    # Step 1/6: Load raw subsets
    log.info("Step 1/6: Loading raw SciEvo subsets from HuggingFace …")
    papers_arxiv, refs_df, s2_df = load_scievo_raw()

    # Step 2/6: Build paper table
    log.info("Step 2/6: Building unified paper DataFrame …")
    papers = build_paper_df(papers_arxiv)

    # Step 3/6: Filter by tags / year / abstract length
    log.info("Step 3/6: Filtering papers …")
    papers = filter_papers(papers,
                           min_abstract_len=min_abstract_len,
                           year_min=year_min,
                           year_max=year_max,
                           subject_tags=subject_tags)

    # Step 4/6: Assign integer indices
    log.info("Step 4/6: Assigning document indices …")
    papers, id_to_idx = assign_indices(papers)

    # Step 5/6: Build S2 → arXiv lookup then resolve citations
    log.info("Step 5/6: Building S2 paperId → arXivId bridge …")
    s2_to_arxiv = build_s2_to_arxiv_map(s2_df)

    log.info("Step 6/6: Resolving citations and building citation matrix …")
    valid_ids = set(papers["paper_id"].tolist())
    citation_dict, citation_pairs = build_citation_dict(
        refs_df, s2_to_arxiv, valid_ids
    )
    citation_matrix = build_citation_matrix(citation_pairs, id_to_idx, len(papers))

    # Summary
    log.info("\n=== Dataset Summary ===")
    log.info(f"  Total papers:          {len(papers):,}")
    log.info(f"  Time range:            {papers['time'].min():.3f} – "
             f"{papers['time'].max():.3f}")
    log.info(f"  Papers with citations: "
             f"{sum(1 for v in citation_matrix.values() if v):,}")

    return papers, id_to_idx, citation_dict, citation_matrix


# ─────────────────────────────────────────────────────────────
# QUICK TEST
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    papers, id_to_idx, citation_dict, citation_matrix = load_scievo(
        year_min=2015, year_max=2023
    )

    print("\nSample papers:")
    print(papers[["paper_id", "title", "year", "time"]].head(5).to_string())

    print(f"\nSample citations:")
    sample_id = papers["paper_id"].iloc[100]
    if sample_id in citation_dict:
        print(f"  {sample_id} cites: {citation_dict[sample_id][:3]}")
    else:
        print("  No citations found for sample paper")