# =============================================================================
# Developer : Methun Kamruzzaman
# Date      : 2026-12-06
# Summary   : Literature search (S14.5) — Europe PMC REST API.
#
#             "What is known about residue X / this ligand" is answered from
#             papers, each one cited: the tool returns titles, authors,
#             journal, year, PMID/DOI and the abstract sentences that mention
#             the topic, verbatim. app.py tells the model to quote and cite,
#             never to state a finding without its PMID, and adds the source
#             list to the reply itself.
#
#             Europe PMC (https://europepmc.org) indexes PubMed/MEDLINE plus
#             PMC full text and preprints; its REST API needs no key. Only the
#             search terms leave the machine (protein name, residue, ligand),
#             never a structure or a sequence. requests is already a pip
#             dependency.
#
#             No Streamlit import; app.py owns caching.
# =============================================================================

import re

import requests

API = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
TIMEOUT = 60             # field-restricted searches took ~30 s (2026-12-06)
MAX_RESULTS = 10
QUOTE_SENTENCES = 2      # matching abstract sentences quoted per paper
QUOTE_CHARS = 400

THREE = {"A": "Ala", "R": "Arg", "N": "Asn", "D": "Asp", "C": "Cys", "Q": "Gln", "E": "Glu",
         "G": "Gly", "H": "His", "I": "Ile", "L": "Leu", "K": "Lys", "M": "Met", "F": "Phe",
         "P": "Pro", "S": "Ser", "T": "Thr", "W": "Trp", "Y": "Tyr", "V": "Val"}
FULL = {"A": "alanine", "R": "arginine", "N": "asparagine", "D": "aspartate", "C": "cysteine",
        "Q": "glutamine", "E": "glutamate", "G": "glycine", "H": "histidine", "I": "isoleucine",
        "L": "leucine", "K": "lysine", "M": "methionine", "F": "phenylalanine", "P": "proline",
        "S": "serine", "T": "threonine", "W": "tryptophan", "Y": "tyrosine", "V": "valine"}


def residue_terms(one: str, number) -> list:
    """The ways papers write one residue: 'His92', 'His-92', 'H92', 'histidine 92'."""
    one = (one or "").upper()
    n = str(number).strip()
    if one not in THREE or not n:
        return [n] if n else []
    three = THREE[one]
    return [f"{three}{n}", f"{three}-{n}", f"{three} {n}", f"{one}{n}", f"{FULL[one]} {n}",
            f"{FULL[one]}-{n}"]


def _q(term: str) -> str:
    return '"' + term.replace('"', "") + '"'


# Words of a molecule name that say nothing about which protein it is.
_NOISE = {"protein", "chain", "subunit", "alpha", "beta", "gamma", "delta", "human",
          "complex", "domain", "fragment", "isoform", "type", "putative", "precursor",
          "recombinant", "mutant", "and", "the", "of", "with"}


def protein_alternatives(terms: list) -> list:
    """
    Every way to match a protein in a search: each name as a phrase, plus its
    own informative words.

    Papers write "hemoglobin", not "Hemoglobin subunit beta", so searching
    only the deposited molecule name as a phrase finds nothing. The phrase
    stays (it is the precise match) and the words join it with OR.
    """
    out = []
    for term in terms:
        t = (term or "").strip()
        if not t or t.lower() in {o.lower() for o in out}:
            continue
        out.append(t)
        for word in re.split(r"[^A-Za-z0-9\-]+", t):
            if (len(word) > 3 and word.lower() not in _NOISE
                    and word.lower() not in {o.lower() for o in out}):
                out.append(word)
    return out


def build_query(protein_terms: list, topic_terms: list, free_text: str = "",
                fields: bool = True) -> str:
    """
    Europe PMC query: (any protein term) AND (any topic term) [AND free text].

    The protein is always matched in title/abstract (a bare full-text match
    on "hemoglobin" pulled in a cytochrome paper). fields=True matches the
    topic there too — every hit then has a sentence to quote, and the search
    takes ~4 s instead of ~30-55 s; False lets the topic match full text.
    """
    parts = []
    prot = protein_alternatives([t for t in protein_terms if t and t.strip()])
    if prot:
        parts.append("TITLE_ABS:(" + " OR ".join(_q(t) for t in prot) + ")")
    topic = [t for t in topic_terms if t and t.strip()]
    if topic:
        inner = "(" + " OR ".join(_q(t) for t in topic) + ")"
        parts.append(("TITLE_ABS:" if fields else "") + inner)
    if free_text.strip():
        words = free_text.strip().replace('"', "")
        parts.append(("TITLE_ABS:" if fields else "") + "(" + words + ")")
    return " AND ".join(parts)


def _sentences(text: str) -> list:
    text = re.sub(r"<[^>]+>", "", text or "")
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z(])", text) if s.strip()]


def _quote(abstract: str, terms: list) -> str:
    """Abstract sentences that name one of the terms, verbatim; '' if none does."""
    pats = [re.compile(r"(?<![A-Za-z0-9])" + re.escape(t) + r"(?![A-Za-z0-9])", re.I)
            for t in terms if t]
    hits = [s for s in _sentences(abstract) if any(p.search(s) for p in pats)]
    out = " … ".join(hits[:QUOTE_SENTENCES])
    return out if len(out) <= QUOTE_CHARS else out[:QUOTE_CHARS].rsplit(" ", 1)[0] + " …"


def search(query: str, quote_terms: list, max_results: int = 5) -> tuple:
    """
    Run one Europe PMC search.

    Returns:
        (ok, message, result): result = {hit_count, records: [{pmid, pmcid,
        doi, title, authors, journal, year, cited_by, quote, url}]}.
    """
    try:
        r = requests.get(API, params={"query": query, "format": "json", "resultType": "core",
                                      # Default order is relevance; an explicit
                                      # sort=RELEVANCE got 503s (2026-12-06).
                                      "pageSize": max(1, min(int(max_results), MAX_RESULTS))},
                         timeout=TIMEOUT)
        r.raise_for_status()
        payload = r.json()
    except Exception as e:
        return False, f"Europe PMC search failed (network or service error): {e}", {}
    records = []
    for x in payload.get("resultList", {}).get("result", []):
        pmid, doi = x.get("pmid") or "", x.get("doi") or ""
        url = (f"https://europepmc.org/article/MED/{pmid}" if pmid else
               f"https://doi.org/{doi}" if doi else
               f"https://europepmc.org/article/{x.get('source', '')}/{x.get('id', '')}")
        authors = (x.get("authorString") or "").rstrip(".")
        first = authors.split(",")[0].strip()
        records.append({
            "pmid": pmid, "pmcid": x.get("pmcid") or "", "doi": doi,
            "source": x.get("source") or "",
            "title": re.sub(r"<[^>]+>", "", x.get("title") or "").strip(),
            "authors": first + (" et al." if "," in authors else ""),
            "journal": (x.get("journalInfo") or {}).get("journal", {}).get("title")
                       or x.get("journalTitle") or x.get("bookOrReportDetails", {}).get(
                           "publisher", "") or "",
            "year": x.get("pubYear") or "",
            "cited_by": x.get("citedByCount") or 0,
            "preprint": x.get("source") == "PPR",
            "quote": _quote(x.get("abstractText") or "", quote_terms),
            "url": url,
        })
    return True, "", {"hit_count": int(payload.get("hitCount") or 0), "records": records}


def cite(rec: dict) -> str:
    """'PMID 12345678' / 'doi:10.x/y' — the short tag a reply cites a paper by."""
    if rec.get("pmid"):
        return f"PMID {rec['pmid']}"
    if rec.get("doi"):
        return f"doi:{rec['doi']}"
    return rec.get("url", "")
