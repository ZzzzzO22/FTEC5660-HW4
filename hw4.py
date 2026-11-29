"""FTEC5660 Homework 4: the retrieval half of a RAG assistant over company reports.

Fill in the five functions marked ### YOUR CODE HERE. You may add imports, constants and helper
functions above them, but do not change the provided code below them (the models, the generator,
the loaders, the runner and the scoring).

    python3 hw4.py --data-folder public_test
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import threading
import time
import traceback
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.documents import Document
from langchain_deepseek import ChatDeepSeek

load_dotenv()


# =============================================================================
# Your code: add imports, constants and helper functions here.
# =============================================================================
#
# Design, in one paragraph.  Every document is parsed the same way: the header gives the
# company, the document type and the fiscal year, then the body is walked in order and cut
# into chunks that never mix two tables and never split a table row.  A table becomes one
# line per row ("Revenue | 2025: 2,710.4 | 2024: 2,629.1") plus a short header that repeats
# the company, the year, the section and the caption, so a chunk is self-describing even
# when it is the only chunk the generator sees.  Retrieval is metadata first, BM25 second:
# parse_query turns the question into (companies, year, doc type), the year is widened to
# the two annual reports that can hold it (the FY2024 report shows 2024 and 2023), and BM25
# only ranks inside the surviving slice.  Two companies mean two separate rankings, so a
# comparison always gets a chunk for each side.  Abstention is decided before ranking: an
# unknown company, a year no report covers, or a term the corpus never uses all mean [].

import math
import unicodedata
from collections import Counter

from bs4 import BeautifulSoup


def _flag(name: str, default: str) -> str:
    """One switch per row of the ablation table (Task 5).  The defaults are what we submit."""
    return os.environ.get("HW4_" + name.upper(), default)


CONFIG = {
    # Task 1.1 / 1.2
    "table_text": _flag("table_text", "rich"),     # rich | naive (get_text)
    "chunking": _flag("chunking", "row"),          # row | table | naive (recursive splitter)
    "header": _flag("header", "on") == "on",       # contextual header on every chunk
    # Task 2 / 3
    "parse": _flag("parse", "on") == "on",         # use parse_query for metadata filtering
    "year_window": _flag("year_window", "on") == "on",  # the two annual reports that can hold a year
    "expand": _flag("expand", "on") == "on",       # synonym expansion of the query
    "per_company": _flag("per_company", "on") == "on",  # one ranking per company
    "abstain": _flag("abstain", "on") == "on",     # return [] when the corpus cannot answer
}

MAX_LINE_CHARS = 400
MAX_CHUNK_CHARS = 1500
MAX_RETRIEVED = 5

DOC_TYPES = ("annual_report", "earnings_call", "research_report")
DOC_KIND = {"annual_report": "annual report", "earnings_call": "earnings call",
            "research_report": "research report"}
LEGAL = {"inc", "corp", "corporation", "ltd", "limited", "plc", "llc", "co"}

# Words that carry no information about *what* is being looked up.
STOP = set("""
a an the of in on at to for from by with without and or but if then than that this these those
it its is are was were be been being do does did done have has had having not no nor so such
what which who whom whose how much many when where why also as per into over under about
company companies group usd million millions billion percent pct fy year years end date reported
according said say says stated one two three four five six seven eight nine ten first second third
fourth quarter q1 q2 q3 q4 full
""".split())

# Question verbs and comparatives: they describe the question, not the fact it asks for.
GENERIC = set("""
guide guided guiding announce announced announces set sets give gives gave given generate generated
generates earn earned earns hold held holds spend spent spends include includes included disclose
disclosed discloses expect expects expected name named serves serve serving make made makes become
became change changed changes appoint appointed remain remains increase increased decrease decreased
grow grew grown high higher highest large larger largest more most less least same other others any
all each both either neither ask asked asks take took taken see seen show shown during within
between among across own owns owned forecast forecasted estimates
""".split())

# Synonyms the corpus may use instead of the word in the question.
SYNONYMS = {
    "headcount": ("employee", "employees", "people", "staff"),
    "employees": ("employee", "people", "staff", "headcount"),
    "staff": ("employee", "employees", "people"),
    "borrowing": ("borrowings", "debt", "loan", "loans"),
    "borrowings": ("borrowing", "debt", "loans"),
    "debt": ("borrowing", "borrowings", "loans"),
    "turnover": ("revenue", "sales"),
    "sales": ("revenue", "turnover"),
    "profit": ("income", "earnings"),
    "earnings": ("income", "profit"),
    "capex": ("capital", "expenditure", "purchases"),
    "city": ("headquarter", "headquarters", "based", "located"),
    "headquartered": ("headquarter", "headquarters", "based", "located", "city"),
    "forecast": ("estimate", "estimates", "expect", "expected", "guide", "guidance"),
    "estimate": ("forecast", "guidance", "expect"),
    "guidance": ("guide", "expect", "forecast", "estimate"),
    "repurchase": ("buyback", "repurchases", "programme"),
    "rating": ("recommendation", "rating"),
    "firm": ("auditor", "audited", "audit", "accounting"),
    "auditor": ("firm", "audited", "audit", "accounting"),
}

# A company name never ends in one of these; a broker's name usually does.
BROKER_TAIL = {"securities", "capital", "research", "partners", "brokers", "brokerage",
               "investments", "markets", "advisors", "analysts", "bank"}

# Capitalised words that are never a company name on their own.
NONENTITY = set("""
chief financial executive officer officers counsel audit committee board director chair independent
senior vice president head investor relations results review fourth quarter full year annual report
equity research securities capital investment rating target price share shares revenue growth
management guidance company companies usd millions percent january february march april may june
july august september october november december single largest total net gross operating income
cash equivalents assets liabilities borrowings employee employees receivables inventories segment
segments region regions asia pacific americas europe middle east africa bakery intermodal midstream
upstream renewables discussion analysis statements governance risk factors business overview letter
shareholders notes corporate quarterly fiscal call conference transcript earnings
""".split())

CAP_RUN = re.compile(r"\b[A-Z][A-Za-z&.\-]*(?:\s+(?:[A-Z][A-Za-z&.\-]*|of|the|and|&))+")


# --------------------------------------------------------------------------- small helpers

def _squash(text) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", str(text))).strip().casefold()


def _clean(text) -> str:
    return re.sub(r"\s+", " ", str(text)).strip()


def _stem(word: str) -> str:
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 4 and word.endswith("ses"):
        return word[:-2]
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def _tokens(text: str) -> list[str]:
    """Lower-case words without digits (years live in the metadata, not in the index)."""
    words = re.findall(r"[a-z]+", unicodedata.normalize("NFKC", str(text)).lower())
    return [_stem(w) for w in words if w not in STOP and len(w) > 1]


def _company_key(name) -> str:
    """'Northgate Robotics Inc.' -> 'northgate robotics'."""
    words = re.findall(r"[a-z0-9]+", unicodedata.normalize("NFKC", str(name)).lower())
    return " ".join(w for w in words if w not in LEGAL)


def _drop(terms: list[str], text: str) -> None:
    for token in _tokens(text):
        while token in terms:
            terms.remove(token)


# --------------------------------------------------------------------------- Task 1.1

def _cells(row):
    return [c for c in row.find_all(["td", "th"], recursive=False)]


def _table_rows(table):
    rows = []
    for tr in table.find_all("tr"):
        cells = []
        for cell in _cells(tr):
            cells.append({"text": _clean(cell.get_text(" ", strip=True)),
                          "th": cell.name == "th",
                          "colspan": int(cell.get("colspan") or 1)})
        if cells:
            rows.append(cells)
    return rows


def table_to_text(table_html: str) -> str:
    """Task 1.1: turn one HTML <table> into text that keeps every value with its row and its column.

    Put each value on a line (at most 400 characters) together with its row label and its column
    header, e.g. "Revenue | 2025: 2,710.4 | 2024: 2,629.1", one table row per line, keep the text of
    every cell unchanged, and include the caption (it holds the unit) in the output. Do not call the
    LLM here.
    """
    soup = BeautifulSoup(table_html, "lxml")
    table = soup.find("table")
    if table is None:
        return _clean(soup.get_text(" ", strip=True))       # a fragment that is not a table
    if CONFIG["table_text"] == "naive":
        return _clean(soup.get_text(" ", strip=True))

    caption = _clean(table.caption.get_text(" ", strip=True)) if table.caption else ""
    rows = _table_rows(table)

    # leading rows made only of header cells are the column headers; everything else is a body row
    header_rows, body_rows, in_body = [], [], False
    for cells in rows:
        if not in_body and all(c["th"] for c in cells) and len(cells) > 1:
            header_rows.append(cells)
            continue
        in_body = True
        body_rows.append(cells)

    columns: list[str] = []
    for cells in header_rows:
        line = []
        for cell in cells:
            line.extend([cell["text"]] * cell["colspan"])
        columns = line
    width = max([len(columns)] + [sum(c["colspan"] for c in r) for r in body_rows] or [0])

    out = [caption] if caption else []
    for cells in body_rows:
        # a section row ("Assets", "Current liabilities") spans the table and labels no value
        if len(cells) == 1 and cells[0]["colspan"] >= max(width, 2):
            out.append(cells[0]["text"])
            continue
        label = cells[0]["text"]
        values, col = [], 1
        for cell in cells[1:]:
            head = columns[col] if col < len(columns) else ""
            if cell["text"]:
                values.append(f"{head}: {cell['text']}" if head else cell["text"])
            col += cell["colspan"]
        line = " | ".join([label] + values) if values else label
        if len(line) <= MAX_LINE_CHARS:
            out.append(line)
        else:                                   # too long: one line per column, label repeated
            out.extend(f"{label} | {value}" for value in values)
    return "\n".join(out)


# --------------------------------------------------------------------------- Task 1.2

def _document_head(soup) -> tuple[str, str, int | None]:
    """(company, doc type, fiscal year) from the first lines of the document."""
    headline = soup.find("h1")
    headline = _clean(headline.get_text(" ", strip=True)) if headline else ""
    company = re.sub(r"\s*\([A-Za-z0-9.:\s]+\)\s*$", "", headline).strip()
    head = _clean(soup.get_text(" ", strip=True))[:1500]
    if re.search(r"Earnings Conference Call", head):
        doc_type = "earnings_call"
    elif re.search(r"Equity Research|results review", head):
        doc_type = "research_report"
    else:
        doc_type = "annual_report"
    year = None
    for pattern in (r"Full Year (\d{4})", r"Annual Report (\d{4})",
                    r"FY(\d{4}) results review", r"year ended 31 December (\d{4})"):
        found = re.search(pattern, head)
        if found:
            year = int(found.group(1))
            break
    return company, doc_type, year


GAZETTEER: dict[str, dict] = {"companies": {}, "brokers": set()}


def _naive_chunks(html: str, prefix: str) -> list[str]:
    """B0 (Task 5): the tutorial's recipe, get_text() and a recursive character splitter."""
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    text = _clean(BeautifulSoup(html, "lxml").get_text(" ", strip=True))
    splitter = RecursiveCharacterTextSplitter(chunk_size=1100, chunk_overlap=100)
    return [f"{prefix}\n{piece}" for piece in splitter.split_text(text)]


def chunk_document(file_name: str, html: str) -> list[Document]:
    """Task 1.2: split one document into chunks of at most MAX_CHUNK_CHARS characters.

    Every chunk needs the metadata "source" (= file_name), "company", "fiscal_year" (an int) and
    "doc_type" (one of DOC_TYPES). Do not call the LLM here.
    """
    soup = BeautifulSoup(html, "lxml")
    company, doc_type, year = _document_head(soup)
    year = year if year is not None else 2025
    prefix = f"{company} | FY{year} {DOC_KIND[doc_type]}"
    GAZETTEER["companies"].setdefault(_company_key(company), company)
    for found in re.finditer(r"([A-Z][\w&.\-]*(?: [A-Z][\w&.\-]*){0,3}) \| Equity Research", soup.get_text("\n")):
        GAZETTEER["brokers"].add(found.group(1).strip())

    meta = {"source": file_name, "company": company, "fiscal_year": year, "doc_type": doc_type}

    if CONFIG["chunking"] == "naive":
        return [Document(page_content=text, metadata=dict(meta, section="", table=""))
                for text in _naive_chunks(html, prefix)]

    for tag in soup(["nav", "style", "script"]):
        tag.decompose()
    body = soup.body or soup

    made: list[tuple[str, str, str]] = []       # (text, section, table caption)
    buffer: list[str] = []
    section = ""

    def flush():
        if buffer:
            made.append((f"{prefix} | section: {section}\n" + "\n".join(buffer), section, ""))
            buffer.clear()

    for element in body.find_all(["h1", "h2", "h3", "p", "ul", "ol", "table"]):
        if element.find_parent("table"):
            continue
        if element.name in ("h1", "h2", "h3"):
            flush()
            section = _clean(element.get_text(" ", strip=True))
            continue
        if element.name != "table":
            text = _clean(element.get_text(" ", strip=True))
            if not text:
                continue
            if buffer and sum(len(piece) for piece in buffer) + len(text) > 900:
                flush()
            buffer.append(text)
            continue

        flush()
        lines = [line for line in table_to_text(str(element)).splitlines() if line.strip()]
        if not lines:
            continue
        caption, rows = lines[0], lines[1:]
        head = f"{prefix} | section: {section} | table: {caption}"
        if CONFIG["chunking"] == "row" and rows:        # one chunk per table row
            for row in rows:
                made.append((f"{head}\n{row}", section, caption))
        else:                                           # one table, split only if too long
            body_text = "\n".join(rows) if rows else "\n".join(lines)
            for start in range(0, len(body_text), 1100):
                made.append((f"{head}\n{body_text[start:start + 1100]}", section, caption))
    flush()

    chunks = []
    for text, title, caption in made:
        if not CONFIG["header"]:
            text = text.split("\n", 1)[1] if "\n" in text else text
        if len(text) > MAX_CHUNK_CHARS:         # the split above keeps this rare, but be safe
            for start in range(0, len(text), MAX_CHUNK_CHARS):
                chunks.append(Document(page_content=text[start:start + MAX_CHUNK_CHARS],
                                       metadata=dict(meta, section=title, table=caption)))
            continue
        chunks.append(Document(page_content=text, metadata=dict(meta, section=title, table=caption)))
    return chunks


# --------------------------------------------------------------------------- Task 2.2

def parse_query(question: str) -> dict:
    """Task 2.2: {"companies": [names], "fiscal_year": int or None, "doc_type": one of DOC_TYPES}.

    The rules for each field are under Task 2.2 in the handout. You may use make_llm() here.
    """
    text = unicodedata.normalize("NFKC", question)
    low = text.lower()
    known = GAZETTEER["companies"]
    brokers = {_company_key(name) for name in GAZETTEER["brokers"]}

    hits: list[tuple[int, int, str]] = []
    spans: list[tuple[int, int]] = []
    for key, display in known.items():
        if not key:
            continue
        pattern = r"\b" + r"\s+".join(re.escape(word) for word in key.split()) + r"\b"
        found = re.search(pattern, low)
        if found:
            hits.append((found.start(), found.end(), display))
            spans.append(found.span())

    # Names that are not in the corpus ("Halcyon Air Cargo", "Northgate Robotic Systems"):
    # take the capitalised runs that no known company covers.
    for found in CAP_RUN.finditer(text):
        start, end = found.span()
        if any(start < seen_end and seen_start < end for seen_start, seen_end in spans):
            continue
        words = found.group(0).split()
        if words[0].lower() in {"which", "what", "who", "how", "on", "in", "the", "a", "and", "or"}:
            words = words[1:]
            if not words:
                continue
        words = [re.sub(r"[^a-z]", "", w.lower()) for w in words]
        words = [w for w in words if w and w not in {"and", "of", "the", "for", "in", "on"}]
        if not words or all(w in NONENTITY for w in words):
            continue
        if (len(words) == 1 and len(words[0]) <= 3) or words[-1] in BROKER_TAIL:
            continue                                  # an acronym, or a broker rather than an issuer
        name = " ".join(w.capitalize() for w in words)
        if _company_key(name) in known or " ".join(words) in brokers:
            continue
        hits.append((start, end, text[start:end].strip()))
        spans.append((start, end))

    companies, seen = [], set()
    for _, _, name in sorted(hits):
        key = _company_key(name)
        if key and key not in seen:
            seen.add(key)
            companies.append(name)

    year = None
    found = re.search(r"(?<!\d)(20\d{2})(?!\d)", text)
    if found:
        year = int(found.group(1))

    if re.search(r"earnings call|fourth[- ]quarter|\bQ4\b|conference call", question, re.I):
        doc_type = "earnings_call"
    elif re.search(r"target price|investment rating|\brating\b|results review|\bforecast", question, re.I):
        doc_type = "research_report"
    else:
        doc_type = "annual_report"

    return {"companies": companies, "fiscal_year": year, "doc_type": doc_type}


# --------------------------------------------------------------------------- Task 2: index

class _BM25:
    """Okapi BM25 over the chunks, with postings so a query only touches the candidate slice."""

    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.length = [len(doc) for doc in docs]
        self.average = sum(self.length) / max(len(docs), 1)
        self.postings: dict[str, list[tuple[int, int]]] = {}
        document_frequency = Counter()
        for i, doc in enumerate(docs):
            for term, count in Counter(doc).items():
                self.postings.setdefault(term, []).append((i, count))
                document_frequency[term] += 1
        n = max(len(docs), 1)
        self.df = document_frequency
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in document_frequency.items()}

    def score(self, terms, candidates) -> dict[int, float]:
        out = dict.fromkeys(candidates, 0.0)
        for term in set(terms):
            idf = self.idf.get(term)
            if idf is None:
                continue
            for i, count in self.postings.get(term, ()):
                if i in out:
                    out[i] += idf * count * (self.k1 + 1) / (
                        count + self.k1 * (1 - self.b + self.b * self.length[i] / self.average))
        return out


def build_index(chunks: list[Document]) -> Any:
    """Task 2: index the chunks of the whole corpus (the output of chunk_document), once per run.

    Return anything retrieve() needs: a BM25 or TF-IDF index, the chunks grouped by metadata, ...
    """
    docs = [_tokens(chunk.page_content) for chunk in chunks]
    by_company: dict[str, list[int]] = {}
    for i, chunk in enumerate(chunks):
        by_company.setdefault(_company_key(chunk.metadata.get("company", "")), []).append(i)
    return {"chunks": chunks, "bm25": _BM25(docs), "by_company": by_company,
            "term_sets": [set(doc) for doc in docs]}


def _can_answer(index: dict, candidates: list[int], terms: list[str]) -> bool:
    """False when the corpus cannot answer the question.

    A term the corpus almost never uses (lobbying, churn, carbon offsets) has to appear in one of
    the candidates, or next to one of its synonyms.  Frequent terms say nothing about whether this
    particular figure is disclosed, so they are skipped.
    """
    bm25 = index["bm25"]
    term_sets = index["term_sets"]
    for term in set(terms):
        if bm25.df.get(term, 0) > 2:
            continue
        options = {term} | set(SYNONYMS.get(term, ()))
        if not any(options & term_sets[i] for i in candidates):
            return False
    return True


# --------------------------------------------------------------------------- Tasks 2 and 3

def retrieve(index: Any, question: str) -> list[Document]:
    """Tasks 2 and 3: at most MAX_RETRIEVED of the chunks given to build_index, best first.

    Return [] when the corpus cannot answer the question: the generator then answers NOT_FOUND.
    """
    chunks = index["chunks"]
    if not chunks:
        return []
    parsed = parse_query(question)
    doc_type = parsed["doc_type"]
    year = parsed["fiscal_year"]
    keys = [_company_key(name) for name in parsed["companies"]]

    if CONFIG["parse"]:
        if keys and any(key not in index["by_company"] for key in keys):
            return []                                 # a company the corpus does not have
        pool = [i for key in keys for i in index["by_company"].get(key, [])] if keys \
            else list(range(len(chunks)))
        pool = [i for i in pool if chunks[i].metadata.get("doc_type") == doc_type]
        if doc_type == "annual_report" and year is not None and CONFIG["year_window"]:
            # an annual report for FY Y shows the columns Y and Y-1, so FY2023 lives in the
            # FY2024 report and nowhere else
            pool = [i for i in pool if chunks[i].metadata.get("fiscal_year") in {year, year + 1}]
            if not pool:
                return []                             # a year no report covers
    else:
        pool = list(range(len(chunks)))

    if not pool:
        return []

    terms = _tokens(question)
    if CONFIG["parse"]:
        for found in CAP_RUN.finditer(question):      # a broker's name is not a fact to look up
            if found.group(0).split()[-1].lower() in BROKER_TAIL:
                _drop(terms, found.group(0))
        for name in parsed["companies"]:
            _drop(terms, name)                        # the metadata filter already used them
        terms = [term for term in terms if term not in GENERIC]

    if CONFIG["abstain"] and not _can_answer(index, pool, terms):
        return []

    query = list(terms)
    if CONFIG["expand"]:
        for term in terms:
            query.extend(SYNONYMS.get(term, ()))
    scores = index["bm25"].score(query, pool)

    def order(i: int):
        return (1 if chunks[i].metadata.get("fiscal_year") == year else 0, scores.get(i, 0.0))

    def dedupe(ranked: list[int]) -> list[int]:
        out, seen = [], set()
        for i in ranked:
            key = (chunks[i].metadata.get("source"), chunks[i].page_content)
            if key not in seen:
                seen.add(key)
                out.append(i)
        return out

    if CONFIG["per_company"] and len(keys) >= 2:
        # a comparison needs a chunk for each company: rank each side on its own, then interleave
        sides = []
        for key in keys:
            mine = [i for i in pool if _company_key(chunks[i].metadata.get("company", "")) == key]
            sides.append(dedupe(sorted(mine, key=order, reverse=True))[:3])
        picked = []
        for depth in range(3):
            for side in sides:
                if depth < len(side):
                    picked.append(side[depth])
        return [chunks[i] for i in dedupe(picked)[:MAX_RETRIEVED]]

    return [chunks[i] for i in dedupe(sorted(pool, key=order, reverse=True))[:MAX_RETRIEVED]]


# =============================================================================
# Provided code below. Do not change it.
# =============================================================================

LLM_MODEL = "deepseek-v4-flash"
DOC_TYPES = ("annual_report", "earnings_call", "research_report")

MAX_CHUNK_CHARS = 1500  # characters per chunk
MAX_RETRIEVED = 5       # chunks per question
TIME_LIMIT_SECONDS = 30 * 60

# USD per 1M tokens, only for the cost estimate that the runner prints.
PRICE_LLM_INPUT, PRICE_LLM_OUTPUT = 0.15, 0.60

# Points (Section 2 of the handout).
POINTS = {"1.1": 8, "1.2": 7, "2.1": 5, "2.2": 10, "2.3": 15, "3": 10, "4": 20}
RECALL_ZERO, RECALL_FULL = 0.50, 0.90  # Task 2.3: 0 points at or below RECALL_ZERO, full points from RECALL_FULL
MAX_LINE_CHARS = 400                   # Task 1.1
MIN_PROBES_FOUND = 0.9                 # Task 1.2


class UsageTracker(BaseCallbackHandler):
    """Counts LLM tokens, for the cost estimate. There is no budget."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.llm_calls = self.llm_input_tokens = self.llm_output_tokens = 0

    def on_llm_end(self, response, **kwargs) -> None:
        tokens_in = tokens_out = 0
        for generations in response.generations:
            for generation in generations:
                usage = getattr(getattr(generation, "message", None), "usage_metadata", None) or {}
                tokens_in += usage.get("input_tokens", 0)
                tokens_out += usage.get("output_tokens", 0)
        with self._lock:
            self.llm_calls += 1
            self.llm_input_tokens += tokens_in
            self.llm_output_tokens += tokens_out

    def cost(self) -> float:
        return (self.llm_input_tokens * PRICE_LLM_INPUT + self.llm_output_tokens * PRICE_LLM_OUTPUT) / 1e6

    def summary(self) -> dict:
        return {"llm_calls": self.llm_calls, "llm_input_tokens": self.llm_input_tokens,
                "llm_output_tokens": self.llm_output_tokens, "cost_usd": round(self.cost(), 4)}


USAGE = UsageTracker()            # your calls
GENERATOR_USAGE = UsageTracker()  # the generator's calls


def _chat(usage: UsageTracker, temperature: float, thinking: bool, max_tokens: int | None) -> ChatDeepSeek:
    return ChatDeepSeek(
        model=LLM_MODEL,
        api_key=os.environ["DEEPSEEK_API_KEY"],
        temperature=temperature,
        max_tokens=max_tokens,
        max_retries=3,
        # Thinking mode ignores `temperature` and its tokens count as output.
        extra_body={"thinking": {"type": "enabled" if thinking else "disabled"}},
        callbacks=[usage],
    )


def make_llm(temperature: float = 0.0, thinking: bool = False, max_tokens: int | None = None) -> ChatDeepSeek:
    """deepseek-v4-flash. Use it for every LLM call you make (only in parse_query, build_index and retrieve)."""
    return _chat(USAGE, temperature, thinking, max_tokens)


# ----------------------------------------------------------------------------- the generator

GENERATOR_PROMPT = """You answer questions about company reports, using only the context below.

Context:
{context}

Question: {question}

Rules:
- Use only the context. The header of each passage says which document it comes from.
- Check that the passage you use is about the company and the fiscal year that the question asks about.
- If the context does not contain the answer, reply exactly NOT_FOUND.
- For a number, reply with that one number only, in the unit the question asks for, without units, words or other numbers (for example: 1913.4).
- For a name (a person, a company, a city, an audit firm or a rating), reply with the name only.

Answer:"""

_generator: ChatDeepSeek | None = None


def format_context(chunks: list[Document]) -> str:
    """The retrieved chunks as the generator sees them: a header from the metadata, then the text."""
    parts = []
    for i, chunk in enumerate(chunks, 1):
        meta = chunk.metadata or {}
        header = " | ".join(f"{key}: {str(meta[key])[:100]}"
                            for key in ("source", "company", "fiscal_year", "doc_type") if meta.get(key) not in (None, ""))
        parts.append(f"[{i}] {header}\n{chunk.page_content}")
    return "\n\n".join(parts)


def generate(question: str, chunks: list[Document]) -> str:
    """The fixed generator: deepseek-v4-flash answers from the retrieved chunks only."""
    global _generator
    if not chunks:
        return "NOT_FOUND"
    if _generator is None:
        _generator = _chat(GENERATOR_USAGE, 0.0, False, 64)
    prompt = GENERATOR_PROMPT.format(context=format_context(chunks), question=question)
    return str(_generator.invoke(prompt).content).strip()


# ----------------------------------------------------------------------------- loaders

def load_corpus(folder: str | Path) -> dict[str, str]:
    """{file name: raw HTML} for every .html file in the folder."""
    return {p.name: p.read_text(encoding="utf-8") for p in sorted(Path(folder).glob("*.html"))}


def load_json(path: str | Path) -> Any:
    """The parsed file, or None if it does not exist (the private set has no answers)."""
    path = Path(path)
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# ----------------------------------------------------------------------------- scoring

# One number: optional minus sign, optional thousands separators, optional decimals.
NUMBER_RE = re.compile(r"(?<![\d.,])-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")
TITLES = {"mr", "mrs", "ms", "dr", "prof", "professor", "sir"}
LEGAL_SUFFIXES = {"inc", "corp", "corporation", "ltd", "limited", "plc", "llc", "co"}


def parse_number(text: str) -> float | None:
    """The single number in the text, or None if there is not exactly one."""
    found = NUMBER_RE.findall(text.replace("\u2212", "-"))
    if len(found) != 1:
        return None
    return float(found[0].replace(",", ""))


def normalize(text: str) -> str:
    """Lower case, no punctuation, no titles, padded with spaces for whole-word matching."""
    text = unicodedata.normalize("NFKC", str(text)).lower().replace("_", " ")
    words = [w for w in re.sub(r"[^a-z0-9]+", " ", text).split() if w not in TITLES]
    return " " + " ".join(words) + " "


def company_key(name: Any) -> str:
    """A company name without case, punctuation or legal suffix: 'Northgate Robotics Inc.' -> 'northgate robotics'."""
    return " ".join(w for w in normalize(name).split() if w not in LEGAL_SUFFIXES)


def squash(text: Any) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", str(text))).strip().casefold()


def as_year(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.strip().isdigit():
        return int(value.strip())
    return None


def answer_correct(answer: str, gold: dict) -> bool:
    answer = str(answer or "")
    said_not_found = " not found " in normalize(answer)
    if gold["type"] == "not_found":
        return said_not_found
    if said_not_found:
        return False
    if gold["type"] == "number":
        value = parse_number(answer)
        if value is None:
            return False
        return abs(value - gold["answer"]) <= max(0.01 * abs(gold["answer"]), 0.05)
    names = [gold["answer"], *gold.get("aliases", [])]
    if not any(normalize(name) in normalize(answer) for name in names):
        return False
    return not any(normalize(other) in normalize(answer) for other in gold.get("reject", []))


def table_score(output: Any, table: dict) -> float:
    """Task 1.1, one table: the share of cells found on a line with their row and column labels and
    without the label of another row, halved if the caption is missing."""
    if not isinstance(output, str) or not table["cells"]:
        return 0.0
    lines = [squash(line) for line in output.splitlines()]
    lines = [line for line in lines if line and len(line) <= MAX_LINE_CHARS]
    labels = {squash(row) for row, _, _ in table["cells"]}

    def kept(row: str, col: str, value: str) -> bool:
        row, col, value = squash(row), squash(col), squash(value)
        others = [o for o in labels if o not in row]  # e.g. "total liabilities" may be in "total liabilities and equity"
        return any(row in line and col in line and value in line and not any(o in line for o in others)
                   for line in lines)

    share = sum(kept(*cell) for cell in table["cells"]) / len(table["cells"])
    return share if squash(table["caption"]) in squash(output) else share / 2


def document_problems(chunks: Any, error: str | None, meta: dict, file_name: str) -> list[str]:
    """Task 1.2, one document: why its chunks fail the checks (an empty list means they pass)."""
    if error:
        return [f"error: {error}"]
    if not isinstance(chunks, list) or not chunks:
        return ["no chunks"]
    if not all(isinstance(c, Document) for c in chunks):
        return ["not a list of Document"]
    problems = []
    longest = max(len(c.page_content) for c in chunks)
    if longest > MAX_CHUNK_CHARS:
        problems.append(f"a chunk has {longest} characters")
    for key, ok in (("source", lambda v: v == file_name),
                    ("company", lambda v: company_key(v) == company_key(meta["company"])),
                    ("fiscal_year", lambda v: as_year(v) == meta["fiscal_year"]),
                    ("doc_type", lambda v: v == meta["doc_type"])):
        wrong = [c.metadata.get(key) for c in chunks if not ok(c.metadata.get(key))]
        if wrong:
            problems.append(f"{key} {wrong[0]!r} (expected {meta.get(key, file_name)!r}) on {len(wrong)} chunk(s)")
    text = squash("\n".join(c.page_content for c in chunks))
    missing = [p for p in meta["probes"] if squash(p) not in text]
    if len(missing) > (1 - MIN_PROBES_FOUND) * len(meta["probes"]):
        problems.append(f"text missing from the chunks: {missing[:3]}")
    return problems


def parse_score(parsed: Any, gold: dict) -> float:
    """Task 2.2, one question: the share of the three fields that are right."""
    if not isinstance(parsed, dict):
        return 0.0
    expected = gold["query"]
    companies = parsed.get("companies")
    if isinstance(companies, str):
        companies = [companies]
    right = 0
    if isinstance(companies, (list, tuple)) and {company_key(c) for c in companies} == {company_key(c) for c in expected["companies"]}:
        right += 1
    if "fiscal_year" in parsed and as_year(parsed["fiscal_year"]) == expected["fiscal_year"] and \
            (parsed["fiscal_year"] is None) == (expected["fiscal_year"] is None):
        right += 1
    if parsed.get("doc_type") == expected["doc_type"]:
        right += 1
    return right / 3


def contains(chunk_text: str, printed: str) -> bool:
    """The fact as printed in the document is in the chunk (a number only as a whole number)."""
    text, printed = squash(chunk_text), squash(printed)
    if re.fullmatch(r"[\d,.%-]+", printed):
        return re.search(rf"(?<![\d.,]){re.escape(printed)}(?![\d]|[.,]\d)", text) is not None
    return printed in text


def retrieval_hit(chunks: list[Document], gold: dict) -> bool:
    """For every fact the question needs, a retrieved chunk of a document that states it contains it."""
    return bool(gold["evidence"]) and all(
        any(c.metadata.get("source") == file and contains(c.page_content, printed)
            for c in chunks for file, printed in group)
        for group in gold["evidence"])


def clip(x: float) -> float:
    return max(0.0, min(1.0, x))


# ----------------------------------------------------------------------------- runner

def main() -> None:
    parser = argparse.ArgumentParser(description="FTEC5660 HW4: retrieval for RAG over company reports")
    parser.add_argument("--data-folder", default="public_test",
                        help="folder with corpus/, questions.json and (optionally) the answer files")
    parser.add_argument("--output", default="results.csv")
    args = parser.parse_args()

    folder = Path(args.data_folder)
    corpus = load_corpus(folder / "corpus")
    questions = load_json(folder / "questions.json")
    ground_truth = load_json(folder / "ground_truth.json")
    docs_meta = load_json(folder / "docs.json")
    tables = load_json(folder / "tables.json")
    print(f"{len(corpus)} documents, {len(questions)} questions")
    start = time.perf_counter()
    points: dict[str, float] = {}

    # Task 1.1: tables (no model calls allowed)
    if tables:
        before = USAGE.llm_calls
        scores = []
        for table in tables:
            try:
                scores.append(table_score(table_to_text(table["html"]), table))
            except Exception as e:
                print(f"table_to_text failed on a table of {table['source']}: {e!r}")
                scores.append(0.0)
        if USAGE.llm_calls != before:
            print("WARNING: table_to_text called the LLM, which is not allowed (Task 1.1 = 0).")
            scores = [0.0]
        points["1.1"] = POINTS["1.1"] * sum(scores) / len(scores)
        print(f"\nTask 1.1 table_to_text: {sum(scores) / len(scores):.1%} of the table cells kept with their labels")

    # Task 1.2: chunks (no model calls allowed)
    before = USAGE.llm_calls
    chunks_by_file: dict[str, list] = {}
    errors: dict[str, str] = {}
    for file_name, html in corpus.items():
        try:
            chunks_by_file[file_name] = list(chunk_document(file_name, html) or [])
        except Exception as e:
            traceback.print_exc()
            chunks_by_file[file_name], errors[file_name] = [], repr(e)
    called_models = USAGE.llm_calls != before
    if called_models:
        print("WARNING: chunk_document called the LLM, which is not allowed (Task 1.2 = 0).")
    if docs_meta:
        problems = {f: document_problems(chunks_by_file.get(f), errors.get(f), m, f) for f, m in docs_meta.items()}
        passed = sum(not p for p in problems.values()) / len(problems)
        points["1.2"] = 0.0 if called_models else POINTS["1.2"] * passed
        print(f"Task 1.2 chunk_document: {passed:.1%} of the documents pass")
        for f, p in [(f, p) for f, p in problems.items() if p][:5]:
            print(f"  {f}: {'; '.join(p)}")

    # the chunks that retrieve() may return
    all_chunks = [c for f in sorted(chunks_by_file) for c in chunks_by_file[f]
                  if isinstance(c, Document) and len(c.page_content) <= MAX_CHUNK_CHARS]
    by_text: dict[str, list[Document]] = {}
    for c in all_chunks:
        by_text.setdefault(c.page_content, []).append(c)
    print(f"{len(all_chunks)} chunks to index")

    # Task 2.2: query parsing
    parsed: dict[str, Any] = {}
    for qid, question in questions.items():
        try:
            parsed[qid] = parse_query(question)
        except Exception as e:
            parsed[qid] = f"error: {e!r}"

    # Tasks 2.1, 2.3 and 3: retrieval
    index = build_index(all_chunks)
    index_seconds = time.perf_counter() - start
    print(f"Index built in {index_seconds:.1f}s | {USAGE.summary()}")
    retrieved: dict[str, list[Document]] = {}
    valid: dict[str, bool] = {}
    for qid, question in questions.items():
        try:
            result = retrieve(index, question)
            ok = isinstance(result, (list, tuple)) and len(result) <= MAX_RETRIEVED
            kept = []
            for chunk in list(result or []) if isinstance(result, (list, tuple)) else []:
                matches = by_text.get(getattr(chunk, "page_content", None), [])
                if not matches:
                    ok = False
                    continue
                source = (getattr(chunk, "metadata", None) or {}).get("source")
                kept.append(next((m for m in matches if m.metadata.get("source") == source), matches[0]))
            retrieved[qid], valid[qid] = kept[:MAX_RETRIEVED], ok
        except Exception:
            traceback.print_exc()
            retrieved[qid], valid[qid] = [], False
    retrieval_seconds = time.perf_counter() - start - index_seconds

    # Task 4: the fixed generator
    def answer(qid: str) -> str:
        try:
            return generate(questions[qid], retrieved[qid])
        except Exception as e:
            print(f"Generator failed on {qid}: {e!r}")
            return ""

    with ThreadPoolExecutor(max_workers=8) as pool:
        answers = dict(zip(questions, pool.map(answer, questions)))
    total_seconds = time.perf_counter() - start

    rows = []
    for qid, question in questions.items():
        sources = sorted({c.metadata.get("source", "") for c in retrieved[qid]})
        row = {"id": qid, "category": "", "question": question, "parsed": json.dumps(parsed[qid], default=str),
               "parse_score": "", "retrieved": ";".join(sources), "valid": valid[qid], "retrieval_hit": "",
               "answer": answers[qid], "correct": "", "expected": ""}
        if ground_truth and qid in ground_truth:
            gold = ground_truth[qid]
            row["category"] = gold["category"]
            row["parse_score"] = round(parse_score(parsed[qid], gold), 3)
            row["retrieval_hit"] = retrieval_hit(retrieved[qid], gold) if gold["evidence"] else ""
            row["correct"] = answer_correct(answers[qid], gold)
            if not row["correct"]:
                row["expected"] = gold["answer"]
        rows.append(row)
    with open(args.output, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {args.output}")

    if ground_truth:
        graded = [r for r in rows if r["id"] in ground_truth]
        answerable = [r for r in graded if ground_truth[r["id"]]["evidence"]]
        unanswerable = [r for r in graded if not ground_truth[r["id"]]["evidence"]]
        parse_mean = sum(r["parse_score"] for r in graded) / len(graded)
        non_empty = sum(r["valid"] and bool(r["retrieved"]) for r in answerable) / max(len(answerable), 1)
        recall = sum(r["retrieval_hit"] for r in answerable) / max(len(answerable), 1)
        kept = sum(bool(r["retrieved"]) for r in answerable) / max(len(answerable), 1)
        rejected = sum(not r["retrieved"] for r in unanswerable) / max(len(unanswerable), 1)
        accuracy = sum(r["correct"] for r in graded) / len(graded)
        points["2.1"] = POINTS["2.1"] * non_empty
        points["2.2"] = POINTS["2.2"] * parse_mean
        points["2.3"] = POINTS["2.3"] * clip((recall - RECALL_ZERO) / (RECALL_FULL - RECALL_ZERO))
        points["3"] = POINTS["3"] * clip(kept + rejected - 1)
        points["4"] = POINTS["4"] * accuracy
        print(f"Task 2.1 valid, non-empty retrieval on answerable questions: {non_empty:.1%}")
        print(f"Task 2.2 parse_query fields right: {parse_mean:.1%}")
        print(f"Task 2.3 retrieval recall@{MAX_RETRIEVED} on answerable questions: {recall:.1%}")
        print(f"Task 3   answerable questions with chunks: {kept:.1%} | unanswerable questions with []: {rejected:.1%}")
        print(f"Task 4   answer accuracy: {accuracy:.1%}")
        by_category: dict[str, list[tuple]] = {}
        for r in graded:
            by_category.setdefault(r["category"], []).append((r["correct"], r["retrieval_hit"]))
        print("\nBy category       accuracy   recall")
        for category, results in sorted(by_category.items()):
            hits = [h for _, h in results if h != ""]
            recall_text = f"{sum(hits) / len(hits):.1%}" if hits else "-"
            print(f"  {category:<14}{sum(c for c, _ in results) / len(results):>9.1%}{recall_text:>9}")

    if points:
        print("\nEstimated points (the grade uses the private set):")
        for task in POINTS:
            if task in points:
                print(f"  Task {task:<4}{points[task]:6.2f} / {POINTS[task]}")
        print(f"  Total    {sum(points.values()):6.2f} / {sum(POINTS[t] for t in points)}")

    print(f"\nYour usage: {USAGE.summary()}")
    print(f"Generator usage: {GENERATOR_USAGE.summary()}")
    print(f"Time: {total_seconds:.1f}s (index {index_seconds:.1f}s, retrieval {retrieval_seconds:.1f}s)")
    if total_seconds > TIME_LIMIT_SECONDS:
        print(f"WARNING: the run took longer than the {TIME_LIMIT_SECONDS // 60}-minute limit.")


if __name__ == "__main__":
    main()
