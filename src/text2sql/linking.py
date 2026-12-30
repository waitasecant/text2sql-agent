"""Schema linking: pick the tables, columns, values and business terms a question needs.

Signals:
1. Keyword search (BM25) over each column's name, description and value notes, and over
   glossary terms. Identifiers are split (``ss_net_paid`` -> ss net paid, ``CDSCode`` -> cds code).
2. Embedding search (bge-small via fastembed, local CPU) over the same texts, for meaning
   ("revenue" ~ "net amount paid").
3. Value matching: question n-grams and quoted literals against stored text values
   ("Contra Costa" -> satscores.cname), exact or fuzzy.
The two rankings are merged with reciprocal-rank fusion; the top-k columns, the columns of the
top glossary terms and the value-matched columns are kept. Then the chosen tables are connected
through the foreign-key graph, adding bridge tables and key columns.
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict, deque
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Literal

import numpy as np
from rapidfuzz import fuzz, process

from text2sql.engines import Engine
from text2sql.semantic import ColumnInfo, ForeignKey, GlossaryTerm, SemanticLayer

ColumnMode = Literal["selected", "all"]
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
_STOP = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have", "how",
        "in", "is", "it", "its", "of", "on", "or", "that", "the", "this", "to", "was", "were",
        "what", "when", "where", "which", "who", "with", "show", "list", "give", "find", "all",
        "each", "per", "their", "there",
    }
)  # fmt: skip
_TEXT_TYPES = ("TEXT", "VARCHAR", "CHAR", "STRING")


def split_identifier(name: str) -> list[str]:
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", name)
    spaced = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1 \2", spaced)
    return [t for t in re.split(r"[^A-Za-z0-9]+", spaced.lower()) if t]


def _stem(token: str) -> str:
    """Very light plural folding, so 'reasons' matches 'reason' and 'categories' 'category'."""
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 4 and token.endswith(("ses", "xes", "ches", "shes")):
        return token[:-2]
    if len(token) > 3 and token.endswith("s") and not token.endswith(("ss", "us", "is")):
        return token[:-1]
    return token


def tokenize(text: str) -> list[str]:
    return [_stem(t) for t in split_identifier(text) if t not in _STOP and len(t) > 1]


class BM25:
    def __init__(self, docs: Sequence[list[str]], k1: float = 1.2, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self.tf = [Counter(d) for d in docs]
        self.len = [len(d) for d in docs]
        self.avg = sum(self.len) / max(len(docs), 1)
        df = Counter(t for d in docs for t in set(d))
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: Iterable[str]) -> np.ndarray:
        q = list(set(query))
        out = np.zeros(len(self.tf))
        for i, tf in enumerate(self.tf):
            norm = self.k1 * (1 - self.b + self.b * self.len[i] / self.avg)
            out[i] = sum(self.idf[t] * tf[t] * (self.k1 + 1) / (tf[t] + norm) for t in q if t in tf)
        return out


@lru_cache(maxsize=1)
def _embedder():
    from fastembed import TextEmbedding

    return TextEmbedding(EMBED_MODEL)


def embed(texts: Sequence[str]) -> np.ndarray:
    vecs = np.array(list(_embedder().embed(list(texts))), dtype=np.float32)
    return vecs / np.linalg.norm(vecs, axis=1, keepdims=True)


def _ranks(scores: np.ndarray) -> np.ndarray:
    order = np.argsort(-scores, kind="stable")
    ranks = np.empty_like(order)
    ranks[order] = np.arange(len(order))
    return ranks


def rrf(*score_lists: np.ndarray, k: int = 60) -> np.ndarray:
    return sum(1.0 / (k + 1 + _ranks(s)) for s in score_lists)  # type: ignore[return-value]


@dataclass(frozen=True)
class ValueMatch:
    table: str
    column: str
    value: str
    score: float


@dataclass
class LinkResult:
    tables: dict[str, list[str]] = field(default_factory=dict)  # table -> columns (ordered)
    values: list[ValueMatch] = field(default_factory=list)
    terms: list[GlossaryTerm] = field(default_factory=list)
    foreign_keys: list[ForeignKey] = field(default_factory=list)

    def column_refs(self) -> set[str]:
        return {f"{t}.{c}".lower() for t, cols in self.tables.items() for c in cols}

    @property
    def n_columns(self) -> int:
        return sum(len(c) for c in self.tables.values())


def _column_text(c: ColumnInfo) -> str:
    words = " ".join(split_identifier(c.name))
    parts = [f"{c.table} {c.name} ({words})"]
    if c.description:
        parts.append(c.description)
    if c.values:
        parts.append(f"values: {c.values}")
    return ". ".join(parts)


def _term_text(g: GlossaryTerm) -> str:
    return f"{g.term} ({', '.join(g.synonyms)}): {g.definition}"


class ValueIndex:
    """Distinct values of short text columns, for matching question phrases to stored values."""

    def __init__(
        self,
        engine: Engine,
        layer: SemanticLayer,
        *,
        max_distinct: int = 5000,
        max_len: int = 80,
    ) -> None:
        self.by_norm: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
        for col in layer.columns():
            if not any(t in col.type.upper() for t in _TEXT_TYPES) and col.type:
                continue
            try:
                values, more = engine.distinct_values(col.table, col.name, max_distinct)
            except Exception:  # unreadable column types are simply not indexed
                continue
            if more or not values:
                continue
            if sum(len(v) for v in values) / len(values) > max_len:
                continue
            for v in values:
                norm = " ".join(v.lower().split())
                if 2 <= len(norm) <= max_len and not norm.replace(".", "").isdigit():
                    self.by_norm[norm].append((col.table, col.name, v))
        self._keys = list(self.by_norm)

    def match(self, question: str, *, limit: int = 8, min_score: float = 90) -> list[ValueMatch]:
        """Match quoted literals and question phrases to stored values.

        Precision rules (common words otherwise match people's names: "Many", "Sales"):
        a single word counts only if it is capitalised and not the first word of the text;
        multi-word phrases and quoted literals always count; fuzzy matches need >= 6 chars.
        """
        quoted = {q.lower().strip() for q in re.findall(r"['\"`]([^'\"`]{2,80})['\"`]", question)}
        words = re.findall(r"[A-Za-z0-9][\w\-.&/]*", question)
        grams: set[str] = set()
        for n in (1, 2, 3, 4):
            for i in range(len(words) - n + 1):
                chunk = words[i : i + n]
                if n == 1 and (i == 0 or not chunk[0][:1].isupper()):
                    continue
                g = " ".join(chunk).lower()
                if g not in _STOP and len(g) >= 3:
                    grams.add(g)
        found: dict[tuple[str, str, str], float] = {}
        for g in grams | quoted:
            if g in self.by_norm:
                for ref in self.by_norm[g]:
                    found[ref] = max(found.get(ref, 0), 100.0)
            elif len(g) >= 6:
                hit = process.extractOne(g, self._keys, scorer=fuzz.ratio, score_cutoff=min_score)
                if hit is not None:
                    for ref in self.by_norm[hit[0]]:
                        found[ref] = max(found.get(ref, 0), float(hit[1]))
        ranked = sorted(found.items(), key=lambda kv: (-kv[1], kv[0]))
        per_column: Counter[tuple[str, str]] = Counter()
        out: list[ValueMatch] = []
        for (t, c, v), s in ranked:
            if per_column[(t, c)] < 3 and len(out) < limit:
                per_column[(t, c)] += 1
                out.append(ValueMatch(t, c, v, s))
        return out


class SchemaLinker:
    def __init__(self, layer: SemanticLayer, engine: Engine, *, use_values: bool = True) -> None:
        self.layer = layer
        self.columns = layer.columns()
        texts = [_column_text(c) for c in self.columns]
        self.col_bm25 = BM25([tokenize(t) for t in texts])
        self.col_vecs = embed(texts)
        self.terms = layer.glossary
        if self.terms:
            term_texts = [_term_text(g) for g in self.terms]
            self.term_bm25 = BM25([tokenize(t) for t in term_texts])
            self.term_vecs = embed(term_texts)
        self.values = ValueIndex(engine, layer) if use_values else None
        self.graph: dict[str, list[tuple[str, ForeignKey]]] = defaultdict(list)
        for fk in layer.foreign_keys:
            self.graph[fk.table].append((fk.ref_table, fk))
            self.graph[fk.ref_table].append((fk.table, fk))

    def link(
        self,
        question: str,
        evidence: str = "",
        *,
        top_k: int = 15,
        top_terms: int = 3,
        column_mode: ColumnMode = "selected",
    ) -> LinkResult:
        query = f"{question} {evidence}".strip()
        qvec = embed([query])[0]
        qtok = tokenize(query)
        fused = rrf(self.col_bm25.scores(qtok), self.col_vecs @ qvec)
        chosen: dict[str, list[str]] = defaultdict(list)

        def add(table: str, column: str) -> None:
            if column not in chosen[table]:
                chosen[table].append(column)

        order_by_score = np.argsort(-fused)
        for i in order_by_score[:top_k]:
            add(self.columns[i].table, self.columns[i].name)
        # A foreign-key column is only useful with its target: bring in the referenced table's
        # key and its best-scoring columns (e.g. sr_reason_sk -> reason.r_reason_desc).
        fk_from = {(fk.table, fk.column): fk for fk in self.layer.foreign_keys}
        rank = {i: r for r, i in enumerate(order_by_score)}
        for t, cols in list(chosen.items()):
            for c in list(cols):
                fk = fk_from.get((t, c))
                if fk is not None and fk.ref_table not in chosen:
                    add(fk.ref_table, fk.ref_column)
                    best = sorted(
                        (i for i, col in enumerate(self.columns) if col.table == fk.ref_table),
                        key=lambda i: rank[i],
                    )[:2]
                    for i in best:
                        add(fk.ref_table, self.columns[i].name)
        result = LinkResult()
        if self.terms:
            tfused = rrf(self.term_bm25.scores(qtok), self.term_vecs @ qvec)
            result.terms = [self.terms[i] for i in np.argsort(-tfused)[:top_terms]]
            # Terms whose trigger patterns match are always included (e.g. a year -> sale date).
            for g in self.terms:
                if g not in result.terms and any(
                    re.search(p, query, re.IGNORECASE) for p in g.patterns
                ):
                    result.terms.append(g)
            for g in result.terms:
                for ref in g.columns:
                    t, c = ref.split(".", 1)
                    add(t, c)
        if self.values is not None:
            result.values = self.values.match(query)
            for v in result.values:
                add(v.table, v.column)
        result.foreign_keys = self._connect(chosen)
        for fk in result.foreign_keys:
            add(fk.table, fk.column)
            add(fk.ref_table, fk.ref_column)
        if column_mode == "all":
            for t in list(chosen):
                for c in self.layer.tables[t].columns:
                    add(t, c)
        order = {c.ref: i for i, c in enumerate(self.columns)}
        result.tables = {
            t: sorted(cols, key=lambda c: order.get(f"{t}.{c}", 0))
            for t, cols in sorted(
                chosen.items(), key=lambda kv: list(self.layer.tables).index(kv[0])
            )
        }
        return result

    def _connect(self, chosen: dict[str, list[str]]) -> list[ForeignKey]:
        """Join the chosen tables: repeatedly add the shortest FK path to an unconnected table."""
        tables = list(chosen)
        if len(tables) < 2:
            return []
        connected = {tables[0]}
        used: list[ForeignKey] = []
        for target in tables[1:]:
            if target in connected:
                continue
            path = self._shortest_path(connected, target)
            if path is None:
                connected.add(target)  # no join path; leave it to the model
                continue
            for fk in path:
                if fk not in used:
                    used.append(fk)
                connected |= {fk.table, fk.ref_table}
        # Also keep every direct join between chosen tables: the shortest-path search can connect
        # two tables through a third one and miss the direct key (e.g. ss_sold_date_sk).
        final = connected | set(tables)
        for fk in self.layer.foreign_keys:
            if fk.table in final and fk.ref_table in final and fk not in used:
                used.append(fk)
        for fk in used:
            chosen.setdefault(fk.table, [])
            chosen.setdefault(fk.ref_table, [])
        return used

    def _shortest_path(self, sources: set[str], target: str) -> list[ForeignKey] | None:
        prev: dict[str, tuple[str, ForeignKey] | None] = dict.fromkeys(sources)
        queue = deque(sources)
        while queue:
            node = queue.popleft()
            if node == target:
                path = []
                while prev[node] is not None:
                    parent, fk = prev[node]  # type: ignore[misc]
                    path.append(fk)
                    node = parent
                return path[::-1]
            for nxt, fk in self.graph.get(node, []):
                if nxt not in prev:
                    prev[nxt] = (node, fk)
                    queue.append(nxt)
        return None
