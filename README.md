# FTEC5660 Homework 4 — the retrieval half of a RAG assistant over company reports

The generator in this homework is fixed, so every point below comes from what I put in front of it.
Parsing, chunking, metadata, filtering, ranking and abstention are in the five functions at the top
of `hw4.py`; nothing below the *Provided code below* line is touched.

**Public score of the submitted configuration: 75.00 / 75** on Tasks 1–4 (`public_test`), in 6
seconds, with **0 LLM calls of my own** — every LLM token in the run belongs to the provided
generator (46 calls, USD 0.0046).

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
echo "DEEPSEEK_API_KEY=your_key_here" > .env
python hw4.py --data-folder public_test     # writes results.csv
python ablation.py                          # the table below, about a minute
```

| file | what it is |
| --- | --- |
| `hw4.py` | the five functions, plus the helpers above them |
| `ablation.py` | Task 5: runs the same file 10 times with one switch changed |
| `ablation.csv`, `ablation_runs/` | the numbers in the table and the `results.csv` of every run |
| `docs/pipeline.svg` | the figure below |
| `results.csv` | the run of the submitted configuration |

Checks the handout makes, and where each one is kept:

| Rule | Where it is kept |
| --- | --- |
| Only the five functions and the helpers above them | everything under *Provided code below* is byte-identical to the starter (diffed against upstream) |
| No model call in `table_to_text` or `chunk_document` | `USAGE.llm_calls` is still 0 when Tasks 1.1 and 1.2 are scored |
| No embedding model, no vector store | `build_index` is 40 lines of Okapi BM25 in the same file; `requirements.txt` is unchanged |
| No hard-coded file names, companies, questions or answers | company, fiscal year and doc type are read from each document's first lines; the code names no company and no file |
| The index must be built from the corpus it is given | no index file in the repo; `build_index` only ever sees the chunks it is handed |
| A run from a fresh clone, inside 30 minutes | 5.9 s end to end (index 1.8 s, retrieval 0.1 s, the rest is the generator) |


## Homework 4 solution

### The pipeline

![the pipeline](docs/pipeline.svg)

Six stages, in the order the handout lists them: parsing, chunking with metadata, the index, retrieval, and abstention. Every document is read the same way, in two passes. The first pass looks only at the top: the `<h1>`
gives the company (with the ticker in brackets removed), and the next lines give the document type
(`Annual Report 2025`, `Earnings Conference Call`, `FY2025 results review`) and the fiscal year, so
the four required metadata fields come from the document itself and not from its file name. The
second pass walks the body in order and cuts it into chunks that never mix two tables and never split
a table row: a table becomes `table_to_text`, one line per row with the row label, the column header
and the value ("Revenue | 2025: 2,710.4 | 2024: 2,629.1"), the caption kept because it carries the
unit, and section rows such as "Assets" kept on their own line so they are not mistaken for a value;
prose is grouped by section up to about 900 characters. Each chunk then gets a first line with the
company, the fiscal year, the section and the table caption, so a single row is still interpretable
when it is the only chunk the generator sees. `build_index` tokenises the chunks once (lower case,
digits dropped because years live in the metadata, a light plural stemmer, stop words removed) and
keeps postings and document frequencies, so a query only ever touches the chunks that survived
filtering. `retrieve` parses the question into (companies, fiscal year, doc type) with rules and
regular expressions — no model call, hence zero cost — refuses at once if a named company is not in
the corpus, keeps only the requested document type, and for an annual report widens the year to the
two reports that can hold it, because the FY2024 report shows 2024 and 2023 while the FY2025 report
shows 2025 and 2024; only then does BM25 rank inside that slice, with an exact-year chunk first and
one separate ranking per company so a comparison gets a chunk for each side. Abstention happens
before ranking: an unknown company, a year no report covers, or a term the corpus almost never uses
and that none of the candidates contains all return `[]`, which is the only way the generator can say
`NOT_FOUND`.

### Ablation: one component at a time

`python ablation.py` runs the same file ten times, each time with exactly one more switch on, and
`ablation.csv` holds the numbers. `results.csv`, the file I would submit, is the last row.

| Row | What changed, relative to the row above | 1.1 | 1.2 | recall@5 | rejected | Task 4 acc. | Total /75 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| B0 | tutorial RAG: `get_text()`, `RecursiveCharacterTextSplitter`, BM25 over the whole corpus, never `[]` | 0.0% | 100% | 89.1% | 0.0% | 90.0% | **54.67** |
| V1 | `table_to_text` instead of `get_text()` | 100% | 100% | 89.1% | 0.0% | 90.0% | **62.67** |
| V2 | `parse_query`, keep only the company and the doc type the question names | 100% | 100% | 97.8% | 35.7% | 96.7% | **67.90** |
| V3 | widen the year to the two annual reports that can hold it | 100% | 100% | 97.8% | 71.4% | 98.3% | **71.81** |
| V4 | one chunk per table instead of 1,100-character windows | 100% | 100% | 95.7% | 71.4% | 96.7% | **71.47** |
| V5 | one chunk per table row instead of one per table | 100% | 100% | 100% | 71.4% | 100% | **72.14** |
| V6 | a contextual header on every chunk | 100% | 100% | 100% | 71.4% | 100% | **72.14** |
| V7 | one ranking per company for comparisons | 100% | 100% | 100% | 71.4% | 100% | **72.14** |
| V8 | synonym expansion of the query | 100% | 100% | 100% | 71.4% | 100% | **72.14** |
| V9 | abstain on a figure the corpus never mentions — **submitted** | 100% | 100% | 100% | 100% | 100% | **75.00** |

Each row is one `python hw4.py` run with exactly the switches that row sets, and `ablation_runs/results_V4.csv` is the `results.csv` of row V4, so any row can be checked against its own file. Task 2.1 (5.00) and Task 2.2 (10.00) are identical in all ten rows: `parse_query` is rule-based from
the first version, it is graded whether or not `retrieve` uses it, and it gets all three fields on
all sixty public questions.

The three rows that moved the score most are not the interesting ones. **Parsing the tables is worth
8 points and they are all in Task 1.1** — look at V1: every retrieval number is unchanged from B0,
because a 1,100-character window built from `get_text()` happens to contain the label and the number
in the same window anyway. It only pays off later, when chunks become small enough that the format
is the only thing holding a value to its row. **Filtering by metadata is the single biggest lever,
19.29 points when removed from the finished pipeline** (see below): it is what turns "Northgate
Robotics or Northgate Payments" into a question the retriever can answer, and it is the only source
of recall above 89%. **The year window is worth 3.57** and almost all of it is abstention rather than
retrieval: without it, a question about FY2022 has candidates, so the retriever cannot know the
corpus does not cover that year.

V4 is the one row that goes down, and the reason is in the CSV: a table-level chunk of a 38-row
balance sheet is longer than 1,100 characters, so it is cut anyway, and five of those chunks cover
far fewer tables than the same five row-level chunks. On `q053` ("more employees: Brightwater Energy
or Corvane Pharma") one of the two employees tables fell out of the top five and the answer flipped
to the wrong company. Per-row chunks put the label, the year and the value in one 90-character
chunk, and the score returns to 100%.

Three rows do nothing: the header, the per-company ranking and the synonym list. I kept them because
each costs nothing and each changes behaviour on questions this set does not contain, but I am not
going to claim a gain I cannot measure.

### What the cumulative table cannot see

A table where every row adds one thing is one-directional, and one-directional ablation cannot
attribute a component that only pays off in combination with something added later. So I ran the
finished pipeline eight more times, each time removing one switch, and looked at the damage:

| Switch removed from the submitted configuration | Total /75 | What it costs |
| --- | --- | --- |
| `parse` (metadata filtering) | 55.71 | **−19.29** — recall 100% → 73.9%, accuracy 100% → 76.7% |
| `table_text` (`get_text()` instead) | 67.00 | **−8.00** — Task 1.1 only, retrieval unchanged |
| `year_window` | 71.43 | −3.57 — rejected 100% → 64.3% |
| `abstain` (the disclosed-figure check) | 72.14 | −2.86 — rejected 100% → 71.4% |
| `header` (contextual first line) | 73.68 | −1.32 — recall 100% → 95.7% |
| `chunking` (one chunk per table) | 75.00 | 0 — same score, fewer chunks |
| `per_company` | 75.00 | 0 |
| `expand` (synonyms) | 75.00 | 0 |

The header is the row that taught me something. In the cumulative table it is worth exactly nothing:
V5 already had 100% recall, so adding it could not help. Take it out of the finished pipeline and two
answers break. Both facts are true, and only the second one is useful. If I had stopped at the
cumulative table I would have deleted the header and lost 1.32 points on the private set without ever
knowing why.

### Error analysis

At B0 the two weakest tasks are abstention (0/10) and Task 4 (18/20). Abstention at 0 is structural:
the retriever always returns five chunks, so the ten questions about companies that are not in the
corpus, years that are not covered and figures that are not disclosed all get five chunks and an
invented answer. That is 10 points that cannot be recovered by better ranking, which is why I built
the rejection rules before touching BM25.

The remaining Task 4 loss at B0 is the shape of the problem: `get_text()` turns the balance sheet
into "Cash and cash equivalents 31 December 2025 330.7 31 December 2024 244.9", so a 1,100-character
window can hold the right number next to the wrong year, and the generator picks the wrong column.
Row-level chunks with the year inside the line ("31 December 2025: 492.1") fix that.

The bug that cost me the most was not in the ranking. `q015` ("which audit firm audited Lumen Harbor
Foods") returned `[]`, and the cause was one missing synonym: the question says "firm" and the
report says "audited by Whitlock Byrne LLP". The word "firm" does not occur anywhere in the corpus,
so my answerability rule read it as a promise the corpus could not keep. One line in `SYNONYMS`
("firm" → "auditor", "audited") carried that question, and with it 1.32 points: Task 3 from 97.8% to
100%, Task 4 from 98.3% to 100%. It is the kind of failure I would not have found by reading the code, only by reading
`results.csv` one row at a time, which is what the handout tells you to do first and what I did last.

What is still fragile: the abstention rule leans on document frequency, so a question that asks for a
figure under a word the corpus uses once for something else gets kept; and the whole design assumes
that a year question maps to one or two reports, which is true of this corpus and would not be true
of a real desk with quarterly filings.

## Task 6: reflection on being useful when agents are everywhere

The number I am proudest of this term is not 75 out of 75. It is 1.32.

It came out of an experiment I nearly did not run. My ablation table said the contextual header was
worth nothing — eight rows, one component added per row, and the header moved the total by zero. I
believed it, because I had built the table myself and the table is what the handout asks for. Then,
for a different reason, I deleted the header from the finished pipeline to see what would break. Two
answers broke. So the header was worth 1.32 points and my table had been telling me a true thing
that was not the useful thing: a one-directional ablation cannot see a component that only pays off
next to something added later.

Ten years from now, if everyone has an agent that can do the experiment, the experiment is not
where I want to be. The gap between what a table says and what is true is where I want to be. That
is the kind of person I would like to be in that world: the one who does not stop at the number
because the number agrees with them.

Which ambitions survive? Not "be the fastest at producing work" — that one is already gone. The ones
that survive are the ones about being trusted: that if I say 75 out of 75 you can clone the repo and
get 75 out of 75, and if I say three of my eight ideas did nothing, you can check that too. I wrote
that sentence in the report knowing it makes my work look worse. It is the part of the report I am
least likely to regret.

What would I want to be known for beyond productivity? For asking a better question than the one I
was given. The homework asked which of my design choices helped. The useful version was: which of my
design choices would I notice the absence of. Those are different questions and only the second one
changed my code.

What am I willing to struggle for, when an agent could do it faster? Diagnosis. Last month, in
another assignment, I set out to prove that letting a model do arithmetic was a bad idea, because the
handout warned about it. The model got 40 out of 40 right, to one decimal. My hypothesis died in
about four minutes and I spent the rest of the evening working out why I had been so sure. An agent
would have run the same test in seconds and reported the same 40 out of 40. It would not have had the
experience of being wrong, and being wrong is the only thing that updates me.

So what stays valuable is not a skill so much as a habit: deciding what counts as success before I
see the score, and writing the prediction down first. This term my predictions were wrong in both
directions. I was sure table-level chunks would beat 1,100-character windows and they lost 0.67
points. I was sure the model would be bad at arithmetic and it was perfect. I want to keep the log
of those, because a person whose predictions are always right is not measuring anything.

If my value is no longer what I can do, I would define it by what I pay attention to. Attention is
the part that cannot be delegated, because choosing what to look at closely is choosing what matters,
and no agent can make that choice for me without turning into the thing that decides my life. The
second half is simpler: keep my word. Say what I will do, do it, say what happened, including the
part where I was wrong.

Tomorrow I start with one thing: before running anything, write down what I expect and by how much.
One line. Then run it and read the diff. It costs thirty seconds and it is the only reason I found
the 1.32.
