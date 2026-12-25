<p><img src=".github/readme/banner.svg" width="100%" alt="Query anomaly detector, with a cloud of dots, a few of them standing apart"></p>

Given 12,613 search queries and no labels, which ones look dangerous? This sorts them into groups by what they say, finds the group where the worrying ones gather, and flags it.

[How it works](#how-it-works) &nbsp; [Open the notebooks](#open-the-notebooks) &nbsp; [What it gets wrong](#what-it-cant-do-yet)

**July 2025: finished experiment**, in two notebooks.

## How it works

<p><img src=".github/readme/how.svg" width="100%" alt="12,613 queries were cleaned and turned into numbers. 668 contain a word from the danger list. 519 sit in the group most of those fell into. 900 are flagged once close neighbours are added"></p>

1. **Clean the text.** Lowercase, no punctuation, no filler words.
2. **Turn it into numbers.** Each query becomes a row that says how much each of 3,549 words matters in it. Words from a hand-picked danger list count three times as much.
3. **Shrink it** from 3,549 columns to 100, keeping as much of the difference between queries as possible.
4. **Group it.** The queries are sorted into 20 groups of similar ones.
5. **Flag it.** The group holding most of the danger words is flagged, plus the five closest neighbours of every query that has one.

The word weighting, the shrinking (PCA) and the grouping (K-Means) are written by hand with NumPy, not called from a library.

The queries come from two public sets: 1,404 Russian ones that the first notebook translates to English, and the English ones in [search-query-json](https://huggingface.co/datasets/togoron/search-query-json).

## Open the notebooks

| Notebook | What it does |
|---|---|
| [`PreProcessingFODS.ipynb`](PreProcessingFODS.ipynb) | Downloads and translates the queries, and saves one file |
| [`Anomaly_Query_Detector.ipynb`](Anomaly_Query_Detector.ipynb) | Everything in the five steps above, with the output of each |

Both open on GitHub with their results showing, or in Colab from the button at the top of each.

The second one reads a file called `query_data_corrected.csv`, which **isn't in the repo**. You can make `query_data.csv` with the first notebook and point the second at it. It'll run up to the last cell, which needs a column only the missing file has.

## What it can't do yet

- **Ignore the 97% accuracy in the last cell.** The labels it's checked against came from an earlier run of the same model, so it's mostly agreeing with itself. Nobody has labelled these queries by hand, so I can't tell you how often it's right.
- It depends on the danger list. A worrying query that avoids those words, and doesn't sit near one that uses them, gets through.
- A harmless question like "how to kill weeds" shares a word with a real threat, so expect some of those among the 900.

MIT licence, see [`LICENSE`](LICENSE).

---

More by dhruv: [Bias in loan models](https://github.com/DhruvJ2k4/Bias_Detection_Mitigation-ResearchPaper) is about models that look fair and aren't, and [KnowledgeGraph-RAG](https://github.com/DhruvJ2k4/KnowledgeGraph-RAG) answers questions about your PDFs.
