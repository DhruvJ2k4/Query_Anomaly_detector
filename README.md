# A map of 12,613 search queries

<a href="https://dhruvj2k4.github.io/sketches/queries/"><img align="right" width="172" src=".github/readme/queries.png" alt="A ticket for the 12,613-query dataset"></a>

I implemented word weighting, PCA and K-means in NumPy to explore how search queries cluster. The output is a review queue. A flag alone cannot establish intent.

**[Pick a query and find its five nearest neighbors](https://dhruvj2k4.github.io/sketches/queries/)** in a synthetic two-dimensional example. The full notebook uses 100 dimensions after PCA.

<br clear="right">

![12,613 queries, 668 keyword matches, 519 in the selected group and 900 candidates after neighbor expansion](.github/readme/how.svg)

## From raw queries to a review queue

1. **Clean the text.** Lowercase, no punctuation, no filler words.
2. **Turn it into numbers.** Each query becomes a row that says how much each of 3,549 words matters in it. Words from a hand-picked danger list count three times as much.
3. **Shrink it** from 3,549 columns to 100, keeping as much of the difference between queries as possible.
4. **Group it.** The queries are sorted into 20 groups of similar ones.
5. **Flag it.** The group holding most of the danger words is flagged, plus the five closest neighbours of every query that has one.

The queries come from two public sets: 1,404 Russian ones that the first notebook translates to English, and the English ones in [search-query-json](https://huggingface.co/datasets/togoron/search-query-json).

## Open the notebooks

| Notebook | What it does |
|---|---|
| [`PreProcessingFODS.ipynb`](PreProcessingFODS.ipynb) | Downloads and translates the queries, and saves one file |
| [`Anomaly_Query_Detector.ipynb`](Anomaly_Query_Detector.ipynb) | Everything in the five steps above, with the output of each |

Both open on GitHub with their results showing, or in Colab from the button at the top of each.

## Reproduction and evaluation

The preprocessing notebook writes `query_data.csv`. The analysis notebook references `query_data_corrected.csv`, which is absent. Point its input at the generated CSV for feature exploration. The final comparison requires the extra `Anomaly` column from the corrected file.

The saved output compares flags against that column. Its provenance is undocumented, and a separate illustrative chart uses hard-coded totals. Neither establishes independently validated detection accuracy. A stronger test would use a held-out, independently labeled set and report precision and recall for the flagged class.

MIT licence, see [LICENSE](LICENSE).
