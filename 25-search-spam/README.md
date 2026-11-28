# The needle sort: a search engine and a spam filter

This is a search engine and a text-message spam filter, both written from the formulas up in Python with
NumPy. The page `web/index.html` runs all of it in the browser through Pyodide. It builds the index, runs the
searches and trains both filters in the tab.

```
python3 scripts/fetch_data.py     # downloads the three datasets and repacks them into data/
python3 scripts/analyze.py        # every number below → results/metrics.json, results/analyze.log
python3 -m pytest tests           # 35 tests
python3 ../serve.py               # then open http://127.0.0.1:8765/25-search-spam/web/
```

## Turning text into an index

`sift/porter.py` is Porter's 1980 suffix-stripping stemmer. It returns the published answer for all 23,531 words
in Porter's own test vocabulary. It follows his reference code rather than the paper, since the vocabulary was
made with the code: "-bli" goes to "-ble" and there is an extra "-logi" rule. `sift/text.py` lower-cases text,
splits it, drops stop words and stems what's left.

`sift/index.py` keeps an inverted index in compressed-row form. For each stem it holds the sorted list of
documents containing it and the counts. Scoring works one term at a time, so a query only reads the postings of
its own words.

| | Cranfield | SciFact |
|---|---:|---:|
| documents | 1,400 aeronautics abstracts (1960s) | 5,183 biomedical abstracts |
| stems | 4,677 | 26,045 |
| postings | 83,563 | 447,213 |
| judged queries | 225, graded relevance 1 to 4 | 300 test claims (809 more for tuning), binary |
| build time | 0.07 s | 0.39 s |

## TF-IDF against BM25

TF-IDF is SMART "ltc" on both sides. Each term weighs (1 + ln tf) · ln(N/df), both vectors are scaled to unit
length, and the score is their cosine. BM25 is the Robertson–Zaragoza form with Lucene's idf,
ln(1 + (N − df + 0.5)/(df + 0.5)). Tests check both against dense brute-force versions of the formulas to 1e-12.

The measure is nDCG@10 with gain 2^rel − 1, which matches scikit-learn's `ndcg_score` in the tests.
Significance comes from a paired randomization test: flip the sign of each query's difference at random,
20,000 times. Parameters were tuned only on tuning queries. For SciFact those are its 809 train claims. Cranfield
has no split, so the odd-numbered queries tune and the even-numbered ones are held out.

**Cranfield** (all 225 queries; last column the 112 held-out ones)

| ranking | nDCG@10 | nDCG@5 | MAP | recall@100 | held out |
|---|---:|---:|---:|---:|---:|
| TF-IDF | 0.338 | 0.302 | 0.282 | 0.739 | 0.351 |
| BM25, k1 1.2, b 0.75 | 0.357 | 0.317 | 0.300 | 0.748 | 0.358 |
| BM25, tuned (k1 2.0, b 0.75) | 0.363 | 0.322 | 0.306 | 0.757 | 0.364 |
| LSA alone, k = 150 | 0.396 | 0.344 | 0.347 | 0.818 | 0.399 |
| BM25 + LSA, weight 0.7 | **0.402** | **0.357** | **0.350** | 0.800 | 0.397 |

**SciFact** (300 test claims)

| ranking | nDCG@10 | nDCG@5 | MAP | recall@100 |
|---|---:|---:|---:|---:|
| TF-IDF | 0.645 | 0.614 | 0.589 | 0.928 |
| BM25, k1 1.2, b 0.75 | 0.678 | 0.652 | 0.634 | 0.923 |
| BM25, tuned (k1 1.2, b 0.5) | 0.674 | 0.654 | 0.631 | 0.923 |
| LSA alone, k = 100 | 0.410 | 0.381 | 0.364 | 0.868 |
| BM25 + LSA, weight 0.2 | **0.693** | **0.668** | **0.652** | 0.919 |

What the tables say:

- BM25 beats TF-IDF on both collections: p = 0.037 over all 225 Cranfield queries (117 wins, 69 losses) and
  p = 0.002 on SciFact (65 wins, 36 losses). On Cranfield's 112 held-out queries alone the gap isn't
  significant (p = 0.53).
- My default BM25 gets 0.678 on SciFact. The BEIR paper reports 0.665, and Anserini's flat index gets 0.672,
  so the implementation behaves like the standard ones.
- Tuning k1 and b barely matters. The nDCG surface is flat near its top, and the tuned setting isn't
  significantly better than 1.2/0.75 on held-out queries (p = 0.13 Cranfield, 0.32 SciFact).

## Latent semantic analysis (the stretch goal)

`sift/lsa.py` takes the truncated SVD of the terms × documents matrix of unit ltc vectors. Queries and documents
are compared by the cosine of their projections onto the top k left singular vectors.

The SVD is my own Golub–Kahan–Lanczos bidiagonalization with full reorthogonalisation, using only sparse
products A·x and Aᵀ·y. One detail took a wrong turn first. The residual ‖Av − σu‖ is exactly zero by
construction, so it proves nothing. The real check is ‖Aᵀu − σv‖ = β_j |e_jᵀ ũ|, which costs nothing to
evaluate, and the iteration runs until it falls below 1e-10 σ₁ for all k triplets. TF-IDF matrices have
nearly flat spectra (σ₁ = 7.99, σ₃₀₀ = 1.17 on Cranfield), so 300 triplets took 760 steps on Cranfield and
960 on SciFact. The singular values match `scipy.sparse.linalg.svds` to a relative 5e-15, and the vectors are
orthonormal to 3e-15. A dense SVD of the SciFact matrix would need over 1 GB.

- On Cranfield, LSA alone beats BM25 (0.396 against 0.357, p = 0.0006), and blending adds little beyond that.
  Blending lifts 108 relevant papers into the top ten from outside BM25's and pushes 37 out. In one case a
  paper sharing one stem of the query's five went from BM25 rank 43 to 10. Cranfield is small and narrow, which
  suits LSA.
- On SciFact, LSA alone is poor (0.410). Its 26,000 stems don't fold into 100 to 300 directions. A light blend
  still helps, 0.693 against 0.674 for tuned BM25 (p = 0.0001), winning on 38 claims and losing on 8.
- The neighbours look right: obes → fat, lean, adipos, viscer, adipokin, leptin; malaria → falciparum,
  plasmodium, vivax, artemisinin; heat → transfer, temperatur, rate, conduct, flux, nusselt.

The page ships the LSA vectors precomputed as int8 with one scale per row (max error 0.003), because the SVD
takes 2 to 19 s natively and much longer in the browser.

## The spam filter

The SMS Spam Collection has 5,574 messages, 747 of them spam. `sift/text.py` turns phone numbers, five-digit
shortcodes, money amounts, web addresses and capitalised words into placeholder tokens such as `<phone>`.
Stop words are kept, because "you" and "your" are spam words. This tokenizer beats plain words for Naive Bayes
in cross-validation.

- **Naive Bayes** (`sift/classify.py`): multinomial, in log space, Laplace smoothing α = 1. It matches
  scikit-learn's `MultinomialNB` to 1e-13 in the tests.
- **Logistic regression**: average log loss + (λ/2)‖w‖² with λ = 1e-5. It uses features log(1 + count) scaled
  to unit length, and Nesterov's accelerated gradient. The step is 1/L, with L = ‖X‖²/(4n) + λ found by power
  iteration, and momentum restarts when the objective goes up. The gradient is checked to 1e-12 against my
  autodiff engine from project 01. It also reaches a tighter optimum than scikit-learn's lbfgs (gradient norm
  1e-11 against 8e-9), and the test bounds the gap between them by strong convexity, ‖w − w*‖ ≤ ‖∇f‖/λ.

| 10-fold stratified CV | ROC AUC | average precision | F1 at 50% |
|---|---:|---:|---:|
| Naive Bayes | 0.9831 ± 0.0126 | 0.974 | 0.950 |
| logistic regression | **0.9949 ± 0.0044** | **0.986** | **0.965** |

Logistic regression wins in all 10 folds (sign-flip p = 0.002). On a fixed held-out fifth (1,114 messages,
149 spam), at the 50% threshold:

| | caught | missed | real flagged | delivered | precision | recall |
|---|---:|---:|---:|---:|---:|---:|
| Naive Bayes | 141 | 8 | 13 | 952 | 0.916 | 0.946 |
| logistic regression | 138 | 11 | **0** | 965 | **1.000** | 0.926 |

Naive Bayes is badly overconfident. It gives 53% of held-out messages odds beyond a million to one, and
logistic regression gives none. Its independence assumption counts every correlated word ("claim", "prize",
"txt", "<shortcode>") as fresh evidence.

Most spam-indicating tokens:

- **Naive Bayes:** `<shortcode>`, `<phone>`, claim, prize, tone, award, guarante, ppm, cs, pobox.
- **Logistic regression:** `<phone>`, `<url>`, `<shortcode>`, `<money>`, text, `<num>`, repli, txt, free, `<caps>`.

Naive Bayes favours words that almost never appear outside spam. Logistic regression spreads credit across
correlated words and leans on the pattern tokens.

## The page

The search box ranks either collection by TF-IDF, BM25 or BM25 + LSA, with live k1 and b sliders. Picking one
of the judged queries shows its relevant papers and nDCG@10. The message box shows both spam probabilities and
every token's exact share of the log odds. There's also a threshold slider over the held-out messages, the
ROC and precision-recall curves, and the mistakes. In headless Chrome the page has Python ready in about 2 s and
the first results at about 2.3 s, and both filters are trained by about 6 s.

## Sources

- Cranfield collection (Cleverdon 1967), the University of Glasgow IR group's copy.
- SciFact (Wadden et al., 2020, "Fact or Fiction: Verifying Scientific Claims"), in the BEIR packaging (Thakur
  et al., 2021).
- SMS Spam Collection v.1 (Almeida, Gómez Hidalgo and Yamakami, 2011), UCI Machine Learning Repository.
- M. F. Porter, "An algorithm for suffix stripping", Program 14(3), 1980, and his test vocabulary at
  tartarus.org/martin/PorterStemmer.
- S. Robertson and H. Zaragoza, "The Probabilistic Relevance Framework: BM25 and Beyond", 2009.
- S. Deerwester et al., "Indexing by Latent Semantic Analysis", 1990.
- M. Smucker, J. Allan and B. Carterette, "A Comparison of Statistical Significance Tests for Information
  Retrieval Evaluation", 2007.
- B. O'Donoghue and E. Candès, "Adaptive Restart for Accelerated Gradient Schemes", 2015.

More detail on each dataset is in `data/ATTRIBUTION.md`.
