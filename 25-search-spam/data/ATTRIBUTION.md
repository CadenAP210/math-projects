# Data sources

`scripts/fetch_data.py` downloads every file here. The raw downloads go to `data/raw/`, which git ignores.

- `cranfield.txt.gz`, `cranfield_queries.txt.gz`, `cranfield_qrels.txt.gz`: the Cranfield 1400 collection
  (C. Cleverdon, Cranfield College of Aeronautics, 1967), from
  http://ir.dcs.gla.ac.uk/resources/test_collections/cran/. Relevance codes 1 to 4 become gains 4 to 1. Each
  query's one pair coded −1 marks the paper whose author wrote the question, so it isn't a relevance judgement
  and is left out.
- `scifact_*.gz`: SciFact (D. Wadden et al., EMNLP 2020; CC BY-NC 2.0) in the BEIR packaging (N. Thakur et al.,
  2021), from https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip.
- `sms_spam.tsv.gz`: SMS Spam Collection v.1 (T. A. Almeida, J. M. Gómez Hidalgo and A. Yamakami, 2011), from
  the UCI Machine Learning Repository, https://archive.ics.uci.edu/dataset/228/sms+spam+collection
  (CC BY 4.0).
- `../tests/porter_voc.txt.gz` and `porter_output.txt.gz`: Martin Porter's stemmer test vocabulary, from
  https://tartarus.org/martin/PorterStemmer/.
- `web/`: derived files written by `scripts/analyze.py` (metrics, and the int8 LSA vectors).
