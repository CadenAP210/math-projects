# Data sources

`prices.csv` has daily adjusted closes (split and dividend adjusted) for 31 US-listed ETFs and stocks, from Yahoo
Finance's public chart endpoint, downloaded on 27 November 2026 by `scripts/fetch_data.py`. Only days on which
all 31 traded are kept: 4,940 days from 11 April 2007 to 25 November 2026. The tickers and their short names
are in `tickers.json`.

`dtb3.csv` is the 3-month Treasury bill secondary market rate (series DTB3) from FRED, Federal Reserve Bank of
St. Louis, downloaded the same day. It is the risk-free rate for excess returns and Sharpe ratios.

Yahoo's data is provided for personal, non-commercial use. It is here so the project's numbers can be
reproduced; refetch it with `python3 scripts/fetch_data.py` rather than redistributing it. FRED data is public.
