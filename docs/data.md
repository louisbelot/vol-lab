# Data

Market data goes into `data/` (gitignored). `chains.fetch_cboe` downloads from
`cdn-api.cboe.com` (no key; quotes are delayed about 15 minutes) and keeps every
snapshot under its quote time. `rates.bill_curve` downloads the Treasury's daily
bill-rate CSV for the year. `history.fetch_history` downloads CBOE's daily close
history for an index (SPX from 1975, VIX from 1990) and caches it for 12 hours.
`realized.fetch_bars` downloads daily open, high, low and close from Yahoo's chart API
(no key) into `data/yahoo` and drops the bar of a session that is still open.
`history.fetch_dividends` takes ten years of ex-dates and amounts from the same API.
`correlation.fetch_holdings` caches State Street's daily SPY holdings file in
`data/ssga`, and `earnings.announcements` caches SEC submissions in `data/sec` (it needs
`SEC_USER_AGENT` set to a name and email, as SEC asks of automated clients). COR3M comes
through `history.fetch_history`. `fetch_cboe("_SPX")` and `fetch_cboe("_VIX")` cache the index option chains (the SPX
one is about 14 MB), and `vixopt.settlements` caches CFE's daily settlement CSV. Tests use small trimmed copies in `tests/data/` and
never touch the network.

---

[All write-ups](README.md)
