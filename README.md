# jess_speeches

Speech scraping and analysis pipeline. Scrapes speech text and performs keyword extraction and analysis.

## Setup

```
pixi install
```

## Usage

```
pixi run scrape       # scrape speech text
pixi run analyze      # run analysis and generate report
```

## Data

| Item | Location |
|------|----------|
| Raw speeches | `mw7680gb:/home/gjbott/github/gregbott/1_Projects/jess_speeches/data/speeches_raw.json` |
| Processed speeches | `mw7680gb:/home/gjbott/github/gregbott/1_Projects/jess_speeches/data/speeches.parquet` |
| HTML report | `mw7680gb:/home/gjbott/github/gregbott/1_Projects/jess_speeches/data/report.html` |
