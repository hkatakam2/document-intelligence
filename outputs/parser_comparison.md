# Parser Trade-off Comparison: `docling` vs. `gemini-pdf`

- **Run A:** `20261210T225820Z-a9b1b9` (`parser=docling`, `model=gemini-4-hydrogen`, docs=`20/20`)
- **Run B:** `20261210T230452Z-27dad0` (`parser=gemini-pdf`, `model=gemini-4-hydrogen`, docs=`18/20`)

## Overall Comparison

| Metric | docling (20261210T225820Z-a9b1b9) | gemini-pdf (20261210T230452Z-27dad0) | Δ (B - A) |
|---|---:|---:|---:|
| Valid / Total Docs | 20/20 | 18/20 | - |
| Micro Precision | 0.875 | 0.868 | -0.007 |
| Micro Recall | 0.772 | 0.676 | -0.096 |
| Micro F1 | 0.820 | 0.760 | -0.060 |
| Avg Span F1 | 0.797 | 0.791 | -0.006 |
| Avg Parse Latency (s) | 6.920 | 0.005 | -6.915s |
| Avg Extract Latency (s) | 12.289 | 12.534 | +0.245s |
| Avg Total Latency / Doc (s) | 19.210 | 12.539 | -6.671s |
| Total Input Tokens | 304,424 | 645,891 | +341,467 |
| Total Output Tokens | 13,686 | 13,538 | -148 |
| Total Cost (USD) | $0.000000 | $0.000000 | 0.000000 |

## Comparison by Document Bucket

| Bucket | Docs (A/B) | F1 (docling) | F1 (gemini-pdf) | Δ F1 | Avg Total s (docling) | Avg Total s (gemini-pdf) | Cost (docling) | Cost (gemini-pdf) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `short_digital` | 5/5 | 0.815 | 0.815 | 0.000 | 10.66 | 9.20 | $0.000000 | $0.000000 |
| `medium_digital` | 9/9 | 0.807 | 0.653 | -0.155 | 15.86 | 13.33 | $0.000000 | $0.000000 |
| `long_digital` | 6/6 | 0.839 | 0.839 | 0.000 | 31.35 | 14.40 | $0.000000 | $0.000000 |

## Comparison by Field Type

| Field Type | P (docling) | P (gemini-pdf) | R (docling) | R (gemini-pdf) | F1 (docling) | F1 (gemini-pdf) | Δ F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| date | 0.698 | 0.676 | 0.652 | 0.543 | 0.674 | 0.602 | -0.072 |
| entity | 1.000 | 1.000 | 1.000 | 0.886 | 1.000 | 0.939 | -0.061 |
| clause | 0.952 | 0.947 | 0.727 | 0.654 | 0.825 | 0.774 | -0.051 |

## Comparison by Field

| Field | Type | F1 (docling) | F1 (gemini-pdf) | Δ F1 |
|---|---|---:|---:|---:|
| `agreement_date` | date | 0.970 | 0.903 | -0.067 |
| `effective_date` | date | 0.963 | 0.880 | -0.083 |
| `expiration_date` | date | 0.069 | 0.000 | -0.069 |
| `parties` | entity | 1.000 | 0.944 | -0.056 |
| `governing_law` | entity | 1.000 | 0.933 | -0.067 |
| `renewal_term` | clause | 1.000 | 0.923 | -0.077 |
| `non_compete` | clause | 0.667 | 0.667 | 0.000 |
| `cap_on_liability` | clause | 0.571 | 0.571 | 0.000 |
| `uncapped_liability` | clause | 0.963 | 0.880 | -0.083 |
