# Result Format

Search results are written to `./results/`. File names follow

```
./{dataset}_{algorithm}_{parameters}_{mode}.log
```

where `{mode}` is the DCO variant:

| mode | name      | DCO method                                     |
|------|-----------|------------------------------------------------|
| 0    | AKNN      | FDScanning (full-dimension scan, no early stop)|
| 1    | AKNN++    | ADSampling                                     |
| 2    | AKNN+     | ADSampling + post-checking                     |
| 3    | AKNN**    | DADE (PCA-based)                               |
| 4    | AKNN\*    | DADE \*                                        |
| 6    | OTDE      | OT-based orthogonal projection  |

Each line of a log file contains four numbers:

1. search parameter (`Nef` for HNSW, `Nprobe` for IVF)
2. recall (%)
3. average running time per query (μs)
4. total evaluated dimensionality

