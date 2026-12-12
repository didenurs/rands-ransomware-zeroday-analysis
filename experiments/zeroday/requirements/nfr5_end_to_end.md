# NFR5 end-to-end response time

200 random test reports (exe_vrw, seed 0), one at a time, CPU only, 4 threads.
Model loading once at start-up: 0.57 s (cached by the web app).

| Step | Median ms | 95th pct ms | Max ms |
|---|---|---|---|
| Read JSON, tokens, model input | 10.1 | 60.5 | 90.6 |
| Prototype score + 16-category explanation | 8.6 | 12.4 | 16.3 |
| TF-IDF + LinearSVM + ensemble | 3.7 | 10.2 | 14.3 |
| **End to end** | 26.0 | 86.2 | 121.3 |

- Reports analysed within 1 s: 100.0%
- Report size (KB): {'median': 25.3, 'p95': 195.9, 'max': 285.9}; events per report: {'median': 347.0, 'p95': 2204.7, 'max': 3410.0}
- Live scores vs saved experiment scores, max abs difference: {'prototype_logit': 2.86102294921875e-06, 'linearsvm': 0.0}