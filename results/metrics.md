| Method | Accuracy | ECE | Mean entropy (ID) | Mean entropy (OOD) |
|---|---|---|---|---|
| Baseline softmax | 0.9904 | 0.0024 | 0.028 | 1.129 |
| Temperature scaling | 0.9904 | 0.0017 | 0.033 | 1.205 |
| MC Dropout | 0.9908 | 0.0102 | 0.067 | 1.325 |
| Deep ensemble | 0.9933 | 0.0052 | 0.037 | 1.298 |

### Conformal prediction

- Target coverage: 90%
- Empirical coverage: **0.905**
- Average set size: **0.906**
- Threshold q̂ = 0.0072 (n_calib = 5000)
