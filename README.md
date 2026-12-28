# Python-Practice
My Python coding projects and practice exercises
# Ret-TS: Retentive Time Series for Elastic Optical Networks

PyTorch implementation of **Ret-TS**, a retentive network (RetNet) model for traffic prediction in elastic optical networks (EONs), with a spectrum reservation simulation driven by its forecasts.

Paper: F. Khosravi and M. Shadaram, "Retentive Time Series: A Scalable Machine Learning Model for Traffic Prediction in Elastic Optical Networks," *IEEE Access*, vol. 13, 2025. [doi:10.1109/ACCESS.2025.3585076](https://doi.org/10.1109/ACCESS.2025.3585076)



![One week of day-ahead forecasts for three demands](results/forecast.png)

## Features

- Multi-head retention with a separate decay rate for each head
- Three equivalent modes: parallel, recurrent and hybrid (chunkwise)
- Patching, instance normalization, trainable time-mixing and a SiLU output gate
- Baselines: GRU, same hour yesterday, same hour last week
- EON simulation on NSFNET (14 nodes, 22 links): k-shortest paths, distance-based modulation and first-fit spectrum allocation

## Quick start

```bash
pip install -r requirements.txt

python ret_ts_eon.py --test    # check the model and the spectrum allocator
python ret_ts_eon.py           # train and evaluate on synthetic traffic
```

The full run takes about 12 minutes on a two-core CPU. It writes `ret_ts.pt`, `forecast_metrics.csv`, `eon_metrics.csv` and `forecast.png` to the current folder.

Tested with Python 3.13, PyTorch 2.16, NumPy 2.5, pandas 3.0, NetworkX 3.7 and Matplotlib 3.11.

## Use your own data

```bash
python ret_ts_eon.py --csv traffic.csv
```

Each row is a time step and each column is one demand in Gbps:

```
0-5,1-9,3-12
412.0,230.5,98.1
405.3,241.2,101.7
```

Column names are `source-destination`, using node numbers 0 to 13. With other names, forecasting still runs and the EON simulation is skipped. The defaults assume hourly data; for other sampling rates, set `--season` (samples per day), `--lookback` and `--horizon`.

## Main options

| Option | Default | Meaning |
|---|---|---|
| `--lookback` | 168 | Input length in time steps |
| `--horizon` | 24 | Forecast length in time steps |
| `--chunk` | 0 | 0 = parallel mode, n = hybrid mode with chunks of n patches |
| `--epochs` | 10 | Maximum training epochs |
| `--slots` | 320 | 12.5 GHz frequency slots per link |
| `--margin` | 0.10 | Safety margin added to forecasts when reserving spectrum |

## Results on synthetic traffic

One run with default settings (40 demands, 150 days of hourly data, seed 0). The baselines were not tuned.

**Forecast accuracy, next 24 hours**

| Method | MSE | MAE | MAE (Gbps) | MAPE |
|---|---|---|---|---|
| **Ret-TS** | **0.109** | **0.230** | **26.6** | **6.1%** |
| GRU | 0.216 | 0.346 | 39.8 | 9.0% |
| Same hour last week | 0.209 | 0.327 | 37.8 | 8.7% |
| Same hour yesterday | 0.390 | 0.448 | 51.5 | 11.6% |

MSE and MAE are computed on standardized traffic.

**Spectrum reservation**

| Reserve by | Unserved traffic | Blocked demands | Spectrum used |
|---|---|---|---|
| Training peak (static) | 20.6% | 27.5% | 45.8% |
| Ret-TS | 4.5% | 4.0% | 35.3% |
| GRU | 4.4% | 3.7% | 35.4% |
| Same hour last week | 4.8% | 3.8% | 35.2% |
| Same hour yesterday | 5.7% | 3.9% | 35.3% |
| Perfect forecast | 2.2% | 2.2% | 32.9% |

In this setup, the better forecasts did not reduce unserved traffic compared with the GRU.

## Citation

```bibtex
@article{khosravi2025retts,
  author  = {Khosravi, Faranak and Shadaram, Mehdi},
  title   = {Retentive Time Series: A Scalable Machine Learning Model for Traffic Prediction in Elastic Optical Networks},
  journal = {IEEE Access},
  volume  = {13},
  year    = {2025},
  doi     = {10.1109/ACCESS.2025.3585076}
}
```
