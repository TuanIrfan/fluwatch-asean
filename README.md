# FluWatch ASEAN: influenza outbreak early warning (UN SDG 3)

**Live dashboard:** https://fluwatch-asean.streamlit.app

BIT34503 Data Science Project, Group 8, UTHM. Theme: *From Data to Decision*.

FluWatch ASEAN predicts whether influenza positivity will cross each country's epidemic threshold **two weeks ahead**, for Malaysia, Singapore, Thailand, Indonesia and the Philippines (2010–2025), and turns that risk into Green / Amber / Red alerts with recommended actions.

## Data
| Dataset | Source | Granularity |
|---|---|---|
| WHO FluNet (influenza lab surveillance) | https://www.who.int/tools/flunet | weekly, national |
| Open-Meteo Historical Weather | https://open-meteo.com/en/docs/historical-weather-api | daily, capital city |

Joined on **country (ISO2) + ISO year + ISO week**.

## Results (unseen test years 2022–2025)
- Random Forest ROC-AUC **0.93**, recall 88.5%, precision 51.7%
- Outbreak followed 1.7% of Green, 20.8% of Amber and 67.9% of Red alert weeks
- Climate adds little beyond recent flu trends (ablation: flu history only 0.945, climate + season only 0.567)

## Repository
| Path | What it is |
|---|---|
| `notebooks/` | Google Colab notebooks: 01 acquisition, 02 cleaning, 03 EDA, 04 modelling |
| `data/raw/` | Raw downloads (never edited by hand) |
| `data/processed/` | Weekly FluNet and coverage outputs |
| `app.py` | Streamlit dashboard (rebuilds the dataset and trains the model at start-up) |
| `run_local.sh` | Run the dashboard on your own computer |
| `Dockerfile` | Container image for reproducible deployment |

## Run it locally
```bash
bash run_local.sh
```
