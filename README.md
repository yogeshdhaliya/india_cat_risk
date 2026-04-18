# 🌊 India Catastrophe Risk Dashboard

**Quantitative analysis of natural disaster losses across India using stochastic CAT modelling.**

> Built by **Yogesh Dhaliya** | Risk Analyst | [yogeshdhaliyaa@gmail.com](mailto:yogeshdhaliyaa@gmail.com) | [LinkedIn](https://linkedin.com/in/yogeshdhaliya) | [GitHub](https://github.com/yogeshdhaliya)

---

## 📋 Project Overview

This project applies professional-grade catastrophe (CAT) modelling methodology — the same techniques used at Swiss Re, Munich Re, Aon, and Verisk — to analyse natural disaster risk across 20 Indian states over a 25-year period (2000–2024).

**Key outputs:**
- OEP & AEP Exceedance Probability (EP) curves by peril
- Return period loss estimates (1-in-50, 1-in-100, 1-in-250, 1-in-500 years)
- Average Annual Loss (AAL) by peril and state — the pure risk premium
- Interactive India choropleth + bubble risk map
- Year-over-year trend analysis with seasonality decomposition

---

## 🛠️ Tech Stack

| Layer | Tools |
|-------|-------|
| Data Processing | Python, Pandas, NumPy |
| Statistical Modelling | SciPy (lognormal severity, Poisson frequency) |
| Visualisation | Plotly (interactive charts + maps) |
| Notebook | Jupyter Notebook (nbformat) |
| Web App | Streamlit |

---

## 📁 Project Structure

```
india_cat_risk/
│
├── data/
│   ├── generate_data.py          # Synthetic data generator
│   ├── historical_events.csv     # 1,372 historical events (2000–2024)
│   └── stochastic_catalog.csv    # 526K events across 10,000 sim-years
│
├── notebooks/
│   ├── build_notebook.py         # Notebook builder script
│   └── india_cat_risk_analysis.ipynb  # Full analysis notebook
│
├── assets/
│   ├── make_geojson.py           # GeoJSON builder
│   └── india_states.geojson      # India states polygons
│
├── app.py                        # Streamlit application
├── requirements.txt
└── README.md
```

---

## 🚀 Quick Start

### 1. Clone & Install
```bash
git clone https://github.com/yogeshdhaliya/india-cat-risk-dashboard
cd india_cat_risk
pip install -r requirements.txt
```

### 2. Generate Data
```bash
python data/generate_data.py
python assets/make_geojson.py
```

### 3. Run Streamlit App
```bash
streamlit run app.py
```

### 4. Run Jupyter Notebook
```bash
python notebooks/build_notebook.py
jupyter notebook notebooks/india_cat_risk_analysis.ipynb
```

---

## 📊 Methodology

### Data Generation
- **Historical catalogue (2000–2024):** 20 states × 5 perils with state-specific risk profiles
- Loss severities modelled as **lognormal distributions** calibrated to real-world events (Kerala 2018: ~₹31K Cr, Cyclone Fani 2019: ~₹15K Cr, Gujarat EQ 2001: ~₹21K Cr)
- Event frequency modelled as **Poisson process** per peril-state combination
- Monsoon seasonality enforced for flood/landslide; cyclone season for Bay of Bengal states

### Stochastic Simulation
- **10,000 simulated years** for robust statistical inference
- Same frequency + severity distributions as historical, with +1.5%/yr loss trend

### EP Curve Construction
```
OEP: Annual max event loss → rank descending → EP = rank / (N+1)
AEP: Annual aggregate loss → rank descending → EP = rank / (N+1)
Return Period = 1 / EP
```

### AAL Calculation
```
AAL = Σ(Annual Aggregate Losses) / N simulated years
    = E[Annual Loss] = Pure Risk Premium
```

---

## 🔑 Key Findings

1. **Flood** is the dominant peril by frequency (43% of events) and a major contributor to AAL
2. **Cyclone** has the heaviest loss tail — highest OEP at 1-in-100yr+ return periods
3. **Earthquake** shows widest OEP-AEP divergence — dominated by rare large events, not accumulation
4. **Bihar, Assam, UP** drive >35% of portfolio AAL; **Maharashtra** has highest absolute exposure
5. **Jun–Sep** concentrates 65%+ of annual flood and landslide losses (monsoon)

---

## 💼 Business Relevance

This project demonstrates skills directly applicable to:
- Reinsurance analytics (Swiss Re, Munich Re, Aon, Guy Carpenter)
- CAT modelling vendor roles (RMS/Moody's, Verisk/AIR Worldwide)
- Insurance analytics and risk consulting (Big 4, InsurTech)

**Concepts demonstrated:** EP curves, OEP/AEP, AAL, return periods, PML, Poisson-lognormal compound loss models, reinsurance pricing framework.

---

*This project uses synthetic data generated to approximate real-world loss magnitudes for demonstration purposes.*
