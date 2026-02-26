# RiskPulse Pro — Enterprise Monte Carlo Simulation Platform

**Version 2.0.0** | **Author: Nikhil Dhand** | **License: MIT**

> "Project is not governed by Time, cost and scope but risk associated with Time, cost and scope."
> — Nikhil Dhand

---

## Overview

RiskPulse Pro is a production-grade probabilistic risk analysis platform for construction project management. It implements full Monte Carlo simulation with 7 distribution types, Iman-Conover correlation, and @Risk-equivalent chart outputs.

## Features

- **Dual Risk Registers:** Separate schedule (days) and cost (multi-currency) analysis
- **7 Distributions:** PERT, Triangular, Normal, Lognormal, Beta, Weibull, Markov Chain
- **Currency Selector:** User-defined symbol (GBP, USD, EUR, INR, etc.)
- **UK/ISO Format:** DD/MM/YYYY dates, 1,234,567.89 number formatting
- **8 Chart Types:** Histogram/PDF, S-Curve, Tornado, Scatter, Box Plot, Overlay, Correlation Heatmap, Summary Dashboard
- **Analyst Box:** P80/P90 contingencies, correlation warnings, longest-tail identification
- **Iman-Conover Correlation:** Rank correlation across correlated activities
- **Upload/Download:** .xlsx risk register upload, template downloads
- **10,000+ Iterations:** Configurable up to 100,000

## File Manifest

| File | Description |
|---|---|
| `riskpulse_pro.py` | Main Streamlit application (1,095 lines) |
| `schedule_sample.xlsx` | Schedule risk register template (20 activities) |
| `cost_sample.xlsx` | Cost risk register template (20 items) |
| `requirements.txt` | Python dependencies |
| `Procfile` | Vercel/Heroku process file |
| `.streamlit/config.toml` | Streamlit configuration |
| `riskpulse_pro.html` | Standalone HTML version (readable) |
| `riskpulse_pro_obf.html` | Standalone HTML version (obfuscated) |
| `README_DEPLOYMENT.md` | This file |

## Local Development

```bash
# Install dependencies
pip install -r requirements.txt

# Run locally
streamlit run riskpulse_pro.py

# Production mode
streamlit run riskpulse_pro.py --server.port 8501 --server.address 0.0.0.0 --server.headless true
```

## Deploy to Streamlit Cloud

1. Push this repository to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Connect your GitHub repository
4. Set main file: `riskpulse_pro.py`
5. Deploy

## Deploy to Vercel

```bash
# Install Vercel CLI
npm install -g vercel

# Deploy
vercel --prod
```

The `Procfile` handles the startup command automatically.

## Deploy to Heroku

```bash
heroku create riskpulse-pro
git push heroku main
```

## Deploy via Docker

```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY . .
RUN pip install --no-cache-dir -r requirements.txt
EXPOSE 8501
HEALTHCHECK CMD curl --fail http://localhost:8501/_stcore/health
CMD ["streamlit", "run", "riskpulse_pro.py", "--server.port=8501", "--server.address=0.0.0.0"]
```

```bash
docker build -t riskpulse-pro .
docker run -p 8501:8501 riskpulse-pro
```

## Excel Template Format

Both templates follow this column structure:

| Column | Description | Example |
|---|---|---|
| Activity | Activity name | Site Preparation |
| WBS | Work breakdown code | 1.1 |
| Min | Minimum value | 15 |
| Likely | Most likely value | 30 |
| Max | Maximum value | 45 |
| Distribution | Distribution type | PERT |
| Correlation | Correlation coefficient | 0.2 |
| Risk Category | Category label | Setup |

Supported distribution values: `PERT`, `Triangular`, `Normal`, `Lognormal`, `Beta`, `Weibull`, `Markov`

## Research Foundation

RiskPulse Pro is grounded in 45 peer-reviewed studies spanning Monte Carlo methods, construction risk management, MCDM frameworks, and probabilistic analysis. Full citations available within the application.

## Design System

- **Navy #1E3A8A (60%):** Headers, navigation, primary UI
- **Gray #F8FAFC (30%):** Cards, tables, backgrounds
- **Gold #F59E0B (10%):** Action buttons, accents, highlights
- **Typography:** DM Serif Display (headings), IBM Plex Sans (body), JetBrains Mono (data)

---

Developed by **Nikhil Dhand** | RiskPulse Pro v2.0.0
