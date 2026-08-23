# Marketing Mix Modeling & Budget Optimizer

**Decision question:** How much did each channel contribute, where are returns saturating, and how should the next dollar be allocated?

This case study builds a transparent regularized MMM with channel-specific adstock and saturation, validates it on a time-based holdout, and converts response curves into constrained budget scenarios. All inputs are reproducibly synthetic.

![Response curves](reports/charts/response_curves.png)

## Run it

```bash
python -m pip install -r requirements.txt
python src/report.py
pytest
```

## What to review

- `src/model.py` — transforms, regularized model, backtest, and optimizer
- `reports/budget_scenarios.csv` — -20%, fixed, and +20% spend cases
- `reports/executive_recommendation.md` — decision, uncertainty, and triangulation

## Measurement stance

MMM, attribution, and experiments answer different questions. This project treats MMM as a planning model and requires experiment reconciliation before material budget changes. The simulated environment does not reproduce all real-world endogeneity, tracking loss, or organizational constraints.
