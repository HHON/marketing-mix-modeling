from pathlib import Path
import json
import matplotlib.pyplot as plt
import pandas as pd
from model import run, CHANNELS, response
root=Path(__file__).parents[1]; df,model,features,metrics,scenarios=run(root); (root/"reports/charts").mkdir(parents=True,exist_ok=True)
fig,ax=plt.subplots(figsize=(8,4)); ax.plot(pd.to_datetime(metrics["weeks"]),metrics["actual"],label="Actual",color="#17251f"); ax.plot(pd.to_datetime(metrics["weeks"]),metrics["predicted"],label="Holdout prediction",color="#7da226",ls="--"); ax.legend(frameon=False); ax.set_title("Time-based holdout validation"); ax.spines[["top","right"]].set_visible(False); fig.tight_layout(); fig.savefig(root/"reports/charts/backtest.png",dpi=180); plt.close(fig)
fig,ax=plt.subplots(figsize=(8,4)); grid=range(0,70001,1000)
for ch in CHANNELS: ax.plot(grid,[response(model,features,ch,[x])[0] for x in grid],label=ch.title())
ax.set(xlabel="Weekly spend ($)",ylabel="Estimated weekly contribution ($)",title="Response curves show diminishing marginal returns"); ax.legend(frameon=False,ncol=2); ax.spines[["top","right"]].set_visible(False); fig.tight_layout(); fig.savefig(root/"reports/charts/response_curves.png",dpi=180); plt.close(fig)
rows=[]
for scenario,allocation in scenarios.items(): rows.append({"scenario":scenario,**allocation,"total":sum(allocation.values())})
pd.DataFrame(rows).to_csv(root/"reports/budget_scenarios.csv",index=False)
memo=f"""# Executive recommendation

> **Synthetic portfolio analysis.** Inputs and results are simulated and are not employer or client work.

## Decision
Use the fixed-budget allocation as the planning baseline, shifting dollars toward channels with the highest modeled marginal return while preserving minimum learning spend in every channel. The model achieved **{metrics['holdout_mape']:.1%} MAPE** on the final 26-week holdout.

## Triangulation
MMM describes blended historical contribution; it does not prove causality alone. Before a material reallocation, compare the channel response with the randomized and geo lift estimates in the Incrementality Lab. Where signals disagree, prioritize a new holdout test rather than averaging incompatible answers.

## Uncertainty and guardrails
The optimizer is a scenario tool, not an autopilot. Coefficients can absorb omitted demand effects, and synthetic data understates real tracking breaks. Refit on a schedule, monitor residuals, and impose operational channel floors and ceilings before use.
"""; (root/"reports/executive_recommendation.md").write_text(memo); print(memo)
