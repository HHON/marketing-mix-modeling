from src.model import generate, fit, optimize
def test_holdout_quality():
    _,_,m=fit(generate()); assert m["holdout_mape"]<.12
def test_budget_constraint():
    df=generate(); model,features,_=fit(df); allocation=optimize(model,features,50000); assert sum(allocation.values())==50000 and all(v>=500 for v in allocation.values())
def test_generated_schema(): assert {"revenue","search_spend","promotion"}.issubset(generate().columns)
