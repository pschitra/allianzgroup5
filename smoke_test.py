"""Fast repository smoke test for data loading, analytics and modelling."""
from pathlib import Path

from src.analytics import channel_summary, tb_funnel_counts
from src.data_loader import load_case_data, make_modeling_frame
from src.modeling import train_classifier

ROOT = Path(__file__).resolve().parent
bundle = load_case_data(ROOT / "data")

assert len(bundle.funnel) == 9373, "Unexpected funnel row count"
assert len(bundle.policies) == 13365, "Unexpected policy row count"
assert len(bundle.regional) == 15539, "Unexpected regional row count"

channels = channel_summary(bundle.funnel).set_index("affinity_name")
assert 0.12 < channels.loc["T&B", "conversion_rate"] < 0.15
assert channels.loc["Insuro", "conversion_rate"] > channels.loc["T&B", "conversion_rate"]
assert channels.loc["Seguros International Ltd.", "conversion_rate"] > channels.loc["T&B", "conversion_rate"]

funnel = tb_funnel_counts(bundle.funnel)
assert funnel["customers"].is_monotonic_decreasing
assert int(funnel.iloc[-1]["customers"]) == 495

model_df = make_modeling_frame(bundle.funnel, bundle.regional)
result = train_classifier(model_df, model_name="Logistic Regression", random_state=42)
assert 0.5 <= result.metrics["roc_auc"] <= 1.0
assert result.confusion.shape == (2, 2)

print("Smoke test passed: data, analytics and modelling are working.")
