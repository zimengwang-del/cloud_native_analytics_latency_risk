"""Basic tests for the research prototype."""

from src.data_generator import generate_synthetic_workflows
from src.preprocessing import BASE_FEATURES, ENGINEERED_FEATURES, add_engineered_features, make_train_test_split


def test_data_generator_shape_and_target():
    df = generate_synthetic_workflows(n_samples=100, random_state=7)
    assert df.shape[0] == 100
    assert "latency_risk" in df.columns
    assert set(df["latency_risk"].unique()).issubset({0, 1})


def test_engineered_features_are_added():
    df = generate_synthetic_workflows(n_samples=50, random_state=7)
    prepared = add_engineered_features(df)
    for feature in ENGINEERED_FEATURES:
        assert feature in prepared.columns


def test_train_test_split_feature_sets():
    df = generate_synthetic_workflows(n_samples=120, random_state=7)
    split = make_train_test_split(df, test_size=0.25, random_state=7)
    assert split.X_train_base.shape[1] == len(BASE_FEATURES)
    assert split.X_train_full.shape[1] == len(BASE_FEATURES) + len(ENGINEERED_FEATURES)
    assert len(split.y_train) + len(split.y_test) == 120
