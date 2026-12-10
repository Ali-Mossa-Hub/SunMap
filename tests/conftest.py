import pytest

from app.core.config import TrainingConfig
from app.ml.training.train import run_training
from app.models.model_loader import load_artifacts
from tests.synthetic import make_dataset

# Small chronological split for the 2014-2019 synthetic file (same logic, fewer years / iterations)
TEST_CFG = TrainingConfig(train_end=2017, val_year=2018, test_start=2019, cv_val_years=(2016, 2017, 2018), n_tune_iter=2,
                          permutation_sample=2000, permutation_repeats=2)


@pytest.fixture(scope="session")
def raw_df():
    return make_dataset()


@pytest.fixture(scope="session")
def trained(tmp_path_factory, raw_df):
    d = tmp_path_factory.mktemp("sunmap")
    csv = d / "final_data.csv"
    raw_df.to_csv(csv, index=False)
    res = run_training(csv, d / "artifacts", TEST_CFG)
    res["csv"] = csv
    return res


@pytest.fixture(scope="session")
def bundle(trained):
    return load_artifacts(trained["artifact_path"])
