import pytest
import pandas as pd

from src.config import EVALUATION_DIR
from views.evaluation import load_evaluation_data


# =========================================
# FIXTURE
# =========================================

@pytest.fixture
def evaluation_data():

    return load_evaluation_data()


# =========================================
# EVALUATION FILES
# =========================================

@pytest.mark.parametrize(
    "filename",
    [
        "retrieval_results.csv",
        "retrieval_metrics.csv",
        "generation_results.csv",
        "generation_metrics.csv"
    ]
)
def test_evaluation_file_exists(filename):

    assert (EVALUATION_DIR / filename).is_file()


# =========================================
# DATA LOADING
# =========================================

def test_load_evaluation_data(evaluation_data):

    expected_keys = {
        "retrieval_results",
        "retrieval_metrics",
        "generation_results",
        "generation_metrics"
    }

    assert set(evaluation_data.keys()) == expected_keys


def test_evaluation_data_not_empty(evaluation_data):

    for df in evaluation_data.values():

        assert isinstance(df, pd.DataFrame)
        assert not df.empty


# =========================================
# RETRIEVAL DATASET
# =========================================

def test_total_questions(evaluation_data):

    df = evaluation_data["retrieval_results"]

    assert df["question_id"].nunique() == 2


def test_total_retrieved_chunks(evaluation_data):

    df = evaluation_data["retrieval_results"]

    assert len(df) == 8


def test_relevant_chunks(evaluation_data):

    df = evaluation_data["retrieval_results"]

    assert df["relevant"].sum() == 6


def test_non_relevant_chunks(evaluation_data):

    df = evaluation_data["retrieval_results"]

    assert (df["relevant"] == 0).sum() == 2


def test_relevance_labels(evaluation_data):

    df = evaluation_data["retrieval_results"]

    assert df["relevant"].isin([0, 1]).all()


# =========================================
# RETRIEVAL METRICS
# =========================================

def test_precision_at_4(evaluation_data):

    df = evaluation_data["retrieval_metrics"]

    assert df["Precision@4"].mean() == pytest.approx(0.75)


def test_hit_rate_at_4(evaluation_data):

    df = evaluation_data["retrieval_metrics"]

    assert df["Hit Rate@4"].mean() == pytest.approx(1.0)


def test_mrr_at_4(evaluation_data):

    df = evaluation_data["retrieval_metrics"]

    assert df["Reciprocal Rank@4"].mean() == pytest.approx(1.0)


def test_average_similarity(evaluation_data):

    df = evaluation_data["retrieval_metrics"]

    assert df["Average Similarity"].mean() == pytest.approx(
        0.6523,
        abs=0.0001
    )


# =========================================
# GENERATION METRICS
# =========================================

@pytest.mark.parametrize(
    "metric, expected_score",
    [
        ("answer_relevance", 1.0),
        ("faithfulness", 0.75),
        ("answer_correctness", 0.75),
        ("citation_accuracy", 0.75),
        ("answer_completeness", 0.75)
    ]
)
def test_generation_metric(
    evaluation_data,
    metric,
    expected_score
):

    df = evaluation_data["generation_metrics"]

    result = df.loc[df["metric"] == metric, "score"]

    assert len(result) == 1

    assert result.iloc[0] == pytest.approx(expected_score)


def test_overall_generation_score(evaluation_data):

    df = evaluation_data["generation_metrics"]

    assert df["score"].mean() == pytest.approx(0.8)


def test_generation_score_range(evaluation_data):

    df = evaluation_data["generation_metrics"]

    assert df["score"].between(0, 1).all()


def test_total_generated_answers(evaluation_data):

    df = evaluation_data["generation_results"]

    assert len(df) == 2


def test_generated_answers_not_empty(evaluation_data):

    df = evaluation_data["generation_results"]

    assert df["answer"].notna().all()

    assert df["answer"].str.strip().ne("").all()


# =========================================
# METRIC CONSISTENCY
# =========================================

def test_precision_consistency(evaluation_data):

    results = evaluation_data["retrieval_results"]
    metrics = evaluation_data["retrieval_metrics"]

    calculated_precision = (
        results.groupby("question_id")["relevant"]
        .mean()
        .mean()
    )

    saved_precision = metrics["Precision@4"].mean()

    assert calculated_precision == pytest.approx(
        saved_precision
    )


def test_generation_metrics_consistency(evaluation_data):

    results = evaluation_data["generation_results"]
    metrics = evaluation_data["generation_metrics"]

    for _, row in metrics.iterrows():

        metric = row["metric"]
        saved_score = row["score"]

        calculated_score = results[metric].mean()

        assert calculated_score == pytest.approx(
            saved_score
        )


# =========================================
# ERROR HANDLING
# =========================================

def test_missing_evaluation_files(
    tmp_path,
    monkeypatch
):

    monkeypatch.setattr(
        "views.evaluation.EVALUATION_DIR",
        tmp_path
    )

    with pytest.raises(
        FileNotFoundError,
        match="Evaluation file not found"
    ):

        load_evaluation_data()


def test_empty_evaluation_file(
    tmp_path,
    monkeypatch
):

    empty_file = tmp_path / "retrieval_results.csv"

    empty_file.touch()

    monkeypatch.setattr(
        "views.evaluation.EVALUATION_DIR",
        tmp_path
    )

    with pytest.raises(pd.errors.EmptyDataError):

        load_evaluation_data()