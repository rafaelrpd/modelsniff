from __future__ import annotations

from pathlib import Path

import pytest

from modelsniff.cli import main
from modelsniff.core import Severity
from modelsniff.detect import analyze_file

FIXTURES = Path(__file__).resolve().parent / "data" / "real_pickles"
FILES = sorted(path.name for path in FIXTURES.iterdir() if path.is_file())


def test_fixtures_are_present():
    expected = {
        "sk_lr.pkl", "sk_lr.joblib", "sk_pipe.pkl", "pd_df.pkl",
        "pd_series.pkl", "np_dict.pkl", "sp_csr.pkl", "stdlib.pkl",
        "sk_rf.joblib",
    }
    assert expected <= set(FILES)


@pytest.mark.parametrize("name", FILES)
def test_real_pickle_has_no_medium_or_high(name):
    result = analyze_file(FIXTURES / name)
    problems = [
        "%s(%s): %s" % (finding.code, finding.severity.name, finding.message)
        for finding in result.findings
        if finding.severity >= Severity.MEDIUM
    ]
    assert not problems, problems


def test_audit_of_real_directory_exits_zero(capsys):
    code = main(["audit", str(FIXTURES), "--min-size", "0", "-q", "--no-table"])
    output = capsys.readouterr().out
    assert code == 0, output


def test_freshly_generated_pickles_are_clean(tmp_path):
    """Opt-in check with the real libraries, skipped when they are absent."""
    joblib = pytest.importorskip("joblib")
    numpy = pytest.importorskip("numpy")
    pandas = pytest.importorskip("pandas")
    pytest.importorskip("sklearn")
    from sklearn.linear_model import LogisticRegression

    rng = numpy.random.default_rng(0)
    features = rng.normal(size=(30, 3))
    labels = (features[:, 0] > 0).astype(int)
    model = LogisticRegression(max_iter=200).fit(features, labels)

    targets = [
        tmp_path / "model.pkl",
        tmp_path / "model.joblib",
        tmp_path / "frame.pkl",
    ]
    import pickle

    with open(targets[0], "wb") as handle:
        pickle.dump(model, handle, protocol=4)
    joblib.dump(model, targets[1])
    with open(targets[2], "wb") as handle:
        pickle.dump(pandas.DataFrame({"a": [1, 2, 3]}), handle, protocol=4)

    for target in targets:
        result = analyze_file(target)
        assert result.severity < Severity.MEDIUM, [
            (finding.code, finding.message) for finding in result.findings
        ]
