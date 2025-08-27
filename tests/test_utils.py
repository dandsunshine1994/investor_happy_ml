from investor_happy.utils import merge_scores
import pytest
import numpy as np
import pandas as pd

@pytest.mark.parametrize("x, y", [(1,0),(3,0),(4,1),(8,1),(9,2),(10,2)])
def test_merge_scores_scalar(x, y):
    assert merge_scores(x) == y

def test_merge_scores_invalid_raises():
    with pytest.raises(ValueError):
        merge_scores(0)

def test_merge_scores_strict_false_returns_nan():
    assert np.isnan(merge_scores(0, strict=False))

def test_merge_scores_series_and_array():
    ser = pd.Series([1,5,10])
    out = merge_scores(ser)
    assert out.tolist() == [0,1,2]

    arr = np.array([3,7,9])
    out_arr = merge_scores(arr)
    assert out_arr.tolist() == [0,1,2]