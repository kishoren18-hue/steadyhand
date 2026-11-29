"""Loaders for the amputee (TMR) and multi-day datasets, on tiny fake files."""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "experiments"))
data = __import__("data")


def test_tmr_order_and_series(tmp_path):
    d = tmp_path / "S1" / "preTMR"
    d.mkdir(parents=True)
    for c in (0, 23):
        for r in range(8):
            np.savetxt(d / f"C{c}_R{r}.txt", np.full((300, 32), r + c / 100), delimiter=",")
    recs = list(data._tmr_recordings(tmp_path / "S1", "preTMR"))
    reps = [int(round(e[0, 0])) for e, _, _ in recs]
    assert reps == sorted(reps)                      # repetition by repetition
    assert [s for _, _, s in recs] == [1] * 12 + [2] * 4
    assert data.GESTURES["tmr_pre"][23] == "rest" and data.REST["tmr_post"] == 23


def test_multiday_split(tmp_path):
    for day in (1, 10, 11, 120):
        for c in range(2):
            np.savetxt(tmp_path / f"S0_D{day}_C{c}.csv", np.zeros((600, 4)))
    recs = list(data._multiday_recordings(tmp_path))
    assert [s for _, _, s in recs] == [1, 1, 1, 1, 2, 2, 2, 2]
    assert recs[0][0].shape == (600, 4)
    assert data.REST["multiday"] == 0
