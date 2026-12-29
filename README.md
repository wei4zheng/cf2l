# The Sweet Spot Under Algorithmic Recommendation: The Inverted U-Shaped Relationship Between Short-Video Duration and Viewer Retention

Programs, stored results, tables and figures for the paper with this title.

The paper asks whether the length at which short videos keep the most viewers depends on how the audience is selected. It uses KuaiRand, a public data set in which the same videos were shown both to viewers chosen by a recommendation algorithm and to viewers chosen at random. The recommendation gain of a video is its stay rate among viewers chosen by the algorithm minus its stay rate among viewers chosen at random. The programs estimate how staying and the recommendation gain vary with the duration of the video.

## Contents

| Folder | What it holds |
|---|---|
| `paper/` | Tables 1–4 in `tables/` and Figures 1–4 in `figures/`. Figure 1 is a finished diagram. |
| `details/` | Tables D1–D24 and Figures D1–D10, including analyses beyond the paper |
| `analysis/` | KuaiRand analysis programs in `code/` and aggregate estimates in `results/`, including alternative stay thresholds in `thresholds/` |
| `cf2l/` | The split-sample two-segment test used in Section 5.5 and its unit tests |
| `simulations/` | Additional simulations of that test, not reported in the paper |

[REPRODUCE.md](REPRODUCE.md) maps the exhibits and numbers in the text to their sources and gives the full sequence of analysis commands.

## Installation

The programs were run with Python 3.14.6 and the package versions in `requirements.txt`. Run all commands from the root of the repository.

```sh
python -m pip install -r requirements.txt
```

## Tables and figures from the stored results

No data download is needed. The plots use Palatino Linotype. Run the five detail table programs first, then build the paper exhibits. The last three programs draw the detail figures and check selected points against the tables.

```sh
python details/engagement_tables.py
python details/gain_tables.py
python details/simulation_table.py
python details/threshold_table.py
python details/days_off_table.py
python paper/tables.py
python paper/figures.py
python details/engagement_figures.py
python details/gain_figures.py
python details/paired_figures.py
```

Keep `paper/figures/Figure1.png` when clearing generated files. Each data figure is saved as PNG and PDF. To run the package tests separately, use `python -m unittest discover -s cf2l/tests`.

## The two-segment test on other data

The test chooses a breakpoint on one part of the clusters and estimates the slopes on both sides of it on the other part. It reports an inverted U only when the left slope is positive and the right slope is negative. This example takes a few seconds.

```python
import numpy as np, cf2l
rng = np.random.default_rng(42)
x, z, c = rng.uniform(size=2000), rng.normal(size=(2000, 3)), np.repeat(np.arange(100), 20)
y = z[:, 0] - 4*(x - 0.45)**2 + rng.normal(0, 0.1, len(x))
print(cf2l.inverted_u_test(y, x, z, c, learner="linear", seed=42)["verdict"])
```

The expected answer is `inverted_u`. The inputs are the outcome, the feature, the matrix of controls and the cluster identifiers. Without `learner="linear"` the adjustment for the controls is chosen by cross-validation. The test describes the relationship that remains after the observed controls. It does not establish causality.

## Running the analyses again

Download the data from [Zenodo 10439422](https://zenodo.org/records/10439422) and [Zenodo 18159199](https://zenodo.org/records/18159199), unpack them and place them as follows.

```text
data/KuaiRand/
  KuaiRand-1K.tar.gz                      (keep it packed)
  kuairand_video_captions.csv
  kuairand_video_categories.csv
  Pure/KuaiRand-Pure/data/*.csv           (from KuaiRand-Pure.tar.gz)
  27K/extracted/KuaiRand-27K/data/*.csv   (from KuaiRand-27K.tar.gz, about 50 GB unpacked)
```

The largest version, KuaiRand-27K, is needed only for the finer measure of taste fit, the collaborative score, the timing of exposures and the content checks. The threshold analysis also uses the finer taste measure. The commands are in REPRODUCE.md. Every analysis writes its working files to a `cache/` folder next to its programs. These files contain records of single exposures, so keep them on your own computer.

## What the stored results contain

The files under `results/` contain estimates, standard errors, counts and group averages. They contain no records of single viewers, videos or creators and no identifiers. Rerunning a program overwrites the stored results of that analysis.

## What has been checked

A clean copy rebuilt all 28 CSV tables and 13 data figures from the stored results. The 35 package tests pass. The complete analysis has not been repeated from the raw data with the arranged programs. REPRODUCE.md gives the details.

## License

The programs are released under the MIT license. The KuaiRand data are distributed by their authors under their own license.
