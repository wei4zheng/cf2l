# An Algorithm-Dependent Sweet Spot: The Inverted U-Shaped Relationship Between Short-Video Duration and the Matching Gain from Recommendation

Programs, stored results, tables and figures for the paper with this title.

The paper asks at which length short videos gain most from being recommended. It uses KuaiRand, a public data set in which the same videos were shown both to viewers chosen by a recommendation algorithm and to viewers chosen at random. The matching gain of a video is the difference between the two in the share of viewers who stay. The programs estimate how staying and the matching gain vary with the duration of the video.

## Contents

| Folder | What it holds |
|---|---|
| `paper/` | Programs that write the tables and figures from the stored results, and their output in `paper/tables/` and `paper/figures/` |
| `analysis/` | One folder for each analysis of the KuaiRand data. `code/` holds the programs and `results/` the stored results |
| `simulations/` | The simulation study of the two-segment test (Supplement S2) |
| `cf2l/` | The two-segment test (Supplement S2.1) as a Python package, with its tests |

[REPRODUCE.md](REPRODUCE.md) lists for every table and figure the programs, the stored results and the output file. It also gives the commands for a full rerun.

In `analysis/`, `content_checks/` holds the checks on topics, on the recorded playing time, on the position of the peak and on two-way clustering (Tables 5, S8 and S9, Figure 2). `platform_totals/` turns the platform statistics, which are averages over days and feeds, into totals for one month (Tables S7 and S11 to S15).

## Installation

The programs were run with Python 3.14.6 and the package versions in `requirements.txt`. Run all commands from the root of the repository.

```sh
python -m pip install -r requirements.txt
```

## Tables and figures from the stored results

No data download is needed. The first six commands take a few seconds each, the tests about a minute.

```sh
python paper/engagement_tables.py
python paper/gain_tables.py
python paper/simulation_table.py
python paper/engagement_figures.py
python paper/gain_figures.py
python paper/paired_figures.py
python -m unittest discover -s cf2l/tests
```

Run the tables first, because the programs for the figures compare some of their points with the tables. Figure 1 is a diagram and has no program. The last command runs the 35 tests of the package.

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

The largest version, KuaiRand-27K, is needed only for the finer measure of taste fit, the collaborative score, the timing of exposures and the content checks. The commands are in REPRODUCE.md. Every analysis writes its working files to a `cache/` folder next to its programs. These files contain records of single exposures, so keep them on your own computer.

## What the stored results contain

The files under `results/` contain estimates, standard errors, counts and group averages. They contain no records of single viewers, videos or creators and no identifiers. Rerunning a program overwrites the stored results of that analysis.

## What has been checked

The programs in `paper/` write the tables and figures of the paper from the stored results, and the 35 tests of the package pass. The complete analysis has not been repeated from the raw data with the arranged programs. REPRODUCE.md gives the details.

## License

The programs are released under the MIT license. The KuaiRand data are distributed by their authors under their own license.
