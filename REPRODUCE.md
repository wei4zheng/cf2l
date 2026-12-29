# An Algorithm-Dependent Sweet Spot: The Inverted U-Shaped Relationship Between Short-Video Duration and the Matching Gain from Recommendation

Reproduction guide

Run all commands from the root of the repository, with the environment described in [README.md](README.md). Folder names in the third column of the first table are folders under `analysis/`, unless a full path is given.

## 1. Where each table and figure comes from

The programs in `paper/` read only the stored results. Run them in the order given in README.md, because the programs for the figures compare some of their points with the tables.

| Item | Program in `paper/` | Stored results | Output in `paper/` |
|---|---|---|---|
| Table 1 | `engagement_tables.py` | `measures`, `replication` | `tables/Table1.csv` |
| Table 2 | `engagement_tables.py` | `measures` | `tables/Table2.csv` |
| Table 3 | `gain_tables.py` | `gain`, `scales` | `tables/Table3.csv` |
| Table 4 | `gain_tables.py` calls `engagement_tables.exposure_panel` | `splits`, `measures`, `replication`, `gain_two_segment` | `tables/Table4.csv` |
| Table 5 | `gain_tables.py` | `gain`, `scales`, `content_checks` | `tables/Table5.csv` |
| Table 6 | `engagement_tables.py` | `fixed_effects` | `tables/Table6.csv` |
| Table 7 | `gain_tables.py` | `gain`, `topics` | `tables/Table7.csv` |
| Table 8 | `gain_tables.py` | `gain` | `tables/Table8.csv` |
| Table S1 | Variable definitions in Supplement S1 | No computation | None |
| Table S2 | `simulation_table.py` | `simulations/results/counts.csv` | `tables/TableS2.csv` |
| Tables S3–S5 | `engagement_tables.py` | `measures` | `tables/TableS3.csv` through `TableS5.csv` |
| Table S6 | `engagement_tables.py` | `replication` | `tables/TableS6.csv` |
| Table S7 | `engagement_tables.py` | `platform_totals` (a), `replication` (b) | `tables/TableS7.csv` |
| Table S8 | `gain_tables.py` | `content_checks` | `tables/TableS8.csv` |
| Table S9 | `gain_tables.py` | `gain`, `scales`, `fine_taste`, `content_checks` | `tables/TableS9.csv` |
| Table S10 | `gain_tables.py` | `gain`, `timing` | `tables/TableS10.csv` |
| Table S11 | `engagement_tables.py` | `replication` and `platform_totals/results/ads.json` (d) | `tables/TableS11.csv` |
| Tables S12–S15 | `engagement_tables.py` | `platform_totals` | `tables/TableS12.csv` through `TableS15.csv` |
| Figure 1 | Finished diagram | None | `figures/Figure1.png` |
| Figure 2 | `paired_figures.py` | `measures`, `content_checks/results/curves.json` | `figures/Figure2.png`, `.pdf` |
| Figures 3, 4 | `gain_figures.py` | `gain`, `scales` | `figures/Figure3.png`, `.pdf` and so on |
| Figure 5 | `gain_figures.py` | `gain`, `topics` | `figures/Figure5.png`, `.pdf` |
| Figure 6 | `gain_figures.py` | `gain` | `figures/Figure6.png`, `.pdf` |
| Figures 7, S3 | `engagement_figures.py` | `replication` | `figures/Figure7.png`, `.pdf` and so on |
| Figures S1, S2 | `engagement_figures.py` | `measures` | `figures/FigureS1.png`, `FigureS2.png` and PDFs |
| Figure S4 | `paired_figures.py` | `platform_totals` | `figures/FigureS4.png`, `.pdf` |

Tables and figures with an S in their number are in the Supplementary Materials of the paper.

The CSV files hold the values and the notes of the tables. The typeset tables follow the format of the journal: they have no comma in four-digit numbers and shorten a few labels.

The figure programs use the font Palatino Linotype, which comes with Windows and Microsoft Office, and stop if it is missing.

Some numbers appear only in the text. They are in these files.

| Section | Numbers | Stored results under `analysis/` |
|---|---|---|
| 3.1 | Sample sizes, exposures per video | `measures/results/check.json`, `measures/results/descriptives.json`, `replication/results/sample_P.json`, `replication/results/sample_K.json` |
| 3.2, Supplement S1 | Agreement of the stay indicator with a playing time of more than seven seconds, limits on watch time | `replication/results/agree_Rall.json`, `agree_Sall.json` and `K_S_all_O1.json`, `measures/results/exposure_sample.json` |
| Supplement S1 | Agreement of the long-view indicator with its definition | `long_view_rule` in `measures/results/descriptives.json` |
| 4.2, 4.3 | Tests of the first and last segment, breakpoints | `measures/results/curve_*_O1.json`, `splits/results/` |
| 4.3 | Matching gain over the full period, with equal weights, slopes of the two segments | `gain/results/results.json`, `scales/results/results.json`, `gain_two_segment/results/results.json` |
| 4.3, Figure 2 | Stay rates of the two exposure modes in the common period | `content_checks/results/results.json` (`D`), `content_checks/results/curves.json` |
| 4.3, Supplement S3.2 | Gain with adjustment for topic categories, duration groups around the peak | `content_checks/results/results.json` (`coverage`, `A1`, `A2`, `A3h`, `A4base`, `A4`, `F`), `content_checks/results/topic_coverage.csv` |
| 4.4, Supplement S3.3 | Taste fit, share of the rise in the gain | `gain/`, `fine_taste/`, `content_checks/results/results.json` (`linear`, `logit`, `LP`, `fine`, `fineLL`, `sameLL`, `ame_*`, `matched_linear_tests`) |
| 4.5 | Viewers and creators with fixed effects, matching of viewers | `fixed_effects/results/`, `measures/results/profile.json`, `measures/results/matching_*.json` |
| 4.6 | Consumption-related videos | `topics/results/results.json` |
| 4.7 | Watch time and completion | `measures/results/curve_*_O3.json`, `curve_*_O4.json` |
| 4.8, Supplement S3.1 | Replication, other feeds, monthly plays | `replication/results/`, `platform_totals/results/results.json` (`platform`) |
| 4.8, Supplement S3.2 | Recorded playing time, two-way clustering | `content_checks/results/results.json` (`base`, `cap`, `C1`, `C1cap`, `C2`, `C3`, `C4`) |
| Supplement S3.4 | Collaborative score | `collaborative/results/results.json` |
| 4.8, Supplement S3.5 and S3.6 | Timing of exposures, days off | `timing/results/`, `days_off/results/` |
| Supplement S2 | Simulation frequencies, agreement of two seeds | `simulations/results/counts.csv` and the console output of `paper/simulation_table.py` |
| Supplement S5 | Interaction totals for one month | `platform_totals/results/results.json` |
| Supplement S4 | Advertising videos | `replication/results/ad*.json`, `platform_totals/results/ads.json` |

The keys of `content_checks/results/results.json` have these meanings.

- `base` and `cap` are the model of Table 3 with all exposures and with at most 20 exposures per video.
- `A1` and `A2` let the gain differ between first-level and between second-level topic categories. `A3h` adds the other attributes of the videos to `A1`. `A4base` and `A4` use only the videos of the 16 categories with at least five videos in each of duration groups 1, 6 and 10, without and with the adjustment for topics. In `coverage`, -1 stands for a missing category.
- `C1` and `C1cap` replace the platform's indicator by the recorded playing time. `C2` compares the two, `C3` uses the recorded playing time in the model with viewer effects under random exposure, and `C4` uses it in the model of taste fit.
- `D` holds the stay rates of Figure 2, in percent. `F` holds the simulated position of the peak, with shares as fractions.
- `one` stands for clustering by creator, and by viewer in the models of taste fit. `two` stands for clustering by both.

## 2. Running the analyses again

### Before you start

1. Place the KuaiRand files under `data/KuaiRand/` as shown in README.md.
2. Work in a separate copy of the repository. In that copy, delete every `results`, `results2` and `results_g` folder under `analysis/`. The stored results are shortened summaries, and the programs skip steps whose results already exist, so old and new results must not be mixed.
3. Use 64-bit Windows for the programs in `fine_taste/`, `collaborative/` and `timing/`. They limit their own memory with a Windows function. The highest limit is 5.9 GB. The other programs do not depend on Windows.
4. Stop at the first command that fails. Repeating a command continues from the finished steps, except where noted.

The commands in this part take many hours in total. On the original computer the three programs called `run_full.py` took about 120 minutes (`measures`), 56 minutes (`replication`) and 94 minutes (`fixed_effects`).

### Engagement and replication

```sh
python analysis/kuai/code/run.py
python analysis/splits/code/prep.py A
python analysis/splits/code/test.py S wide cv
python analysis/splits/code/test.py S wide linear
python analysis/splits/code/test.py R wide cv
python analysis/splits/code/test.py R wide linear
python analysis/measures/code/check.py
python analysis/measures/code/run_full.py --workers 1
python analysis/measures/code/describe.py
python analysis/replication/code/run_full.py --workers 1
python analysis/fixed_effects/code/run_full.py --smoke
python analysis/fixed_effects/code/run_full.py
```

`S` stands for exposures chosen by the algorithm and `R` for random exposures. The run with `--smoke` uses a small sample. The later programs need its working files.

### Matching gain and taste fit

```sh
python analysis/gain/code/ap.py gate
python analysis/gain/code/ap.py run --smoke
python analysis/gain/code/ap.py run
python analysis/gain/code2/check.py --smoke
python analysis/gain/code2/check.py
python analysis/gain/code2/models.py --smoke
python analysis/gain/code2/models.py
python analysis/gain/code2/boot.py
python analysis/gain/code2/report.py
```

### Scales, consumption topics and the two-segment test of the gain

```sh
python analysis/scales/code/rebuild.py smoke
python analysis/scales/code/au.py smoke
python analysis/scales/code/rebuild.py full
python analysis/scales/code/au.py full
python analysis/topics/code/gate.py
python analysis/topics/code/run.py --smoke
python analysis/topics/code/run.py
python analysis/gain_two_segment/code/build.py
python analysis/gain_two_segment/code/test_av.py --workers 1
```

### Finer measure of taste fit, collaborative score and timing (KuaiRand-27K)

```sh
python analysis/fine_taste/code/ay.py smoke
python analysis/fine_taste/code/ay.py full
python analysis/fine_taste/code_g/run.py smoke
python analysis/fine_taste/code_g/run.py full
python analysis/fine_taste/code_g/aygb.py full
python analysis/collaborative/code/az.py smoke test
python analysis/collaborative/code/az.py full start
python analysis/collaborative/code/az.py full
python analysis/timing/code/ba.py smoke
python analysis/timing/code/ba2.py smoke
python analysis/timing/code/ba.py full
python analysis/timing/code/ba2.py full
```

Give `az.py full start` only once. To continue an interrupted run, repeat `az.py full` without `start`.

### Monthly platform statistics and content checks

```sh
python analysis/platform_totals/code/main.py
python analysis/content_checks/code/run.py
```

The first command turns the platform statistics into totals for one month. The platform reports averages over records, one for each day and feed, and the program multiplies them by the number of records in `counts`. It needs the caches of `kuai`, `measures` and `replication`, the statistics file of KuaiRand-Pure and the packed archive of KuaiRand-1K. Some of the earlier programs also summarize the averages. The paper does not use those summaries.

The second command needs the caches of `fixed_effects`, `gain` and `fine_taste` and the results of `scales`. It first computes the gain of Table 3 again and stops if the result differs. Hashtags are counted in the titles, and the 59 videos of the common period without a title get the median. The first 20,000 rows of the caption file hold all titles needed. Start with empty caches when an input has changed.

### Days off

```sh
python analysis/days_off/code/bb_main.py build
python analysis/days_off/code/rebins.py
python analysis/days_off/code/bb_main.py main
python analysis/days_off/code/bb_main.py rest
python analysis/days_off/code/bb_main.py gain
```

### Simulations of the two-segment test

```sh
python simulations/formal/code/run.py --full --jobs 2
python simulations/supplement/run.py --full --jobs 2
python simulations/confounding/run.py --jobs 2
python simulations/threshold_smooth/run.py --jobs 2
python simulations/summarize.py
```

These programs need no data. The last one writes `simulations/results/counts.csv`. For a short trial, add `--only A_G2_0000` to the first command.

After the runs, use the programs in `paper/` to write the tables and figures. They compare several values with the published ones and stop if a result has changed.

## 3. What has been checked

The analyses were run before the programs were arranged in their present form. The arrangement changed paths, labels and file names and removed internal reports and checks. It did not change models, samples, thresholds or random seeds. One line of `replication/code/analysis_ah.py` was corrected afterwards: the shares in Table S7b now count playing times of more than 7 s, as the paper states, and no longer those of exactly 7 s (28 random and 23 algorithmic exposures). No printed number changed.

- The programs in `paper/` write the 22 tables and ten figures from the stored results. The tables agree with the paper number by number, the figures pixel by pixel.
- `content_checks/` and `platform_totals/` were run again in full with the arranged programs, from the working files of the earlier analyses. The results agreed with the stored ones to within 2e-7, and the tables and figures written from the new results were identical.
- After that correction, the main-sample part of `replication/` was run again from the raw logs. All other results were identical to the stored ones.
- For every other folder under `analysis/` and for one of the simulation programs, at least one step was computed again with the arranged programs from the original working files. The results agreed with the stored ones to within 1e-10.
- The 35 tests of the package pass.
- The complete analysis has not been repeated from the raw data with the arranged programs.

## 4. Working files

`cache/` folders and the detailed results of a new run contain records of single exposures and scores of single viewers and creators. Keep them on your own computer. `.gitignore` leaves out the data and the caches, but not the detailed results.
