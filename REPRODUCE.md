# An Algorithm-Dependent Sweet Spot: The Inverted U-Shaped Relationship Between Short-Video Duration and the Matching Gain from Recommendation

Reproduction guide

Run all commands from the root of the repository, with the environment described in [README.md](README.md).

## 1. Sources for the paper and the detail files

Run the ten commands in README.md in order. The first five build the detail tables. The next two build the paper tables and plots. The last three draw the detail plots. The scripts check selected estimates before writing output. The plots require Palatino Linotype. Section 4.3 describes the shape test for Models 1 and 2. Table 2 also reports matching gain (Model 3, Equation (1)) and taste fit (Model 4). Table 3 covers robustness in Section 5.5. Table 4 and Figure 4 compare videos within creators in the second sample in Section 5.6.

### Rebuild tables and figures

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

### Paper

Program and output paths are relative to `paper/`. D numbers in this table refer to CSV files in `details/tables/`. Result paths start under `analysis/`. The common duration limits for the data figures and Table 2 come from `gain/results2/results.json` (`bins`).

| Item | Program | Inputs | Output |
|---|---|---|---|
| Table 1 | `tables.py` | D1a–b, video count and capped exposure means | `tables/Table1.csv` |
| Table 2 | `tables.py` | D1a, D2, D3, D5, `measures/results/curve_Rcap_O1.json`, `measures/results/curve_Scap_O1.json`, `gain/results2/results.json` (all.meta), `scales/results/results.json` (L1) | `tables/Table2.csv` |
| Table 3 | `tables.py` | D3, D15a, D23a, D17b, D7, D8 and `content_checks/results/results.json` (F.one.tests[2:4]) | `tables/Table3.csv` |
| Table 4 | `tables.py` | D6a, `fixed_effects/results/K2_cap_O1.json` (meta.authors and meta.cross_authors) and the same duration limits as Table 2 | `tables/Table4.csv` |
| Figure 1 | Finished research model | No computation | `figures/Figure1.png` |
| Figure 2 | `figures.py` | Both capped O1 curves from Table 2 and `gain/results2/results.json` (all.results.O1) | `figures/Figure2.png`, `figures/Figure2.pdf` |
| Figure 3 | `figures.py` | `gain/results/results.json` (L1) | `figures/Figure3.png`, `figures/Figure3.pdf` |
| Figure 4 | `figures.py` | `fixed_effects/results/K0_cap_O1.json`, `fixed_effects/results/K3_cap_O1.json` | `figures/Figure4.png`, `figures/Figure4.pdf` |

### Detail tables and figures

Program and output paths are relative to `details/`. A module name stands for `analysis/<module>/results/`. Here `gain` includes `results2/` and `fine_taste` includes `results_g/`. The gain plots also check the indicated CSV tables. Each table ends with a Notes row.

| Item | Content | Program | Stored results | Output |
|---|---|---|---|---|
| Table D1 | Sample counts and engagement means | `engagement_tables.py` | `measures`, `replication` | `tables/TableD1.csv` |
| Table D2 | Capped exposure curves by outcome | `engagement_tables.py` | `measures` | `tables/TableD2.csv` |
| Table D3 | Matching gain on several scales | `gain_tables.py` | `gain`, `scales` | `tables/TableD3.csv` |
| Table D4 | Two-segment tests for exposures and gain | `gain_tables.py` | `splits`, `measures`, `replication`, `gain_two_segment` | `tables/TableD4.csv` |
| Table D5 | Taste fit and staying under random exposure | `gain_tables.py` | `gain`, `scales`, `content_checks` | `tables/TableD5.csv` |
| Table D6 | Fixed effects in both samples | `engagement_tables.py` | `fixed_effects` | `tables/TableD6.csv` |
| Table D7 | Consumption-related and other videos | `gain_tables.py` | `gain`, `topics` | `tables/TableD7.csv` |
| Table D8 | Gains for long views, profile visits and likes | `gain_tables.py` | `gain` | `tables/TableD8.csv` |
| Table D9 | Simulation frequencies outside the paper | `simulation_table.py` | `simulations/results/counts.csv` | `tables/TableD9.csv` |
| Table D10 | Engagement curves with all exposures | `engagement_tables.py` | `measures` | `tables/TableD10.csv` |
| Table D11 | Viewer and video subgroup contrasts | `engagement_tables.py` | `measures` | `tables/TableD11.csv` |
| Table D12 | Viewer characteristics and matching | `engagement_tables.py` | `measures` | `tables/TableD12.csv` |
| Table D13 | Replication and differences across feeds | `engagement_tables.py` | `replication` | `tables/TableD13.csv` |
| Table D14 | Platform measures and recorded playing time | `engagement_tables.py` | `platform_totals`, `replication` | `tables/TableD14.csv` |
| Table D15 | Content controls, outcome definition and clustering | `gain_tables.py` | `content_checks` | `tables/TableD15.csv` |
| Table D16 | Taste measures and the share of gain explained | `gain_tables.py` | `gain`, `scales`, `fine_taste`, `content_checks` | `tables/TableD16.csv` |
| Table D17 | Exposure timing and matching gain | `gain_tables.py` | `gain`, `timing` | `tables/TableD17.csv` |
| Table D18 | Advertising videos across positive durations | `engagement_tables.py` | `replication`, `platform_totals/results/ads.json` | `tables/TableD18.csv` |
| Table D19 | Monthly totals in the video sample | `engagement_tables.py` | `platform_totals` | `tables/TableD19.csv` |
| Table D20 | Adjusted platform measures by duration | `engagement_tables.py` | `platform_totals` | `tables/TableD20.csv` |
| Table D21 | Engagement at the long end of the duration range | `engagement_tables.py` | `platform_totals` | `tables/TableD21.csv` |
| Table D22 | Within-creator comparisons in the video sample | `engagement_tables.py` | `platform_totals` | `tables/TableD22.csv` |
| Table D23 | Alternative stay thresholds for gain, shape and taste fit | `threshold_table.py` | `thresholds/results/gain_taste.json`, `thresholds/results/shapes.json`, `thresholds/results/viewer_shapes.json` | `tables/TableD23.csv` |
| Table D24 | Staying and matching gain on working and non-working days | `days_off_table.py` | `days_off/results/main.json`, `days_off/results/rest.json`, `days_off/results/gain.json` | `tables/TableD24.csv` |
| Figure D1 | Stay rates by exposure and weighting method | `paired_figures.py` | `measures`, `content_checks/results/curves.json` | `figures/FigureD1.png`, `figures/FigureD1.pdf` |
| Figure D2 | Matching gain, differences, ratios and log odds | `gain_figures.py` | `gain`, `scales`, `D3` | `figures/FigureD2.png`, `figures/FigureD2.pdf` |
| Figure D3 | Taste fit on probability and log-odds scales | `gain_figures.py` | `gain`, `scales`, `D5` | `figures/FigureD3.png`, `figures/FigureD3.pdf` |
| Figure D4 | Stay and long-view gains by consumption topic status | `gain_figures.py` | `gain`, `topics`, `D7` | `figures/FigureD4.png`, `figures/FigureD4.pdf` |
| Figure D5 | Gains for three other engagement outcomes | `gain_figures.py` | `gain`, `D8` | `figures/FigureD5.png`, `figures/FigureD5.pdf` |
| Figure D6 | Algorithmic stay rates in the two samples | `engagement_figures.py` | `replication` | `figures/FigureD6.png`, `figures/FigureD6.pdf` |
| Figure D7 | Viewer tolerance and adjusted stay rates | `engagement_figures.py` | `measures` | `figures/FigureD7.png`, `figures/FigureD7.pdf` |
| Figure D8 | Four other outcomes under both exposure modes | `engagement_figures.py` | `measures` | `figures/FigureD8.png`, `figures/FigureD8.pdf` |
| Figure D9 | Click rates across four feeds | `engagement_figures.py` | `replication` | `figures/FigureD9.png`, `figures/FigureD9.pdf` |
| Figure D10 | Monthly likes and exposures by duration | `paired_figures.py` | `platform_totals` | `figures/FigureD10.png`, `figures/FigureD10.pdf` |

### Numbers and comparisons in the text

Paths start under `analysis/`. Array positions start at zero. R denotes random exposure and S algorithmic exposure. The index links the findings to the tables, including the calculations behind rounded comparisons. G1 to G10 follow the rows of Table 2 in order of increasing duration. pp denotes percentage points.

| Section | Quantity | File and field |
|---|---|---|
| 1, 4.1 | 8 April–8 May 2022, intervention 22 April–8 May | Pure logs `log_standard_4_08_to_4_21_pure.csv`, `log_standard_4_22_to_5_08_pure.csv` and `log_random_4_22_to_5_08_pure.csv`. See `gain/code2/boot.py`, `dates()` (`date`, 20220422–20220508). |
| 4.1 | Main feed, 99% of random exposures before video filters | `replication/results/random_tabs.json`, `tabs["1"]` / `total` = 1,178,025 / 1,186,059. `main_percent` rounds to 99.32%. |
| 4.1 | Minimum 7 s and trimming at the 1st and 99th percentiles | `kuai/code/run.py`, `basic()` and `logs()`. `measures/results/check.json`, `trim` (seconds). |
| 4.1 | 6,786 videos by 5,846 creators. About 1.06 million R and 0.98 million S exposures, each reaching over 26,000 viewers. | `replication/results/sample_P.json`, `R.after` and `S.after` (`videos`, `authors`, `n`, `users`). Counts are 1,062,742 and 976,978 exposures for 27,000 and 26,418 viewers. |
| 4.1, 4.2 | 8–510 s, mean 104.5 s, median 80.8 s. Ten duration groups with lower bounds of about 8, 15, 25, 41, 63, 81, 100, 129, 169 and 232 s. | `measures/results/check.json`, `bins` (observed ranges). `measures/results/descriptives.json`, `duration[1]` and `duration[5]`. Table 2 uses `gain/results2/results.json`, `bins`. |
| 4.1 | About 135,000 R and 104,000 S exposures after the cap of 20 per video and type | `replication/results/sample_P.json`, `R.cap.n` = 134,529 and `S.cap.n` = 104,159. |
| 4.1 | KuaiRand-1K panel of 1,000 viewers. Second sample of about 5.5 million exposures, 2.09 million videos and 680,000 creators. | The panel size describes the source dataset [10]. `replication/results/sample_K.json`, `S.cap` gives `n` = 5,534,319, `videos` = 2,086,913, `authors` = 680,761 and `users` = 991 after selection. Few of these videos had random exposure (compare `R.cap.videos` with `S.cap.videos`). The original panel count is not archived here. |
| 1, 4.2 | Staying means watching for more than 7 s. Agreement above 98% between the click indicator and playing for more than 7 s | `replication/results/agree_Rall.json` and `replication/results/agree_Sall.json`, minimum of `agree` across groups in each file. |
| 4.2, 4.3 | Exposure coded R = 0, S = 1. Staying and group membership are binary. | `gain/code2/check.py`, `pdesign()` (`s = i >= n`, `binid`, `Y`). `gain/code2/boot.py`, `dates()` checks `Y` against `is_click` for staying. |
| 4.2 | First-level taste fit from 8–21 April (two weeks), range 0–1. At least 20 prior exposures leaves 13,700 viewers. | `gain/code/ap.py`, `base`, `N >= 20` and `M[ok]` (percentile ranks). `gain/results/results.json`, `L1.meta.G`. |
| 4.3 | Common period, 5,465 videos and about 0.86 million R and 0.21 million S exposures | `gain/results2/results.json`, `sample.videos`, `sample.R_both` = 861,598 and `sample.S_both` = 211,807 before singleton removal. |
| 4.3 | 50 random half-splits for Models 1 and 2. One-sided levels of 0.05 for Models 1 and 2 and 0.025 with Holm adjustment for Models 3 and 4. | `measures/results/curve_Rcap_O1.json` and `measures/results/curve_Scap_O1.json`, length of `peaks`. See `kuai/code/run.py` (`shape`) and `gain/code2/models.py` and `gain/code/ap.py` (`holm`). |
| 4.3 | Intermediate groups and clustering | Table 2, Models 1–2 use a peak selected on other creators, Model 3 uses G6 and Model 4 averages G5–G7. Cluster by creator in Models 1–3 and by viewer in Model 4 and Table 4. |
| 5.1 | Stay rates of 48.3% under S and 18.3% under R. Watch time, completion and likes were also higher under S. | Table 1 and D1b, Up to 20 rows. |
| Abstract, 1, 5.2, 6, 6.1, 7 | Under S the stay rate rose from 42.63% to 52.51% at 81–100 s and fell to 45.65%. Both p < 0.001. | Table 2, Model 2, G1, G6 and G10 and the two split-sample tests. Figure 2a and D2. |
| Abstract, 1, 5.2, 6, 6.1, 7 | Under R the rate was about 18–20% through roughly two minutes and lowest for G10 (15.97%). Only the decline was significant (p = 0.002, rise p = 1.000). | Table 2, Model 1. In `measures/results/curve_Rcap_O1.json`, 100 × `mean[0:7]` ranges from 17.84 to 19.68. |
| 5.3 | The adjusted stay rate was higher under S in all ten groups. The advantage varied with duration. | Compare Models 2 and 1 row by row in Table 2. Model 3 tests differences in gain in the common period. |
| Abstract, 1, 5.3, 6.2, 7 | The matching gain rose to G6 and then fell. G6 exceeded G1 by 8.97 pp and G10 by 5.27 pp (both p < 0.001). | Table 2, Model 3, Figure 2b and D3, Fixed effects, all exposures. |
| 5.3 | Broad peak around one to two minutes. Adjacent groups were within about 1.3 pp and the next groups about 3 pp below the maximum. | Table 2, Model 3 and D3. Subtract G5 and G7 from G6 (0.65 and 1.33 pp), then G4 and G8 (2.97 and 2.95 pp), using the printed estimates. |
| 5.3 | The ratio of the two stay rates was highest for G6 (2.41, against 1.80 for G1 and 2.16 for G10) | `content_checks/results/results.json`, `D.a[i] / D.r[i]` at i = 0, 5, 9 (D3, Rate ratio). In the common period, weight videos by the harmonic mean of their two exposure counts. D3 uses half that mean, which gives identical weighted rates. These ratios use the common-period rates, separate from Models 1 and 2. |
| 5.4 | Best versus poorest fit under R gave 8.46 pp overall. The largest single estimate was 10.50 pp at 41–63 s. | `gain/results/results.json`, `L1.pool`, D16a, Pooled, first linear measure. Table 2, Model 4, G4 and Figure 3. |
| Abstract, 1, 5.4, 5.5, 6.1 | The taste-fit advantage at 63–129 s exceeded that at the short end by 1.47 pp (p = 0.007) and at the long end by 3.00 pp (p < 0.001). | Table 2, Model 4 and D5, linear fixed effects. Compare the mean for G5–G7 with G1 and G10. |
| 5.4 | Mean fit about 0.50 under R and 0.65–0.70 under S | `gain/results2/results.json`, `L2.R` and `L2.S` across the ten groups. The S endpoints round to two decimals. |
| 5.4, 6.3 | Better fit would account for about 5% of the rise in gain from G1 to G6. | D16c, first measure, product of coefficient and difference in means, G6 minus G1. See `gain/results2/results.json`, `L3.common_period.pct[0]`. |
| 4.3, 5.5 | The inverted U remained with the mean of G5–G7, other stay thresholds, a cap on exposures or timing controls. | Table 3. See `content_checks/results/results.json`, `F.one.tests[2:4]` for the mean, D23a for thresholds, D3 for the cap and D17b for timing. |
| 5.5, 6.3 | Allowing gain to vary by topic and other video features reduced the rise, which remained significant. | Table 3, Content of the videos, and D15a, G6 minus G1. |
| 5.5 | The inverted U remained significant with clustering by viewer and creator and in the split-sample two-segment test with machine-learning adjustment (p = 0.016). | D15b, both two-way t statistics for the platform indicator with all exposures and no topic adjustment. D4b, All videos, Difference in stay rates, Cross-validated (`gain_two_segment/results/results.json`, common period, Y1, cv). |
| 5.5 | H1 showed stronger evidence at the long end. Model 1 showed only a decline at every threshold. With viewer fixed effects the shape varied and a rise appeared at 10 s. | D23b and D23c, Random, up to 20. Compare the rise and fall p-values across thresholds. |
| 5.5 | H3 held at the long end at every threshold. The short-end comparison missed the 0.025 level at 5 s (p = 0.034) and without fixed effects (p = 0.091). | D23d, first measure, both contrasts. D5, “Linear, same controls as logit model (pp)”, Holm-adjusted p immediately below G5–G7 minus G1 (`scales/results/results.json`, `LP.tests.holm[0]`). |
| 5.5, 6.3 | The finer measure supported H3 with linear fixed effects and would account for about 14% of the rise in gain. | `fine_taste/code/ay.py` uses second-level topics and all earlier main-feed videos. D16a, finer linear measure, both contrasts. D16c, finer measure, product of coefficient and difference in means, G6 minus G1. |
| 5.5 | With finer fit the short-end comparison was insignificant at lower thresholds and in logit models. The long-end logit result varied by specification. | D23d, finer measure at 3 and 5 s. D16a and D16b, finer logit coefficients and Holm-adjusted p-values for both contrasts across samples and history definitions. |
| 5.5, 6.2 | Consumption-related videos had their highest gain at intermediate durations but a lower overall gain than other videos. | Table 3 and D7, stay rate columns, Group 3 versus Groups 1 and 5 and Overall gain (all durations). |
| 5.5, 6.1 | Gains for long views and profile visits showed an inverted U. The gain for likes was highest for the shortest videos. | Table 3, Other outcomes, and D8, all exposures, comparing G1–G10 for each outcome. |
| 5.6 | About 205,000 of 680,000 creators span duration groups | `fixed_effects/results/K2_cap_O1.json`, `meta.cross_authors` = 204,577 among `meta.authors` = 370,188 retained creators. The full count is `replication/results/sample_K.json`, `S.cap.authors` = 680,761. |
| 5.6 | In the second sample the peak was at 63–81 s without fixed effects. Highest minus shortest was 6.32, 4.15, 2.94 and 0.54 pp with neither, viewer, creator and both effects, respectively. | Table 4 and D6a, highest group in each column. Figure 4 compares the first and last specifications. |
| Abstract, 1, 5.6, 6, 6.2, 7 | With both effects the rise was no longer significant (p = 0.261) and rates were lower beyond about two minutes. The decline was significant in all four models (p < 0.001). | Table 4, split-sample rise and decline tests and G8–G10 in the last column. D6a. |
| 6.3 | Under random exposure the disadvantage of long videos was not significantly smaller on non-working days. | Table D24, panel (a). Compare `stat` and its one-sided `p_perm` for `daytime` and `evening` in `days_off/results/main.json` and `all_day` in `days_off/results/rest.json`. The regression coefficient is `beta`. |
| 6.3 | No inverted U in algorithmic clicks in the three other scenarios | `replication/results/tab0_S_cap_O1.json`, `tab2_S_cap_O1.json` and `tab4_S_cap_O1.json` in the same directory, `test.shape` and `test.hit` (D13d). |
| 6.3 | Few advertisements were available for a separate duration analysis in the main sample. | D18e–f, advertising videos in the main feed in Pure, split into two duration groups. |

The keys of `content_checks/results/results.json` have these meanings.

- `base` and `cap` are Model 3 (Equation (1)) with all exposures and with at most 20 exposures per video.
- `A1` and `A2` let the gain differ between first-level and between second-level topic categories. `A3h` adds the other attributes of the videos to `A1`. `A4base` and `A4` use only the videos of the 16 categories with at least five videos in each of duration groups 1, 6 and 10, without and with the adjustment for topics. In `coverage`, -1 stands for a missing category.
- `C1` and `C1cap` replace the platform's indicator by the recorded playing time. `C2` compares the two, `C3` uses the recorded playing time in the model with viewer effects under random exposure, and `C4` uses it in the model of taste fit.
- `D` holds the stay rates of Figure D1, in percent. `F.one.tests[2:4]` compares the mean of G5–G7 with G1 and G10. `F` also holds the simulated position of the peak, with shares as fractions.
- `one` stands for clustering by creator, and by viewer in the models of taste fit. `two` stands for clustering by both.

## 2. Running the analyses again

### Before you start

1. Place the KuaiRand files under `data/KuaiRand/` as shown in README.md.
2. Work in a separate copy of the repository. In that copy, delete every `results`, `results2` and `results_g` folder under `analysis/`. The stored results are shortened summaries, and the programs skip steps whose results already exist, so old and new results must not be mixed.
3. Use 64-bit Windows for the programs in `fine_taste/`, `collaborative/` and `timing/`. They limit their own memory with a Windows function. The highest limit is 5.9 GB. The other programs do not depend on Windows.
4. Stop at the first command that fails. Repeating a command continues from the finished steps, except where noted.

Use ordinary Python script invocation as shown below. Under isolated mode, the simulation runners for confounding and the second simulation family need their own script directory on the import path to load the local `fast.py`.

The commands in this part take many hours in total. On the original computer the three programs called `run_full.py` took about 120 minutes (`measures`), 56 minutes (`replication`) and 94 minutes (`fixed_effects`).

### Engagement and replication

```sh
python -I -B analysis/replication/code/random_tabs.py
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

`random_tabs.py` reads the unfiltered random log from `data/KuaiRand/Pure/KuaiRand-Pure/data/` by default. An optional directory argument overrides this location. It writes only aggregate counts and the main-feed percentage to `analysis/replication/results/random_tabs.json`.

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

The second command needs the caches of `fixed_effects`, `gain` and `fine_taste` and the results of `scales`. It first computes the gain of Table D3 again and stops if the result differs. Hashtags are counted in the titles, and the 59 videos of the common period without a title get the median. The first 20,000 rows of the caption file hold all titles needed. Start with empty caches when an input has changed.

### Stay thresholds

Run these after the full fixed-effects, measures, finer taste and content checks above. Keep the caches and the full fixed-effects results, including PR and PS for both exposure limits. The compact files distributed with the repository alone cannot replace those inputs.

```sh
python analysis/thresholds/code/gain_taste.py
python analysis/thresholds/code/shapes.py
python analysis/thresholds/code/viewer_shapes.py
```

The first command uses the common-period design and the two taste measures. The second fits Models 1 and 2 with the full controls. The third adds viewer effects with reduced controls. Each writes a JSON file under `analysis/thresholds/results/` with the same stem as the program. In the gain file `10*` means videos longer than 10 s. The shape files call this `10long` and use `platform` or `O1` for the platform indicator.

### Days off

```sh
python analysis/days_off/code/bb_main.py build
python analysis/days_off/code/rebins.py
python analysis/days_off/code/bb_main.py main
python analysis/days_off/code/bb_main.py rest
python analysis/days_off/code/bb_main.py gain
```

### Additional simulations of the two-segment test

```sh
python simulations/formal/code/run.py --full --jobs 2
python simulations/supplement/run.py --full --jobs 2
python simulations/confounding/run.py --jobs 2
python simulations/threshold_smooth/run.py --jobs 2
python simulations/summarize.py
```

The paper uses the split-sample two-segment test only in Section 5.5. It does not report this simulation study. These programs need no data. The last one writes `simulations/results/counts.csv`. For a short trial, add `--only A_G2_0000` to the first command.

After the runs, run the ten table and figure commands in README.md in order. They compare several values with the published ones and stop if a result has changed.

## 3. What has been checked

The earlier analyses were run before the programs were arranged in their present form. The arrangement changed paths, labels and file names and removed internal reports and checks. It did not change models, samples, thresholds or random seeds. One line of `replication/code/analysis_ah.py` was corrected afterwards: the shares in Table D14b now count playing times of more than 7 s, as defined in Section 4.2, and no longer those of exactly 7 s (28 random and 23 algorithmic exposures). No printed number changed.

For this revision, all four paper tables were regenerated from stored results. Every cell and each note matched the corresponding manuscript table exactly. The main-feed share was recomputed from the raw random log. No estimates changed.

A clean copy regenerated 28 CSV tables (24 detail and four paper tables) and 13 data figures (ten detail and three paper figures), each in PNG and PDF. All 54 generated files matched byte for byte. The finished diagram (Figure 1) was kept unchanged. In an earlier check, the random capped shape test was repeated from cached data for the platform indicator and the 5 s threshold. Both matched the stored results exactly.

Earlier checks on the arranged programs were as follows.

- `content_checks/` and `platform_totals/` were run again in full with the arranged programs, from the working files of the earlier analyses. The results agreed with the stored ones to within 2e-7, and the tables and figures written from the new results were identical.
- After that correction, the main-sample part of `replication/` was run again from the raw logs. All other results were identical to the stored ones.
- For every other analysis folder present at that time and for one of the simulation programs, at least one step was computed again with the arranged programs from the original working files. The results agreed with the stored ones to within 1e-10.

The 35 package tests pass in this release.
The complete analysis has not been repeated from the raw data with the arranged programs.

## 4. Working files

`cache/` folders and the detailed results of a new run contain records of single exposures and scores of single viewers and creators. Keep them on your own computer. `.gitignore` leaves out the data and the caches, but not the detailed results.
