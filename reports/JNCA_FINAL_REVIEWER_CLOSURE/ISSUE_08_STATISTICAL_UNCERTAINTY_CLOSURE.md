# Issue 8 Closure Report: Statistical Uncertainty & Effective Sample Size Qualification

**Status:** CLOSED

- **`08_STATISTICAL_UNCERTAINTY/CLUSTER_STRUCTURE.csv` & `UNCERTAINTY_INTERVALS.csv` (`B = 1,000` uniform cluster & row replicates):**
  - `BCCC Test` (`105,117` flows) comprises `13,430` undirected host-pair clusters, yet cluster sizes are heavily right-skewed (`max cluster = 19,407` = `18.46%` of flows, `Size CV = 24.90`, `HHI = 0.04625`, effective sample size **`1/HHI = 21.62`** clusters).
  - Row i.i.d. bootstrap F1 range `[90.06%, 90.50%]` (width `0.44 pp`) ignores intra-cluster correlation; host-pair cluster resampling yields `[71.93%, 95.56%]` (width `23.64 pp`, `~53.6x` wider at `0.50`), and 5-minute time-window block resampling yields `[80.88%, 94.93%]`.
  - `CICIDS_Fri_Test` concentrates `100%` of its `19,204` attacks inside `1` single host pair out of `2,164` (`1/HHI = 1.999`), causing **`347 / 1,000` cluster bootstrap draws to contain zero positive flows** (degenerate undefined recall/F1 skipped).
  - Cluster-paired F1 differences between `M3_Stacking` and `M3_CatBoost`, `M3_XGBoost`, and `M3_RF` all include `0.0` (`[-0.96, +2.05]`, `[-1.10, +1.78]`, `[-1.65, +0.97]` pp).
- **Strict Qualification:** All cluster intervals are explicitly qualified as **descriptive sensitivity bounds**, NOT valid asymptotic confidence intervals under i.i.d. sampling assumptions.

| Domain | Resampling_Method | Threshold | Replicates_Valid | Zero_Pos_Skipped | Units_Resampled | F1_Point | F1_CI95_Lo | F1_CI95_Hi | F1_Width_pp |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| BCCC_Test | Row_IID_Bootstrap | 0.5 | 1000 | 0 | 105117 | 0.9027380416123888 | 0.9005912003973808 | 0.9050002354219384 | 0.4409035024557695 |
| BCCC_Test | HostPair_Cluster_Bootstrap | 0.5 | 1000 | 0 | 13430 | 0.9027380416123888 | 0.7192578047351081 | 0.955621011034816 | 23.6363206299708 |
| BCCC_Test | TimeWindow_Block_Bootstrap | 0.5 | 1000 | 0 | 390 | 0.9027380416123888 | 0.8088000673976946 | 0.9493122778396348 | 14.05122104419403 |
| BCCC_Test | Row_IID_Bootstrap | 0.8 | 1000 | 0 | 105117 | 0.9046999169363136 | 0.902528068860862 | 0.906765018472608 | 0.4236949611746143 |
| BCCC_Test | HostPair_Cluster_Bootstrap | 0.8 | 1000 | 0 | 13430 | 0.9046999169363136 | 0.7233468476346702 | 0.9563691011240266 | 23.302225348935647 |
| BCCC_Test | TimeWindow_Block_Bootstrap | 0.8 | 1000 | 0 | 390 | 0.9046999169363136 | 0.8098576399373275 | 0.9508051192056032 | 14.094747926827557 |
| CICIDS_Fri_Test | Row_IID_Bootstrap | 0.5 | 1000 | 0 | 33862 | 0.9992446933194428 | 0.998958687192112 | 0.999510538675072 | 0.0551851482959886 |
| CICIDS_Fri_Test | HostPair_Cluster_Bootstrap | 0.5 | 653 | 347 | 2164 | 0.9992446933194428 | 0.9991145833333334 | 0.9994131059473929 | 0.0298522614059493 |
| CICIDS_Fri_Test | TimeWindow_Block_Bootstrap | 0.5 | 1000 | 0 | 47 | 0.9992446933194428 | 0.9984766794035858 | 0.9995954262813128 | 0.1118746877727061 |
| CICIDS_Fri_Test | Row_IID_Bootstrap | 0.8 | 1000 | 0 | 33862 | 0.9992183428869202 | 0.9989219264374078 | 0.999505176114966 | 0.0583249677558295 |
| CICIDS_Fri_Test | HostPair_Cluster_Bootstrap | 0.8 | 653 | 347 | 2164 | 0.9992183428869202 | 0.9991662758584752 | 0.999244378436124 | 0.0078102577648619 |
| CICIDS_Fri_Test | TimeWindow_Block_Bootstrap | 0.8 | 1000 | 0 | 47 | 0.9992183428869202 | 0.998706056699304 | 0.9995771161699888 | 0.0871059470684665 |
