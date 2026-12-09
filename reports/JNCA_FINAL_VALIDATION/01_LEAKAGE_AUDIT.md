# Experiment 1: Data Leakage and Split-Independence Audit

## 1. Exact Duplicate & Cross-Split Overlap Audit (`01_DUPLICATE_OVERLAP.csv`)

Using exact 64-bit canonical tuple hashing across all 28 harmonized Mode H2 features (and all 78 ML-CVE features on CICIDS2017), we quantified pre-split redundancy, intra-split duplication, and train/validation/test feature collisions:

```text
               Dataset                                        Schema  Total_Flows  Unique_Feature_Vectors  Dup_Feature_Vectors_Pct  Conflicting_Feature_Groups  Test_Rows_Matching_Train  Test_Rows_Matching_Train_Pct
     BCCC-cPacket-2024       H2 (28 harmonized feats, full 70/15/15)       700774                  190478                    72.82                        1586                     77884                         74.09
     BCCC-cPacket-2024 H2 (28 harmonized feats, 80k train subsample)       700774                  190478                    72.82                        1586                     74322                         70.70
CICIDS2017-Friday-DDoS       H2 (28 harmonized feats, full 70/15/15)       225745                  211415                     6.35                          25                      2475                          7.31
CICIDS2017-Friday-DDoS H2 (28 harmonized feats, 80k train subsample)       225745                  211415                     6.35                          25                      2040                          6.02
CICIDS2017-Friday-DDoS       Raw ML-CVE (78 features, full 70/15/15)       225745                  223112                     1.17                           0                       473                          1.40
```

**Critical Correction to Historical Audit:** `src/paper_final/execute_final_pipeline.py` previously reported duplicate counts using `X_tr.isin(X_te.to_dict('list')).all(axis=1)` (column-wise set containment rather than exact row-vector equality) and performed deduplication *post-split on the test set only*. Under exact tuple matching, **70.7%–74.09% of BCCC random-split test flows** and **6.02%–7.31% of CICIDS2017 Friday random-split test flows** match an exact training feature vector.

## 2. Group, Host-Pair, and Temporal Session Correlation (`01_GROUP_OVERLAP.csv`)

```text
               Dataset          Grouping_Rule  Total_Unique_Groups  Groups_Shared_Train_Test  Test_Flows_From_Train_Groups_Pct
     BCCC-cPacket-2024     Undirected_IP_Pair                31385                     11446                             97.97
     BCCC-cPacket-2024       Directed_IP_Pair                37704                     12865                             97.47
     BCCC-cPacket-2024 HostPair_DstPort_Proto               316310                     36130                             64.46
     BCCC-cPacket-2024     IPPair_1Min_Bucket               157403                     24405                             82.98
     BCCC-cPacket-2024           Capture_Date                    5                         5                            100.00
     BCCC-cPacket-2024        Attack_Activity                   26                        26                            100.00
CICIDS2017-Friday-DDoS     Undirected_IP_Pair                 3940                      2063                             99.59
CICIDS2017-Friday-DDoS       Directed_IP_Pair                 6963                      2225                             98.41
CICIDS2017-Friday-DDoS HostPair_DstPort_Proto                33142                      3739                             88.17
CICIDS2017-Friday-DDoS     IPPair_1Min_Bucket                11216                      2911                             96.94
```

### Metadata Structural Limitations Discovered
1. **CICIDS2017 Friday DDoS Single-Pair Confinement:** Extracting `Source IP` and `Destination IP` from `GeneratedLabelledFlows.zip` reveals that **100.0% of DDoS attack flows (128,027 / 128,027)** occur between a single undirected IP pair (`172.16.0.1 <-> 192.168.10.50`) within a single 21-minute burst (`2017-07-07 03:56` to `04:16`). Consequently, an IP-pair group-disjoint supervised split on Friday DDoS is infeasible.
2. **BCCC Capture-Day Class Confinement:** Days 1 and 2 (`2023-12-14` with 105,087 flows; `2023-12-16` with 189,678 flows) contain **0 Attack and 0 Suspicious flows** (100% Benign). Attacks occur solely on Days 3 (`2023-12-18`, 220,276 Attack / 31,808 Suspicious) and 4 (`2023-12-19`, 8,193 Attack / 27,296 Suspicious).
3. **BCCC IP-Pair Dominance:** Although BCCC spans 31,385 undirected IP pairs (8,162 with attack labels), a single pair (`10.0.6.142 <-> 130.63.226.46`) accounts for 131,096 attack flows (>45% of all Attack+Suspicious records).

## 3. Split-Protocol Comparison (`01_SPLIT_PROTOCOL_COMPARISON.csv`)

```text
                        Protocol_ID                Dataset  Train_N  Test_N  Test_Pos  Train_Test_Feat_Overlap_Pct  Test_Recall  Test_Attack_F1  Test_FPR  Test_ROC_AUC
                  A_Original_Random      BCCC-cPacket-2024    80000  105117     43137                        70.70     0.839511        0.904017  0.012375      0.962119
        A_Original_Random_FullTrain      BCCC-cPacket-2024   490541  105117     43137                        74.09     0.841459        0.905447  0.011972      0.963026
            B_PreSplit_Deduplicated      BCCC-cPacket-2024   132224   28334     15424                         0.00     0.897238        0.930854  0.036483      0.980940
          C1_Group_Disjoint_IP_Pair      BCCC-cPacket-2024   457254  121760     39120                        61.45     0.698338        0.814824  0.007454      0.852806
C2_Unseen_Attack_Family_With_Benign      BCCC-cPacket-2024   510944   88712     26732                        65.47     0.742182        0.837732  0.012811      0.940190
       D1_BCCC_Capture_Day4_Holdout      BCCC-cPacket-2024   523000   85479     35489                        51.58     0.580011        0.698390  0.057491      0.823601
     D2_BCCC_Chronological_70_15_15      BCCC-cPacket-2024   490541  105117     48978                        49.28     0.528829        0.676964  0.029249      0.790545
                  A_Original_Random CICIDS2017-Friday-DDoS    80000   33862     19204                         6.02     0.999219        0.999453  0.000409      0.999980
            B_PreSplit_Deduplicated CICIDS2017-Friday-DDoS   147973   31709     19118                         0.00     0.999215        0.999477  0.000397      0.999996
          C1_Group_Disjoint_IP_Pair CICIDS2017-Friday-DDoS        0       0         0                          NaN          NaN             NaN       NaN           NaN
    D_CICIDS_Chronological_65_15_20 CICIDS2017-Friday-DDoS   146734   45149     11359                        12.31     0.995510        0.992539  0.003522      0.999808
```

## 4. What Leakage Risks Were Ruled Out vs. What Risks Remain
- **Ruled Out:** Feature-identifier leakage (IPs, ports, timestamps, flow IDs excluded from H2), preprocessing-scaler leakage (training-only statistics), and label-overlap artifacts under pre-split deduplication (Protocol B maintains strong performance with 0% overlap).
- **Remaining Qualification:** Random-flow splits overestimate stability relative to group-disjoint IP-pair splits and day-separated Day-4 holdout splits on BCCC, where unseen host-pair and unseen capture-day traffic exhibit measurable distribution shift. Moreover, CICIDS2017 Friday DDoS represents a single attacker-victim pair and single 21-minute burst, requiring an independent third dataset (Experiment 3) to claim genuine domain generalization.
