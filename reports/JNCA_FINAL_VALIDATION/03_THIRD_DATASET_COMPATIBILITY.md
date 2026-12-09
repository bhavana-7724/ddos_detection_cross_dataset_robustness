# Experiment 3: Independent Third-Dataset Generalization (`CIC-DDoS2019`)

## 1. Dataset Selection, Provenance, and Independence Verification
- **Selected Dataset:** UNB **CIC-DDoS2019** (`03-11` Testing Day captures: `Portmap.csv` + `UDPLag.csv`), totaling **916,859 flows** (`8,802` Benign, `606,749` Syn, `186,960` Portmap, `112,475` UDP, `1,873` UDPLag).
- **Capture Independence:** Captured on `2018-11-03` in a separate UNB testbed network (distinct from `BCCC-cPacket-Cloud-DDoS-2024` collected `2023-12` and `CICIDS2017` collected `2017-07`).
- **Exact Feature Overlap with Training Pool:** 112 flows out of 916,859 (0.01%) share an exact H2 feature vector with the 160k training pool (zero dataset file contamination).
- **Label / Class Composition Caveat:** Across both 03-11 files combined, **99.04%** of flows are DDoS attacks (`908,057 / 916,859`) and **0.96%** (`8,802`) are Benign. Therefore raw Accuracy alone is strongly dominated by positive-class recall; **Balanced Accuracy, Macro F1, Recall, and Benign FPR** must all be inspected alongside Accuracy.

## 2. Feature Compatibility & Anomaly Audit

| Schema Aspect | BCCC-2024 | CICIDS2017 | CIC-DDoS2019 | Compatibility Status |
|---|---|---|---|---|
| Extractor | NTLFlowLyzer | CICFlowMeter | CICFlowMeter | Harmonizable (28 H2 features) |
| `Flow Duration` unit | Seconds | Microseconds | Microseconds | Divided by `1e6`, clipped `>= 1e-4 s` |
| `Fwd Header Length` overflow | Clean non-negative | Clean non-negative | **Negative int32 overflows** | Clipped at `0.0` pre-ratio |
| `Flow Bytes/s` / `Flow Pkts/s` | Direct finite | Contains `inf` when dur=0 | Contains `inf` when dur=0 | Recomputed with `dur >= 1e-4` & `log1p` |
| `SimillarHTTP` / `Inbound` | Absent | Partial/Absent | CIC-DDoS2019 specific | Excluded (incompatible) |

### Observed Raw Anomalies in CIC-DDoS2019 Files
```text
       file   rows  neg_fwd_header_len_rows  inf_flow_bytes_s  inf_flow_pkts_s
Portmap.csv 191694                     1785              9799             9800
 UDPLag.csv 725165                     6393             50699            50702
```

## 3. Unseen-Domain Results (`03_UNSEEN_DOMAIN_RESULTS.csv`)

```text
                     Task_ID  Sample_Count  Pos_Support  Neg_Support   Recall  Precision  Attack_F1  Macro_F1  Balanced_Accuracy      FPR  ROC_AUC
       T4_FinalSelected_th50        916859       908057         8802 0.017045   0.996908   0.033517  0.026377           0.505796 0.005453 0.700111
      T4_FinalSelected_thVal        916859       908057         8802 0.016850   0.997848   0.033141  0.026203           0.506551 0.003749 0.700111
      T4_FinalSelected_Dedup        127629       120612         7017 0.127624   0.996891   0.226279  0.171602           0.560392 0.006841 0.941823
T4_FinalSelected_PortmapFile        191694       186960         4734 0.000005   0.058824   0.000011  0.024026           0.498313 0.003380 0.755428
 T4_FinalSelected_UDPLagFile        725165       721097         4068 0.021463   0.997937   0.042022  0.026666           0.506798 0.007866 0.660442
           G1_BCCC_Only_th50        916859       908057         8802 0.000021   0.032095   0.000042  0.008916           0.467461 0.065099 0.250052
         G2_CICIDS_Only_th50        916859       908057         8802 0.020358   0.997141   0.039901  0.029595           0.507168 0.006021 0.730263
```

## 4. Per-Attack-Family Results (`03_ATTACK_FAMILY_RESULTS.csv`)

```text
Attack_Family          Model  Attack_Support   Recall  Precision  Attack_F1  Macro_F1      FPR  ROC_AUC
      Portmap    M3_Stacking          186960 0.000005   0.020408   0.000011  0.042809 0.005453 0.722824
      Portmap   G1_BCCC_Only          186960 0.000070   0.022184   0.000139  0.040412 0.065099 0.118042
      Portmap G2_CICIDS_Only          186960 0.000005   0.018519   0.000011  0.042786 0.006021 0.480859
          Syn    M3_Stacking          606749 0.025506   0.996908   0.049740  0.039249 0.005453 0.657403
          Syn   G1_BCCC_Only          606749 0.000000   0.000000   0.000000  0.013192 0.065099 0.310668
          Syn G2_CICIDS_Only          606749 0.030466   0.997141   0.059125  0.044004 0.006021 0.828581
          UDP    M3_Stacking          112475 0.000000   0.000000   0.000000  0.067322 0.005453 0.890319
          UDP   G1_BCCC_Only          112475 0.000009   0.001742   0.000018  0.063551 0.065099 0.144072
          UDP G2_CICIDS_Only          112475 0.000000   0.000000   0.000000  0.067287 0.006021 0.618112
       UDPLag    M3_Stacking            1873 0.000534   0.020408   0.001041  0.451107 0.005453 0.846000
       UDPLag   G1_BCCC_Only            1873 0.002670   0.008651   0.004080  0.437460 0.065099 0.155258
       UDPLag G2_CICIDS_Only            1873 0.000000   0.000000   0.000000  0.450422 0.006021 0.510313
```
