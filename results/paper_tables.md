# Bảng số cho paper

Sinh bởi `analysis/paper_tables.py` từ CSV theo từng episode; Holm trong từng họ (docs/PAPER_OUTLINE.md mục 3). Cột cuối đối chiếu với bảng tự động trong README.

### Bảng 1 (F-A): adaptive horizon so với h cố định

| So sánh (A − B) | Phạm vi | Success A / B (%) | Hiệu, điểm % [CI 95%] | p McNemar | p Holm | n cặp | Khớp README |
|---|---|---|---|---|---|---|---|
| `v5090:aac` − `v5090:fixed_10` | tất cả | 25.4 / 25.9 | **-0.5 [-2.6; +1.7]** | 0.676 | 0.849 | 2460 | ✓ |
| `v5090:duac` − `v5090:fixed_10` | tất cả | 24.3 / 25.9 | **-1.5 [-3.7; +0.5]** | 0.161 | 0.608 | 2460 | ✓ |
| `v5090:aac` − `v5090:vanilla` | tất cả | 25.4 / 22.7 | **+2.7 [+0.7; +4.7]** | 0.013 | 0.092 | 2460 | ✓ |
| `lib:aac` − `lib:fixed_10` | suites: libero_10_object/libero_10_env | 67.5 / 70.5 | **-3.0 [-5.3; -0.6]** | 0.020 | 0.120 | 1000 | ✓ |
| `lib:duac` − `lib:fixed_10` | suites: libero_10_object/libero_10_env | 68.5 / 70.5 | **-2.0 [-4.5; +0.6]** | 0.152 | 0.608 | 1000 | ✓ |
| `rc5090:duac` − `rc5090:fixed_50` | tất cả | 20.0 / 25.0 | **-5.0 [-14.0; +5.0]** | 0.424 | 0.849 | 100 | ✓ |
| `rc5090:aac` − `rc5090:fixed_50` | tất cả | 15.0 / 25.0 | **-10.0 [-20.0; +0.0]** | 0.099 | 0.494 | 100 | ✓ |

### Bảng 2 (F-B): medoid so với một mẫu, theo benchmark và checkpoint

| So sánh (A − B) | Phạm vi | Success A / B (%) | Hiệu, điểm % [CI 95%] | p McNemar | p Holm | n cặp | Khớp README |
|---|---|---|---|---|---|---|---|
| `vclu:medoid_h8` − `vclu:sample0_h8` | tất cả | 36.6 / 24.3 | **+12.3 [+10.3; +14.4]** | 0.000 | 0.000 | 2460 | ✓ |
| `vpi0:medoid_h8` − `vpi0:sample0_h8` | tất cả | 36.0 / 32.4 | **+3.6 [+1.6; +5.4]** | 0.000 | 0.001 | 2460 | ✓ |
| `libclu:medoid_h8` − `libclu:sample0_h8` | suites: libero_10 | 95.8 / 93.4 | **+2.4 [-0.0; +4.8]** | 0.081 | 0.161 | 500 | — |
| `rcclu:medoid_h50` − `rcclu:fixed_50` | trial_lt: 50 | 26.4 / 27.2 | **-0.8 [-7.2; +6.4]** | 0.911 | 0.911 | 250 | ✓ |

### Bảng 3 (F-D): cơ chế (VLABench π0.5, cluster)

| So sánh (A − B) | Phạm vi | Success A / B (%) | Hiệu, điểm % [CI 95%] | p McNemar | p Holm | n cặp | Khớp README |
|---|---|---|---|---|---|---|---|
| `vclu:rejrand_h8` − `vclu:medoid_h8` | tất cả | 30.0 / 36.6 | **-6.6 [-8.7; -4.7]** | 0.000 | 0.000 | 2460 | ✓ |
| `vclu:mean_h8` − `vclu:medoid_h8` | exclude_tasks: select_toy | 34.5 / 36.4 | **-1.9 [-3.7; +0.1]** | 0.077 | 0.155 | 2210 | — |
| `vclu:cold50medoid_h8` − `vclu:medoid_h8` | exclude_tasks: select_toy | 40.1 / 36.4 | **+3.8 [+1.9; +5.8]** | 0.000 | 0.001 | 2210 | — |
| `vclu:medoidn40_h8` − `vclu:medoid_h8` | tất cả | 37.1 / 36.6 | **+0.5 [-1.3; +2.4]** | 0.642 | 0.642 | 2460 | ✓ |

### Bảng 4: phép thử tiên đoán M1 (tiêu chí dải, không hiệu chỉnh)

| So sánh (A − B) | Phạm vi | Success A / B (%) | Hiệu, điểm % [CI 95%] | p McNemar | p Holm | n cặp | Khớp README |
|---|---|---|---|---|---|---|---|
| `vclu:cold25medoid_h8` − `vclu:medoid_h8` | tracks: T1/T2/T3/T4/T6, exclude_tasks: select_toy | 38.2 / 36.4 | **+1.8 [-0.2; +3.8]** | 0.100 | — | 2210 | ✓ |
| `vclu:cold75medoid_h8` − `vclu:medoid_h8` | tracks: T1/T2/T3/T4/T6, exclude_tasks: select_toy | 39.5 / 36.4 | **+3.1 [+1.1; +5.0]** | 0.003 | — | 2210 | ✓ |
| `vclu:cold75_h8` − `vclu:medoid_h8` | tracks: T1/T2/T3/T4/T6, exclude_tasks: select_toy | 31.0 / 36.4 | **-5.4 [-7.5; -3.3]** | 0.000 | — | 2210 | ✓ |
| `vclu:cold25medoid_h8` − `vclu:medoid_h8` | tracks: T1/T2/T3/T4/T6, tasks: select_toy | 24.0 / 38.4 | **-14.4 [-21.2; -7.2]** | 0.000 | — | 250 | ✓ |
| `vclu:cold75medoid_h8` − `vclu:medoid_h8` | tracks: T1/T2/T3/T4/T6, tasks: select_toy | 35.2 / 38.4 | **-3.2 [-10.0; +4.0]** | 0.416 | — | 250 | ✓ |
| `vclu:cold75_h8` − `vclu:medoid_h8` | tracks: T2/T3/T6, exclude_tasks: select_toy | 26.9 / 31.9 | **-5.0 [-7.7; -2.2]** | 0.001 | — | 1310 | ✓ |

