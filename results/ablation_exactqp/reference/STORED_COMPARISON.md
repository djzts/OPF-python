# Stored reference comparisons

The primary reference JSON records case_data comparisons. Additional 2/3-bus stored references exist in the IBM repository; their saved full vectors were independently re-evaluated on the current native rectangular model. The IPOPT cost-gap denominator is unchanged.

| Bus | IPOPT cost | Existing stored cost | IPOPT minus stored | Stored-vector native r2 |
|---|---:|---:|---:|---:|
| 2 | 0.609639734673288 | 0.609639734673289 | -3.330669e-16 | 1.348e-15 |
| 3 | 0.531710655973438 | 0.531710655972517 | +9.208190e-13 | 3.110e-13 |
| 5 | 9.19504654127511 | 9.19504654 | +1.275113e-09 | rounded table only |
| 9 | 4.09813221882837 | 4.09813222 | -1.171630e-09 | rounded table only |
| 14 | 4.87528804329481 | 4.87526215 | +2.589329e-05 | rounded table only |

Sources:
- 2-bus: `E:\ZZQ_python_script\QHDOPT_IBM\QHDOPT_IBM\results\qlalm_local_20261102\reference_validation.json`
- 3-bus: `E:\ZZQ_python_script\QHDOPT_IBM\QHDOPT_IBM\results\qlalm_3bus_r4_20261112\hybrid_table\reference.json`
- 5-bus: `case_data/5bus-answer.txt`
- 9-bus: `case_data/9bus-answer.txt`
- 14-bus: `case_data/14bus-answer.txt`
