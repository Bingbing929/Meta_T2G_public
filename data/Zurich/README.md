# Zurich

`zurich_20190202_0730-0930.csv`: 2019-02-02, 07:30–09:30 (1 Hz, 7,201 rows) of a fully-actuated intersection in Zurich,
taken without modification from file `intersection_data_set_feb_01_15.csv` of

> A. Genser, M. A. Makridis, K. Yang, L. Ambühl, M. Menendez, A. Kouvelas, "A traffic signal and loop detector dataset of an
> urban intersection regulated by a fully actuated signal control system," *Data in Brief*, vol. 48, 109117, 2023.
> Dataset: https://doi.org/10.3929/ethz-b-000556642 (licence: CC BY 4.0)

Only the columns used in the paper are kept: signal groups `sg2`–`sg6` (1 = green, yellow counted as red) and loop
detectors `d4`–`d6` (1 = occupied). Signal groups sg2/sg3 share detector d4 and sg4/sg5 share d5.
If you use these data, please cite the dataset paper above.
