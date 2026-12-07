# Hamburg

`1209_20230919_0730-0930.csv`: intersection 1209 in Hamburg, 2023-09-19 07:30–09:30 local time (1 Hz), derived from

> Traffic Light Data of Hamburg collected in September and October 2023 (Observations from SensorThings API),
> TU Dresden OPARA, https://doi.org/10.25532/OPARA-466. Data provider: Freie und Hansestadt Hamburg (LSBG).
> Licence: CC BY 4.0 / Datenlizenz Deutschland – Namensnennung – Version 2.0 (dl-de/by-2-0).
> Related paper: P. Jeschor et al., "Cloudy with a Chance of Green: Measuring the Predictability of 18,009 Traffic Lights
> in Hamburg," IEEE IV 2024.

Columns: `K{signal group}_{k}` is the signal state of a detector-equipped ingress lane (1 = green; yellow and red-amber
are counted as red) and `e1_K{signal group}_{k}` the occupancy (%) of its loop detector (binarised as > 0 in `t2g/data.py`).
The raw observations were resampled to 1 s; missing green messages between red-amber and amber were filled with a green
state, and duplicate detector series within a signal group were removed. `1209_20230919_0730-0930.json` lists the
SensorThings datastream ids of every lane. If you use these data, please cite the dataset above.
