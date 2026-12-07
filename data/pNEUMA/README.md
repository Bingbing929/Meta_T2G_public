# pNEUMA simulations

SUMO simulations of 11 signalised intersections along a corridor in Athens (10 source intersections and the target J2 = `1001`).
Intersection layouts, demand and car-following behaviour were calibrated with the pNEUMA trajectory dataset

> E. Barmpounakis, N. Geroliminis, "On the new era of urban traffic monitoring with massive drone data: The pNEUMA
> large-scale field experiment," *Transportation Research Part C*, vol. 111, pp. 50–71, 2020. https://open-traffic.epfl.ch

and every intersection is controlled by an actuated controller with a loop detector on each controlled lane.

Per intersection `{id}/`:
- `{id}_traffic_signals_state.csv` — signal state per controlled lane and second (1 = green; the simulator records the
  yellow interval as green). The exporter labels the columns in detector order although they are written in signal-link
  order; `t2g/data.py` (`reorder_pneuma_columns`) restores the correct signal–detector pairing using `sumo/*.net.xml`.
- `{id}_detector_state.csv` — loop detector state per lane and second (1 = occupied).
- `phase_dict.pkl` — lanes released in each phase (used to build the graph).
- `sumo/` — SUMO network, detector, demand and route files.
