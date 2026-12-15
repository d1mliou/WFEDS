# Output files of a WFEDS run

Every scenario execution writes its results to its own run directory
(`data/Fire/cell2fire/runs/<run_id>/`). The four GIS layers are produced by the
web application for download and are stored in the Greek Grid coordinate
reference system (EPSG:2100). Field names are given exactly as they appear in
the files.

| File | One record per | Fields |
|---|---|---|
| `timestep_summary.json` | model hour | `period`, `time_utc`, `fire_km2`, `at_risk`, `population`, `routed`, `cut_off`, `impacted`, `edges_removed`, `longest_route_km` |
| `result.json` | run | `run_id`, `run_dir`, `inputs`, `hours_simulated`, `per_hour`, `final_hour`, `final_front_class4_pct`, `files`, `elapsed_min` |
| `isochrones_polygons.geojson` | model hour (polygon) | `hour`, `datetime_local`, `settlements_at_risk` |
| `isochrones_lines.geojson` | model hour (line) | `hour`, `datetime_local`, `settlements_at_risk`, `pct4` |
| `settlements_evacuation.geojson` | settlement (point) | `name`, `pop`, `evac_hour`, `evac_datetime_local` |
| `evacuation_routes.geojson` | road link (line) | `u`, `v`, `highway`, `length`, `evac_route`, `evac_hour_first` |
| `provenance.json` | agent-triggered run | `run_id`, `preset`, `provider`, `model_configured`, `models_reported`, `system_prompt_sha256`, `tools_schema_sha256`, `user_text`, `pins`, `tool_args_from_llm`, `tool_args_resolved`, `deterministic_result`, `final_reply`, `started_utc`, `finished_utc` |

## Notes on the fields

- `timestep_summary.json`: `fire_km2` is the area inside the fire perimeter of
  the hour; `at_risk` is the number of settlements at risk and `population`
  their known population subtotal; `routed`, `cut_off` and `impacted` are the
  counts of the three settlement statuses; `edges_removed` is the number of
  road links removed because they intersect the fire perimeter;
  `longest_route_km` is the longest computed route of the hour.
- `result.json`: `inputs` holds the scenario parameters as they were used
  (fire locations, window, grid, start time, horizon, weather source);
  `per_hour` repeats the records of `timestep_summary.json` and `final_hour`
  is the last of them; `files` lists the paths of the map, the animation, the
  dashboard and the spatial layers of the run.
- `isochrones_polygons.geojson` holds the area newly reached by the fire at
  each hour and `isochrones_lines.geojson` the outer fire front of each hour;
  `pct4` is the share of the front in the highest fire-intensity class.
- `settlements_evacuation.geojson`: `evac_hour` is the first hour at which the
  settlement is classified as at risk (empty if never).
- `evacuation_routes.geojson` holds the whole road network; `evac_route` flags
  the road links that belong to a computed route and `evac_hour_first` gives
  the first hour at which they do.
- `provenance.json` is written only for runs started through the agent. It
  keeps both the tool arguments proposed by the model (`tool_args_from_llm`)
  and those actually used after validation (`tool_args_resolved`).

## Example

One record of `timestep_summary.json` (reference simulation of the 2021 North
Evia fire, model hour 6):

```json
{"period": 6, "time_utc": "2021-08-06T05:00:00", "fire_km2": 150.31,
 "at_risk": 21, "population": 2881, "routed": 5, "cut_off": 15,
 "impacted": 1, "edges_removed": 439, "longest_route_km": 6.36}
```
