# Trailer docking results page

Open [index.html](index.html) in a browser. The page works directly from
this checkout and references the original videos, plots, and policy
bundles by relative path. Keep the repository's directory layout so those
links resolve. Replay videos are local ignored artifacts.

- Edit headings and figure links in `index.html` and the layout in `styles.css`.
- Save a presentation note beside any selected replay. Notes stay in that
  browser when local storage is available. Use **Export notes** for a JSON
  copy to carry to another machine.
- To update the numbers when source metrics change, run
  `python reports/results/refresh_data.py` using the project's Python
  environment. It reads the replay CSV, archived robustness and yard metrics,
  and checkpoint catalog, then builds `data.js` for the browser. Edit
  `refresh_data.py` to change the snapshot's sources or fields.
