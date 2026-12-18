# RAT Scanner app (native Ubuntu desktop app)

A packaged, **local** desktop application built on top of the RATID lab. It
runs as a native Tkinter window on Ubuntu - no web server and no browser.

- **Packaged model** - the RATID CNN (Tran et al.) trained on
  `data/sessions.npz` and stored as portable `.keras` models plus metadata
  in `app/package/`.
- **Folder scanner** - pick a folder containing `.pcap/.pcapng/.cap` files
  (uploaded traffic), extract the first 5 TCP-data packets (TDP) of every
  session, run the binary + multiclass RATID models, and report **whether a
  Remote Access Trojan is present and the name of its family**.
- **Native UI** - Tkinter window with a folder-path entry + **Browse...**
  (native folder dialog), a live-updating **scan log**, a per-file results
  table (Treeview), a verdict banner and confidence bars for the top RAT
  families. Also a **Scan file...** button for a single capture.

## Requirements (Ubuntu)

    sudo apt-get install python3-tk        # Tkinter (stdlib GUI toolkit)
    pip install -r app/requirements.txt    # tensorflow, dpkt, numpy, pandas, sklearn

Tkinter ships with Python on most desktops; Python 3.8+ is recommended.
No Gradio, no web server, no browser is needed anymore.

## Quick start (from the workspace root)

    # 1) Build the packaged model (trains the RATID CNN, ~1-3 min on CPU)
    python -m app.package_model

    # 2) Generate sample pcaps for a quick end-to-end test (optional)
    python -m app.sample_data

    # 3) Launch the native desktop app
    python -m app.run_app

    # Headless (no display) alternative - use the CLI:
    python -m app.cli app/sample_data
    python -m app.cli app/sample_data --json
    python -m app.cli --upload app/sample_data/njRat/njRat_000.pcap

CLI exit codes: `0` = clean, `2` = trojan detected, `1` = error.

## Desktop UI behaviour

- **Folder** entry: type/paste a path, or click **Browse...** to pick a
  folder with the native GTK/Tk dialog. Recursively scans `.pcap`,
  `.pcapng`, `.cap`.
- **Scan folder**: runs on a background thread (the window stays responsive)
  and streams progress into the **Scan log** (`[INFO]`, `[ OK ]`, `[HIT ]`,
  `[WARN]`, `[ERR ]` lines with timestamps), fills the **Per-file results**
  table live, and shows the verdict banner + top-family confidence bars.
- **Scan file...**: pick one `.pcap/.pcapng/.cap` and scan it directly.
- The **RATID model** is loaded in the background at startup (the status line
  shows when it is ready).
- If no display is available (e.g. plain SSH), `run_app` prints a hint and
  exits; use the CLI instead.

## Layout

    app/
      __init__.py
      config.py          paths, thresholds, UI strings
      dataset.py         read data/sessions.npz + label ordering
      core.py            pcap session extraction + TrojanDetector (inference)
      package_model.py   trains RATID CNN (binary + multiclass) -> package/
      ui_desktop.py      native Tkinter desktop UI (window, log, table, bars)
      cli.py / cli_impl.py  command-line scanner
      run_app.py         launch the native desktop app (Tkinter)
      sample_data.py     make test .pcap files from the dataset
      package/           generated: ratid_binary.keras,
                         ratid_multiclass.keras, meta.json

## Notes

The packaged model is trained on the lab's **simulated** dataset, which
contains no real RAT signatures (see the workspace README). Detection quality
on real captures depends on the training data quality; rebuild the dataset
with `pcap_to_sessions.py` on real labeled pcaps and then rerun
`python -m app.package_model` to get a model trained on real traffic.
