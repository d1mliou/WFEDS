# WFEDS

**Wildfire Evacuation Decision Support: time-dependent road accessibility under simulated wildfire spread**

WFEDS is a research prototype that couples a fire-spread simulation with an
hourly road-network analysis and an LLM agent that turns a natural-language
request into one reproducible run. This repository holds its source code, build
instructions and tests.

![The WFEDS web interface: map with the simulated fire, routes and eligible destinations, and the chat panel](docs/wfeds_interface.jpg)

---

## 1. What the application is

WFEDS is a decision-support tool for wildfire evacuation, built for an
emergency-management analyst (not the evacuee). Study area: North Evia, Greece
(Istiaia-Aidipsos + Mantoudi-Limni-Agia Anna municipalities).

**What the user does:** opens the web app, marks where fire has been observed on
the map (dropped pins and/or a drawn polygon of the observed front), and asks a
question in plain language - e.g. *"τι θα κάψει σε 6 ώρες;"* ("what will burn in
6 hours?") or *"τρέξε 12 ώρες με παράθυρο 20 km για αύριο το μεσημέρι"* ("run 12
hours with a 20 km window for tomorrow at noon"). The page has a Greek/English switch: the
buttons, the legend and the fixed result cards are pre-translated in the page.
The agent itself works and answers in Greek, the language in which it was
evaluated. In English mode a request typed in English is translated into Greek
before it reaches the agent, and the reply is translated into English for
display only. This step uses the Google Cloud Translation API, not a language
model, and leaves the agent unchanged (`docker/translate.py`). It needs a
`GOOGLE_TRANSLATE_API_KEY` line in `.env`; without it the page shows the Greek
text.

**What the system does:** a fully deterministic geospatial pipeline simulates the
fire hour by hour (Cell2Fire, free-burning = the worst credible case), removes the
road links the fire cuts, penalises roads near the flames, and re-solves the
routing of every settlement at risk to its nearest eligible destination at
EVERY hourly time step. An LLM sits only at the workflow-control layer: it extracts
the parameters from the free text, calls the one deterministic tool, and narrates
the result in plain Greek with recommended response measures - always closing with
an advisory/limits statement (the decision belongs to the operational commander,
not the model).

**What the user gets back:**

- two deterministic cards (scenario parameters, numeric results),
- a plain-Greek narration + advisory measures,
- the result played back ON the map (hour slider: fire growth, evacuation routes,
  settlement status routed / cut off / impacted),
- a static map (PNG), an hour-by-hour animation (MP4), an interactive dashboard (HTML),
- 4 GIS files per run (GeoJSON, EPSG:2100): hourly fire zones (polygons), hourly
  fronts (lines), all settlements with their evacuation hour, and the full road
  network with the road links of the routes flagged,
- an automatic per-simulation deliverable folder (`Data/Exports/<run_id>/`) with all
  of the above.

The fields of every output file are listed in [docs/outputs.md](docs/outputs.md).

Two interfaces share the same agent: the **web app** (primary, fully containerized)
and a **Telegram bot** (secondary/mobile, runs on the host with the engine in WSL).

## 2. Installation & running, step by step

You need a Windows 10/11 PC (8 GB+ RAM recommended) and an internet connection.
Everything else is installed below.

### Step 1 - Install Docker Desktop

The whole system (fire engine + pipeline + web server) runs inside one Docker
container, so Docker is the only real dependency.

1. Download Docker Desktop for Windows from <https://www.docker.com/products/docker-desktop/>.
2. Run the installer. When asked, keep the default **"Use WSL 2"** option
   (Windows may install/enable WSL automatically; approve it).
3. Restart the PC if the installer asks for it.
4. Start **Docker Desktop** from the Start menu and wait until its whale icon in
   the system tray reports "running".
5. Verify: open **PowerShell** and run
   ```powershell
   docker --version
   ```
   You should see a version number, not an error.

### Step 2 - Get the code

Either clone with git:

```powershell
git clone https://github.com/d1mliou/WFEDS.git
cd WFEDS
```

or, without git: on the GitHub page press **Code → Download ZIP**, extract it,
and open PowerShell inside the extracted folder.

### Step 3 - Get the input data folder

The geodata (~230 MB: DEM, slope, fuel raster, road network, settlements, the 2021
ground truth) is **not** in the repository. Obtain the input data separately and put
it anywhere on your disk, e.g. `C:\WFEDS_Data`. Remember that path for Step 6.

### Step 4 - Get an LLM API key and create the .env file

The narration/advisory layer calls an LLM. For the evaluated configuration, use the
`gpt` preset and provide an OpenAI API key:

1. Create a plain-text file named exactly `.env` in the repository root.
2. Add these lines, replacing the placeholder with your own key:
   ```
   OPENAI_API_KEY=your_key_here
   WFEDS_LLM_PRESET=gpt
   ```
   This file is excluded from Git. Other provider presets are defined in
   `scripts/agent/llm_config.py`.
3. Optional, only for the English mode of the page: to have requests and
   replies translated, create an API key for the Google Cloud Translation API
   in your own Google Cloud project and add
   ```
   GOOGLE_TRANSLATE_API_KEY=your_key_here
   ```
   Without this line everything else works; in English mode the buttons, the
   legend and the result cards are in English and the agent's reply stays in
   Greek.

### Step 5 - Build the container image (once)

In PowerShell, inside the repo folder:

```powershell
docker build -f docker/Dockerfile -t wfeds .
```

First build takes ~10 minutes: it downloads Ubuntu, clones + patches + compiles
the Cell2Fire engine, and installs the Python stack - all inside the image.
Re-running it later is nearly instant unless the code changed.

### Step 6 - Start the server

With the data at `C:\WFEDS_Data`, run in PowerShell:

```powershell
docker run -d --name wfeds_web -p 8000:8000 --env-file .env `
  -v "C:\WFEDS_Data:/data" -e WFEDS_DATA_DIR=/data wfeds
```

Then open **http://localhost:8000** in any browser.

### Step 7 - Use it

Drop a pin (or draw a polygon) on the map where fire was observed, type a request
(e.g. «τι θα κάψει σε 6 ώρες;», "what will burn in 6 hours?") and send. A simulation takes ~1-3 minutes;
the reply arrives in the chat panel and the result plays back on the map. Weather
is fetched live per scenario, so the container needs internet while running.

### Stopping / restarting

```powershell
docker stop wfeds_web      # stop
docker start wfeds_web     # start again later (or re-run Step 6)
```

### If something goes wrong

| Symptom | Fix |
|---|---|
| `docker: error during connect ...` | Docker Desktop isn't running - start it and wait for "running" |
| Port 8000 already in use | `docker rm -f wfeds_web` and run Step 6 again, or map another port (`-p 8080:8000` → http://localhost:8080) |
| Chat returns a 500 about the LLM key | the `.env` is missing/misnamed or the key variable doesn't match the preset (Step 4) |
| "data directory does not exist" on startup | the `-v` path in Step 6 doesn't point at the data folder |

### Optional: the Telegram channel

`scripts/agent/start_bot.bat` (needs `TELEGRAM_BOT_TOKEN` in `.env`, Python on the
host, and a WSL Cell2Fire build - the pre-Docker setup; see branch `legacy-main`
for that system in its original form).

### Optional: run the test suite (no Docker, data or keys needed)

All dependencies live in `pyproject.toml`, in groups: core (the deterministic
pipeline), `web` (LLM agent + FastAPI backend), `telegram` (LLM agent +
Telegram channel), `test`. The suite imports the agent and telegram modules,
so install everything:

```powershell
pip install ".[web,telegram,test]"
python -m pytest          # all mocked - no real engine/network/keys
```

### Agent evaluation: two ways to call the model

The agent evaluation (`scripts/validation/agent_eval.py`) gives the model the
agent's system prompt, its single tool and a frozen tool output, and scores the
answer deterministically (Stages A and B) and through a judge (Stage C). The
model can be reached in two ways, with the same prompt, tool, frozen output and
scoring:

* **API**, through LiteLLM and the presets in `scripts/agent/llm_config.py`. This
  is the route of the GPT-5.6 Luna and Terra runs.
* **Claude Code in headless mode**, through a Claude subscription instead of
  API credit. The WFEDS system prompt replaces Claude Code's own, its built-in
  tools are switched off, and the tool is served by
  `scripts/validation/agent_eval_cli_tool.py` (MCP over stdio), which calls the
  agent's real tool code over the frozen output. `scripts/validation/agent_eval_cli.py`
  turns each run's transcript and tool log into a row with the same fields and
  verdicts as the API route. `scripts/validation/agent_eval_cli_run.py` starts
  the runs (`claude -p`, one new empty folder per run, no settings, skills or
  memory) and scores them. This is the route of the Claude Opus 5.5
  runs, which are not reported in the article. No API version exists on this route, so the Claude Code version
  and its settings are recorded with each run.

The run script takes `--prompt v1|v2`. `v1` (the default) is the agent's own
system prompt, the one every evaluated model ran with. `v2` is
`scripts/validation/system_prompt_v2.txt`, the same rules rewritten for Claude
Opus 5.5. A session folder keeps one prompt version, and the version and the
prompt's hash are written to its `provenance.json`. For example:

```
python scripts/validation/agent_eval_cli_run.py --name stagec33v2 --prompt v2 --cases scripts/validation/agent_eval_cases_stagec33.jsonl
```

Without `--cases` the script runs all 53 cases of `agent_eval_cases.jsonl`.

`tests/validation/test_agent_eval_cli.py` checks that both routes give the model
the same message and the same tool output, and that the command-line route
reproduces the stored verdicts of the evaluation runs.

## Evaluation (brief)

All experiments use the 2021 North Evia fire as the scenario. Three questions
are examined, each with its own scripts in `scripts/validation/`:

* **Fire simulation settings.** The reference simulation is compared with
  variants that change the initialization, the wind input or the internal time
  step, against VIIRS active-fire detections and in terms of the resulting
  accessibility states (`validate_overlay.py`, `perimeter_convergence.py`,
  `fire_settings_sensitivity.py`). This is a sensitivity analysis of the
  settings, not a claim about which one reproduces the 2021 fire best.
* **Hourly rerouting against a static plan.** Each settlement's first route and
  destination are kept fixed as a static baseline, and the hour in which that
  plan stops being valid is compared with the hourly recomputation of WFEDS
  (`static_vs_dynamic.py`, `initial_state_accessibility.py`).
* **The LLM agent.** Parameter extraction, the decision to call the tool and
  the communication of the result are assessed separately on a suite of test
  requests in Greek (`agent_eval.py` and the `stage_c_*` scripts).

## Under the hood (brief)

| Component | Description |
|---|---|
| Fire spread | **Cell2Fire** - the actual fire-spread simulator, run hour by hour, free-burning (worst case: no firefighting assumed). Its source code is not copied into this repository. Instead, the repo only records which exact version of the original Cell2Fire project to use (commit `b860bcc`) plus two small changes made for WFEDS, in `scripts/cell2fire/engine_patch/` (let the fire start from an observed front line; report flame intensity). Every time the Docker image is built, that exact version is automatically downloaded and compiled from scratch - checked to produce identical results to the original (non-Docker) setup it replaced. |
| Network & exposure | Edges crossing the perimeter removed; survivors friction-penalised by distance; per-hour re-routing to the nearest eligible destination; settlements flagged routed / cut off / impacted. |
| LLM layer | One coarse tool wraps the whole pipeline; user times are Greece-local (the tool owns the UTC conversion); geometry only ever comes from the user (pins/polygon - never guessed). Every agent-triggered run also writes a `provenance.json` audit record (preset, exact model IDs reported by the API, SHA-256 of the system prompt and tool schema, the tool arguments as extracted and as resolved, the user's text/pins, the final narration, timestamps) - full traceability for the system-level evaluation. |
| Web backend | FastAPI in the same container: cookie sessions, SSE progress, GIS export generation, same-origin UI (vanilla JS + Leaflet). |

```
scripts/cell2fire/   the deterministic pipeline (fire sim, evacuation, dashboard)
scripts/agent/       the LLM agent + Telegram channel
scripts/validation/  the evaluation scripts (VIIRS comparison, static plan vs hourly rerouting, agent evaluation)
scripts/data_prep/   one-off geodata acquisition
docker/              container build, FastAPI backend, browser UI, verification tooling
tests/               pytest suite
```

Branches: `main` = current system. `legacy-main` = frozen pre-Docker (WSL/Telegram-only) state.

## Status

The implementation is complete end to end. The system and its evaluation are
described in a journal article that is in preparation; the reference will be
added here once it is available.
