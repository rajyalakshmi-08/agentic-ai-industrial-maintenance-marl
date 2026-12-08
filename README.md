# AI Industrial Maintenance — Beginner Setup

This project is an educational prototype for the MCA mini project:
**Agentic AI for Cognitive Industrial Maintenance with Multi-Agent Reinforcement Learning**.

## What it demonstrates
- Simulated machine sensor readings: temperature, vibration, and operating hours.
- Monitoring agent: classifies the machine as Normal, Warning, or Critical.
- Diagnosis agent: describes possible concerns based on demo thresholds.
- Maintenance agent: uses a small tabular Q-learning policy to select an action.
- Streamlit dashboard with metrics, Q-values, sample sensor history, and a maintenance log.

**Important:** All data and thresholds are simulated for learning. Do not use this prototype to operate or make safety decisions about real industrial equipment. It demonstrates a simplified multi-agent design and tabular Q-learning, not a full deep multi-agent reinforcement learning system.

## Install and run (Windows laptop)
1. Install Python 3.11 or newer from https://www.python.org/downloads/
   - During installation, tick **Add Python to PATH**.
2. Extract the downloaded ZIP file.
3. Open the extracted `industrial_maintenance_marl` folder.
4. Click the folder address bar in File Explorer, type `cmd`, and press Enter.
5. In the Command Prompt, run:

   ```bash
   python -m venv .venv
   .venv\Scripts\activate
   python -m pip install -r requirements.txt
   streamlit run app.py
   ```

6. A browser tab should open with the dashboard. If it does not, copy the local URL printed in Command Prompt (usually `http://localhost:8501`) into your browser.
7. Move the sidebar sliders and observe how the machine state and recommended action change.

## If `python` is not recognized
Try `py` instead:
```bash
py -m venv .venv
.venv\Scripts\activate
py -m pip install -r requirements.txt
streamlit run app.py
```

## How the demo works
- The monitoring agent assigns points for high temperature, vibration, and operating hours.
- The diagnosis agent reports possible concerns based on the readings.
- The Q-learning policy learns action values for each of three states using a simple reward table.
- The highest-valued action for the detected state is displayed as the recommendation.

## Suggested demo cases
- Normal: temperature 45, vibration 2, operating hours 200.
- Warning: temperature 75, vibration 3, operating hours 400.
- Critical: temperature 95, vibration 9, operating hours 900.

These are example values for the demonstration, not real-world safety thresholds.
