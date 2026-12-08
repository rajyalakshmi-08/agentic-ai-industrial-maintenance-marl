
import random
from datetime import datetime

import pandas as pd
import streamlit as st

from multy_agent import train_agents, recommend, STATES, ACTIONS


# -------------------- Page setup --------------------
st.set_page_config(
    page_title="Agentic AI for Cognitive Industrial Maintenance with Multi-Agent Reinforcement Learning",
    page_icon="🏭",
    layout="wide",
)

st.title("🏭 Agentic AI for Cognitive Industrial Maintenance with Multi-Agent Reinforcement Learning")
st.caption(
    "MCA mini-project prototype • Simulated sensor data • "
    "Tabular Q-learning demonstration"
)

st.info(
    "This is an educational prototype. Sensor values, thresholds, rewards, "
    "and actions are simulated for demonstration only. They are not validated "
    "for real industrial safety or equipment control."
)


# -------------------- Agent definitions --------------------
def monitor_agent(temperature, vibration, hours):
    """Classify machine health using demo thresholds."""
    score = 0

    if temperature >= 85:
        score += 2
    elif temperature >= 70:
        score += 1

    if vibration >= 8:
        score += 2
    elif vibration >= 5:
        score += 1

    if hours >= 800:
        score += 1

    if score >= 3:
        return "Critical", score
    elif score >= 1:
        return "Warning", score
    else:
        return "Normal", score


def diagnosis_agent(temperature, vibration, hours, state):
    """Suggest possible concerns based on demo readings."""
    issues = []

    if temperature >= 70:
        issues.append("high temperature / possible overheating")

    if vibration >= 5:
        issues.append("elevated vibration / possible imbalance or wear")

    if hours >= 800:
        issues.append("high operating hours / inspection may be due")

    if not issues:
        return "No obvious issue detected from these demo readings."

    return "Possible concern: " + "; ".join(issues) + "."


def reward_for(state, action):
    """Illustrative reward function for the Q-learning demonstration."""
    if state == "Normal":
        return {
            "Continue operation": 5,
            "Inspect machine": 1,
            "Schedule maintenance": -2,
        }[action]

    elif state == "Warning":
        return {
            "Continue operation": -4,
            "Inspect machine": 5,
            "Schedule maintenance": 2,
        }[action]

    else:
        return {
            "Continue operation": -10,
            "Inspect machine": 1,
            "Schedule maintenance": 8,
        }[action]


@st.cache_data
def train_q_learning(episodes=2500, seed=7):
    """Train a simple tabular Q-learning policy."""
    random.seed(seed)

    q = {
        state: {action: 0.0 for action in ACTIONS}
        for state in STATES
    }

    alpha = 0.15

    for episode in range(episodes):
        state = random.choice(STATES)
        epsilon = max(0.05, 1.0 - episode / episodes)

        if random.random() < epsilon:
            action = random.choice(ACTIONS)
        else:
            action = max(ACTIONS, key=lambda a: q[state][a])

        reward = reward_for(state, action)
        q[state][action] += alpha * (reward - q[state][action])

    return q


def choose_action(q, state):
    """Choose the action with the highest learned Q-value."""
    return max(ACTIONS, key=lambda action: q[state][action])


# -------------------- Train agents --------------------
q_table = train_q_learning()
operations_q, maintenance_q = train_agents()


# -------------------- Machine sensor inputs --------------------
with st.sidebar:
    st.header("Machine sensor inputs")

    machine = st.selectbox(
        "Select machine",
        [
            "Machine A - Motor",
            "Machine B - Pump",
            "Machine C - Conveyor",
        ],
    )

    temperature = st.slider(
        "Temperature (°C)", 20, 120, 65
    )

    vibration = st.slider(
        "Vibration level (demo units)", 0.0, 12.0, 3.0, 0.5
    )

    hours = st.slider(
        "Operating hours since service", 0, 1500, 400, 25
    )

    st.caption("Move the sliders to test different machine conditions.")


# -------------------- Analyze current readings --------------------
state, score = monitor_agent(temperature, vibration, hours)

diagnosis = diagnosis_agent(
    temperature, vibration, hours, state
)

action = choose_action(q_table, state)

operations_action = recommend(operations_q, state)
maintenance_action = recommend(maintenance_q, state)


# Coordinate the two agent recommendations by choosing the
# more conservative action according to this demo priority order.
action_priority = {
    "Continue operation": 0,
    "Inspect machine": 1,
    "Schedule maintenance": 2,
}

coordinated_action = max(
    [operations_action, maintenance_action],
    key=lambda selected_action: action_priority[selected_action],
)


# IMPORTANT: Define maintenance_priority BEFORE displaying it.
if state == "Normal":
    maintenance_priority = "Low"
elif state == "Warning":
    maintenance_priority = "Medium"
else:
    maintenance_priority = "High"


# -------------------- Main dashboard --------------------
c1, c2, c3, c4 = st.columns(4)

c1.metric("Machine health", state)
c2.metric("Condition score", f"{score} / 5")
c3.metric("Recommended action", coordinated_action)
c4.metric("Maintenance priority", maintenance_priority)


if state == "Normal":
    st.success("🟢 Machine status: NORMAL")
elif state == "Warning":
    st.warning("🟡 Machine status: WARNING")
else:
    st.error("🔴 Machine status: CRITICAL")


# -------------------- Multi-agent recommendations --------------------
st.subheader("Multi-agent learning recommendations")

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("**Operations Agent**")
    st.write(operations_action)

with col2:
    st.markdown("**Maintenance Agent**")
    st.write(maintenance_action)

with col3:
    st.markdown("**Coordinated Recommendation**")
    st.success(coordinated_action)


# -------------------- Agent results --------------------
st.subheader("Agent results")

left, right = st.columns(2)

with left:
    st.markdown("#### Agent 1 — Monitoring")
    st.write(f"**Machine:** {machine}")
    st.write(f"**Temperature:** {temperature} °C")
    st.write(f"**Vibration:** {vibration}")
    st.write(f"**Operating hours:** {hours}")
    st.write(f"**Detected state:** {state}")

with right:
    st.markdown("#### Agent 2 — Diagnosis")
    st.write(diagnosis)

    st.markdown("#### Agent 3 — Maintenance decision (Q-learning)")
    st.write(f"**Recommended action:** {action}")
    st.write(
        "This action is selected from the learned Q-values "
        "for the current health state."
    )


# -------------------- Q-learning policy table --------------------
st.subheader("Q-learning policy")

policy_rows = []

for current_state in STATES:
    best_action = choose_action(q_table, current_state)

    policy_rows.append({
        "Machine state": current_state,
        "Continue Q-value": round(
            q_table[current_state]["Continue operation"], 2
        ),
        "Inspect Q-value": round(
            q_table[current_state]["Inspect machine"], 2
        ),
        "Maintenance Q-value": round(
            q_table[current_state]["Schedule maintenance"], 2
        ),
        "Learned recommendation": best_action,
    })

st.dataframe(
    pd.DataFrame(policy_rows),
    use_container_width=True,
    hide_index=True,
)


# -------------------- Illustrative sensor history --------------------
st.subheader("Illustrative sensor history")

history = pd.DataFrame({
    "Reading": list(range(1, 11)),
    "Temperature (°C)": [
        max(20, min(120, temperature + random.uniform(-8, 8)))
        for _ in range(10)
    ],
    "Vibration": [
        max(0, min(12, vibration + random.uniform(-1.5, 1.5)))
        for _ in range(10)
    ],
})

st.line_chart(
    history.set_index("Reading")[
        ["Temperature (°C)", "Vibration"]
    ]
)


# -------------------- Maintenance log --------------------
st.subheader("Maintenance log")


# -------------------- Automatic maintenance history --------------------

# Keep recorded readings during the current dashboard session.
if "maintenance_history" not in st.session_state:
    st.session_state.maintenance_history = []

# Create a unique key for the current machine readings.
current_reading = {
    "Date & Time": datetime.now().strftime("%d-%m-%Y %I:%M:%S %p"),
    "Machine": machine,
    "Temperature °C": temperature,
    "Vibration": vibration,
    "Operating hours": hours,
    "Health state": state,
    "Maintenance priority": maintenance_priority,
    "Possible diagnosis": diagnosis,
    "Operations agent": operations_action,
    "Maintenance agent": maintenance_action,
    "Recommended action": coordinated_action,
}

# Automatically record only when the readings change.
if "last_recorded_reading" not in st.session_state:
    st.session_state.last_recorded_reading = None

if current_reading != st.session_state.last_recorded_reading:
    st.session_state.maintenance_history.append(current_reading.copy())
    st.session_state.last_recorded_reading = current_reading.copy()

st.success("Current machine reading recorded automatically.")

# Display maintenance history.
if st.session_state.maintenance_history:
    log = pd.DataFrame(st.session_state.maintenance_history)

    st.download_button(
        label="Download maintenance history (CSV)",
        data=log.to_csv(index=False).encode("utf-8"),
        file_name="maintenance_history.csv",
        mime="text/csv",
    )

    st.dataframe(
        log,
        use_container_width=True,
        hide_index=True,
    )

    if st.button("Clear maintenance history"):
        st.session_state.maintenance_history = []
        st.session_state.last_recorded_reading = None
        st.rerun()


# -------------------- Project note --------------------
st.markdown("---")

st.caption(
    "Project scope: a small simulation demonstrating agent roles and "
    "a tabular Q-learning policy. It is not a production-grade industrial "
    "control system and does not implement deep multi-agent reinforcement learning."
)