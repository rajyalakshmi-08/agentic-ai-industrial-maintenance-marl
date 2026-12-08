
import random

STATES = ["Normal", "Warning", "Critical"]

ACTIONS = [
    "Continue operation",
    "Inspect machine",
    "Schedule maintenance",
]


def next_state(state, action):
    """Simulate how a maintenance action affects machine health."""
    if action == "Schedule maintenance":
        return "Normal"

    if action == "Inspect machine":
        if state == "Critical":
            return "Warning"
        return state

    if state == "Normal":
        return "Warning"
    if state == "Warning":
        return "Critical"
    return "Critical"


def calculate_reward(state, action, new_state):
    """Give rewards for actions that improve maintenance decisions."""
    if action == "Schedule maintenance":
        return 8 if state == "Critical" else 2

    if action == "Inspect machine":
        if state == "Critical":
            return 6
        if state == "Warning":
            return 5
        return 1

    if state == "Normal":
        return 4
    if state == "Warning":
        return -4
    return -10


def train_agents(episodes=5000, seed=42):
    """Train two simple Q-learning agents."""
    rng = random.Random(seed)

    operations_q = {
        state: {action: 0.0 for action in ACTIONS}
        for state in STATES
    }

    maintenance_q = {
        state: {action: 0.0 for action in ACTIONS}
        for state in STATES
    }

    learning_rate = 0.15
    discount_factor = 0.80

    for episode in range(episodes):
        state = rng.choice(STATES)
        epsilon = max(0.05, 1 - episode / episodes)

        for q_table in (operations_q, maintenance_q):
            if rng.random() < epsilon:
                action = rng.choice(ACTIONS)
            else:
                action = max(
                    ACTIONS,
                    key=lambda a: q_table[state][a]
                )

            new_state = next_state(state, action)
            reward = calculate_reward(state, action, new_state)

            old_value = q_table[state][action]
            future_value = max(q_table[new_state].values())

            q_table[state][action] = old_value + learning_rate * (
                reward
                + discount_factor * future_value
                - old_value
            )

    return operations_q, maintenance_q


def recommend(q_table, state):
    """Return the highest-valued action for a machine state."""
    return max(ACTIONS, key=lambda action: q_table[state][action])


def main():
    operations_q, maintenance_q = train_agents()

    print("MULTI-AGENT MAINTENANCE LEARNING DEMO")
    print("=" * 45)

    priority = {
        "Continue operation": 0,
        "Inspect machine": 1,
        "Schedule maintenance": 2,
    }

    for state in STATES:
        action1 = recommend(operations_q, state)
        action2 = recommend(maintenance_q, state)

        coordinated_action = max(
            [action1, action2],
            key=lambda action: priority[action]
        )

        print(f"\nMachine state: {state}")
        print(f"Operations agent: {action1}")
        print(f"Maintenance agent: {action2}")
        print(f"Coordinated recommendation: {coordinated_action}")


if __name__ == "__main__":
    main()
