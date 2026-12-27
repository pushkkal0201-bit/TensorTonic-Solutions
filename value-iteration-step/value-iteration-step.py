def value_iteration_step(values: list, transitions: list,
                         rewards: list, gamma: float) -> list[float]:

    result = []

    for s in range(len(values)):
        actions = []

        for a in range(len(rewards[s])):

            expected = sum(p * v for p, v in
                           zip(transitions[s][a], values))

            q = rewards[s][a] + gamma * expected

            actions.append(q)

        result.append(float(max(actions)))

    return result