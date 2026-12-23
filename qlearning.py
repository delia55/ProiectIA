
import random
from collections import defaultdict

# Dimensiunea camerei
SIZE = 4

# Pozitia statiei de incarcare
BASE = (0, 0)

# Pozitiile zonelor murdare
DIRT = [(0, 3), (2, 1), (3, 3)]

# Bateria initiala
MAX_BATTERY = 22

# Actiunile posibile
ACTIONS = ["sus", "jos", "stanga", "dreapta", "curata"]


class VacuumEnvironment:

    def reset(self):
        # Robotul incepe de la statie
        self.position = BASE

        # Toate zonele sunt initial murdare
        self.dirt_mask = (1 << len(DIRT)) - 1

        # Bateria este plina
        self.battery = MAX_BATTERY

        return self.get_state()

    def get_state(self):
     # Starea contine pozitia si zonele murdare
     return (
        self.position[0],
        self.position[1],
        self.dirt_mask
    )

    def step(self, action):
        x, y = self.position
        reward = -1
        done = False

        # Actiunea de curatare
        if action == 4:

            for i, dirt_position in enumerate(DIRT):

                if dirt_position == self.position:

                    if self.dirt_mask & (1 << i):
                        self.dirt_mask &= ~(1 << i)
                        reward = 15
                    else:
                        reward = -3

                    break

            else:
                reward = -3

        # Actiunile de deplasare
        else:

            if action == 0:
                new_position = (x - 1, y)

            elif action == 1:
                new_position = (x + 1, y)

            elif action == 2:
                new_position = (x, y - 1)

            else:
                new_position = (x, y + 1)

            nx, ny = new_position

            # Verificam daca deplasarea este valida
            if 0 <= nx < SIZE and 0 <= ny < SIZE:
                self.position = new_position
            else:
                reward = -3

        # Fiecare actiune consuma o unitate de baterie
        self.battery -= 1

        # Verificam daca toate zonele au fost curatate
        all_clean = self.dirt_mask == 0

        # Verificam daca robotul a revenit la statie
        if all_clean and self.position == BASE:
            reward = 30
            done = True

        # Verificam daca bateria s-a terminat
        elif self.battery <= 0:
            reward = -20
            done = True

        return self.get_state(), reward, done


class QLearningAgent:

    def __init__(self):

        # Tabelul Q
        self.q_table = defaultdict(
            lambda: [0.0] * len(ACTIONS)
        )

        # Parametrii algoritmului
        self.alpha = 0.1
        self.gamma = 0.9
        self.epsilon = 1.0

    def choose_action(self, state):

        # Explorare
        if random.random() < self.epsilon:
            return random.randint(0, len(ACTIONS) - 1)

        # Exploatare
        values = self.q_table[state]
        maximum = max(values)

        # Alegem aleatoriu intre actiunile cu aceeasi valoare
        best_actions = [
            i for i in range(len(ACTIONS))
            if values[i] == maximum
        ]

        return random.choice(best_actions)

    def learn(self, state, action, reward, next_state, done):

        current = self.q_table[state][action]

        if done:
            future = 0
        else:
            future = max(self.q_table[next_state])

        # Formula standard Q-Learning
        self.q_table[state][action] = current + self.alpha * (
            reward + self.gamma * future - current
        )


def train():

    environment = VacuumEnvironment()
    agent = QLearningAgent()

    episodes = 50000
    successful_episodes = 0

    print("Incepe antrenarea robotului...\n")

    for episode in range(episodes):

        state = environment.reset()
        done = False

        while not done:

            action = agent.choose_action(state)

            next_state, reward, done = environment.step(action)

            agent.learn(
                state,
                action,
                reward,
                next_state,
                done
            )

            state = next_state

        # Verificam daca episodul s-a terminat cu succes
        if environment.dirt_mask == 0 and environment.position == BASE:
            successful_episodes += 1

        # Reducem explorarea treptat
        agent.epsilon = max(0.05, agent.epsilon * 0.9999)

        # Afisam progresul la fiecare 10000 de episoade
        if (episode + 1) % 10000 == 0:

            print(
                "Episoade:",
                episode + 1,
                "| Episoade reusite:",
                successful_episodes,
                "| Epsilon:",
                round(agent.epsilon, 3)
            )

    print("\nAntrenarea s-a terminat!")

    print("Numar de stari invatate:", len(agent.q_table))

    print(
        "Procent episoade reusite:",
        round(successful_episodes / episodes * 100, 2),
        "%"
    )

    return agent


def test_robot(agent):

    environment = VacuumEnvironment()

    state = environment.reset()

    # Dezactivam explorarea: robotul foloseste ce a invatat
    agent.epsilon = 0

    done = False
    steps = 0

    print("\n========== TESTAREA ROBOTULUI ==========\n")

    print("Pozitia initiala:", environment.position)
    print("Bateria initiala:", environment.battery)

    while not done:

        # Robotul alege cea mai buna actiune invatata
        action = agent.choose_action(state)

        next_state, reward, done = environment.step(action)

        steps += 1

        print("\nPasul:", steps)
        print("Actiune:", ACTIONS[action])
        print("Pozitie:", environment.position)
        print("Baterie ramasa:", environment.battery)

        remaining_dirt = [
            position for i, position in enumerate(DIRT)
            if environment.dirt_mask & (1 << i)
        ]

        print("Zone murdare ramase:", remaining_dirt)

        state = next_state

    print("\n========== REZULTAT FINAL ==========")

    if environment.dirt_mask == 0 and environment.position == BASE:
        print("SUCCES! Robotul a curatat toate zonele.")
        print("Robotul s-a intors la statia de incarcare.")
    else:
        print("ESUAT! Robotul nu a reusit sa termine misiunea.")

    print("Numar total de actiuni:", steps)
    print("Baterie ramasa:", environment.battery)


if __name__ == "__main__":

    random.seed(42)

    agent = train()

    test_robot(agent)
