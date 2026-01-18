import copy
from collections import deque
import random
import numpy as np
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import os
import warnings

from moevent_env import TTOPEnv

warnings.simplefilter('ignore')

begin = time.time()

output_dir = "output_event"
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

experiment_id = int(time.time())
experiment_dir = os.path.join(output_dir, f"result_{experiment_id}")
if not os.path.exists(experiment_dir):
    os.makedirs(experiment_dir)


class ReplayBuffer:
    def __init__(self, buffer_size, batch_size):
        self.buffer = deque(maxlen=buffer_size)
        self.batch_size = batch_size

    def add(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def __len__(self):
        return len(self.buffer)

    def get_batch(self):
        data = random.sample(self.buffer, self.batch_size)
        state = torch.tensor(np.stack([x[0] for x in data]))
        action = torch.tensor(np.array([x[1] for x in data]), dtype=torch.long)
        reward = torch.tensor(np.array([x[2] for x in data]).astype(np.float32))
        next_state = torch.tensor(np.stack([x[3] for x in data]))
        done = torch.tensor(np.array([x[4] for x in data]).astype(np.int32))
        return state, action, reward, next_state, done


class QNet(nn.Module):
    def __init__(self, action_size):
        super().__init__()
        self.l1 = nn.Linear(3, 128)
        self.l2 = nn.Linear(128, 128)
        self.l3 = nn.Linear(128, action_size)

    def forward(self, x):
        x = F.relu(self.l1(x))
        x = F.relu(self.l2(x))
        return self.l3(x)


class DQNAgent:
    def __init__(self):
        self.lr = 0.0005
        self.epsilon = 0.1
        self.buffer_size = 10000
        self.batch_size = 32
        self.action_size = 80
        self.time_step = 2

        self.replay_buffer = ReplayBuffer(self.buffer_size, self.batch_size)
        self.qnet = QNet(self.action_size)
        self.qnet_target = QNet(self.action_size)
        self.optimizer = optim.Adam(self.qnet.parameters(), lr=self.lr)
        self.env = TTOPEnv()

    def get_action(self, state, previous_action, train=True):
        feasible_actions = self.env.can_action(previous_action)

        if train and np.random.rand() < self.epsilon:
            feasible_action_ids = [a for a in range(self.action_size)
                                   if self.env.convert_action(a)[0] in feasible_actions]
            return np.random.choice(feasible_action_ids) if feasible_action_ids else np.random.choice(self.action_size)
        else:
            state = torch.tensor(state[np.newaxis, :])
            qs = self.qnet(state)
            feasible_q = [(a, qs[0][a].item()) for a in range(self.action_size)
                          if self.env.convert_action(a)[0] in feasible_actions]
            if feasible_q:
                return max(feasible_q, key=lambda x: x[1])[0]
            return qs.argmax().item()

    def update(self, state, action, reward, next_state, done):
        self.replay_buffer.add(state, action, reward, next_state, done)
        if len(self.replay_buffer) < self.batch_size:
            return

        state, action, reward, next_state, done = self.replay_buffer.get_batch()
        qs = self.qnet(state)
        q = qs[np.arange(len(action)), action]

        next_qs = self.qnet_target(next_state)
        next_q = next_qs.max(1)[0]
        next_q.detach()
        target = reward + (1 - done) * next_q

        loss = nn.MSELoss()(q, target)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        return loss.item()

    def sync_qnet(self):
        self.qnet_target.load_state_dict(self.qnet.state_dict())


def evaluate(env, agent, weight=[0.5, 0.5], episode=0, draw=False):
    state = env.reset()
    previous_action = None
    done = False
    energy_sum = 0
    total_reward = 0
    v_s0, v_energy_s0, v_time_s0 = 0, 0, 0
    v_energy_s0_unweighted, v_time_s0_unweighted = 0, 0

    energy_sequence, action_sequence, accel_sequence = [], [], []
    step_sequence, position_sequence, velocity_sequence = [], [], []

    step_sequence.append(env.inverse_norm_state(state)[0])
    position_sequence.append(env.inverse_norm_state(state)[1])
    velocity_sequence.append(env.inverse_norm_state(state)[2])
    energy_sequence.append(0)

    while not done and env.inverse_norm_state(state)[0] < 180:
        action = agent.get_action(state, previous_action, False)
        action1, action2 = env.convert_action(action)
        previous_action = action1
        current_time = env.inverse_norm_state(state)[0]
        reward = 0

        while env.inverse_norm_state(state)[0] < current_time + action2:
            next_state, r, energy_reward, time_reward, energy_reward_unweighted, time_reward_unweighted, done, info = env.step(
                current_time, action1, action2, action_sequence, weight
            )
            energy_sum += info["energy"]
            reward += r
            v_s0 += r
            v_energy_s0 += energy_reward
            v_time_s0 += time_reward
            v_energy_s0_unweighted += energy_reward_unweighted
            v_time_s0_unweighted += time_reward_unweighted

            step_sequence.append(env.inverse_norm_state(state)[0])
            position_sequence.append(env.inverse_norm_state(state)[1])
            velocity_sequence.append(env.inverse_norm_state(state)[2])
            energy_sequence.append(info["energy"])
            action_sequence.append(action1)
            accel_sequence.append(round(info["accel"], 2))
            state = next_state

        total_reward += reward

    final_state = env.inverse_norm_state(state)
    final_position, final_velocity = final_state[1], final_state[2]
    goal_reached = (abs(final_position - 2000) <= 50.0 and final_velocity == 0 and done)

    if total_reward > 2 or draw:
        episode_dir = os.path.join(experiment_dir, f"episode_{episode}")
        os.makedirs(episode_dir, exist_ok=True)
        draw_trajectory(step_sequence, energy_sequence, action_sequence, accel_sequence,
                       position_sequence, velocity_sequence, episode_dir)

    return {
        'energy_consumption': energy_sum, 'total_reward': total_reward, 'v_s0': v_s0,
        'v_energy_s0': v_energy_s0, 'v_time_s0': v_time_s0,
        'v_energy_s0_unweighted': v_energy_s0_unweighted, 'v_time_s0_unweighted': v_time_s0_unweighted,
        'weight': weight, 'goal_reached': goal_reached,
        'final_position': final_position, 'final_velocity': final_velocity,
        'sequences': {
            'energy_sequence': energy_sequence, 'action_sequence': action_sequence,
            'accel_sequence': accel_sequence, 'position_sequence': position_sequence,
            'velocity_sequence': velocity_sequence, 'step_sequence': step_sequence
        }
    }


def draw_trajectory(step_sequence, energy_sequence, action_sequence, accel_sequence,
                   position_sequence, velocity_sequence, episode_dir):
    plt.figure(figsize=(10, 6))
    plt.plot(step_sequence, energy_sequence, color='red', linewidth=4)
    plt.xlabel('Time [s]', fontsize=20)
    plt.ylabel('Energy Consumption [MJ]', fontsize=20)
    plt.xticks(np.arange(min(step_sequence), max(step_sequence) + 1, 30), fontsize=20)
    plt.yticks(fontsize=20)
    plt.savefig(os.path.join(episode_dir, 'energy_plot.pdf'), bbox_inches='tight')
    plt.close()

    plt.figure(figsize=(10, 6))
    plt.step(step_sequence[:-1], action_sequence, color='red', where='post', linewidth=4)
    plt.xlabel('Time [s]', fontsize=20)
    plt.ylabel('Driving operation', fontsize=20)
    plt.xticks(np.arange(min(step_sequence[:-1]), max(step_sequence[:-1]) + 2, 30), fontsize=20)
    plt.yticks(fontsize=20)
    plt.gca().set_yticks([0, 1, 2, 3])
    plt.gca().set_yticklabels([4, 3, 2, 1], fontsize=20)
    plt.gca().yaxis.set_major_locator(MaxNLocator(integer=True))
    plt.savefig(os.path.join(episode_dir, 'action_plot.pdf'), bbox_inches='tight')
    plt.close()

    fig, ax1 = plt.subplots(figsize=(10, 6))
    ax1.set_xlabel('Time [s]', fontsize=20)
    ax1.set_ylabel('Position [m]', fontsize=20)
    ax1.plot(step_sequence, position_sequence, color='blue', linewidth=4)
    ax1.tick_params(axis='y', labelsize=20)
    ax1.tick_params(axis='x', labelsize=20)
    ax1.set_xticks(np.arange(min(step_sequence), max(step_sequence) + 1, 30))

    ax2 = ax1.twinx()
    ax2.set_ylabel('Velocity [m/s]', fontsize=20)
    ax2.plot(step_sequence, velocity_sequence, color='red', linewidth=4)
    ax2.tick_params(axis='y', labelsize=20)

    fig.tight_layout()
    plt.savefig(os.path.join(episode_dir, 'position_velocity_plot.pdf'), bbox_inches='tight')
    plt.close()


def calculate_hypervolume_2d(points, reference_point):
    if len(points) == 0:
        return 0.0
    valid_points = [(x, y) for x, y in points if x >= reference_point[0] and y >= reference_point[1]]
    if len(valid_points) == 0:
        return 0.0
    valid_points.sort(key=lambda p: p[0])
    hypervolume = 0.0
    prev_x = reference_point[0]
    for x, y in valid_points:
        width = x - prev_x
        height = y - reference_point[1]
        if width > 0 and height > 0:
            hypervolume += width * height
        prev_x = x
    return hypervolume


def train_multi_objective():
    weights = [[1.0 - i * 0.1, i * 0.1] for i in range(11)]
    all_results = []
    best_agents = {}

    for weight_idx, weight in enumerate(weights):
        print(f"\n===== Training with weight {weight} =====")

        episodes = 100000
        sync_interval = 20
        env = TTOPEnv()
        agent = DQNAgent()

        best_v_s0 = float('-inf')
        best_agent_state = None
        best_episode = 0
        loss_list, reward_list, eva_reward_list = [], [], []
        loss = None

        for episode in range(episodes + 1):
            state = env.reset()
            previous_action = None
            done = False
            total_reward = 0
            action_sequence = []

            while not done and env.inverse_norm_state(state)[0] < 180:
                action = agent.get_action(state, previous_action)
                action1, action2 = env.convert_action(action)
                previous_action = action1
                current_time = env.inverse_norm_state(state)[0]
                reward = 0

                while env.inverse_norm_state(state)[0] < current_time + action2:
                    next_state, r, _, _, _, _, done, info = env.step(
                        current_time, action1, action2, action_sequence, weight
                    )
                    action_sequence.append(action1)
                    reward += r
                    total_reward += r

                    if env.inverse_norm_state(next_state)[0] >= current_time + action2:
                        loss = agent.update(state, action, reward, next_state, done)

                    state = next_state

            if episode % sync_interval == 0:
                agent.sync_qnet()

            if loss is not None:
                loss_list.append(loss)
            reward_list.append(total_reward)

            if episode % 100 == 0 and episode > 0:
                eval_result = evaluate(env, agent, weight, episode, draw=(episode == episodes))
                eva_reward_list.append(eval_result['total_reward'])

                if eval_result['v_s0'] > best_v_s0:
                    best_v_s0 = eval_result['v_s0']
                    best_agent_state = copy.deepcopy(agent.qnet.state_dict())
                    best_episode = episode

        if best_agent_state is not None:
            agent.qnet.load_state_dict(best_agent_state)
            final_result = evaluate(env, agent, weight, best_episode, draw=True)
            all_results.append(final_result)
            best_agents[weight_idx] = agent

            weight_dir = os.path.join(experiment_dir, f"weight_{weight[0]:.1f}_{weight[1]:.1f}")
            os.makedirs(weight_dir, exist_ok=True)
            save_training_progress(loss_list, reward_list, weight_dir)

    return all_results, best_agents


def save_training_progress(loss_list, reward_list, save_dir):
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 2, 1)
    if loss_list:
        plt.plot(range(len(loss_list)), loss_list)
    plt.xlabel('Episode')
    plt.ylabel('Loss')

    plt.subplot(1, 2, 2)
    plt.plot(range(len(reward_list)), reward_list)
    plt.xlabel('Episode')
    plt.ylabel('Reward')

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'training_progress.pdf'), bbox_inches='tight')
    plt.close()


def plot_pareto_front(results):
    plt.figure(figsize=(12, 10))
    goal_reached_results = [r for r in results if r.get('goal_reached', False)]

    if len(goal_reached_results) == 0:
        print("No results reached the goal.")
        return

    v_energy_values = [r['v_energy_s0_unweighted'] for r in goal_reached_results]
    v_time_values = [r['v_time_s0_unweighted'] for r in goal_reached_results]
    weights = [r['weight'] for r in goal_reached_results]

    all_weights = [[1.0 - i * 0.1, i * 0.1] for i in range(11)]
    weight_to_color = {f"{w[0]:.1f}_{w[1]:.1f}": 1.0 - (i / 10.0) for i, w in enumerate(all_weights)}
    colors = [weight_to_color[f"{w[0]:.1f}_{w[1]:.1f}"] for w in weights]

    reference_point = (-0.4, -1.7)
    hypervolume = calculate_hypervolume_2d(list(zip(v_energy_values, v_time_values)), reference_point)

    scatter = plt.scatter(v_energy_values, v_time_values, c=colors, cmap='RdYlBu', s=100, alpha=0.7, edgecolors='black', linewidth=1, vmin=0, vmax=1)

    for ve, vt, w in zip(v_energy_values, v_time_values, weights):
        plt.annotate(f'({w[0]:.1f},{w[1]:.1f})', (ve, vt), xytext=(5, 5), textcoords='offset points', fontsize=9)

    plt.xlabel('V_energy(s0)', fontsize=14)
    plt.ylabel('V_time(s0)', fontsize=14)
    plt.title('Multi-Objective Pareto Front', fontsize=16)
    plt.xlim(-0.4, 0)
    plt.ylim(-1.7, -0.3)
    plt.colorbar(scatter, label='Energy Weight')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(experiment_dir, 'pareto_front.pdf'), bbox_inches='tight')
    plt.close()

    print(f"Hypervolume: {hypervolume:.6f}")


if __name__ == "__main__":
    TEST_MODE = False

    if TEST_MODE:
        env = TTOPEnv()
        agent = DQNAgent()
        weight = [0.5, 0.5]

        for episode in range(50000):
            state = env.reset()
            previous_action = None
            done = False
            action_sequence = []

            while not done and env.inverse_norm_state(state)[0] < 180:
                action = agent.get_action(state, previous_action)
                action1, action2 = env.convert_action(action)
                previous_action = action1
                current_time = env.inverse_norm_state(state)[0]
                reward = 0

                while env.inverse_norm_state(state)[0] < current_time + action2:
                    next_state, r, _, _, _, _, done, _ = env.step(
                        current_time, action1, action2, action_sequence, weight
                    )
                    action_sequence.append(action1)
                    reward += r
                    if env.inverse_norm_state(next_state)[0] >= current_time + action2:
                        agent.update(state, action, reward, next_state, done)
                    state = next_state

            if episode % 20 == 0:
                agent.sync_qnet()
            if episode % 1000 == 0:
                evaluate(env, agent, weight, episode, draw=True)
    else:
        all_results, best_agents = train_multi_objective()
        plot_pareto_front(all_results)

    print(f"Total running time: {int(time.time() - begin)} [sec]")
