# CartPole Balancing: Tabular Q-Learning vs Deep Q-Network

**Course:** ESI 6684 — Decision Making with Deep Reinforcement Learning  
**University:** University of South Florida  
**Team:** Rohan Adithya G · Harshavamsi J · Thanishk P (Group 8)

---

## Overview

This project benchmarks two reinforcement learning approaches on the **CartPole-v1** control task — a classic continuous-state problem from OpenAI Gymnasium. The goal is to balance a pole on a moving cart by applying left/right forces.

| Method | Avg Reward (last 100 eps) | Best Episode | Status |
|---|---|---|---|
| Tabular Q-Learning | ~42.0 | ~200 | ❌ Failed |
| Deep Q-Network (DQN) | ~337.5 | 500 (max) | ✅ Solved (v0 criteria) |

**Key finding:** DQN's neural function approximation fundamentally outperforms discretization-based Q-Learning on continuous state spaces.

---

## Environment

The CartPole-v1 environment from [Gymnasium](https://gymnasium.farama.org/):

- **State space:** Continuous 4D vector — [Cart Position, Cart Velocity, Pole Angle, Pole Angular Velocity]
- **Action space:** Discrete — Push Left (0) or Push Right (1)
- **Reward:** +1 for every timestep the pole remains upright
- **Termination:** Pole angle > ±12°, cart position > ±2.4 units, or episode length > 500
- **Solved threshold:** Average reward ≥ 475 over 100 consecutive episodes (v1); ≥ 195 (v0)

---

## Approach

### Tabular Q-Learning
Discretizes the continuous state space into finite "buckets" (1, 1, 6, 12) across the 4 dimensions — producing 72 discrete states. Uses a lookup table to map state-action pairs to Q-values.

**Limitation:** Aggressive discretization causes *perceptual aliasing* — the agent cannot distinguish between safe central positions and dangerous edge positions.

| Hyperparameter | Value |
|---|---|
| Learning Rate (α) | 0.1 |
| Discount Factor (γ) | 0.99 |
| Epsilon Decay | 0.995 |
| Total States | 72 |

### Deep Q-Network (DQN)
Uses a Multi-Layer Perceptron to approximate Q-values directly from continuous state inputs. Implements two key stability mechanisms from [Mnih et al., 2015](https://www.nature.com/articles/nature14236):

- **Experience Replay** — replay buffer of 50,000 transitions to break correlations
- **Target Network** — frozen copy updated every 20 episodes for stable Q-targets

| Hyperparameter | Value |
|---|---|
| Architecture | Input(4) → Dense(24) → Dense(48) → Output(2) |
| Learning Rate | 0.001 (Adam) |
| Discount Factor (γ) | 0.99 |
| Batch Size | 64 |
| Replay Buffer | 50,000 |
| Target Update Freq | Every 20 episodes |
| Loss Function | MSE |

---

## Results

Both agents trained for **1500 episodes** (seed = 42).

- DQN showed a clear upward trend, crossing the v0 solved threshold (~episode 680) and reaching the maximum reward of 500 repeatedly in later episodes.
- Q-Learning plateaued around ~42 average reward with no meaningful improvement across all 1500 episodes.

See `/docs/` for the full report and presentation slides.

---

## Repository Structure

```
cartpole-rl-comparison/
├── notebooks/
│   └── DeepRL_CartPole.ipynb      # Full implementation (Q-Learning + DQN)
├── docs/
│   ├── ESI6684_Final_Report.pdf   # Written report
│   └── RL_CartPole_Slides.pdf     # Presentation slides
├── results/
│   └── (learning curve plots saved here when notebook is run)
└── README.md
```

---

## How to Run

### Option 1 — Google Colab (Recommended)
1. Open `notebooks/DeepRL_CartPole.ipynb` in [Google Colab](https://colab.research.google.com/)
2. Set runtime to **GPU (T4)**
3. Run all cells (`Runtime → Run all`)
4. Expected runtime: ~11–12 minutes

### Option 2 — Local
```bash
git clone https://github.com/<your-username>/cartpole-rl-comparison.git
cd cartpole-rl-comparison
pip install numpy gymnasium matplotlib torch
jupyter notebook notebooks/DeepRL_CartPole.ipynb
```

---

## Future Work

- **Double DQN** — reduce Q-value overestimation bias
- **Dueling DQN** — decouple state-value and advantage estimation
- Benchmark against policy-gradient methods (PPO, A2C) for sample efficiency comparison

---

## References

1. Barto, A. G., Sutton, R. S., & Anderson, C. W. (1983). Neuronlike adaptive elements that can solve difficult learning control problems. *IEEE Transactions on Systems, Man, and Cybernetics.*
2. Mnih, V., et al. (2015). Human-level control through deep reinforcement learning. *Nature.*
3. Kumar, S. (2020). Balancing a CartPole System with Reinforcement Learning — A Tutorial. *arXiv.*
4. Kumar, Y., & Kumar, P. (2024). Empirical study of deep reinforcement learning algorithms for CartPole problem. *SPIN.*
