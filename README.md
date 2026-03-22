# Hybrid RSI System

Combining the best of Karpathy's AutoResearch, Bayesian Optimization, and RSI Task Suite.

## Components

### 1. Karpathy's AutoResearch (`autoresearch/`)
- Autonomous experiment loop
- Git-based experiment tracking
- 5-minute training iterations
- **Status**: Cloned and ready

### 2. Bayesian Optimization (`BayesianOptimization/`)
- Gaussian Process surrogate model
- Acquisition functions (UCB, EI)
- Efficient hyperparameter search
- **Status**: Cloned and ready

### 3. RSI Task Suite (`recursive-self-improvement-suite/`)
- Generalizable skill tasks
- Self-evaluation loops
- Programming challenges
- **Status**: Cloned and ready

### 4. Hybrid Core (`hybrid_rsi.py`)
- Combines all three approaches
- Bayesian-guided experiment selection
- Autonomous improvement loop
- Progress tracking and visualization

## Quick Start

```bash
cd /home/coe/.openclaw/workspace/rsi-library

# Install dependencies
pip install -r requirements.txt

# Run hybrid RSI system
python hybrid_rsi.py
```

## Architecture

```
┌─────────────────────────────────────────────────────┐
│              Hybrid RSI System                      │
├─────────────────────────────────────────────────────┤
│                                                     │
│  ┌───────────────────────────────────────────────┐ │
│  │  Bayesian Optimization Layer                  │ │
│  │  - Suggests next experiment                   │ │
│  │  - Balances exploration/exploitation          │ │
│  └────────────────────┬──────────────────────────┘ │
│                       │                             │
│                       ▼                             │
│  ┌───────────────────────────────────────────────┐ │
│  │  AutoResearch Loop (Karpathy)                 │ │
│  │  - Modifies train.py                          │ │
│  │  - Runs 5-min experiments                     │ │
│  │  - Git commits changes                        │ │
│  └────────────────────┬──────────────────────────┘ │
│                       │                             │
│                       ▼                             │
│  ┌───────────────────────────────────────────────┐ │
│  │  RSI Task Suite Evaluation                    │ │
│  │  - Programming challenges                     │ │
│  │  - Self-evaluation metrics                    │ │
│  └───────────────────────────────────────────────┘ │
│                                                     │
└─────────────────────────────────────────────────────┘
```

## Key Features

1. **Autonomous Experimentation**: Runs experiments overnight
2. **Intelligent Selection**: Bayesian optimization guides which experiments to run
3. **Git Integration**: All changes tracked in git
4. **Progress Tracking**: JSON logs of all experiments
5. **Convergence Detection**: Stops when improvements plateau

## Next Steps

1. Integrate with actual training code (nanoGPT/nanochat)
2. Add more sophisticated task evaluation
3. Implement meta-learning on top of improvements
4. Visualize experiment history

## Research Links

- Karpathy AutoResearch: https://github.com/karpathy/autoresearch
- RSI Task Suite: https://github.com/keskival/recursive-self-improvement-suite
- Bayesian Optimization: https://github.com/bayesian-optimization/BayesianOptimization
- Google Bayesian AI: https://www.youtube.com/watch?v=vF3RVZsfQhg
