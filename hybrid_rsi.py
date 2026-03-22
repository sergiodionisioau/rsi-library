#!/usr/bin/env python3
"""
Hybrid RSI System - Combining Karpathy's AutoResearch + Bayesian Optimization + RSI Task Suite

This system implements recursive self-improvement by:
1. Running autonomous experiments (Karpathy approach)
2. Using Bayesian optimization to guide modifications
3. Evaluating on generalizable tasks (RSI suite)
"""

import os
import sys
import json
import time
import random
import subprocess
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Tuple, Any

# Add BayesianOptimization to path
sys.path.insert(0, str(Path(__file__).parent / "BayesianOptimization"))

from bayes_opt import BayesianOptimization
from bayes_opt.util import UtilityFunction


class RSIExperiment:
    """Single experiment configuration and result"""
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.result = None
        self.duration = 0
        self.timestamp = datetime.now().isoformat()
        self.git_commit = None
    
    def to_dict(self):
        return {
            "config": self.config,
            "result": self.result,
            "duration": self.duration,
            "timestamp": self.timestamp,
            "git_commit": self.git_commit
        }


class RSICore:
    """
    Core RSI system combining:
    - AutoResearch-style iterative training
    - Bayesian optimization for experiment selection
    - Task suite evaluation
    """
    
    def __init__(self, 
                 experiment_budget: int = 100,
                 experiment_time: int = 300,  # 5 minutes
                 target_metric: str = "val_bpb"):
        self.experiment_budget = experiment_budget
        self.experiment_time = experiment_time
        self.target_metric = target_metric
        self.experiments: List[RSIExperiment] = []
        self.best_result = float('inf')
        self.best_config = None
        
        # Bayesian optimizer
        self.optimizer = None
        self.utility = UtilityFunction(
            kind="ucb",  # Upper Confidence Bound
            kappa=2.5,   # Exploration parameter
            xi=0.0       # Exploitation parameter
        )
        
    def initialize_optimizer(self, param_bounds: Dict[str, Tuple[float, float]]):
        """Initialize Bayesian optimizer with parameter bounds"""
        self.optimizer = BayesianOptimization(
            f=self._objective_function,
            pbounds=param_bounds,
            random_state=42
        )
    
    def _objective_function(self, **params) -> float:
        """
        Objective function for Bayesian optimization.
        Returns negative metric (since BayesianOptimization maximizes).
        """
        # Run experiment with given parameters
        experiment = self.run_experiment(params)
        
        # Store experiment
        self.experiments.append(experiment)
        
        # Return negative metric (lower is better)
        metric_value = experiment.result.get(self.target_metric, float('inf'))
        
        # Update best
        if metric_value < self.best_result:
            self.best_result = metric_value
            self.best_config = params
            print(f"🎉 New best: {metric_value:.4f} with config {params}")
        
        return -metric_value
    
    def run_experiment(self, config: Dict[str, Any]) -> RSIExperiment:
        """
        Run a single experiment with given configuration.
        This is where you'd integrate with actual training code.
        """
        experiment = RSIExperiment(config)
        
        print(f"\n🔬 Running experiment with config: {config}")
        start_time = time.time()
        
        # TODO: Integrate with actual training code
        # For now, simulate with random result
        # In real implementation, this would:
        # 1. Modify train.py with new hyperparameters
        # 2. Run training for experiment_time seconds
        # 3. Measure validation metric
        # 4. Git commit the changes
        
        # Simulated result (replace with actual training)
        time.sleep(1)  # Simulate work
        simulated_metric = random.uniform(2.0, 4.0)  # val_bpb range
        
        experiment.result = {
            self.target_metric: simulated_metric,
            "status": "completed"
        }
        experiment.duration = time.time() - start_time
        
        print(f"✅ Result: {simulated_metric:.4f} {self.target_metric} (took {experiment.duration:.1f}s)")
        
        return experiment
    
    def suggest_next_experiment(self) -> Dict[str, Any]:
        """Use Bayesian optimization to suggest next experiment"""
        if len(self.experiments) < 5:
            # Random exploration for first few experiments
            return self._random_config()
        
        # Use Bayesian optimization
        next_point = self.optimizer.suggest(self.utility)
        return next_point
    
    def _random_config(self) -> Dict[str, Any]:
        """Generate random configuration for exploration"""
        return {
            "learning_rate": random.uniform(1e-5, 1e-2),
            "batch_size": random.choice([16, 32, 64, 128]),
            "dropout": random.uniform(0.0, 0.5),
            "weight_decay": random.uniform(1e-6, 1e-3)
        }
    
    def run_autonomous_loop(self):
        """Main autonomous improvement loop"""
        print("=" * 60)
        print("🚀 Starting Recursive Self-Improvement Loop")
        print("=" * 60)
        
        # Initialize optimizer
        param_bounds = {
            "learning_rate": (1e-5, 1e-2),
            "batch_size": (16, 128),
            "dropout": (0.0, 0.5),
            "weight_decay": (1e-6, 1e-3)
        }
        self.initialize_optimizer(param_bounds)
        
        # Run experiments
        for i in range(self.experiment_budget):
            print(f"\n📊 Experiment {i+1}/{self.experiment_budget}")
            
            # Suggest next configuration
            config = self.suggest_next_experiment()
            
            # Run experiment
            experiment = self.run_experiment(config)
            
            # Register with optimizer
            if len(self.experiments) >= 5:
                metric_value = experiment.result[self.target_metric]
                self.optimizer.register(params=config, target=-metric_value)
            
            # Save progress
            self.save_progress()
            
            # Early stopping if converged
            if i > 20 and self._converged():
                print("\n🛑 Convergence detected. Stopping early.")
                break
        
        # Final summary
        self.print_summary()
    
    def _converged(self, window: int = 10, threshold: float = 0.01) -> bool:
        """Check if optimization has converged"""
        if len(self.experiments) < window * 2:
            return False
        
        recent = [e.result[self.target_metric] for e in self.experiments[-window:]]
        previous = [e.result[self.target_metric] for e in self.experiments[-window*2:-window]]
        
        improvement = (sum(previous) / len(previous)) - (sum(recent) / len(recent))
        relative_improvement = improvement / (sum(previous) / len(previous))
        
        return relative_improvement < threshold
    
    def save_progress(self):
        """Save experiment history to file"""
        output = {
            "experiments": [e.to_dict() for e in self.experiments],
            "best_result": self.best_result,
            "best_config": self.best_config,
            "timestamp": datetime.now().isoformat()
        }
        
        with open("rsi_progress.json", "w") as f:
            json.dump(output, f, indent=2)
    
    def print_summary(self):
        """Print final summary"""
        print("\n" + "=" * 60)
        print("📈 RSI Loop Complete")
        print("=" * 60)
        print(f"Total experiments: {len(self.experiments)}")
        print(f"Best {self.target_metric}: {self.best_result:.4f}")
        print(f"Best configuration: {self.best_config}")
        print(f"Progress saved to: rsi_progress.json")
        print("=" * 60)


def main():
    """Main entry point"""
    # Create RSI system
    rsi = RSICore(
        experiment_budget=50,  # Run 50 experiments
        experiment_time=300,   # 5 minutes each
        target_metric="val_bpb"
    )
    
    # Run autonomous improvement loop
    rsi.run_autonomous_loop()


if __name__ == "__main__":
    main()
