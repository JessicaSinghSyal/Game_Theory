import numpy as np
import pickle
import os
import sys
sys.path.append('..')

from environments.two_state_matrix_game import TwoStateMatrixGame
from environments.simple_spread_env import SimpleSpreadEnv
from environments.leduc_env import LeducEnv
from experiments.metrics import compute_fairness_metrics, compute_transfer_metrics

class ExperimentRunner:
    """
    Main experiment coordinator.
    Runs all methods on all environments and saves results.
    """
    
    def __init__(self, output_dir='results'):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
    
    def run_two_state_matrix(self, num_seeds=5):
        """Run experiments on 2-state matrix game."""
        print("\n" + "="*60)
        print("RUNNING: Two-State Matrix Game")
        print("="*60)
        
        all_results = []
        
        for seed in range(num_seeds):
            print(f"\nSeed {seed+1}/{num_seeds}")
            np.random.seed(seed)
            
            game = TwoStateMatrixGame()
            
            # Compute values for each method
            hss_vals = game.compute_hss_values()
            coco_vals = game.compute_coco_values()
            abv_vals = game.compute_abv_values()
            
            # Store results
            result = {
                'seed': seed,
                'hss_state0': hss_vals[0],
                'hss_state1': hss_vals[1],
                'coco_state0': coco_vals[0],
                'coco_state1': coco_vals[1],
                'abv_state0': abv_vals[0],
                'abv_state1': abv_vals[1]
            }
            
            # Compute metrics for state 0
            for method_name, vals in [('hss', hss_vals[0]), ('coco', coco_vals[0]), ('abv', abv_vals[0])]:
                metrics = compute_fairness_metrics(vals)
                for metric_name, metric_val in metrics.items():
                    result[f'{method_name}_{metric_name}_state0'] = metric_val
            
            all_results.append(result)
            
            print(f"  HS-S (state 0): {hss_vals[0]}")
            print(f"  Coco-S (state 0): {coco_vals[0]}")
            print(f"  ABV (state 0): {abv_vals[0]}")
        
        # Save results
        save_path = os.path.join(self.output_dir, 'two_state_matrix_results.pkl')
        with open(save_path, 'wb') as f:
            pickle.dump(all_results, f)
        
        print(f"\nResults saved to: {save_path}")
        return all_results
    
    def run_simple_spread(self, num_seeds=5, num_episodes=100):
        """Run experiments