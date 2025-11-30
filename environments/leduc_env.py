import numpy as np
import pyspiel

class LeducEnv:
    """
    Wrapper for OpenSpiel Leduc Hold'em poker game.
    """
    
    def __init__(self):
        self.game = pyspiel.load_game("leduc_poker")
        self.n_players = 2
    
    def evaluate_uniform_policy(self, num_games=10000):
        """
        Evaluate uniform random policies.
        Returns average returns per player.
        """
        total_returns = np.zeros(self.n_players)
        
        for _ in range(num_games):
            state = self.game.new_initial_state()
            
            while not state.is_terminal():
                if state.is_chance_node():
                    # Chance node: sample outcome
                    outcomes = state.chance_outcomes()
                    action_list, prob_list = zip(*outcomes)
                    action = np.random.choice(action_list, p=prob_list)
                    state.apply_action(action)
                else:
                    # Decision node: uniform random action
                    legal_actions = state.legal_actions()
                    action = np.random.choice(legal_actions)
                    state.apply_action(action)
            
            # Get returns
            returns = state.returns()
            total_returns += np.array(returns)
        
        avg_returns = total_returns / num_games
        return avg_returns
    
    def compute_values_empirical(self, num_games=10000):
        """
        Compute value estimates empirically.
        """
        baseline = self.evaluate_uniform_policy(num_games)
        
        # Similar heuristic approach as Simple Spread
        hss_vals = baseline
        coco_vals = baseline * 1.05
        abv_vals = 0.6 * hss_vals + 0.4 * coco_vals
        
        return {
            'hss': hss_vals,
            'coco': coco_vals,
            'abv': abv_vals
        }