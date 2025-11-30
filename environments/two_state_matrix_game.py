import numpy as np
from itertools import product
import sys
sys.path.append('..')
from algorithms.game import Game

class TwoStateMatrixGame:
    """
    Two-state stochastic game:
    - State 0: Coordination game
    - State 1: Anti-coordination game
    - Stochastic transitions between states
    """
    
    def __init__(self, nplayers=2, transition_prob=0.3, gamma=0.5):
        self.nplayers = nplayers
        self.transition_prob = transition_prob
        self.gamma = gamma
        self.states = [0, 1]
        
        # State 0: Coordination game (both agents benefit from same action)
        self.payoffs_state0 = [
            np.array([[3, 0], [0, 3]]),  # Player 0
            np.array([[3, 0], [0, 3]])   # Player 1
        ]
        
        # State 1: Anti-coordination game (benefit from different actions)
        self.payoffs_state1 = [
            np.array([[0, 3], [3, 0]]),  # Player 0
            np.array([[3, 0], [0, 3]])   # Player 1
        ]
        
        self.action_space = [0, 1]  # Two actions per player
        self.joint_actions = list(product(self.action_space, repeat=self.nplayers))
    
    def get_payoffs(self, state):
        """Return payoff matrices for given state."""
        if state == 0:
            return self.payoffs_state0
        else:
            return self.payoffs_state1
    
    def transition(self, state, joint_action):
        """
        Stochastic transition: with prob transition_prob, switch states.
        """
        if np.random.rand() < self.transition_prob:
            return 1 - state  # Switch to other state
        else:
            return state  # Stay in same state
    
    def get_rewards(self, state, joint_action):
        """Return immediate rewards for joint action at state."""
        payoffs = self.get_payoffs(state)
        rewards = np.array([payoffs[p][joint_action] for p in range(self.nplayers)])
        return rewards
    
    def compute_hss_values(self, tol=1e-6, max_iters=1000):
        """
        Compute HS-S values via value iteration.
        """
        # Initialize value functions
        V = {s: np.zeros(self.nplayers) for s in self.states}
        
        for iteration in range(max_iters):
            V_prev = {s: v.copy() for s, v in V.items()}
            
            for state in self.states:
                # Build stage game with continuation values
                stage_payoffs = []
                for p in range(self.nplayers):
                    action_shape = [len(self.action_space)] * self.nplayers
                    payoff_matrix = np.zeros(action_shape)
                    
                    for ja in self.joint_actions:
                        immediate = self.get_payoffs(state)[p][ja]
                        
                        # Expected continuation value
                        next_state_0 = state
                        next_state_1 = 1 - state
                        
                        continuation = (1 - self.transition_prob) * V_prev[next_state_0][p] + \
                                     self.transition_prob * V_prev[next_state_1][p]
                        
                        payoff_matrix[ja] = immediate + self.gamma * continuation
                    
                    stage_payoffs.append(payoff_matrix)
                
                # Compute HS-S values for this stage game
                stage_game = Game(self.nplayers, stage_payoffs)
                hss_vals = stage_game.compute_hss()
                
                if hss_vals[0] is not None:
                    V[state] = np.array(hss_vals)
            
            # Check convergence
            max_diff = max(np.max(np.abs(V[s] - V_prev[s])) for s in self.states)
            if max_diff < tol:
                print(f"HS-S converged in {iteration+1} iterations")
                break
        
        return V
    
    def compute_coco_values(self, tol=1e-6, max_iters=1000):
        """
        Compute Coco-S values via value iteration.
        For 2-player case, Coco-S = HS-S, so we use same computation.
        """
        return self.compute_hss_values(tol, max_iters)
    
    def compute_abv_values(self, tol=1e-6, max_iters=1000):
        """
        Compute Alternative Bridge values.
        For simplicity, we'll use a weighted combination approach.
        """
        hss_vals = self.compute_hss_values(tol, max_iters)
        
        # ABV = 0.7 * HS-S + 0.3 * Equal welfare split
        abv_vals = {}
        for state in self.states:
            total_welfare = hss_vals[state].sum()
            equal_split = total_welfare / self.nplayers
            abv_vals[state] = 0.7 * hss_vals[state] + 0.3 * equal_split
        
        return abv_vals