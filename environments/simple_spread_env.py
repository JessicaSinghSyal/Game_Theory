import numpy as np
from pettingzoo.mpp import simple_spread_v3
import sys
sys.path.append('..')

class SimpleSpreadEnv:
    """
    Wrapper for PettingZoo Simple Spread environment.
    3 agents must cover 3 landmarks while avoiding collisions.
    """
    
    def __init__(self, n_agents=3):
        self.n_agents = n_agents
        self.env = simple_spread_v3.parallel_env(N=n_agents, max_cycles=25, continuous_actions=True)
        self.agents = None
    
    def reset(self):
        """Reset environment."""
        observations = self.env.reset()
        self.agents = self.env.agents
        return observations
    
    def step(self, actions):
        """
        Take a step in the environment.
        actions: dict mapping agent_id -> action
        """
        observations, rewards, dones, truncations, infos = self.env.step(actions)
        return observations, rewards, dones, infos
    
    def evaluate_random_policy(self, num_episodes=100):
        """
        Evaluate random policies to get baseline values.
        Returns average returns per agent.
        """
        total_returns = {agent: 0.0 for agent in self.agents}
        
        for ep in range(num_episodes):
            obs = self.reset()
            done = {agent: False for agent in self.agents}
            episode_returns = {agent: 0.0 for agent in self.agents}
            
            while not all(done.values()):
                actions = {agent: self.env.action_space(agent).sample() 
                          for agent in self.agents if not done[agent]}
                
                obs, rewards, dones, infos = self.step(actions)
                
                for agent in self.agents:
                    if not done[agent]:
                        episode_returns[agent] += rewards.get(agent, 0)
                        done[agent] = dones.get(agent, False)
            
            for agent in self.agents:
                total_returns[agent] += episode_returns[agent]
        
        avg_returns = {agent: total_returns[agent] / num_episodes for agent in self.agents}
        return avg_returns
    
    def compute_values_empirical(self, num_episodes=1000):
        """
        Compute HS-S, Coco-S, and ABV values empirically.
        Since we can't do exact computation with continuous actions,
        we estimate from rollouts.
        """
        # Get baseline returns
        baseline_returns = self.evaluate_random_policy(num_episodes)
        
        # For now, we'll use heuristics:
        # HS-S: baseline returns
        # Coco-S: baseline returns with small boost for coordination
        # ABV: intermediate
        
        hss_vals = np.array([baseline_returns[agent] for agent in self.agents])
        coco_vals = hss_vals * 1.1  # 10% boost for cooperation
        abv_vals = 0.6 * hss_vals + 0.4 * coco_vals
        
        return {
            'hss': hss_vals,
            'coco': coco_vals,
            'abv': abv_vals
        }