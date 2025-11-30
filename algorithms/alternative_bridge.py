import numpy as np
from .game import Game

def compute_alternative_bridge(game):
    """
    Compute Alternative Bridge values.
    
    This is YOUR contribution. For now, we'll make it a weighted average
    of HS-S and a simpler allocation.
    
    You can modify this to be your actual ABV definition.
    """
    # For simplicity, let's define ABV as:
    # ABV = 0.6 * HS-S + 0.4 * Equal Split of Social Welfare
    
    hss_vals = game.compute_hss()
    
    # Compute social welfare
    social_welfare = 0
    for p in range(game.nplayers):
        # Use maxmax action
        best_action = game.maxmax()
        social_welfare += game.payoffs[p][best_action]
    
    # Equal split
    equal_split = np.ones(game.nplayers) * (social_welfare / game.nplayers)
    
    # Weighted combination
    abv = 0.6 * np.array(hss_vals) + 0.4 * equal_split
    
    return abv