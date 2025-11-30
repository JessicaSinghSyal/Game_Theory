import numpy as np
from itertools import product, combinations
from cvxopt import matrix, solvers
import math
from copy import deepcopy

# Suppress CVXOPT output
solvers.options['show_progress'] = False
solvers.options['glpk'] = {'msg_lev': 'GLP_MSG_OFF'}

def maxmin_val_fast(A, solver="glpk"):
    """
    Compute maxmin value for matrix A using linear programming.
    A is the payoff matrix for player 1 in a two-player zero-sum game.
    """
    num_vars = int(A.shape[0])
    
    # minimize matrix c
    c = [-1] + [0 for i in range(num_vars)]
    c = np.array(c, dtype="float")
    c = matrix(c)

    # constraints G*x <= h
    G = np.matrix(A, dtype="float").T
    G *= -1
    G = np.vstack([G, np.eye(num_vars) * -1])
    new_col = [1 for i in range(A.shape[1])] + [0 for i in range(num_vars)]
    G = np.insert(G, 0, new_col, axis=1)
    G = matrix(G)
    
    h = ([0 for i in range(A.shape[1])] + [0 for i in range(num_vars)])
    h = np.array(h, dtype="float")
    h = matrix(h)

    # constraints Ax = b
    A_eq = [0] + [1 for i in range(num_vars)]
    A_eq = np.matrix(A_eq, dtype="float")
    A_eq = matrix(A_eq)
    b = np.matrix(1, dtype="float")
    b = matrix(b)

    try:
        sol = solvers.lp(c=c, G=G, h=h, A=A_eq, b=b, solver=solver)
        if sol['primal objective'] is not None:
            return -1 * sol['primal objective']
        else:
            return None
    except:
        return None


class Game:
    """
    One-shot normal-form game with n players.
    """
    
    def __init__(self, nplayers, payoffs):
        """
        nplayers: number of players
        payoffs: list of payoff tensors, one per player
        """
        self.nplayers = nplayers
        self.payoffs = np.array(payoffs)
        self.pmat = [payoffs[p] for p in range(nplayers)]
        
        self.nStates = np.prod(payoffs[0].shape)
        self.states = self.gen_States()
        self.idxState = {}
        for i in range(len(self.states)):
            self.idxState[self.states[i]] = i

    def flatten_nested_tuple(self, data):
        """Helper to flatten tuples."""
        if isinstance(data, tuple):
            if len(data) == 0:
                return ()
            else:
                return self.flatten_nested_tuple(data[0]) + self.flatten_nested_tuple(data[1:])
        else:
            return (data,)

    def gen_States(self, shape_vector=[], p=-1, pact=-1):
        """Generate all joint action profiles."""
        if isinstance(shape_vector, list):
            if shape_vector == []:
                shape_vector = self.payoffs[0].shape

        nplayers = len(shape_vector)
        if p == 0:
            states = [pact]
        else:
            states = list(range(0, shape_vector[0]))

        for i in range(1, nplayers):
            if p == i:
                states = list(product(states, [pact]))
            else:
                states = list(product(states, range(0, shape_vector[i])))

        for i in range(len(states)):
            states[i] = self.flatten_nested_tuple(states[i])

        return states

    def compute_coeff_coal(self, coal):
        """
        Compute HS-S coefficient for coalition.
        coeff = 1 / (n * C(n-1, |I|-1))
        """
        n = self.nplayers
        size_c = int(sum(coal))
        s = size_c - 1
        denom = math.comb(n-1, s) * n
        return 1.0 / denom

    def coal_complement(self, coal):
        """Return complement coalition."""
        return tuple(1 - c for c in coal)

    def all_nonempty_coalitions(self):
        """Yield all non-empty coalitions."""
        n = self.nplayers
        for k in range(1, n+1):
            for comb in combinations(range(n), k):
                coalition = [0] * n
                for idx in comb:
                    coalition[idx] = 1
                yield tuple(coalition)

    def compute_cc_coal_val(self, coal, payoffs=None):
        """
        Compute coalition value: coalition I vs complement.
        Coalition maximizes: sum of I's payoffs - sum of non-I's payoffs
        Returns the maxmin value.
        """
        if payoffs is None:
            payoffs = self.payoffs
            
        shapeActionsPlayer1 = []
        shapeActionsPlayer2 = []
        nplayers = self.nplayers

        for p in range(nplayers):
            if coal[p] == 1:
                shapeActionsPlayer1.append(payoffs[0].shape[p])
            else:
                shapeActionsPlayer2.append(payoffs[0].shape[p])

        nActionsPlayer2 = int(np.prod(shapeActionsPlayer2)) if shapeActionsPlayer2 else 1
        nActionsPlayer1 = int(np.prod(shapeActionsPlayer1)) if shapeActionsPlayer1 else 1
        
        player1mat = np.zeros((nActionsPlayer1, nActionsPlayer2))

        p1states = self.gen_States(shapeActionsPlayer1) if shapeActionsPlayer1 else [()]
        p2states = self.gen_States(shapeActionsPlayer2) if shapeActionsPlayer2 else [()]

        for p1act in range(nActionsPlayer1):
            for p2act in range(nActionsPlayer2):
                origState = []
                p1actSep = list(p1states[p1act]) if isinstance(p1states[p1act], tuple) else [p1states[p1act]]
                p2actSep = list(p2states[p2act]) if isinstance(p2states[p2act], tuple) else [p2states[p2act]]
                
                for p in range(nplayers):
                    if coal[p] == 1:
                        origState.append(p1actSep[0])
                        p1actSep.pop(0)
                    else:
                        origState.append(p2actSep[0])
                        p2actSep.pop(0)
                
                origState = tuple(origState)
                
                # Coalition value: sum members - sum non-members
                for p in range(nplayers):
                    if coal[p] == 1:
                        player1mat[(p1act, p2act)] += payoffs[p][origState]
                    else:
                        player1mat[(p1act, p2act)] -= payoffs[p][origState]

        # Grand coalition: just maximize
        test_tup = tuple([1] * nplayers)
        if coal == test_tup:
            return player1mat.max()
        else:
            return maxmin_val_fast(player1mat)

    def compute_hss(self):
        """
        Compute exact HS-S values for one-shot game.
        V_HS-S,j = sum_{I: j in I} coeff(I) * V*_I
        """
        n = self.nplayers
        coalVals = {}

        # Compute all coalition values
        for coal in self.all_nonempty_coalitions():
            comp = self.coal_complement(coal)
            if comp in coalVals:
                coalVals[coal] = -coalVals[comp]
            else:
                val = self.compute_cc_coal_val(coal)
                if val is not None:
                    coalVals[coal] = val
                else:
                    return [None] * n

        # Aggregate
        hss_vals = np.zeros(n)
        for coal in coalVals.keys():
            coeff = self.compute_coeff_coal(coal)
            for j in range(n):
                if coal[j] == 1:
                    hss_vals[j] += coeff * coalVals[coal]

        return hss_vals

    def compute_coco(self):
        """
        Compute exact Coco values for one-shot game.
        Same as HS-S for one-shot games.
        """
        return self.compute_hss()

    def maxmax(self):
        """Find action that maximizes social welfare."""
        mm = self.payoffs[0]
        for p in range(1, self.nplayers):
            mm += self.payoffs[p]
        act = np.unravel_index(mm.argmax(), mm.shape)
        return act