import logging
import math

import numpy as np
from utils import state_str
from nnet import SpiderSolitaireModel
import torch

EPS = 1e-8

log = logging.getLogger(__name__)


class MCTS():
    """
    This class handles the MCTS tree.
    """

    def __init__(self, nnet: SpiderSolitaireModel, cpuct=1):
        self.root_env = None
        self.env = None
        self.nnet = nnet
        self.cpuct = cpuct


        self.Qsa = {}  # stores Q values for s,a (as defined in the paper)
        self.Nsa = {}  # stores #times edge s,a was visited
        self.Ns = {}  # stores #times state s was visited
        self.Ps = {}  # stores initial policy (returned by neural net)

        self.Es = {}  # stores game.eval() ended for state s
        self.Vs = {}  # stores game.valid_moves() for state s

    def getActionProb(self, root_env, temp=1):
        """
        This function performs numMCTSSims simulations of MCTS starting from the root_env.

        Returns:
            probs: a policy vector where the probability of the ith action is
                   proportional to Nsa[(s,a)]**(1./temp)
        """

        with torch.no_grad():
            self.nnet.eval()
            self.root_env = root_env

            for _ in range(1000):
                self.env = self.root_env.clone()
                self.search()

            s = state_str(self.root_env.state())

            counts = [self.Nsa[(s, a)] if (s, a) in self.Nsa else 0 for a in range(self.env.game.action_size)]

            if temp == 0:
                bestAs = np.array(np.argwhere(counts == np.max(counts))).flatten()
                bestA = np.random.choice(bestAs)
                probs = [0] * len(counts)
                probs[bestA] = 1
                return probs

            counts = [x ** (1. / temp) for x in counts]
            counts_sum = float(sum(counts))
            probs = [x / counts_sum for x in counts]
            return probs
    
    @torch.no_grad()
    def search(self, depth=0):
        """
        This function performs one iteration of MCTS. It is recursively called
        till a leaf node is found. The action chosen at each node is one that
        has the maximum upper confidence bound as in the paper.

        Once a leaf node is found, the neural network is called to return an
        initial policy P and a value v for the state. This value is propagated
        up the search path. In case the leaf node is a terminal state, the
        outcome is propagated up the search path. The values of Ns, Nsa, Qsa are
        updated.

        Returns:
            v: the value of the current self.env state
        """
        state = self.env.state()
        s = self.env.str

        if s not in self.Es:
            self.Es[s] = self.env.eval
        if self.env.terminal:
            # terminal node
            if self.env.eval == 1:
                self.Es[s] = 1
                return 1
            else:
                self.Es[s] = 0
                return 0
        # elif depth > 20:
        #     # depth limit reached
        #     return self.Es[s]

        if s not in self.Ps:
            # leaf node
            self.Ps[s], v = self.nnet.predict(state)
            self.Ps[s] = self.Ps[s].squeeze(0).detach().cpu()
            valids = self.env.legal_moves
            self.Ps[s] = self.Ps[s] * valids  # masking invalid moves
            sum_Ps_s = torch.sum(self.Ps[s])
            if sum_Ps_s > 0:
                self.Ps[s] /= sum_Ps_s  # renormalize
            else:
                # if all valid moves were masked make all valid moves equally probable

                # NB! All valid moves may be masked if either your NNet architecture is insufficient or you've get overfitting or something else.
                # If you have got dozens or hundreds of these messages you should pay attention to your NNet and/or training process.   
                log.error("All valid moves were masked, doing a workaround.")
                self.Ps[s] = self.Ps[s] + valids
                self.Ps[s] /= torch.sum(self.Ps[s])

            self.Vs[s] = valids
            self.Ns[s] = 0
            return v

        valids = self.env.legal_moves
        cur_best = -float('inf')
        best_act = -1

        # pick the action with the highest upper confidence bound
        for a in range(self.env.game.action_size):
            if valids[a]:
                if (s, a) in self.Qsa:
                    u = self.Qsa[(s, a)] + self.cpuct * self.Ps[s][a] * math.sqrt(self.Ns[s]) / (1 + self.Nsa[(s, a)])
                else:
                    u = self.cpuct * self.Ps[s][a] * math.sqrt(self.Ns[s] + EPS)  # Q = 0 ?

                if u > cur_best:
                    cur_best = u
                    best_act = a

        a = best_act
        self.env.step(a)
        v = self.search(depth+1)

        if (s, a) in self.Qsa:
            self.Qsa[(s, a)] = (self.Nsa[(s, a)] * self.Qsa[(s, a)] + v) / (self.Nsa[(s, a)] + 1)
            self.Nsa[(s, a)] += 1

        else:
            self.Qsa[(s, a)] = v
            self.Nsa[(s, a)] = 1

        self.Ns[s] += 1
        return v