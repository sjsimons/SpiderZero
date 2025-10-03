import torch
from solitaire import SolitaireGame
from mcts import MCTS
from utils import state_str
import numpy as np

class Environment():
    def __init__(self, num_stacks=10, num_suits=2, device='cpu'):
        self.game = SolitaireGame(num_stacks,num_suits,device)
        self.device = device
        self.steps_since_meaningful_update = 0
        self.history = []
        self.str = ""
        self.legal_moves = torch.zeros(self.game.action_size, dtype=torch.int, device=self.device)
        self.eval = 0.
        self.terminal = False

    def reset(self):
        self.game.reset()
        self.steps_since_meaningful_update = 0
        self.history = []
        self.str = state_str(self.state())
        self.legal_moves = self.find_legal_moves()
        self.eval = 0.
        self.terminal = 0
        return self.state()
    
    def find_legal_moves(self):
        move_indexes = self.game.legal_moves()
        move_indexes = [a for a in move_indexes if (self.str,a) not in self.history]
        moves = torch.zeros(self.game.action_size, dtype=torch.int, device=self.device)
        moves[move_indexes] = 1
        return moves
    
    def state(self):
        stacks = torch.zeros((self.game.num_stacks, max(len(stack) for stack in self.game.stacks)), dtype=torch.int, device=self.device)
        for i in range(len(self.game.stacks)):
            stacks[i,:len(self.game.stacks[i])] = self.game.stacks[i]*self.game.face_up[i]+53*(1-self.game.face_up[i])
        global_features = torch.tensor([self.game.backups, self.game.completed], device=self.device)

        return (stacks, global_features)
    

    def step(self, action):

        self.history.append((self.str,action))

        if action == self.game.action_size-1:
            self.game.backup()
            meaningful_update = True
        else:
            # Move card(s) from source stack to target stack
            source_idx, target_idx = action // self.game.num_stacks, action % self.game.num_stacks           
            meaningful_update = self.game.move(source_idx, target_idx)
        
        self.str = state_str(self.state())
        self.legal_moves = self.find_legal_moves()
        self.eval = self.game.eval()
        self.steps_since_meaningful_update = 0 if meaningful_update else self.steps_since_meaningful_update + 1

        if self.eval == 1 or sum(self.legal_moves) == 0 or self.steps_since_meaningful_update > 10:
            self.terminal = True

        next_state = self.state()

        return next_state
    
    def simulate(self, agent: torch.nn.Module, max_steps=100, use_MCTS=True):

        if use_MCTS:
            mcts = MCTS(agent)

        examples = []
        episode_steps = 0
        state = self.reset()
        agent.eval()

        while not self.terminal and episode_steps < max_steps:

            # Get action probabilities using MCTS or base agent
            if use_MCTS:
                action_probs = mcts.getActionProb(self)
                action_probs = torch.tensor(action_probs)
            else:
                action_probs, _ = agent.predict(state)
                action_probs = action_probs.squeeze().cpu().detach()
                valids = self.legal_moves
                action_probs *= valids  # masking invalid moves
                action_probs /= torch.sum(action_probs)

            # Sample action 
            dist = torch.distributions.Categorical(action_probs)
            action = dist.sample()
    
            # Store experience
            examples.append((state, action_probs.detach().numpy()))

            # Take a step in the environment
            state = self.step(action.item())

            episode_steps += 1
        
        return [(state, action_probs, self.eval) for state, action_probs in examples]
    
    def clone(self):
        env = Environment(self.game.num_stacks, self.device)
        env.game = self.game.clone()
        env.steps_since_meaningful_update = self.steps_since_meaningful_update
        env.history = self.history.copy()
        env.str = self.str
        env.legal_moves = self.legal_moves.clone()
        env.eval = self.eval
        env.terminal = self.terminal

        return env
    
class SmallEnvironment(Environment):
    def __init__(self,num_stacks=5,num_decks=1):
        super().__init__(num_stacks, num_decks)