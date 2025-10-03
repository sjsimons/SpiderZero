"""
Simple JAX environment wrapper for Solitaire.
Uses functional approach with explicit state passing.
"""

import jax
import jax.numpy as jnp
from jax import random
from typing import Tuple, Dict, List

try:
    from . import solitaire_jax as sol
except ImportError:
    import solitaire_jax as sol


class Environment:
    """JAX Solitaire environment."""
    
    def __init__(self, num_stacks: int = 10, num_suits: int = 2):
        self.config = sol.create_game_config(num_stacks, num_suits)
        self.num_stacks = num_stacks
        self.num_suits = num_suits
        self.action_size = self.config['action_size']
    
    def reset(self, rng_key):
        """Reset environment and return initial state and observation."""
        # Reset game
        game_state = sol.reset_game(rng_key, self.config)
        
        # Create environment state
        env_state = {
            'game_state': game_state,
            'steps_since_update': jnp.int32(0),
            'history': [],  # (state_str, action) pairs
            'legal_moves': sol.get_legal_moves(game_state, self.config),
            'eval': sol.evaluate_state(game_state, self.config),
            'terminal': jnp.int32(0)
        }
        
        observation = self.get_observation(game_state)
        
        return env_state, observation
    
    def get_observation(self, game_state):
        """Convert game state to observation."""
        stacks = game_state['stacks']
        face_up = game_state['face_up']
        
        # Face-down cards become 53
        obs_stacks = jnp.where(face_up == 1, stacks, jnp.where(stacks > 0, 53, 0))
        
        global_features = jnp.array([
            game_state['backups'],
            game_state['completed']
        ], dtype=jnp.int32)
        
        return (obs_stacks, global_features)
    
    def step(self, env_state, action: int):
        """Take a step in the environment."""
        game_state = env_state['game_state']
        
        # Execute action
        if action == self.action_size - 1:
            # Backup/deal action
            new_game_state = sol.deal_backup(game_state, self.config)
            meaningful = True
        else:
            # Move action
            source_idx = action // self.num_stacks
            target_idx = action % self.num_stacks
            new_game_state, meaningful = sol.move_cards(game_state, source_idx, target_idx, self.config)
        
        # Update steps counter
        steps = jnp.where(meaningful, 0, env_state['steps_since_update'] + 1)
        
        # Calculate new state
        eval_score = sol.evaluate_state(new_game_state, self.config)
        legal_moves = sol.get_legal_moves(new_game_state, self.config)
        
        # Check terminal conditions
        won = eval_score >= 1.0
        no_moves = jnp.sum(legal_moves) == 0
        stuck = steps > 10
        terminal = won | no_moves | stuck
        
        new_env_state = {
            'game_state': new_game_state,
            'steps_since_update': steps,
            'history': env_state['history'],  # Can add current state/action if needed
            'legal_moves': legal_moves,
            'eval': eval_score,
            'terminal': terminal
        }
        
        observation = self.get_observation(new_game_state)
        reward = float(eval_score)
        done = bool(terminal)
        
        info = {
            'eval': float(eval_score),
            'meaningful_update': bool(meaningful),
            'steps_since_update': int(steps)
        }
        
        return new_env_state, observation, reward, done, info
    
    def display(self, env_state):
        """Display current state."""
        sol.display_state(env_state['game_state'], self.config)
        print(f"\nSteps since update: {env_state['steps_since_update']}")
        print(f"Eval: {env_state['eval']:.4f}")
        print(f"Terminal: {bool(env_state['terminal'])}")
        print(f"Legal moves: {int(jnp.sum(env_state['legal_moves']))}")


class SmallEnvironment(Environment):
    """Smaller environment for testing."""
    
    def __init__(self, num_stacks: int = 5, num_suits: int = 1):
        super().__init__(num_stacks, num_suits)
