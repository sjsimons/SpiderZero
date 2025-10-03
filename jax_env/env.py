import jax
import jax.numpy as jnp
from jax import random
from typing import Tuple, Dict, Any, List
from functools import partial

try:
    from .solitaire import SolitaireGame
    from .utils import state_str
except ImportError:
    from solitaire import SolitaireGame
    from utils import state_str


class Environment:
    """JAX-based environment for Solitaire game with GPU optimizations."""
    
    def __init__(self, num_stacks: int = 10, num_suits: int = 2):
        self.game = SolitaireGame(num_stacks, num_suits)
        self.num_stacks = num_stacks
        self.num_suits = num_suits
        self.action_size = self.game.action_size
        
    def create_env_state(self):
        """Create initial environment state."""
        return {
            'game_state': None,  # Will be filled on reset
            'steps_since_meaningful_update': jnp.int32(0),
            'history_states': [],  # List of state strings
            'history_actions': [],  # List of actions
            'legal_moves': jnp.zeros(self.action_size, dtype=jnp.int32),
            'eval': jnp.float32(0.0),
            'terminal': jnp.int32(0)
        }
    
    def reset(self, rng_key):
        """Reset the environment.
        
        Returns: (env_state, observation)
        """
        game_state = self.game.reset(rng_key)
        
        env_state = {
            'game_state': game_state,
            'steps_since_meaningful_update': jnp.int32(0),
            'history_states': [],
            'history_actions': [],
            'legal_moves': jnp.zeros(self.action_size, dtype=jnp.int32),
            'eval': jnp.float32(0.0),
            'terminal': jnp.int32(0)
        }
        
        # Calculate legal moves
        legal_moves = self.game.legal_moves(game_state)
        env_state['legal_moves'] = legal_moves
        
        # Get observation
        observation = self.get_observation(game_state)
        
        return env_state, observation
    
    def get_observation(self, game_state):
        """Convert game state to observation format.
        
        Returns: (stacks, global_features)
        - stacks: (num_stacks, max_stack_size) array where face-down cards are 53
        - global_features: (2,) array with [backups, completed]
        """
        stacks = game_state['stacks']
        stack_sizes = game_state['stack_sizes']
        face_up = game_state['face_up']
        
        # Convert face-down cards to value 53
        observation_stacks = jnp.where(
            face_up == 1,
            stacks,
            jnp.where(stacks > 0, 53, 0)
        )
        
        global_features = jnp.array([
            game_state['backups'],
            game_state['completed']
        ], dtype=jnp.int32)
        
        return (observation_stacks, global_features)
    
    def find_legal_moves(self, env_state):
        """Find legal moves excluding those in history."""
        game_state = env_state['game_state']
        all_legal = self.game.legal_moves(game_state)
        
        # Filter out moves in history
        current_state_str = state_str(self.get_observation(game_state))
        history_states = env_state.get('history_states', [])
        history_actions = env_state.get('history_actions', [])
        
        legal_moves = all_legal.copy()
        for i, (hist_state, hist_action) in enumerate(zip(history_states, history_actions)):
            if hist_state == current_state_str:
                legal_moves = legal_moves.at[hist_action].set(0)
        
        return legal_moves
    
    def step(self, env_state, action: int):
        """Take a step in the environment.
        
        Returns: (new_env_state, observation, reward, done, info)
        """
        game_state = env_state['game_state']
        
        # Add to history
        current_state_str = state_str(self.get_observation(game_state))
        history_states = env_state.get('history_states', []) + [current_state_str]
        history_actions = env_state.get('history_actions', []) + [action]
        
        # Execute action
        if action == self.action_size - 1:
            # Backup action
            new_game_state = self.game.backup(game_state)
            meaningful_update = jnp.int32(1)
        else:
            # Move action
            source_idx = action // self.num_stacks
            target_idx = action % self.num_stacks
            new_game_state, meaningful_update = self.game.move(game_state, source_idx, target_idx)
        
        # Update environment state
        steps_since_update = jnp.where(
            meaningful_update,
            0,
            env_state['steps_since_meaningful_update'] + 1
        )
        
        # Calculate evaluation
        eval_score = self.game.eval(new_game_state)
        
        # Find legal moves
        temp_env_state = {
            'game_state': new_game_state,
            'history_states': history_states,
            'history_actions': history_actions,
            'steps_since_meaningful_update': steps_since_update,
            'legal_moves': jnp.zeros(self.action_size, dtype=jnp.int32),
            'eval': eval_score,
            'terminal': jnp.int32(0)
        }
        legal_moves = self.find_legal_moves(temp_env_state)
        
        # Check terminal conditions
        won = eval_score >= 1.0
        no_legal_moves = jnp.sum(legal_moves) == 0
        stuck = steps_since_update > 10
        terminal = won | no_legal_moves | stuck
        
        new_env_state = {
            'game_state': new_game_state,
            'steps_since_meaningful_update': steps_since_update,
            'history_states': history_states,
            'history_actions': history_actions,
            'legal_moves': legal_moves,
            'eval': eval_score,
            'terminal': jnp.int32(terminal)
        }
        
        observation = self.get_observation(new_game_state)
        reward = eval_score  # Can be modified based on requirements
        done = bool(terminal)
        
        info = {
            'eval': float(eval_score),
            'meaningful_update': bool(meaningful_update),
            'steps_since_update': int(steps_since_update)
        }
        
        return new_env_state, observation, reward, done, info
    
    def simulate(self, agent, rng_key, max_steps: int = 100, use_mcts: bool = False):
        """Simulate an episode using the agent.
        
        Returns: List of (observation, action_probs, final_eval) tuples
        """
        examples = []
        episode_steps = 0
        
        env_state, observation = self.reset(rng_key)
        
        while not env_state['terminal'] and episode_steps < max_steps:
            rng_key, action_key = random.split(rng_key)
            
            # Get action probabilities from agent
            if use_mcts:
                # MCTS would need to be implemented separately for JAX
                raise NotImplementedError("MCTS not yet implemented for JAX version")
            else:
                action_probs, _ = agent.predict(observation)
                action_probs = jnp.array(action_probs).squeeze()
                
                # Mask invalid moves
                valid_moves = env_state['legal_moves']
                action_probs = action_probs * valid_moves
                action_probs = action_probs / jnp.sum(action_probs)
            
            # Sample action
            action = random.choice(action_key, self.action_size, p=action_probs)
            
            # Store experience
            examples.append((observation, action_probs))
            
            # Take step
            env_state, observation, reward, done, info = self.step(env_state, int(action))
            
            episode_steps += 1
        
        # Add final evaluation to all examples
        final_eval = env_state['eval']
        examples_with_eval = [
            (obs, probs, final_eval) for obs, probs in examples
        ]
        
        return examples_with_eval
    
    def clone(self, env_state):
        """Create a deep copy of environment state."""
        return jax.tree_map(lambda x: x.copy() if hasattr(x, 'copy') else x, env_state)
    
    def display(self, env_state):
        """Display the current state."""
        self.game.display(env_state['game_state'])
        print(f"Steps since meaningful update: {env_state['steps_since_meaningful_update']}")
        print(f"Evaluation: {env_state['eval']:.4f}")
        print(f"Terminal: {bool(env_state['terminal'])}")
        print(f"Legal moves: {jnp.sum(env_state['legal_moves'])}")


class SmallEnvironment(Environment):
    """Small environment for testing with fewer stacks."""
    
    def __init__(self, num_stacks: int = 5, num_suits: int = 1):
        super().__init__(num_stacks, num_suits)
