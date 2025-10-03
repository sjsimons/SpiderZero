# JAX Solitaire Environment

This is a JAX-based implementation of the Solitaire game environment, optimized for GPU acceleration and parallel execution.

## Features

- **GPU Optimized**: All core operations are JIT-compiled with JAX for maximum performance
- **Functional Design**: Immutable state management following JAX best practices
- **Batching Support**: Built-in utilities for batch processing of observations
- **Standardized Interface**: Compatible with standard RL training loops

## Key Differences from PyTorch Version

1. **Immutable State**: Instead of modifying objects in-place, all operations return new state dictionaries
2. **Fixed-Size Arrays**: Uses fixed-size arrays with size tracking instead of dynamic lists
3. **JIT Compilation**: Core game logic is JIT-compiled for performance
4. **Functional Style**: Pure functions without side effects

## Usage

```python
import jax
from jax import random
from jax_env import Environment

# Create environment
env = Environment(num_stacks=10, num_suits=2)

# Initialize RNG
rng_key = random.PRNGKey(0)

# Reset environment
env_state, observation = env.reset(rng_key)

# Take a step
action = 5  # Example action
env_state, observation, reward, done, info = env.step(env_state, action)

# Display state
env.display(env_state)
```

## State Structure

The environment state is a dictionary containing:
- `game_state`: The internal game state
  - `stacks`: (num_stacks, max_stack_size) array of card values
  - `stack_sizes`: (num_stacks,) array of actual sizes
  - `face_up`: (num_stacks, max_stack_size) binary mask
  - `backup_stacks`: (num_stacks, max_stack_size) backup cards
  - `backup_sizes`: (num_stacks,) backup stack sizes
  - `backups`: Number of backups remaining
  - `completed`: Number of completed sequences
- `steps_since_meaningful_update`: Counter for detecting stalls
- `history_states`: List of previous state strings
- `history_actions`: List of previous actions
- `legal_moves`: Binary mask of legal moves
- `eval`: Current evaluation score
- `terminal`: Terminal flag

## Observation Format

Observations are tuples of:
1. `stacks`: (num_stacks, max_stack_size) array where:
   - 0 = empty position
   - 1-52 = face-up card values
   - 53 = face-down card
2. `global_features`: (2,) array with [backups_remaining, completed_sequences]

## Performance Tips

1. **Use JIT compilation**: The environment automatically JITs core operations
2. **Batch operations**: Use `batch_observations` for processing multiple states
3. **GPU execution**: JAX will automatically use GPU if available
4. **Pre-allocate keys**: Generate RNG keys in advance for better performance

## Installation

```bash
pip install jax jaxlib  # CPU version
# OR for GPU (CUDA 12):
pip install jax[cuda12_pip]
```

## Future Improvements

- [ ] Implement MCTS for JAX
- [ ] Add parallel environment execution (vmap)
- [ ] Optimize history tracking for better performance
- [ ] Add checkpointing utilities
- [ ] Implement replay buffer utilities
