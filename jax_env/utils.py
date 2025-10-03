import jax.numpy as jnp
from typing import Tuple


def state_str(observation: Tuple[jnp.ndarray, jnp.ndarray]) -> str:
    """Convert observation to a string representation for history tracking.
    
    Args:
        observation: Tuple of (stacks, global_features)
        
    Returns:
        String representation of the state
    """
    stacks, global_features = observation
    
    # Convert arrays to strings
    stacks_str = jnp.array2string(stacks, separator=',', max_line_width=1000000)
    global_str = jnp.array2string(global_features, separator=',')
    
    return f"{stacks_str}|{global_str}"


def normalize_observation(observation: Tuple[jnp.ndarray, jnp.ndarray]) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Normalize observation for neural network input.
    
    Args:
        observation: Tuple of (stacks, global_features)
        
    Returns:
        Normalized observation
    """
    stacks, global_features = observation
    
    # Normalize card values (1-52 -> 0-1, 53 for face-down -> special value)
    normalized_stacks = jnp.where(
        stacks == 53,
        -1.0,  # Face-down cards
        jnp.where(stacks == 0, 0.0, stacks / 52.0)  # Empty or normalized card value
    )
    
    # Normalize global features
    # backups: 0-5 -> 0-1
    # completed: 0-8 -> 0-1
    normalized_global = jnp.array([
        global_features[0] / 5.0,
        global_features[1] / 8.0
    ], dtype=jnp.float32)
    
    return (normalized_stacks, normalized_global)


def observation_to_tensor(observation: Tuple[jnp.ndarray, jnp.ndarray]) -> jnp.ndarray:
    """Convert observation to a single tensor for neural network input.
    
    Args:
        observation: Tuple of (stacks, global_features)
        
    Returns:
        Single flattened tensor
    """
    stacks, global_features = normalize_observation(observation)
    
    # Flatten stacks
    flat_stacks = stacks.flatten()
    
    # Concatenate with global features
    tensor = jnp.concatenate([flat_stacks, global_features])
    
    return tensor


def batch_observations(observations: list) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Batch multiple observations together.
    
    Args:
        observations: List of (stacks, global_features) tuples
        
    Returns:
        Batched (stacks, global_features) tuple
    """
    stacks_list = [obs[0] for obs in observations]
    global_list = [obs[1] for obs in observations]
    
    batched_stacks = jnp.stack(stacks_list, axis=0)
    batched_global = jnp.stack(global_list, axis=0)
    
    return (batched_stacks, batched_global)


def unbatch_observations(batched_observation: Tuple[jnp.ndarray, jnp.ndarray]) -> list:
    """Unbatch observations.
    
    Args:
        batched_observation: Batched (stacks, global_features) tuple
        
    Returns:
        List of individual observations
    """
    batched_stacks, batched_global = batched_observation
    
    batch_size = batched_stacks.shape[0]
    observations = [
        (batched_stacks[i], batched_global[i])
        for i in range(batch_size)
    ]
    
    return observations
