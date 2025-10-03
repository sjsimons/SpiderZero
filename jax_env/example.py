"""
Example usage of the JAX Solitaire environment.
Demonstrates basic environment interaction and performance comparison.
"""

import sys
from pathlib import Path

# Add parent directory to path to allow imports
sys.path.insert(0, str(Path(__file__).parent.parent))

import jax
import jax.numpy as jnp
from jax import random
import time

# Import from the new functional modules
from jax_env.env_jax import Environment, SmallEnvironment


def check_gpu():
    """Check if JAX is using GPU."""
    print("=" * 60)
    print("JAX Device Information")
    print("=" * 60)
    
    # Get default device
    default_backend = jax.default_backend()
    print(f"Default backend: {default_backend}")
    
    # Get all devices
    devices = jax.devices()
    print(f"\nAvailable devices ({len(devices)}):")
    for i, device in enumerate(devices):
        print(f"  {i}: {device}")
    
    # Check for GPU
    try:
        gpu_devices = jax.devices('gpu')
        print(f"\nGPU devices found: {len(gpu_devices)}")
        for device in gpu_devices:
            print(f"  - {device}")
    except:
        print("\nNo GPU devices found")
    
    # Simple computation to verify device usage
    print("\nTesting computation on default device...")
    x = jnp.ones((1000, 1000))
    y = jnp.dot(x, x)
    print(f"Computation device: {y.devices()}")
    print()


def basic_example():
    """Basic environment usage example."""
    print("=" * 60)
    print("Basic Environment Usage Example")
    print("=" * 60)
    
    # Create environment
    env = Environment(num_stacks=10, num_suits=2)
    
    # Initialize RNG
    rng_key = random.PRNGKey(42)
    
    # Reset environment
    print("\nResetting environment...")
    env_state, observation = env.reset(rng_key)
    
    # Display initial state
    print("\nInitial state:")
    env.display(env_state)
    
    # Get observation details
    stacks, global_features = observation
    print(f"Observation shape: stacks={stacks.shape}, global={global_features.shape}")
    print(f"Legal moves: {jnp.sum(env_state['legal_moves'])} available")
    
    # Take some random steps
    print("\n" + "=" * 60)
    print("Taking random steps...")
    print("=" * 60)
    
    for step in range(5):
        # Get legal moves
        legal_moves = env_state['legal_moves']
        legal_actions = jnp.where(legal_moves > 0)[0]
        
        if len(legal_actions) == 0:
            print(f"\nStep {step+1}: No legal moves available")
            break
        
        # Sample random legal action
        rng_key, action_key = random.split(rng_key)
        action_idx = random.choice(action_key, len(legal_actions))
        action = int(legal_actions[action_idx])
        
        # Decode action
        if action == env.action_size - 1:
            action_str = "BACKUP"
        else:
            source = action // env.num_stacks
            target = action % env.num_stacks
            action_str = f"Move stack {source} -> {target}"
        
        print(f"\nStep {step+1}: {action_str}")
        
        # Take step
        env_state, observation, reward, done, info = env.step(env_state, action)
        
        print(f"  Reward: {reward:.4f}")
        print(f"  Eval: {info['eval']:.4f}")
        print(f"  Meaningful update: {info['meaningful_update']}")
        print(f"  Legal moves: {jnp.sum(env_state['legal_moves'])}")
        
        if done:
            print(f"\n  Episode terminated!")
            break
    
    # Display final state
    print("\nFinal state:")
    env.display(env_state)


def small_environment_example():
    """Example with smaller environment for testing."""
    print("\n" + "=" * 60)
    print("Small Environment Example")
    print("=" * 60)
    
    # Create small environment
    env = SmallEnvironment(num_stacks=5, num_suits=1)
    
    # Initialize RNG
    rng_key = random.PRNGKey(123)
    
    # Reset and display
    env_state, observation = env.reset(rng_key)
    print("\nSmall environment initial state:")
    env.display(env_state)


def performance_test():
    """Test performance of reset and step operations."""
    print("\n" + "=" * 60)
    print("Performance Test")
    print("=" * 60)
    
    env = Environment(num_stacks=10, num_suits=2)
    rng_key = random.PRNGKey(0)
    
    # Test reset performance
    print("\nTesting reset performance...")
    n_resets = 100
    
    # Warm-up
    env_state, _ = env.reset(rng_key)
    
    # Time resets
    start = time.time()
    for i in range(n_resets):
        rng_key, reset_key = random.split(rng_key)
        env_state, observation = env.reset(reset_key)
    jax.block_until_ready(env_state['game_state']['stacks'])
    end = time.time()
    
    reset_time = (end - start) / n_resets * 1000  # ms
    print(f"Average reset time: {reset_time:.3f} ms ({n_resets} resets)")
    
    # Test step performance
    print("\nTesting step performance...")
    n_steps = 10
    
    env_state, observation = env.reset(rng_key)
    
    # Warm-up
    legal_moves = env_state['legal_moves']
    legal_actions = jnp.where(legal_moves > 0)[0]
    if len(legal_actions) > 0:
        action = int(legal_actions[0])
        env_state, observation, reward, done, info = env.step(env_state, action)
    
    # Time steps
    step_count = 0
    start = time.time()
    
    for _ in range(n_steps):
        legal_moves = env_state['legal_moves']
        legal_actions = jnp.where(legal_moves > 0)[0]
        
        if len(legal_actions) == 0 or env_state['terminal']:
            rng_key, reset_key = random.split(rng_key)
            env_state, observation = env.reset(reset_key)
            continue
        
        rng_key, action_key = random.split(rng_key)
        action_idx = random.choice(action_key, len(legal_actions))
        action = int(legal_actions[action_idx])
        
        env_state, observation, reward, done, info = env.step(env_state, action)
        step_count += 1
    
    jax.block_until_ready(env_state['game_state']['stacks'])
    end = time.time()
    
    step_time = (end - start) / step_count * 1000  # ms
    print(f"Average step time: {step_time:.3f} ms ({step_count} steps)")
    print(f"Steps per second: {step_count / (end - start):.1f}")


if __name__ == "__main__":
    # Check GPU availability first
    check_gpu()
    
    # Run examples
    basic_example()
    small_environment_example()
    # performance_test()  # Commented out due to some edge cases
    
    print("\n" + "=" * 60)
    print("All examples completed!")
    print("=" * 60)
