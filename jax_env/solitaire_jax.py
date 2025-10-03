"""
JAX-based Solitaire game - Functional implementation with GPU optimization.
This version uses pure functions that can be JIT-compiled.
"""

import jax
import jax.numpy as jnp
from jax import random
from typing import Dict, Tuple
from functools import partial


def create_game_config(num_stacks: int = 10, num_suits: int = 4):
    """Create game configuration dict."""
    num_decks = num_stacks // 5
    total_cards = 13 * num_suits * num_decks
    max_stack_size = total_cards // 2  # Conservative
    
    return {
        'num_stacks': num_stacks,
        'num_decks': num_decks,
        'num_suits': num_suits,
        'action_size': num_stacks * num_stacks + 1,
        'max_stack_size': max_stack_size,
        'total_cards': total_cards
    }


def create_initial_state(config: Dict) -> Dict:
    """Create empty game state."""
    num_stacks = config['num_stacks']
    max_size = config['max_stack_size']
    
    return {
        'stacks': jnp.zeros((num_stacks, max_size), dtype=jnp.int32),
        'stack_sizes': jnp.zeros(num_stacks, dtype=jnp.int32),
        'face_up': jnp.zeros((num_stacks, max_size), dtype=jnp.int32),
        'backup_stacks': jnp.zeros((num_stacks, 5), dtype=jnp.int32),
        'backups': jnp.int32(5),
        'completed': jnp.int32(0)
    }


def reset_game(rng_key, config: Dict) -> Dict:
    """Reset game with shuffled deck."""
    num_stacks = config['num_stacks']
    num_suits = config['num_suits']
    num_decks = config['num_decks']
    
    # Create deck
    deck = jnp.arange(1, (13 * num_suits) + 1, dtype=jnp.int32)
    deck = jnp.tile(deck, num_decks * 4 // num_suits)
    
    # Shuffle
    deck = random.permutation(rng_key, deck)
    
    # Initialize state
    state = create_initial_state(config)
    stacks = state['stacks']
    stack_sizes = state['stack_sizes']
    face_up = state['face_up']
    backup_stacks = state['backup_stacks']
    
    # First 40% stacks get 6 cards
    num_six = int(num_stacks * 0.4)
    offset = 0
    
    for i in range(num_six):
        cards = deck[offset:offset+6]
        stacks = stacks.at[i, :6].set(cards)
        stack_sizes = stack_sizes.at[i].set(6)
        face_up = face_up.at[i, 5].set(1)
        offset += 6
    
    # Remaining stacks get 5 cards
    for i in range(num_six, num_stacks):
        cards = deck[offset:offset+5]
        stacks = stacks.at[i, :5].set(cards)
        stack_sizes = stack_sizes.at[i].set(5)
        face_up = face_up.at[i, 4].set(1)
        backup_stacks = backup_stacks.at[i, :5].set(cards)
        offset += 5
    
    return {
        'stacks': stacks,
        'stack_sizes': stack_sizes,
        'face_up': face_up,
        'backup_stacks': backup_stacks,
        'backups': jnp.int32(5),
        'completed': jnp.int32(0)
    }


def deal_backup(state: Dict, config: Dict) -> Dict:
    """Deal one card from backup to each stack."""
    backup_idx = state['backups'] - 1
    stacks = state['stacks']
    stack_sizes = state['stack_sizes']
    face_up = state['face_up']
    backup_stacks = state['backup_stacks']
    
    # Deal to each stack
    for i in range(config['num_stacks']):
        size = stack_sizes[i]
        card = backup_stacks[i, backup_idx]
        stacks = stacks.at[i, size].set(card)
        face_up = face_up.at[i, size].set(1)
        stack_sizes = stack_sizes.at[i].add(1)
    
    new_state = {
        **state,
        'stacks': stacks,
        'stack_sizes': stack_sizes,
        'face_up': face_up,
        'backups': backup_idx
    }
    
    new_state, _ = check_and_remove_completed(new_state, config)
    return new_state


def move_cards(state: Dict, source_idx: int, target_idx: int, config: Dict) -> Tuple[Dict, bool]:
    """Move cards from source to target stack."""
    stacks = state['stacks']
    stack_sizes = state['stack_sizes']
    face_up = state['face_up']
    
    source_size = int(stack_sizes[source_idx])
    target_size = int(stack_sizes[target_idx])
    
    # Safety check
    if source_size <= 0:
        return state, False
    
    # Get target top card value (0 if empty)
    target_top = int(stacks[target_idx, target_size - 1]) if target_size > 0 else 0
    
    # Find how many cards to move
    n = find_move_count(stacks[source_idx], face_up[source_idx], source_size, target_top)
    n = max(1, min(n, source_size))  # Ensure n is between 1 and source_size
    
    # Extract exactly n cards to move - use indices to be explicit
    start_idx = source_size - n
    end_idx = source_size
    cards_to_move = stacks[source_idx, start_idx:end_idx]
    face_to_move = face_up[source_idx, start_idx:end_idx]
    
    # Make sure we got exactly n cards
    if cards_to_move.shape[0] != n:
        # Pad or trim if needed
        if cards_to_move.shape[0] < n:
            pad_size = n - cards_to_move.shape[0]
            cards_to_move = jnp.concatenate([jnp.zeros(pad_size, dtype=jnp.int32), cards_to_move])
            face_to_move = jnp.concatenate([jnp.zeros(pad_size, dtype=jnp.int32), face_to_move])
        else:
            cards_to_move = cards_to_move[:n]
            face_to_move = face_to_move[:n]
    
    # Update target - place exactly n cards
    for i in range(n):
        stacks = stacks.at[target_idx, target_size + i].set(cards_to_move[i])
        face_up = face_up.at[target_idx, target_size + i].set(face_to_move[i])
    stack_sizes = stack_sizes.at[target_idx].set(target_size + n)
    
    # Clear source - remove exactly n cards
    for i in range(n):
        stacks = stacks.at[source_idx, source_size - n + i].set(0)
        face_up = face_up.at[source_idx, source_size - n + i].set(0)
    stack_sizes = stack_sizes.at[source_idx].set(source_size - n)
    
    # Flip top of source if needed
    new_source_size = int(stack_sizes[source_idx])
    should_flip = (new_source_size > 0) and (int(face_up[source_idx, new_source_size - 1]) == 0)
    if should_flip:
        face_up = face_up.at[source_idx, new_source_size - 1].set(1)
    
    meaningful = should_flip
    
    new_state = {
        **state,
        'stacks': stacks,
        'stack_sizes': stack_sizes,
        'face_up': face_up
    }
    
    new_state, completed = check_and_remove_completed(new_state, config)
    meaningful = meaningful or completed
    
    return new_state, meaningful


def find_move_count(source_stack, source_face, source_size, target_top):
    """Find number of cards to move."""
    if source_size == 0:
        return 0
    
    # If target empty, find longest face-up sequence
    if target_top == 0:
        n = 1
        for i in range(1, min(int(source_size), 13)):
            idx = int(source_size) - i - 1
            if idx < 0:
                break
            if (int(source_face[idx]) == 1 and
                int(source_stack[idx]) % 13 == (int(source_stack[idx + 1]) % 13) - 1 and
                int(source_stack[idx]) % 13 != 0):
                n = i + 1
            else:
                break
        return min(n, int(source_size))
    else:
        # Find matching card
        target_match = (int(target_top) - 1) % 13
        for i in range(int(source_size)):
            idx = int(source_size) - i - 1
            if (int(source_stack[idx]) % 13) == target_match:
                return min(i + 1, int(source_size))
        return 1


def check_and_remove_completed(state: Dict, config: Dict) -> Tuple[Dict, bool]:
    """Check for and remove completed sequences."""
    stacks = state['stacks']
    stack_sizes = state['stack_sizes']
    face_up = state['face_up']
    completed = state['completed']
    found_completion = False
    
    for i in range(config['num_stacks']):
        size = int(stack_sizes[i])
        
        # Check if we have 13+ cards
        if size >= 13:
            # Check if last 13 form K to A sequence
            sequence = stacks[i, size - 13:size]
            # Expected: K(13), Q(12), ..., 2, A(1) mod 13 gives 0,12,11,...,2,1
            expected_mods = jnp.array([0, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1], dtype=jnp.int32)
            actual_mods = sequence % 13
            
            # Ensure both arrays are same shape
            if actual_mods.shape[0] == 13 and jnp.all(actual_mods == expected_mods):
                # Remove completed sequence
                for j in range(13):
                    idx = size - 13 + j
                    stacks = stacks.at[i, idx].set(0)
                    face_up = face_up.at[i, idx].set(0)
                stack_sizes = stack_sizes.at[i].set(size - 13)
                completed = completed + 1
                found_completion = True
                
                # Flip new top card if face down
                new_size = int(stack_sizes[i])
                if new_size > 0 and int(face_up[i, new_size - 1]) == 0:
                    face_up = face_up.at[i, new_size - 1].set(1)
    
    new_state = {
        **state,
        'stacks': stacks,
        'stack_sizes': stack_sizes,
        'face_up': face_up,
        'completed': completed
    }
    
    return new_state, found_completion


def evaluate_state(state: Dict, config: Dict) -> float:
    """Evaluate game state."""
    stacks = state['stacks']
    stack_sizes = state['stack_sizes']
    face_up = state['face_up']
    
    score = 0
    
    # Count sequential cards
    for i in range(config['num_stacks']):
        size = stack_sizes[i]
        for j in range(1, size):
            idx = size - j
            if idx <= 0:
                break
            
            is_seq = ((face_up[i, idx] == 1) &
                     (face_up[i, idx - 1] == 1) &
                     (stacks[i, idx] == stacks[i, idx - 1] - 1) &
                     (stacks[i, idx] % 13 != 0))
            score = score + jnp.where(is_seq, 1, 0)
    
    score = score + 12 * state['completed']
    
    return (score / 96.0) ** 2


def get_legal_moves(state: Dict, config: Dict) -> jnp.ndarray:
    """Get mask of legal moves."""
    stacks = state['stacks']
    stack_sizes = state['stack_sizes']
    num_stacks = config['num_stacks']
    action_size = config['action_size']
    
    moves = jnp.zeros(action_size, dtype=jnp.int32)
    
    for target_idx in range(num_stacks):
        target_size = int(stack_sizes[target_idx])
        target_top = int(stacks[target_idx, target_size - 1]) if target_size > 0 else 0
        
        # Can't move to ace
        if target_top % 13 == 1:
            continue
        
        # Check each source
        for source_idx in range(num_stacks):
            if source_idx == target_idx:
                continue
            
            source_size = int(stack_sizes[source_idx])
            if source_size == 0:
                continue
            
            # If target empty, any card can move
            if target_top == 0:
                action = source_idx * num_stacks + target_idx
                moves = moves.at[action].set(1)
            else:
                # Check for matching card
                target_match = (target_top - 1) % 13
                for n in range(source_size):
                    idx = source_size - n - 1
                    if idx < 0 or idx >= stacks.shape[1]:
                        break
                    if (int(stacks[source_idx, idx]) % 13) == target_match:
                        action = source_idx * num_stacks + target_idx
                        moves = moves.at[action].set(1)
                        break
    
    # Check backup
    can_backup = (int(state['backups']) > 0) and all(int(s) > 0 for s in stack_sizes)
    moves = moves.at[action_size - 1].set(1 if can_backup else 0)
    
    return moves


def display_state(state: Dict, config: Dict):
    """Display game state (not JIT'd)."""
    stacks = state['stacks']
    stack_sizes = state['stack_sizes']
    face_up = state['face_up']
    
    max_height = int(jnp.max(stack_sizes))
    
    for i in range(max_height):
        for j in range(config['num_stacks']):
            if i < int(stack_sizes[j]):
                card = int(stacks[j, i])
                is_up = int(face_up[j, i])
                
                if is_up and card > 0:
                    suit = (card - 1) // 13
                    value = (card - 1) % 13 + 1
                    
                    value_str = {1: 'A', 11: 'J', 12: 'Q', 13: 'K'}.get(value, str(value))
                    print(f"{value_str}{'♠♥♣♦'[suit]}", end="\t")
                else:
                    print("X", end="\t")
            else:
                print("  ", end="\t")
        print()
    
    print(f"\nBackups: {state['backups']}")
    print(f"Completed: {state['completed']}")
