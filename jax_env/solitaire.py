import jax
import jax.numpy as jnp
from jax import random
from typing import List, Tuple, Dict
from functools import partial


class SolitaireGame:
    """JAX-based Solitaire game implementation with GPU optimizations."""
    
    def __init__(self, num_stacks: int = 10, num_suits: int = 4):
        self.num_stacks = num_stacks
        self.num_decks = int(num_stacks / 5)
        self.num_suits = num_suits
        self.action_size = num_stacks * num_stacks + 1
        
        # Calculate max stack size for fixed-size arrays
        total_cards = 13 * self.num_suits * self.num_decks
        self.max_stack_size = total_cards // 2  # Conservative estimate
    
    def create_initial_state(self, rng_key):
        """Create initial game state.
        
        Returns a dictionary containing:
        - stacks: (num_stacks, max_stack_size) array of card values
        - stack_sizes: (num_stacks,) array of actual stack sizes
        - face_up: (num_stacks, max_stack_size) binary array indicating face-up cards
        - backup_stacks: (num_stacks, max_stack_size) array for backup cards
        - backup_sizes: (num_stacks,) array of backup stack sizes
        - backups: scalar, number of backups remaining
        - completed: scalar, number of completed sequences
        """
        state = {
            'stacks': jnp.zeros((self.num_stacks, self.max_stack_size), dtype=jnp.int32),
            'stack_sizes': jnp.zeros(self.num_stacks, dtype=jnp.int32),
            'face_up': jnp.zeros((self.num_stacks, self.max_stack_size), dtype=jnp.int32),
            'backup_stacks': jnp.zeros((self.num_stacks, self.max_stack_size), dtype=jnp.int32),
            'backup_sizes': jnp.zeros(self.num_stacks, dtype=jnp.int32),
            'backups': jnp.int32(5),
            'completed': jnp.int32(0)
        }
        return state
    
    @partial(jax.jit, static_argnums=(0,))
    def reset(self, rng_key):
        """Reset the game with a shuffled deck."""
        # Create and shuffle deck
        deck = jnp.arange(1, (13 * self.num_suits) + 1, dtype=jnp.int32)
        deck = jnp.tile(deck, self.num_decks * 4 // self.num_suits)
        
        # Shuffle
        shuffled_deck = random.permutation(rng_key, deck)
        
        # Initialize state
        state = self.create_initial_state(rng_key)
        
        # Distribute cards to stacks
        # First 40% of stacks get 6 cards each
        num_six_card_stacks = int(self.num_stacks * 0.4)
        # Last 60% get 5 cards each
        num_five_card_stacks = self.num_stacks - num_six_card_stacks
        
        stacks = state['stacks']
        stack_sizes = state['stack_sizes']
        face_up = state['face_up']
        
        # Distribute 6 cards to first stacks
        for i in range(num_six_card_stacks):
            stacks = stacks.at[i, :6].set(shuffled_deck[i*6:(i+1)*6])
            stack_sizes = stack_sizes.at[i].set(6)
            face_up = face_up.at[i, 5].set(1)  # Only top card is face up
        
        # Distribute 5 cards to remaining stacks
        offset = num_six_card_stacks * 6
        for i in range(num_five_card_stacks):
            stack_idx = num_six_card_stacks + i
            stacks = stacks.at[stack_idx, :5].set(shuffled_deck[offset + i*5:offset + (i+1)*5])
            stack_sizes = stack_sizes.at[stack_idx].set(5)
            face_up = face_up.at[stack_idx, 4].set(1)  # Only top card is face up
        
        # Set backup stacks (same as initial deal for last stacks)
        backup_stacks = state['backup_stacks']
        backup_sizes = state['backup_sizes']
        for i in range(self.num_stacks):
            backup_stacks = backup_stacks.at[i, :5].set(shuffled_deck[offset + i*5:offset + (i+1)*5])
            backup_sizes = backup_sizes.at[i].set(5)
        
        state = {
            'stacks': stacks,
            'stack_sizes': stack_sizes,
            'face_up': face_up,
            'backup_stacks': backup_stacks,
            'backup_sizes': backup_sizes,
            'backups': jnp.int32(5),
            'completed': jnp.int32(0)
        }
        
        return state
    
    @partial(jax.jit, static_argnums=(0,))
    def backup(self, state):
        """Deal one card from backup to each stack."""
        backups = state['backups'] - 1
        stacks = state['stacks']
        stack_sizes = state['stack_sizes']
        face_up = state['face_up']
        backup_stacks = state['backup_stacks']
        
        # Add one card from backup to each stack
        for i in range(self.num_stacks):
            backup_idx = backups
            card = backup_stacks[i, backup_idx]
            stack_size = stack_sizes[i]
            stacks = stacks.at[i, stack_size].set(card)
            face_up = face_up.at[i, stack_size].set(1)
            stack_sizes = stack_sizes.at[i].add(1)
        
        new_state = {**state, 'stacks': stacks, 'stack_sizes': stack_sizes, 
                     'face_up': face_up, 'backups': backups}
        
        # Check for completed sequences
        new_state = self.check_completed(new_state)
        
        return new_state
    
    @partial(jax.jit, static_argnums=(0,))
    def move(self, state, source_idx: int, target_idx: int):
        """Move card(s) from source stack to target stack.
        
        Returns: (new_state, meaningful_update)
        """
        stacks = state['stacks']
        stack_sizes = state['stack_sizes']
        face_up = state['face_up']
        
        source_size = stack_sizes[source_idx]
        target_size = stack_sizes[target_idx]
        
        # Get target top value
        target_top_value = jnp.where(target_size == 0, 0, stacks[target_idx, target_size - 1])
        
        # Determine how many cards to move
        n = self._find_move_count(stacks[source_idx], face_up[source_idx], 
                                   source_size, target_top_value)
        
        # Move cards
        cards_to_move = stacks[source_idx, source_size - n:source_size]
        face_to_move = face_up[source_idx, source_size - n:source_size]
        
        # Update target stack
        stacks = stacks.at[target_idx, target_size:target_size + n].set(cards_to_move)
        face_up = face_up.at[target_idx, target_size:target_size + n].set(face_to_move)
        stack_sizes = stack_sizes.at[target_idx].add(n)
        
        # Update source stack
        stacks = stacks.at[source_idx, source_size - n:source_size].set(0)
        face_up = face_up.at[source_idx, source_size - n:source_size].set(0)
        stack_sizes = stack_sizes.at[source_idx].add(-n)
        
        # Flip top card of source if needed
        new_source_size = stack_sizes[source_idx]
        meaningful_update = jnp.int32(0)
        
        # Check if we need to flip the top card
        was_face_down = jnp.where(
            new_source_size > 0,
            face_up[source_idx, new_source_size - 1] == 0,
            False
        )
        face_up = jnp.where(
            was_face_down,
            face_up.at[source_idx, new_source_size - 1].set(1),
            face_up
        )
        meaningful_update = jnp.where(was_face_down, 1, meaningful_update)
        
        # Check if cards are different (meaningful move)
        cards_different = (stacks[source_idx, new_source_size - 1] % 13) != (target_top_value % 13)
        meaningful_update = jnp.where(
            (new_source_size > 0) & cards_different,
            1,
            meaningful_update
        )
        
        new_state = {**state, 'stacks': stacks, 'stack_sizes': stack_sizes, 'face_up': face_up}
        
        # Check for completed sequences
        new_state, completion = self.check_completed_with_flag(new_state)
        meaningful_update = jnp.where(completion, 1, meaningful_update)
        
        return new_state, meaningful_update
    
    def _find_move_count(self, source_stack, source_face_up, source_size, target_top_value):
        """Find how many cards to move from source to target."""
        
        # If target is empty, find longest face-up sequence
        def count_for_empty():
            n = 1
            for i in range(1, source_size):
                idx = source_size - i - 1
                if (source_face_up[idx] == 1 and 
                    source_stack[idx] % 13 == (source_stack[idx + 1] % 13) - 1 and
                    source_stack[idx] % 13 != 0):
                    n = i + 1
                else:
                    break
            return n
        
        # If target has cards, find matching card
        def count_for_filled():
            n = 1
            target_match = (target_top_value - 1) % 13
            for i in range(source_size):
                idx = source_size - i - 1
                if (source_stack[idx] % 13) == target_match:
                    n = i + 1
                    break
            return n
        
        n = jnp.where(target_top_value == 0, count_for_empty(), count_for_filled())
        return n
    
    @partial(jax.jit, static_argnums=(0,))
    def check_completed(self, state):
        """Check for completed sequences and remove them."""
        new_state, _ = self.check_completed_with_flag(state)
        return new_state
    
    @partial(jax.jit, static_argnums=(0,))
    def check_completed_with_flag(self, state):
        """Check for completed sequences and return completion flag."""
        stacks = state['stacks']
        stack_sizes = state['stack_sizes']
        face_up = state['face_up']
        completed = state['completed']
        completion_found = jnp.int32(0)
        
        for i in range(self.num_stacks):
            stack_size = stack_sizes[i]
            
            # Check if stack has at least 13 cards
            has_enough = stack_size >= 13
            
            if has_enough:
                # Check if last 13 cards form a complete sequence (K to A)
                sequence = stacks[i, stack_size - 13:stack_size]
                expected = jnp.arange(13, 0, -1, dtype=jnp.int32)
                
                # Check if sequence matches (mod 13 gives us 0 for 13, 1 for 1, etc.)
                matches = jnp.all((sequence[::-1] - 1) % 13 == expected - 1)
                
                if matches:
                    # Remove the completed sequence
                    stacks = stacks.at[i, stack_size - 13:stack_size].set(0)
                    face_up = face_up.at[i, stack_size - 13:stack_size].set(0)
                    stack_sizes = stack_sizes.at[i].add(-13)
                    completed = completed + 1
                    completion_found = jnp.int32(1)
                    
                    # Flip top card if it was face down
                    new_size = stack_sizes[i]
                    should_flip = (new_size > 0) & (face_up[i, new_size - 1] == 0)
                    face_up = jnp.where(
                        should_flip,
                        face_up.at[i, new_size - 1].set(1),
                        face_up
                    )
        
        new_state = {**state, 'stacks': stacks, 'stack_sizes': stack_sizes, 
                     'face_up': face_up, 'completed': completed}
        
        return new_state, completion_found
    
    @partial(jax.jit, static_argnums=(0,))
    def eval(self, state):
        """Evaluate the current game state."""
        stacks = state['stacks']
        stack_sizes = state['stack_sizes']
        face_up = state['face_up']
        completed = state['completed']
        
        score = 0
        
        # Count sequential face-up cards
        for i in range(self.num_stacks):
            stack_size = stack_sizes[i]
            for j in range(1, stack_size):
                idx = stack_size - j
                is_sequence = (
                    (face_up[i, idx] == 1) &
                    (face_up[i, idx - 1] == 1) &
                    (stacks[i, idx] == stacks[i, idx - 1] - 1) &
                    (stacks[i, idx] % 13 != 0)
                )
                score = jnp.where(is_sequence, score + 1, score)
        
        # Add completed sequences
        score = score + 12 * completed
        
        return (score / 96) ** 2
    
    @partial(jax.jit, static_argnums=(0,))
    def legal_moves(self, state):
        """Get binary mask of legal moves."""
        stacks = state['stacks']
        stack_sizes = state['stack_sizes']
        face_up = state['face_up']
        backups = state['backups']
        
        moves = jnp.zeros(self.action_size, dtype=jnp.int32)
        
        for target_idx in range(self.num_stacks):
            target_size = stack_sizes[target_idx]
            target_top_value = jnp.where(target_size == 0, 0, stacks[target_idx, target_size - 1])
            
            # Can't move to an ace
            if target_top_value % 13 == 1:
                continue
            
            # Empty target - can move any card
            if target_top_value == 0:
                for source_idx in range(self.num_stacks):
                    if source_idx != target_idx and stack_sizes[source_idx] > 0:
                        action = source_idx * self.num_stacks + target_idx
                        moves = moves.at[action].set(1)
            else:
                # Non-empty target - check for matching cards
                for source_idx in range(self.num_stacks):
                    if source_idx == target_idx or stack_sizes[source_idx] == 0:
                        continue
                    
                    source_size = stack_sizes[source_idx]
                    # Check cards from top of source stack
                    for n in range(1, source_size + 1):
                        idx = source_size - n
                        card_value = stacks[source_idx, idx]
                        
                        # Check if this card matches target
                        if (card_value % 13) == ((target_top_value - 1) % 13):
                            action = source_idx * self.num_stacks + target_idx
                            moves = moves.at[action].set(1)
                            break
                        
                        # Check if we can continue checking (sequential face-up cards)
                        if n < source_size:
                            next_idx = idx + 1
                            is_sequence = (
                                (face_up[source_idx, idx] == 1) &
                                (card_value == stacks[source_idx, next_idx] + 1)
                            )
                            if not is_sequence:
                                break
                        else:
                            break
        
        # Check if backup is available
        all_stacks_have_cards = jnp.all(stack_sizes > 0)
        can_backup = (backups > 0) & all_stacks_have_cards
        moves = moves.at[self.action_size - 1].set(jnp.where(can_backup, 1, 0))
        
        return moves
    
    def display(self, state):
        """Display the current game state (not JIT compiled)."""
        stacks = state['stacks']
        stack_sizes = state['stack_sizes']
        face_up = state['face_up']
        
        max_height = int(jnp.max(stack_sizes))
        
        for i in range(max_height):
            for j in range(self.num_stacks):
                if i < stack_sizes[j]:
                    card_value = int(stacks[j, i])
                    is_face_up = int(face_up[j, i])
                    
                    if is_face_up:
                        suit = (card_value - 1) // 13
                        value = (card_value - 1) % 13 + 1
                        
                        if value == 1:
                            value_str = 'A'
                        elif value == 11:
                            value_str = 'J'
                        elif value == 12:
                            value_str = 'Q'
                        elif value == 13:
                            value_str = 'K'
                        else:
                            value_str = str(value)
                        
                        print(f"{value_str}{'♠♥♣♦'[suit]}", end="\t")
                    else:
                        print("X", end="\t")
                else:
                    print("  ", end="\t")
            print()
        
        print(f"Backups: {state['backups']}")
        print(f"Completed: {state['completed']}")
        print()
    
    def clone_state(self, state):
        """Create a deep copy of the state."""
        return jax.tree_map(lambda x: x.copy(), state)
