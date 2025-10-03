import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from utils import positional_encoding, AverageMeter
from tqdm import tqdm

class StackTransformer(nn.Module):
    def __init__(self, embed_dim=128, num_heads=4, num_layers=4, num_cards=54, padding_idx = 0, device='cpu'):
        super().__init__()

        self.embed_dim = embed_dim      # embedding dimension
        self.num_heads = num_heads      # num heads in the transformer
        self.num_layers = num_layers    # num layers in the transformer
        self.num_cards = num_cards      # scale this depending on number of suits
        self.padding_idx = padding_idx  # padding index for the embedding
        self.device = device

        self.base_card_embedding = nn.Embedding(num_cards, embed_dim, padding_idx).to(device)
        self.transformer_layer = nn.TransformerEncoderLayer(d_model=embed_dim, nhead=num_heads,batch_first=True)
        self.transformer_encoder = nn.TransformerEncoder(self.transformer_layer, num_layers=num_layers)
    
    def embed_stacks(self, stacks): 
        """
        stacks: tensor of stacks, shape (batch_size, stack_length)
        """
        batch_size, stack_length = stacks.shape

        # get basic card embeddings
        base_card_embedding = self.base_card_embedding(stacks)

        # add positional encoding
        pos_enc = positional_encoding(stack_length, self.embed_dim)
        pos_enc = pos_enc.unsqueeze(0).repeat(batch_size, 1, 1).to(device=self.device)  # Shape (batch_size, stack_length, embed_dim)

        return base_card_embedding + pos_enc

    def forward(self, stacks):
        """
        stacks: Tensor of card indices (batch_size, max_stack_len)
        """

        # Pad the stacks to the same length and 
        stack_embedding = self.embed_stacks(stacks)

        stack_encoding = self.transformer_encoder(stack_embedding)

        stack_encoding = stack_encoding.mean(dim=1)  # Average over the stack length

        return stack_encoding

class SpiderSolitaireModel(nn.Module):
    """Full model with shared Transformer and policy/value heads."""
    def __init__(self, num_stacks=10, embed_dim=64, num_heads=2, num_layers=2, device='cpu'):
        super().__init__()
        self.stack_transformer = StackTransformer(embed_dim, num_heads, num_layers, device=device)
        self.to(device)

        # Fully connected network
        self.fc = nn.Sequential(
            nn.Linear((embed_dim * num_stacks)+2, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU()
        ).to(device)

        # Policy head (move selection)
        self.policy_head = nn.Linear(128,(num_stacks**2)+1).to(device)

        # Value head (game outcome)
        self.value_head = nn.Linear(128, 1).to(device)

    def predict(self, state):
        """
        state: tuple of (stacks, global_features)
        stacks: (batch_size, num_stacks, stack_size) tensor of card indices.
        global_features: (batch_size, 2) tensor of global features.
        """

        stacks, global_features = state

        # Add batch dimension if necessary
        if len(stacks.shape) == 2:
            stacks = stacks.unsqueeze(0)
            global_features = global_features.unsqueeze(0)

        # pass through transformer in batches
        b, n, s = stacks.shape
        stacks = stacks.view(b * n, s)
        stack_features = self.stack_transformer(stacks)
        stack_features = stack_features.view(b, n, self.stack_transformer.embed_dim)

        # Flatten stack features
        board_features = stack_features.view(b, -1)  # (batch_size, num_stacks * embed_dim)

        global_features = global_features.float()
        board_features = torch.cat([board_features, global_features], dim=1)

        # Pass through FC network
        x = self.fc(board_features)  # (batch_size, 128)

        # Compute outputs
        policy_logits = self.policy_head(x)  # (batch_size, num_moves)
        value = self.value_head(x)  # (batch_size, 1)
        policy_probs = F.softmax(policy_logits, dim=1)

        return policy_probs, value

    def nn_train(self, examples, batch_size=32, epochs=10):
        # adapted from https://github.com/suragnair/alpha-zero-general/blob/master/othello/pytorch/NNet.py
        for epoch in range(epochs):
            print("Epoch ", epoch+1)

            optimiser = torch.optim.Adam(self.parameters(), lr=0.001)

            self.train()
            pi_losses = AverageMeter()
            v_losses = AverageMeter()

            batch_count = int(len(examples) / batch_size)

            t = tqdm(range(batch_count), desc='Training Net')
            for _ in t:

                sample_ids = np.random.randint(len(examples), size=batch_size)
                states, pis, vs = list(zip(*[examples[i] for i in sample_ids]))
                target_pis = torch.FloatTensor(np.array(pis))
                target_vs = torch.FloatTensor(np.array(vs).astype(np.float64))

                # Prepare the input data
                stacks =[s[0] for s in states]
                biggest_stack = max([s.shape[1] for s in stacks])
                stacks = torch.stack([torch.cat([s, torch.zeros((s.shape[0],biggest_stack-s.shape[1]),dtype=torch.int)],dim=1) for s in stacks])
                global_features = torch.FloatTensor(np.array([s[1] for s in states]))
                
                # compute output
                out_pi, out_v = self.predict((stacks, global_features))
                l_pi = self.loss_pi(target_pis, out_pi)
                l_v = self.loss_v(target_vs, out_v)
                total_loss = l_pi + l_v

                # record loss
                pi_losses.update(l_pi.item(), stacks.size(0))
                v_losses.update(l_v.item(), stacks.size(0))
                t.set_postfix(Loss_pi=pi_losses, Loss_v=v_losses)

                # compute gradient and do SGD step
                optimiser.zero_grad()
                total_loss.backward()
                optimiser.step()
    
    def nn_eval(self, examples, batch_size=8):
        # Similar to nn_train but for evaluation
        self.eval()
        pi_losses = AverageMeter()
        v_losses = AverageMeter()
        
        batch_count = int(len(examples) / batch_size) + (1 if len(examples) % batch_size != 0 else 0)
        
        with torch.no_grad():
            t = tqdm(range(batch_count), desc='Evaluating Net')
            for i in t:
                # Handle the last batch which might be smaller
                start_idx = i * batch_size
                end_idx = min((i+1) * batch_size, len(examples))
                
                sample_ids = range(start_idx, end_idx)
                states, pis, vs = list(zip(*[examples[i] for i in sample_ids]))
                target_pis = torch.FloatTensor(np.array(pis))
                target_vs = torch.FloatTensor(np.array(vs).astype(np.float64))
                
                # Prepare the input data
                stacks = [s[0] for s in states]
                biggest_stack = max([s.shape[1] for s in stacks])
                stacks = torch.stack([torch.cat([s, torch.zeros((s.shape[0], biggest_stack-s.shape[1]), dtype=torch.int)], dim=1) for s in stacks])
                global_features = torch.FloatTensor(np.array([s[1] for s in states]))
                
                # Compute output
                out_pi, out_v = self.predict((stacks, global_features))
                l_pi = self.loss_pi(target_pis, out_pi)
                l_v = self.loss_v(target_vs, out_v)
                
                # Record loss
                pi_losses.update(l_pi.item(), stacks.size(0))
                v_losses.update(l_v.item(), stacks.size(0))
                t.set_postfix(Loss_pi=pi_losses, Loss_v=v_losses)
                
        return pi_losses.avg, v_losses.avg
    
    def save(self, name, directory):
        torch.save(self.state_dict(), f'{directory}/{name}.pth')
    
    def load(self, name, directory):
        self.load_state_dict(torch.load(f'{directory}/{name}.pth'))

    def loss_pi(self, targets, outputs):
        return -torch.sum(targets * outputs) / targets.size(0)
    
    def loss_v(self, targets, outputs):
        return torch.sum((targets - outputs.view(-1)) ** 2) / targets.size(0)
    

