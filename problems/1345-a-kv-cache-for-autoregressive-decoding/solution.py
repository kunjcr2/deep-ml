import torch
import torch.nn as nn


class KVCache:
    def __init__(self):
        # TODO: start empty
        # Not sure where to start tbh
        self.k = None
        self.v = None
        # start with None actually

    def append(self, k, v):
        # TODO: concatenate k, v onto the cache along the sequence dim (dim=2)
        if self.k is None:
            self.k = k
            self.v = v
        else:
            self.k = torch.cat([self.k, k], dim=2)
            self.v = torch.cat([self.v, v], dim=2)
        # TODO: return the full (k, v) accumulated so far
        return (self.k, self.v)
        
    def __len__(self):
        # TODO: number of cached positions, 0 when empty
        return 0 if self.k is None else self.k.shape[2]

    def reset(self):
        # TODO: drop everything
        self.k = None
        self.v = None


def attend_with_cache(q, k_new, v_new, cache):
    # TODO: append the new keys/values, then attend q over the full cache
    # TODO: softmax(q @ k^T / sqrt(head_dim)) @ v
    Q = q # (b, n, s, h)
    K, V = cache.append(k_new, v_new) # forgot to use append
    
    attn_scores = Q @ K.transpose(-2, -1)
    attn_scores = attn_scores / Q.shape[-1]**0.5 # (b, n, s, s)

    # wrong softmax dim. its -1 not -2.
    attn_weights = torch.softmax(attn_scores, dim=-1)
    out = attn_weights @ V

    return out
