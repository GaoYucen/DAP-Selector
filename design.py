import numpy as np
def make(prob,W,seed,balanced=False):
 rng=np.random.default_rng(seed)
 if not balanced:return [np.flatnonzero(rng.random(len(prob))<prob) for j in range(W)]
 # Joint stratified sampling. For binary edges, jitter only matters in one stratum.
 order=rng.permuted(np.broadcast_to(np.arange(W,dtype=np.int32),(len(prob),W)),axis=1)
 counts=np.floor(W*prob+rng.random(len(prob))).astype(np.int32)
 return [np.flatnonzero(x<counts)for x in order.T]
