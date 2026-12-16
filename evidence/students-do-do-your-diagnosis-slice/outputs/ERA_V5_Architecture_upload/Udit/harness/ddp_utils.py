"""Deterministic data partitioning and update planning for replicated DDP."""
from input_utils import MixtureSampler, token_budget_batch


class ShardedMixtureSampler(MixtureSampler):
    """Disjoint window indices per rank; permutations remain checkpointable."""
    def __init__(self, windows, labels, seed, rank, world_size):
        super().__init__(windows, labels, seed + rank)
        self.groups = [group[rank::world_size] for group in self.groups]
        if any(not group for group in self.groups):
            raise ValueError('Every training slice needs at least WORLD_SIZE windows')


def plan_update(windows, sampler, weights, batch_size, local_budget):
    """CPU plan identifies the last microbatch (the only DDP sync backward).

    Earlier backward calls use no_sync, so short documents can cause different
    microbatch counts on different ranks without mismatching collectives.
    """
    batches, seen = [], 0
    while seen < local_budget:
        indices = sampler.batch(batch_size, weights)
        x, y, nbytes = token_budget_batch(windows, indices, local_budget-seen, 'cpu')
        count = int(y.ne(-100).sum())
        if not count:
            raise ValueError('Empty target batch')
        batches.append((x, y, nbytes, indices[:len(y)]))
        seen += count
    return batches
