import torch
import torch.distributed as dist


def _exchange(send_t, dst, recv_t, src):
    # we need to start send and recv at the same time to avoid blocking
    reqs = [dist.irecv(recv_t, src=src), dist.isend(send_t, dst=dst)]
    for r in reqs:
        r.wait()
        
# AllGather

def allgather_ring(block, rank, n):
    # we will end up creating n processes for the n ranks and each process will run this
    
    #create the results vector which will contain all blocks
    out = torch.empty((n, block.numel()), dtype=block.dtype)
    
    #initally copy the passed in block for the current rank
    out[rank].copy_(block)
    
    # set pointers to left and right ranks in the ring
    right, left = (rank + 1) % n, (rank - 1) % n
    
    # send the latest block to the right rank and recv the latest block from the left rank
    for s in range(n - 1):
        _exchange(out[(rank - s) % n], right, out[(rank - s - 1) % n], left)
        
    #return this ranks completely full vector
    return out


def allgather_recursive_doubling(block, rank, n):
    print("Hi")  

def allgather_swing(block, rank, n):
    print("Hi")

# Broadcast

def bcast_binary_tree(buf, rank, n):
    print("Hi")


def bcast_binomial_tree(buf, rank, n):
    print("Hi")


ALLGATHER = {
    "ring": allgather_ring,
    "recursive_doubling": allgather_recursive_doubling,
    "swing": allgather_swing,
}
BROADCAST = {
    "binary_tree": bcast_binary_tree,
    "binomial_tree": bcast_binomial_tree,
}
