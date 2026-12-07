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
    # distance will decrease and data sent will increase 
    # we will end up creating n processes for the n ranks and each process will run this
        
    #create the results vector which will contain all blocks
    out = torch.empty((n, block.numel()), dtype=block.dtype)    
    #initally copy the passed in block for the current rank
    out[rank].copy_(block)
    
    #number of steps
    k = n.bit_length() - 1
    #starting distance
    d = n // 2
    
    #keep track of indicies of sections filled.
    mine = [rank]
    for _ in range(k):
        # find who to swap with. rank xor distance
        partner = rank ^ d
        
        # find what indicies they have filled in (what is in [mine - d] mod n)
        theirs = [(j - d) % n for j in mine]
        
        tmp = torch.empty((len(theirs), block.numel()), dtype=block.dtype)
        
        # send mine and recv partners
        _exchange(out[sorted(mine)], partner, tmp, partner)
        
        # fill in my out at the empty indexes which they had with what was sent
        out[sorted(theirs)] = tmp
        mine = mine + theirs
        d //= 2
    return out 

def allgather_swing(block, rank, n):
     # similar swaps to rd
    # we will end up creating n processes for the n ranks and each process will run this
        
    #create the results vector which will contain all blocks
    out = torch.empty((n, block.numel()), dtype=block.dtype)    
    #initally copy the passed in block for the current rank
    out[rank].copy_(block)
    
    #number of steps
    k = n.bit_length() - 1  
    #keep track of indicies of sections filled.
    mine = [rank]
    
    for s in range(k-1, -1, -1):
        # find who to swap with
        rho = sum([(-2) ** j for j in range(s+1)])
        #pi piecewise
        def partner_of(r):
            return (r + rho) % n if r % 2 == 0 else (r - rho) % n
        
        pi = partner_of(rank)
        theirs = [partner_of(j) for j in mine]
        
        tmp = torch.empty((len(theirs), block.numel()), dtype=block.dtype)
                
        # send mine and recv partners
        _exchange(out[sorted(mine)], pi, tmp, pi)
                
        # fill in my out at the empty indexes which they had with what was sent
        out[sorted(theirs)] = tmp
        mine = mine + theirs 
    return out 
 
 
# Broadcast

def bcast_binary_tree(buf, rank, n):
    # get rank pointers
    parent = (rank  - 1) // 2
    left = 2 * rank + 1
    right = 2 * rank + 2
    # for left and right send and wait and if not root recv from parent
    if rank != 0:
        dist.irecv(buf, src=parent).wait()
    if left < n:
        dist.isend(buf, dst=left).wait()
    if right < n:
        dist.isend(buf, dst=right).wait()
    


def bcast_binomial_tree(buf, rank, n):
    if rank == 0:
        s = 0
    else:
        # step at which the current process receives
        hb = rank.bit_length() - 1
        dist.irecv(buf, src=(rank - 2**hb)).wait()
        s = hb + 1
    # keep sending every remaining step
    while 2**s < n:
        if rank + 2**s < n:
            dist.isend(buf, dst=(rank + 2**s)).wait()
        s += 1


ALLGATHER = {
    "ring": allgather_ring,
    "recursive_doubling": allgather_recursive_doubling,
    "swing": allgather_swing,
}
BROADCAST = {
    "binary_tree": bcast_binary_tree,
    "binomial_tree": bcast_binomial_tree,
}
POWER_OF_TWO_ONLY = {"recursive_doubling", "swing"}