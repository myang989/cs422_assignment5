import torch
import torch.distributed as dist


def _exchange(send_t, dst, recv_t, src):
    # we need to start send and recv at the same time to avoid blocking
    reqs = [dist.irecv(recv_t, src=src), dist.isend(send_t, dst=dst)]
    for r in reqs:
        r.wait()
        
# AllGather

def allgather_ring(block, rank, n):
    print("Hi")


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
