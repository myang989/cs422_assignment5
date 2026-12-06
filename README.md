## Homework 5

We need to implment algorithms for AllGather and Broadcast collective communication primatives.

## The collectives

Remember, AllGather is: 
- Before: Rank i has chunk i
- After: Everyone has all chunks

and Broadcast is:
- Before: Root has the full data
- After: Everyone has the full data

## Algorithms

The AllGather algorithms are: Ring, Recursive doubling (halving/doubling), and Swing.

The Broadcast algorithms are: Binary tree and Binomial tree