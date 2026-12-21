"""Artificial tasks with explicit scores at the context-dependent positions."""

import numpy as np


def brackets(rng,length):
    tokens=[]
    tags=[]
    while len(tokens)<length:
        depth=int(rng.integers(2,7))
        opens=list(map(int,rng.integers(4,size=depth)))
        tokens.extend(opens)
        tags.extend([(0,0)]*depth)
        for i,value in enumerate(reversed(opens),1):
            tokens.append(value+4)
            tags.append((2*i-1,depth-i+1))
        tokens.append(16)
        tags.append((0,0))
    return tokens[:length],tags[:length]


def key_copy(rng,length,split):
    offsets={"train":[0,1,2,3,5,6],"validation":[4],"test":[7]}[split]
    tokens=[]
    tags=[]
    while len(tokens)<length:
        first=int(rng.integers(8))
        second=(first+int(rng.choice(offsets)))%8
        order=rng.permutation(2)
        values=(first,second)
        prefix=[16,*[item for key in order for item in (20+int(key),values[int(key)])]]
        gap=int(rng.integers(4,9))
        noise=list(map(int,rng.integers(8,16,gap)))
        key=int(rng.integers(2))
        earlier=prefix.index(20+key)+1
        context=prefix+noise+[17,20+key]
        tokens.extend(context+[values[key]])
        tags.extend([(0,0)]*len(context)+[(len(context)-earlier,1)])
    return tokens[:length],tags[:length]


def generate(kind, sizes, context, seed):
    occupied=set()
    out={}
    for index,split in enumerate(("train","validation","test")):
        rng=np.random.default_rng(seed+index)
        rows,tags=[],[]
        attempts=0
        while len(rows)<sizes[split]:
            attempts+=1
            if attempts>sizes[split]*100:
                raise ValueError("Unable to generate distinct sequences at requested context length")
            tokens, flags=brackets(rng,context+1) if kind=="D3" else key_copy(rng,context+1,split)
            mark=tuple(tokens)
            if mark not in occupied and any(a>0 for a,_ in flags[1:]):
                occupied.add(mark)
                rows.append(tokens)
                tags.append(flags)
        out[split]=(np.array(rows,dtype=np.int64),np.array(tags,dtype=np.int64))
    return out
