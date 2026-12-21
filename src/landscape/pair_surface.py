"""Sparse separable pair terms with uniform-code main effects removed."""

import numpy as np

from landscape.surface_models import AxisSurface


class PairSurface(AxisSurface):
    def __init__(self,axes,width,rate,damping,weight,*,centered):
        super().__init__(axes,width,rate,damping)
        self.pair_weight=weight
        self.centered=centered
        avg=self.kernel.mean(axis=0)
        self.pair_kernel=self.kernel-avg[:,None]-avg[None,:]+avg.mean() if centered else self.kernel

    def predict_delta(self,origin,axes,codes):
        old,pairs=self.terms(origin,axes,codes)
        return self.predict(axes,old,codes,pairs)

    def paired_axes(self, axes):
        return {int(axis)^1 for axis in axes if int(axis) - int(axis)%2 in self.pairs}

    def context_rows(self, indices, origin):
        rows = self.rows(indices)
        for row, position in zip(rows, indices, strict=True):
            left = int(position) - int(position)%2
            term = self.pairs.get(left)
            if term is not None:
                row += term[:, origin[left+1]] if position == left else term[origin[left], :]
        return rows

    def update(self,observation):
        if not self.centered:
            return super().update(observation)
        axes,old,codes,pairs,actual=observation
        residual=actual-self.predict(axes,old,codes,pairs)
        matrix=self.pair_kernel
        norm=np.sum(2.-2.*self.kernel[old,codes],dtype=np.float64)
        for a,b,c,d in pairs.values():
            norm+=self.pair_weight*(matrix[a,a]*matrix[b,b]+matrix[c,c]*matrix[d,d]-2.*matrix[a,c]*matrix[b,d])
        amount=self.rate*residual/(max(0.,norm)+self.damping)
        self.values[axes]+=amount*(self.kernel[codes]-self.kernel[old])
        self.changed_rows.update(map(int,axes))
        for key,(a,b,c,d) in pairs.items():
            term=self.pairs.setdefault(key,np.zeros(matrix.shape,dtype=np.float32))
            term+=(amount*self.pair_weight)*(np.outer(matrix[c],matrix[d])-np.outer(matrix[a],matrix[b]))
        return float(residual)

    def state_dict(self):
        out=super().state_dict()
        entries=[]
        lengths=[]
        for _,_,_,pairs,_ in self.history:
            lengths.append(len(pairs))
            entries.extend((key,*codes) for key,codes in pairs.items())
        out["pair_offsets"]=np.r_[0,np.cumsum(lengths,dtype=np.int64)]
        out["pair_history"]=np.asarray(entries,dtype=np.int32).reshape(-1,5)
        out["pair_keys"]=np.array(sorted(self.pairs),dtype=np.int32)
        out["pair_tables"]=np.stack([self.pairs[k] for k in out["pair_keys"]]) if self.pairs else (
            np.empty((0,*self.kernel.shape),dtype=np.float32)
        )
        return out

    def load_state_dict(self,state):
        super().load_state_dict(state)
        self.pairs={int(k):v.copy() for k,v in zip(state["pair_keys"],state["pair_tables"],strict=True)}
        offsets=state["pair_offsets"]
        for i,(a,b,c,pairs,y) in enumerate(self.history):
            entries=state["pair_history"][offsets[i]:offsets[i+1]]
            self.history[i]=a,b,c,{int(k):tuple(map(int,q)) for k,*q in entries},y
