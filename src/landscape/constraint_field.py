"""Fixed-size sufficient statistics for local linear output constraints."""

import numpy as np


class QuadraticConstraint:
    """Accumulate mean squared residuals, with optional diagonal or projected statistics."""

    def __init__(self, inputs, outputs=1, *, diagonal=False, projection=None):
        if inputs < 1 or outputs < 1:
            raise ValueError("A linear constraint needs positive dimensions")
        self.projection = None if projection is None else np.array(projection, dtype=float, copy=True)
        if self.projection is not None and (self.projection.ndim != 2 or self.projection.shape[0] != inputs):
            raise ValueError("Projection must map input coordinates to the feature space")
        reduced = inputs if self.projection is None else self.projection.shape[1]
        self.diagonal = bool(diagonal)
        self.gram = np.zeros(reduced if diagonal else (reduced,reduced))
        self.cross = np.zeros((outputs,reduced))
        self.target_square = np.zeros(())
        self.count = np.zeros((),dtype=np.int64)

    def observe(self, inputs, targets):
        x=np.asarray(inputs,dtype=float)
        y=np.asarray(targets,dtype=float).reshape(len(x),-1)
        if self.projection is not None:
            x=x@self.projection
        self.gram += np.einsum("ni,ni->i",x,x) if self.diagonal else x.T@x
        self.cross += y.T@x
        self.target_square += np.sum(y*y)
        self.count += len(x)

    def energy(self, weights):
        if int(self.count)==0:
            raise ValueError("No constraint data")
        w=np.asarray(weights,dtype=float).reshape(-1,self.cross.shape[0],self.input_dim)
        if self.projection is not None:
            w=w@self.projection
        quadratic=np.einsum("bki,i,bki->b",w,self.gram,w) if self.diagonal else np.einsum("bki,ij,bkj->b",w,self.gram,w)
        return (quadratic-2*np.einsum("bki,ki->b",w,self.cross)+self.target_square)/(int(self.count)*self.cross.shape[0])

    @property
    def input_dim(self):
        return self.cross.shape[-1] if self.projection is None else self.projection.shape[0]

    def direction(self, weights, damping):
        """Return the change to a ridge fit around the current local weights."""
        w = np.asarray(weights,dtype=float).reshape(self.cross.shape[0],self.input_dim)
        projected = w if self.projection is None else w@self.projection
        if self.diagonal:
            result = (self.cross - projected*self.gram)/(self.gram+damping)
        else:
            clipped = self.gram+damping*np.eye(len(self.gram))
            result = np.linalg.solve(clipped, (self.cross-projected@self.gram).T).T
        return result if self.projection is None else result@self.projection.T

    def state_dict(self):
        arrays={"gram":self.gram,"cross":self.cross,"target_square":self.target_square,"count":self.count}
        if self.projection is not None:
            arrays["projection"]=self.projection
        return {name:array.copy() for name,array in arrays.items()}

    def load_state_dict(self, state):
        expected = self.state_dict()
        if set(expected) != set(state) or any(expected[k].shape!=np.shape(state[k]) for k in expected):
            raise ValueError("Invalid linear constraint state")
        for name, array in state.items():
            getattr(self,name)[...] = array

    def state_bytes(self):
        return sum(array.nbytes for array in self.state_dict().values())
