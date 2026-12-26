"""Shared Transformer initialization and reference updates for Phase 10."""

import numpy as np
import torch
from torch.nn import functional as F

from experiments.E505 import run as legacy
from experiments.E508.run import StudyCodes
from experiments.E518.run import factory, proposed_step
from experiments.E525.run import compact_step, init_compact, lattice_for

from .accounting import memory
from .quantization import Codes


def initial_model(config, seed):
    ref = config["ref"]
    torch.manual_seed(0)
    calibrator = legacy.old.Decoder(**ref["model"])
    bounds = config["learning"]["int4_bounds"]
    calibration_bounds = config.get("calibration_bounds", bounds)
    matrix = legacy.old.DiscreteWeights(calibrator, *calibration_bounds).scales
    scales, centers = lattice_for(calibrator,matrix,False)
    if bounds != calibration_bounds:
        low, high = bounds
        base_low, base_high = calibration_bounds
        factor = (base_high - base_low) / (high - low)
        for name, base_scale in scales.items():
            scales[name] = base_scale * factor
            centers[name] = centers.get(name, 0.) + base_low * base_scale - low * scales[name]
    torch.manual_seed(seed)
    return legacy.old.Decoder(**ref["model"]).eval(), scales, centers


def nll(logits, labels):
    return F.cross_entropy(logits.reshape(-1,logits.shape[-1]), labels.reshape(-1))


class LowBit:
    def __init__(self,config,seed,rate,method):
        model, scales, centers = initial_model(config,seed)
        self.codes = Codes(model,scales,centers,config["learning"]["int4_bounds"],seed+100533)
        self.rate, self.seed, self.method = rate, seed, method

    def logits(self,tokens):
        return self.codes.logits(tokens)

    def auxiliary(self):
        return {}

    def state_dict(self):
        return self.codes.checkpoint() | {"auxiliary":self.auxiliary()}

    def load_state_dict(self,state):
        self.codes.restore(state)

    def memory(self):
        return memory({"codes":self.codes.q,"counter":self.codes.counters,
                       "scales_offsets":np.array([*self.codes.scales.values(),*self.codes.centers.values()]),
                       "buffers":self.codes.buffers,"auxiliary":self.auxiliary(),
                       "rounding_rng":self.codes.rng.get_state()},
                      {"codes":(self.codes.bounds[1]-self.codes.bounds[0]).bit_length(),"counter":4})


class BPDirect(LowBit):
    def step(self,batch):
        params = self.codes.decode(gradients=True)
        loss = nll(self.codes.logits(batch[:,:-1],params),batch[:,1:])
        grads = torch.autograd.grad(loss,tuple(params.values()))
        mode={"D-round":"round","D-counter":"counter"}.get(self.method,"sr")
        self.codes.apply(dict(zip(params,grads,strict=True)),self.rate,mode=mode)
        return {"full_f":1,"full_b":1,"loss":float(loss.detach())}


class Adam:
    def __init__(self,config,seed,rate,method):
        initial, scales, centers=initial_model(config,seed)
        self.method=method
        # Use exactly the same decoded initialization for the two references.
        _, integer,_=legacy.build_arm("rbf",initial,scales,centers,config["learning"],config["ref"])
        approx=integer.model
        approx.requires_grad_(True)
        self.model=approx if method=="R0" else legacy.Quantized(approx,scales,integer.bounds,centers)
        self.optimizer=torch.optim.AdamW(self.model.parameters(),lr=rate)

    def logits(self,tokens):
        return self.model(tokens)

    def step(self,batch):
        self.optimizer.zero_grad(set_to_none=True)
        loss=nll(self.logits(batch[:,:-1]),batch[:,1:])
        loss.backward()
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        if self.method=="R1":
            self.model.project()
        return {"full_f":1,"full_b":1,"loss":float(loss.detach())}

    def state_dict(self):
        return {"model":self.model.state_dict(),"optimizer":self.optimizer.state_dict()}

    def load_state_dict(self,state):
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])

    def memory(self):
        return memory({"weights_or_master":list(self.model.parameters()),"buffers":list(self.model.buffers()),
                       "optimizer":self.optimizer.state_dict()})


class Search:
    def __init__(self,config,seed,rate,method):
        initial, scales, centers=initial_model(config,seed)
        _, integer,_=legacy.build_arm("rbf",initial,scales,centers,config["learning"],config["ref"])
        self.state=StudyCodes(integer)
        self.method,self.settings=config.get("search_method",method),config["search"]
        self.rng=np.random.default_rng(seed+52517)
        self.choice=np.random.default_rng(seed+52519)
        self.replay=np.random.default_rng(seed+52518)
        self.step_index=0
        if method=="R2":
            self.field=factory("orthogonal-256-8",len(self.state.current),self.settings)
        else:
            self.field,self.groups,self.labels,self.rolling=init_compact("compact-joint-gibbs",integer,self.settings,seed)
        self.ref_method=method

    def logits(self,tokens):
        return self.state.integer.model(tokens)

    @torch.no_grad()
    def step(self,batch):
        if self.ref_method=="R2":
            info=proposed_step(legacy,self.state,self.field,"orthogonal-256-8",batch,self.rng,self.replay,self.settings)
        else:
            info=compact_step(self.state,self.field,self.groups,self.labels,self.rolling,"compact-joint-gibbs",
                              batch,"D1",self.rng,self.choice,self.settings,self.step_index,2048,False)
        self.step_index+=1
        return {"full_f":info["forwards"],"full_b":0,
                "queried_candidates":len(info["candidates"]),"accepted_axes":len(info["accepted_axes"])}

    def state_dict(self):
        return {"codes":self.state.integer.codes,"field":self.field.state_dict(),
                "best_gain":self.state.best_gain,"best_code":self.state.best_code,
                "diagnostics":{k:getattr(self.state,k) for k in ("visits","residuals") if hasattr(self.state,k)},
                "rng":[r.bit_generator.state for r in (self.rng,self.choice,self.replay)],"step":self.step_index}

    def load_state_dict(self,data):
        integer=self.state.integer
        flat=np.concatenate([data["codes"][name].numpy().ravel() for name in integer.names]).astype(np.int16)
        self.state.set(np.arange(len(flat)),flat-integer.bounds[0],accepted=True)
        self.field.load_state_dict(data["field"])
        self.state.best_gain[:]=data["best_gain"]
        self.state.best_code[:]=data["best_code"]
        for k in ("visits","residuals"):
            if k in data.get("diagnostics",{}):
                setattr(self.state,k,data["diagnostics"][k].copy())
            elif hasattr(self.state,k):
                delattr(self.state,k)
        self.step_index=data["step"]
        for r,v in zip((self.rng,self.choice,self.replay),data["rng"],strict=True):
            r.bit_generator.state=v

    def memory(self):
        integer=self.state.integer
        return memory({"codes":integer.codes,"decoded_reference":integer.params,"buffers":list(integer.model.buffers()),
                       "field":self.field.state_dict(),"proposal_state":[self.state.current,self.state.best_gain,self.state.best_code,
                       getattr(self.state,"visits",None),getattr(self.state,"residuals",None)],
                       "scales_offsets":np.array([*integer.scales.values(),*integer.centers.values()])},{"codes":4})
