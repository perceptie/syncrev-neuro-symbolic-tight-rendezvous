"""CoSy and reserve features from the public ledger and observer-local ETAs."""
import ctypes as ct
from pathlib import Path
import numpy as np
from .cosy_reference import CHANNELS

_native = ct.CDLL(str(Path(__file__).with_name("cosy_ops.so"))).prospective
ptr, integer = ct.c_void_p, ct.c_int
_native.argtypes = [ptr,integer,integer,ptr,integer,ptr,integer,ptr,integer,integer,integer,ptr,ptr,integer]
_native.restype = None

def prospective(a, task, edge, focal, candidates, old=None, idle=None, geometric=False):
    if a.dtype not in (np.float32,np.float64) or task.dtype!=np.float32 or edge.dtype!=np.float32:
        raise TypeError("expected float32 task/edges and float32/64 agent features")
    if edge.shape[2] < 13 or not edge.flags.c_contiguous or not edge.flags.writeable:
        raise ValueError("expected writable contiguous CoSy edges with at least 13 channels")
    a,task=np.ascontiguousarray(a),np.ascontiguousarray(task)
    mask=np.ascontiguousarray(candidates,np.uint8)
    n,m,_=edge.shape
    if a.shape[0]!=n or a.shape[1]<18 or len(task)!=m or task.shape[1]<12 or mask.shape!=(m,) or not 0<=focal<n:
        raise ValueError("inconsistent actor graph dimensions")
    old=np.ascontiguousarray(old,np.int32) if old is not None else None
    idle=np.ascontiguousarray(idle,np.uint8) if idle is not None else None
    _native(a.ctypes.data,8*a.itemsize,a.shape[1],task.ctypes.data,task.shape[1],edge.ctypes.data,edge.shape[2],
            mask.ctypes.data,focal,n,m,old.ctypes.data if old is not None else None,idle.ctypes.data if idle is not None else None,int(geometric))

def add_cosy(a,task,edge,mask,focal,horizon_mode,remaining,horizon,old=None,idle=None,complete=True):
    agent=np.empty((len(a),20),np.float32)
    agent[:,:18]=a
    agent[:,18]=remaining/horizon if horizon_mode else 1.
    agent[:,19]=float(horizon_mode)
    if horizon_mode:
        edge[:,:,6]=remaining-edge[:,:,5]
        edge[:,:,7]=edge[:,:,5]<=remaining
        mask[1:] &= edge[focal,1:,7].astype(bool)
        if not mask.any():mask[0]=True
    else:
        edge[:,:,6:8]=1.
    if mask[1:].any():
        prospective(a,task,edge,focal,mask,old,idle,geometric=(old is not None))
        if edge.shape[-1]>13 and not complete:edge[focal,:,13]=0.
    return agent
