"""Independent reference kernels: analytic clipping, heap Dijkstra and refraction.

Only the frozen geometric parameters and graph specification are shared with production.
"""
from itertools import product
import heapq
import math
import numpy as np
from scipy.optimize import brentq


def bedding(spec):
    dip,strike = map(math.radians,(spec["dip_deg"],spec["strike_deg"]))
    # Elevation of the midplane: anchor_z + gradient dot horizontal displacement.
    return np.array([-math.tan(dip)*math.cos(strike), math.tan(dip)*math.sin(strike)]), math.cos(dip)


def band_interval(origin, change, lower, upper, horizon_atol=0.):
    moving = change != 0
    t0 = np.divide(lower-origin,change,out=np.zeros_like(origin),where=moving)
    t1 = np.divide(upper-origin,change,out=np.ones_like(origin),where=moving)
    lo = np.maximum(np.minimum(t0,t1),0.)
    hi = np.minimum(np.maximum(t0,t1),1.)
    hi=np.where(~moving & ((origin<lower)|(origin>upper)), -1., hi)
    if horizon_atol:
        end=origin+change
        face=((abs(origin-lower)<=horizon_atol)&(abs(end-lower)<=horizon_atol)) | (
              (abs(origin-upper)<=horizon_atol)&(abs(end-upper)<=horizon_atol))
        lo,hi=np.where(face,0.,lo),np.where(face,1.,hi)
    return lo,hi


def exact_edges(spec, anchor, a, b, *, horizon_atol=0.):
    """Clip a parametric segment to block and bed half-spaces; subtract the disk chord."""
    a,b = np.asarray(a,dtype=float),np.asarray(b,dtype=float)
    count = len(a)
    permit = np.ones(count,dtype=bool)
    if not spec["layers"]:
        return np.zeros(count),permit
    if spec["fold"] or len(spec["layers"])!=1 or len(spec["faults"])>1:
        raise ValueError("Ref-1 covers single planar beds")
    layer, = spec["layers"]
    delta = b-a
    gradient,cos_dip = bedding(spec)
    centre = anchor[2] + (a[:,:2]-anchor[:2]) @ gradient + layer["offset_m"]/cos_dip
    height = a[:,2]-centre
    dz = delta[:,2]-delta[:,:2] @ gradient
    half = layer["thickness_m"]/(2*cos_dip)
    blocks = [(np.zeros(count),np.ones(count),0.)]
    if spec["faults"]:
        fault, = spec["faults"]
        cot = 0. if fault["dip_deg"]==90 else 1/math.tan(math.radians(fault["dip_deg"]))
        left = a[:,0]-fault["x_m"]+(a[:,2]-anchor[2])*cot
        right = b[:,0]-fault["x_m"]+(b[:,2]-anchor[2])*cot
        on_positive = left>=0
        cut = on_positive != (right>=0)
        split = np.divide(-left,right-left,out=np.ones(count),where=cut)
        block0 = np.where(on_positive,fault["throw_m"],0.)
        blocks = [(0.,split,block0),(split,1.,fault["throw_m"]-block0)]
        z0 = height[cut]+split[cut]*dz[cut]
        permit[cut] = (abs(z0)>half)&(abs(z0-fault["throw_m"])>half)
    disk_lo,disk_hi = np.ones(count),np.zeros(count)
    if layer["windows"]:
        window, = layer["windows"]
        # Orthogonal projection onto the horizontal line and half chord length.
        d = delta[:,:2]
        v = np.array([window["x_m"],window["y_m"]])-a[:,:2]
        speed2 = np.sum(d*d,axis=1)
        closest = np.divide(np.sum(d*v,axis=1),speed2,out=np.zeros(count),where=speed2>0)
        miss2 = np.sum((v-closest[:,None]*d)**2,axis=1)
        rem = window["radius_m"]**2-miss2
        hit = rem>0
        half_t = np.sqrt(np.divide(np.maximum(0,rem),speed2,out=np.zeros(count),where=speed2>0))
        disk_lo[hit],disk_hi[hit] = closest[hit]-half_t[hit],closest[hit]+half_t[hit]
        vertical = (speed2==0)&hit
        disk_lo[vertical],disk_hi[vertical] = 0.,1.
    fraction = np.zeros(count)
    for begin,end,offset in blocks:
        l,r = band_interval(height-offset,dz,-half,half,horizon_atol/cos_dip)
        l,r = np.maximum(l,begin),np.minimum(r,end)
        length = np.maximum(0,r-l)
        covered = np.maximum(0,np.minimum(r,disk_hi)-np.maximum(l,disk_lo))
        fraction += np.maximum(length-covered,0.)
    return fraction*np.linalg.norm(delta,axis=1),permit


class ReferenceGraph:
    def __init__(self,bounds,step,spec,anchor):
        axes = [np.linspace(lo,hi,round((hi-lo)/ds)+1) for (lo,hi),ds in zip(bounds,step)]
        self.shape = tuple(map(len,axes))
        self.xyz = np.array(list(product(*axes)))
        self.index = {tuple(point):i for i,point in enumerate(self.xyz)}
        links = []
        for i,point in enumerate(self.xyz):
            for offset in product((-1,0,1),repeat=3):
                j = self.index.get(tuple(point+np.multiply(offset,step)))
                if j is not None and j>i:
                    links.append((i,j))
        self.edges = np.array(links)
        a,b = self.xyz[self.edges.T]
        self.length = np.linalg.norm(b-a,axis=1)
        self.weak,self.permit = exact_edges(spec,anchor,a,b)

    def costs(self, carbonate, barrier, gated):
        host = np.maximum(0.,self.length-self.weak)*carbonate
        if math.isinf(barrier):
            total = np.where(self.weak>0,np.inf,host)
        else:
            total = host + self.weak*barrier
        if gated:
            total[~self.permit & (self.weak==0)] = np.inf
        return total

    def solve(self, weights, start, end):
        source,target = self.index[tuple(start)],self.index[tuple(end)]
        adjacency = [[] for _ in self.xyz]
        for (i,j),w in zip(self.edges,weights):
            if math.isfinite(w):
                adjacency[i].append((j,w))
                adjacency[j].append((i,w))
        dist = {source:0.}
        prev = {}
        queue = [(0.,source)]
        while queue:
            value,i = heapq.heappop(queue)
            if value>dist[i]:
                continue
            if i==target:
                line = [i]
                while line[-1]!=source:
                    line.append(prev[line[-1]])
                return list(reversed(line)),value
            for j,w in adjacency[i]:
                proposal = value+w
                if proposal<dist.get(j,math.inf):
                    dist[j],prev[j] = proposal,i
                    heapq.heappush(queue,(proposal,j))
        return None,math.inf


def continuous(spec,anchor,start,end,host,weak):
    """Shortest transmission path in unbounded parallel layers with opposite-side terminals."""
    a,b = np.array(start,dtype=float),np.array(end,dtype=float)
    if not spec["layers"]:
        return np.array([a,b]),np.linalg.norm(b-a)*host
    if spec["faults"] or spec["fold"] or len(spec["layers"])!=1 or spec["layers"][0]["windows"]:
        raise ValueError("Ref-3 is specified for S0, S1 and S2 only")
    gradient,c = bedding(spec)
    normal = np.r_[-gradient,1.]*c
    h = spec["layers"][0]["thickness_m"]
    sa,sb = np.dot(a-anchor,normal),np.dot(b-anchor,normal)
    mid = spec["layers"][0]["offset_m"]
    if sa>sb:
        pts,price = continuous(spec,anchor,b,a,host,weak)
        return pts[::-1],price
    widths = np.array([mid-h/2-sa,h,sb-mid-h/2])
    if (widths<=0).any():
        raise ValueError("Terminals must lie on opposite outer sides")
    tangent = (b-a)-(sb-sa)*normal
    span = np.linalg.norm(tangent)
    speeds = np.array([host,weak,host])
    def shift(p):
        return widths*p/np.sqrt(speeds**2-p**2)
    p = brentq(lambda u:sum(shift(u))-span,0,np.nextafter(speeds.min(),0.))
    travel = shift(p)
    offsets = widths[:,None]*normal
    if span>0:
        offsets += travel[:,None]*tangent/span
    points = np.vstack([a,a+np.cumsum(offsets,axis=0)])
    np.testing.assert_allclose(points[-1],b,atol=1e-9,rtol=0)
    return points,float(speeds @ np.hypot(widths,travel))
