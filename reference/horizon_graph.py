"""Independent half-space clipping of triangular horizons and heap graph search."""
import heapq
import numpy as np


def clip_horizons(fit,a,b):
    delta=b-a
    length=np.linalg.norm(delta,axis=1)
    if fit.omitted:
        return np.zeros(len(a))
    disk_l=disk_r=np.zeros(len(a))
    if fit.disk:
        cx,cy,r=fit.disk
        xy=delta[:,:2]
        speed=(xy*xy).sum(1)
        v=np.array([cx,cy])-a[:,:2]
        closest=np.divide((v*xy).sum(1),speed,out=np.zeros(len(a)),where=speed>0)
        rem=r*r-((v-closest[:,None]*xy)**2).sum(1)
        half=np.sqrt(np.divide(np.maximum(0.,rem),speed,out=np.zeros(len(a)),where=speed>0))
        disk_l,disk_r=closest-half,closest+half
        disk_r=np.where((speed==0)&(rem>0),1.,disk_r)
    total=np.zeros(len(a))
    for start,end in [(0.,.5),(.5,1.)]:
        center=a+(start+end)*delta/2
        ux,uy=fit.axes
        i=np.clip(np.searchsorted(ux,center[:,0],side="right")-1,0,len(ux)-2)
        j=np.clip(np.searchsorted(uy,center[:,1],side="right")-1,0,len(uy)-2)
        dx,dy=ux[i+1]-ux[i],uy[j+1]-uy[j]
        diag=(center[:,0]-ux[i])/dx>=(center[:,1]-uy[j])/dy
        lo=np.full(len(a),start)
        hi=np.full(len(a),end)
        for h,sign in [(fit.base,1.),(fit.top,-1.)]:
            hx=np.where(diag,h[i+1,j]-h[i,j],h[i+1,j+1]-h[i,j+1])/dx
            hy=np.where(diag,h[i+1,j+1]-h[i+1,j],h[i,j+1]-h[i,j])/dy
            origin=sign*(a[:,2]-h[i,j]-hx*(a[:,0]-ux[i])-hy*(a[:,1]-uy[j]))
            slope=sign*(delta[:,2]-hx*delta[:,0]-hy*delta[:,1])
            root=np.divide(-origin,slope,out=np.zeros(len(a)),where=slope!=0)
            lo=np.where(slope>0,np.maximum(lo,root),lo)
            hi=np.where(slope<0,np.minimum(hi,root),hi)
            hi=np.where((slope==0)&(origin<0),-1.,hi)
        overlap=np.maximum(0.,np.minimum(hi,disk_r)-np.maximum(lo,disk_l))
        total+=np.maximum(0.,hi-lo)-overlap
    return total*length


class HeapRouter:
    def __init__(self,ref,weights):
        self.adj=[[] for _ in ref.xyz]
        for (i,j),price in zip(ref.edges,weights):
            self.adj[i].append((j,price))
            self.adj[j].append((i,price))
        self.trees={}

    def route(self,i,o):
        if o not in self.trees:
            cost=np.full(len(self.adj),np.inf)
            pred=np.full(len(self.adj),-1)
            cost[o]=0.
            queue=[(0.,o)]
            while queue:
                val,node=heapq.heappop(queue)
                if val>cost[node]:
                    continue
                for other,w in self.adj[node]:
                    proposed=val+w
                    if proposed<cost[other]:
                        cost[other],pred[other]=proposed,node
                        heapq.heappush(queue,(proposed,other))
            self.trees[o]=(cost,pred)
        costs,pred=self.trees[o]
        if not np.isfinite(costs[i]):
            raise ValueError("No route on finite graph")
        path=[i]
        while path[-1]!=o:
            path.append(int(pred[path[-1]]))
        return np.array(path),float(costs[i])
