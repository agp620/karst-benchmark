"""Line averages for the continuous terms of the frozen L2 field."""
import numpy as np


def noise_average(field, a, b):
    """A Fourier mode integrates to its midpoint cosine times a sinc factor."""
    mean = np.empty(len(a))
    for start in range(0,len(a),4096):
        end = start+4096
        mid = (a[start:end]+b[start:end])/2-field.model.anchor
        phase = mid@field.modes.T + field.phase
        half_cycles = (b[start:end]-a[start:end])@field.modes.T/(2*np.pi)
        mean[start:end] = np.sqrt(2/len(field.phase))*(np.cos(phase)*np.sinc(half_cycles)).sum(axis=1)
    return mean


def certify_floor(field, bounds):
    """Bound the continuous cost at every location using a 12.5 m covering lattice."""
    axes = [np.linspace(lo,hi,int(np.ceil((hi-lo)/12.5))+1) for lo,hi in bounds]
    points = np.stack(np.meshgrid(*axes,indexing="ij"),axis=-1).reshape(-1,3)
    p = field.params
    noise_min = p["sigma"]*field.noise(points).min()
    lipschitz = p["sigma"]*np.sqrt(2/len(field.phase))*np.linalg.norm(field.modes,axis=1).sum()
    radius = .5*np.linalg.norm([v[1]-v[0] for v in axes])
    lower = min(p["carbonate"],p["weak"])+noise_min-lipschitz*radius-p["fault_preference"]
    if lower<=p["minimum"]:
        raise ValueError("This design requires integration of the clipped continuous L2 field")
    return lower


def fault_average(a, b, decay):
    """Average exp(-|signed distance|/decay), splitting at a fault crossing."""
    width = abs(b-a)
    nearest = np.minimum(abs(a),abs(b))
    same_side = np.signbit(a)==np.signbit(b)
    def mean_exp(length):
        return np.divide(-np.expm1(-length/decay),length/decay,
                         out=np.ones_like(length),where=length>0)
    same = np.exp(-nearest/decay)*mean_exp(width)
    opposite = np.divide(abs(a)*mean_exp(abs(a))+abs(b)*mean_exp(abs(b)),width,
                         out=np.ones_like(width),where=width>0)
    return np.where(same_side,same,opposite)


def elevation_average(a, b, inlet, outlet):
    """Integrate |z-z_pref| after splitting at projection clamps and the zero crossing."""
    axis = outlet-inlet
    span = axis[:2]@axis[:2]
    if span==0:
        raise ValueError("Distinct horizontal terminals required")
    proj_a = (a[:,:2]-inlet[:2])@axis[:2]/span
    proj_b = (b[:,:2]-inlet[:2])@axis[:2]/span
    delta = proj_b-proj_a
    cuts = [np.zeros(len(a)),np.ones(len(a))]
    for end in (0.,1.):
        t = np.divide(end-proj_a,delta,out=np.zeros_like(delta),where=delta!=0)
        cuts.append(np.clip(t,0,1))
    cuts = np.sort(cuts,axis=0)
    dz = b[:,2]-a[:,2]
    heights = a[:,2]-inlet[2]+cuts*dz-axis[2]*np.clip(proj_a+cuts*delta,0,1)
    first,last = heights[:-1],heights[1:]
    abs_sum = abs(first)+abs(last)
    opposite = np.divide(first**2+last**2,2*abs_sum,out=np.zeros_like(first),where=abs_sum>0)
    avg = np.where(first*last<0,opposite,abs_sum/2)
    return (np.diff(cuts,axis=0)*avg).sum(axis=0)
