"""Figure 1. Sample the same analytic geometry for block views and E-W sections."""
import argparse
from itertools import product
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from geology.synthetic_models import CONFIG, load_models

BED, SIDE, HOST, FAULT = "#b76b28", "#8d501e", "#d6e4e7", "#944850"


def quads(mesh, x, y, z, valid, color):
    points = np.stack(np.broadcast_arrays(x,y,z),axis=-1)
    valid = np.broadcast_to(valid,points.shape[:2])
    take = valid[:-1,:-1] & valid[1:,:-1] & valid[1:,1:] & valid[:-1,1:]
    if take.any():
        faces = np.stack([points[:-1,:-1][take],points[1:,:-1][take],
                          points[1:,1:][take],points[:-1,1:][take]],axis=1)
        mesh.append((faces,color))


def block(ax, model):
    (xmin,xmax),(ymin,ymax),(zmin,zmax) = model.bounds
    ax.view_init(elev=23,azim=-63)
    bounds = np.asarray(model.bounds)
    ax.set(xlim=(xmin,xmax),ylim=(ymin,ymax),zlim=(zmin,zmax))
    ax.set_box_aspect((xmax-xmin,ymax-ymin,2*(zmax-zmin)),zoom=.88)
    ax.set_axis_off()
    # Draw a pale floor and an outline with a common physical extent in every panel.
    corners = np.array([[xmin,ymin,zmin],[xmax,ymin,zmin],[xmax,ymax,zmin],[xmin,ymax,zmin]])
    mesh = []
    if not model.beds:
        top = corners + [0,0,zmax-zmin]
        faces = [top, corners]
        for j in range(4):
            k = (j+1)%4
            faces.append([corners[j],corners[k],top[k],top[j]])
        ax.add_collection3d(Poly3DCollection(faces,facecolor=HOST,alpha=.32,edgecolors="none"))
    for bits in product((0,1),repeat=3):
        point = bounds[np.arange(3),bits]
        for axis in range(3):
            if bits[axis] == 0:
                end = point.copy()
                end[axis] = bounds[axis,1]
                ax.plot(*np.stack([point,end]).T,color="#798d96",lw=.55,alpha=.8)
    for fault in model.faults:
        z = np.array([zmin,zmax])
        x = fault.x_m-(z-model.anchor[2])/np.tan(np.deg2rad(fault.dip_deg))
        for y in (ymin,ymax):
            ax.plot(x,[y,y],z,color=FAULT,lw=.9,ls="--")
        ax.plot([x[1]]*2,[ymin,ymax],[zmax]*2,color=FAULT,lw=.7,ls="--")

    X,Y = np.meshgrid(np.linspace(xmin,xmax,151),np.linspace(ymin,ymax,101))
    nx,ny,nz = model.normal
    def elevation(x,y,s,shift):
        z = model.anchor[2] + (s-nx*(x-model.anchor[0])-ny*(y-model.anchor[1]))/nz + shift
        if model.fold:
            f = model.fold
            a = np.deg2rad(f.azimuth_deg)
            u = (x-model.anchor[0])*np.sin(a)+(y-model.anchor[1])*np.cos(a)
            z += f.amplitude_m*np.sin(2*np.pi*u/f.wavelength_m)
        return z
    for sides in product((False, True),repeat=len(model.faults)):
        shift = sum(f.throw_m for f, side in zip(model.faults,sides) if side)
        def visible(x,y,z):
            p = np.stack(np.broadcast_arrays(x,y,z),axis=-1)
            ok = (z>=zmin)&(z<=zmax)
            for f,side in zip(model.faults,sides):
                ok &= (f.signed_distance(p,model.anchor[2])>=0)==side
            return ok
        for bed in model.beds:
            low, high = bed.offset_m-bed.thickness_m/2, bed.offset_m+bed.thickness_m/2
            for s,color in [(low,SIDE),(high,BED)]:
                Z = elevation(X,Y,s,shift)
                valid = visible(X,Y,Z)
                for w in bed.windows:
                    valid &= np.hypot(X-w.x_m,Y-w.y_m)>=w.radius_m
                quads(mesh,X,Y,Z,valid,color)
            def wall(x,y):
                x,y = np.broadcast_arrays(x,y)
                x,y = np.tile(x,(2,1)),np.tile(y,(2,1))
                z = elevation(x,y,np.array([[low],[high]]),shift)
                quads(mesh,x,y,z,visible(x,y,z),SIDE)
            for edge in (ymin,ymax):
                wall(X[0],edge)
            for edge in (xmin,xmax):
                wall(edge,Y[:,0])
            angle = np.linspace(0,2*np.pi,181)
            for w in bed.windows:
                wall(w.x_m+w.radius_m*np.cos(angle),w.y_m+w.radius_m*np.sin(angle))
    if mesh:
        faces = np.concatenate([part for part,_ in mesh])
        colors = [color for part,color in mesh for _ in range(len(part))]
        ax.add_collection3d(Poly3DCollection(faces,facecolor=colors,edgecolors="none",linewidths=0,
                                             antialiased=False,rasterized=True))


def section(ax, model, y):
    (xmin,xmax),_,(zmin,zmax) = model.bounds
    x = np.linspace(xmin,xmax,901)
    z = np.linspace(zmin,zmax,361)
    X,Z = np.meshgrid(x,z)
    weak = model.weak(np.stack([X,np.full_like(X,y),Z],axis=-1))
    ax.imshow(weak,origin="lower",extent=(xmin/1000,xmax/1000,zmin,zmax),aspect="auto",
              interpolation="nearest",vmin=0,vmax=1,cmap=ListedColormap([HOST,BED]))
    for f in model.faults:
        xf = f.x_m-(z-model.anchor[2])/np.tan(np.deg2rad(f.dip_deg))
        ax.plot(xf/1000,z,color=FAULT,lw=1,ls="--")
    ax.set(xticks=np.linspace(xmin,xmax,4)/1000,yticks=np.linspace(zmin,zmax,3),
           xlabel="Easting (km)",ylabel="Elevation (m)")
    ax.tick_params(length=2,pad=2,labelsize=7)
    for spine in ax.spines.values():
        spine.set_color("#91a2a6")


def render(path, only=None, config=CONFIG):
    cfg, models = load_models(config)
    entries = [models[only]] if only else list(models.values())
    rows,cols = (1,1) if only else (3,2)
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8,"pdf.fonttype":42,
                         "axes.labelsize":8,"text.color":"#233841","axes.labelcolor":"#233841"})
    fig = plt.figure(figsize=(5.6*cols,2.32*rows+.7))
    panels = fig.add_gridspec(rows,cols,left=.015,right=.98,bottom=.105 if rows==3 else .25,
                              top=.97,wspace=.12,hspace=.21)
    for i, model in enumerate(entries):
        sub = panels[i].subgridspec(3,2,height_ratios=[.15,1,.18],width_ratios=[1.22,1],wspace=.18)
        title = fig.add_subplot(sub[0,:]);title.set_axis_off()
        title.text(.045,.08,model.name+"   "+model.label,fontsize=11,weight="semibold")
        block(fig.add_subplot(sub[1:,0],projection="3d"),model)
        section(fig.add_subplot(sub[1,1]),model,cfg["section_y_m"])
    handles = [Patch(facecolor=HOST,label="Carbonate host"),Patch(facecolor=BED,label="Barrier bed"),
               Line2D([],[],color=FAULT,ls="--",label="Fault")]
    fig.legend(handles=handles,loc="lower center",bbox_to_anchor=(.5,.001),ncol=3,frameon=False)
    fig.text(.5,.059 if rows==3 else .144,
             f"Block views: 2× vertical exaggeration   |   E–W sections at northing {cfg['section_y_m']/1000:.1f} km",
             ha="center",fontsize=8,color="#465a62")
    path.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(path,dpi=220,facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=Path(__file__).with_name("figure1_synthetic_geology.pdf"))
    parser.add_argument("--model",choices=[f"S{i}" for i in range(6)])
    parser.add_argument("--config",type=Path,default=CONFIG)
    args = parser.parse_args()
    render(args.out,args.model,args.config)
