"""Export a virtual camera rig by ray tracing CLEAR360's textured parking courtyard."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import trimesh
from trimesh.ray.ray_pyembree import RayMeshIntersector

from render import VIEWER, project, bake


def capture(intersector, mesh, uv, texture, center, rays):
    color = np.full((len(rays),3),[180,174,152],dtype='uint8')
    depth = np.full(len(rays),np.nan,dtype='f')
    for start in range(0,len(rays),24000):
        chunk=rays[start:start+24000]
        locations, ids, faces=intersector.intersects_location(
            np.broadcast_to(center,chunk.shape).copy(),chunk,multiple_hits=False)
        if not len(ids):
            continue
        bary=trimesh.triangles.points_to_barycentric(mesh.triangles[faces],locations)
        coords=(uv[mesh.faces[faces]]*bary[:,:,None]).sum(axis=1).clip(0,1)
        h,w=texture.shape[:2]
        color[start+ids]=texture[((1-coords[:,1])*(h-1)).astype(int),(coords[:,0]*(w-1)).astype(int)]
        depth[start+ids]=np.linalg.norm(locations-center,axis=1)
    return color,depth


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--cameras',type=int,default=8,choices=range(4,17))
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    assets=VIEWER/'courtyard'
    geom=np.load(assets/'parking.npz')
    mesh=trimesh.Trimesh(geom['vertices'],geom['faces'],process=False)
    engine=RayMeshIntersector(mesh)
    atlas=cv2.imread(str(assets/'atlas.jpg'))
    def trace(center,rays):
        return capture(engine,mesh,geom['uv'],atlas,center,rays)
    w,h=640,480
    focal=w/(2*np.tan(np.deg2rad(115/2)))
    y,x=np.indices((h,w))
    rays=np.column_stack(((x.ravel()-w/2)/focal,(y.ravel()-h/2)/focal,np.ones(x.size)))
    rig=dict(label=f'Simulated parking courtyard · {args.cameras} cameras',cameras=[])
    for i in range(args.cameras):
        yaw=2*np.pi*i/args.cameras
        pitch=np.deg2rad(32)
        heading=np.array([np.sin(yaw),np.cos(yaw),0])
        center=heading/max(abs(heading[0])/.96,abs(heading[1])/2.17)
        center[2]=.95
        right=np.array([np.cos(yaw),-np.sin(yaw),0])
        forward=heading*np.cos(pitch)-[0,0,np.sin(pitch)]
        rotation=np.stack([right,np.cross(forward,right),forward])
        # Camera coordinates are right, down, forward.
        color,_=trace(center,rays@rotation)
        name=f'camera-{i:02}.jpg'
        cv2.imwrite(str(args.out/name),color.reshape(h,w,3))
        rig['cameras'].append(dict(file=name,size=[w,h],model='pinhole',
             intrinsics=[focal,focal,w/2,h/2],world_to_camera=np.column_stack([rotation,-rotation@center]).tolist()))
    (args.out/'rig.json').write_text(json.dumps(rig,indent=2))
    # Independently ray trace overhead ground truth; compare only visible road samples.
    ax,ay=np.meshgrid(np.linspace(-5,5,201),np.linspace(6,-6,241))
    centers=np.stack((ax,ay,np.full_like(ax,8)),axis=-1).reshape(-1,3)
    dirs=np.tile([0.,0.,-1.],(len(centers),1))
    pts,ids,faces=engine.intersects_location(centers,dirs,multiple_hits=False)
    coords=(geom['uv'][mesh.faces[faces]]*trimesh.triangles.points_to_barycentric(mesh.triangles[faces],pts)[:,:,None]).sum(1).clip(0,1)
    truth=atlas[((1-coords[:,1])*(atlas.shape[0]-1)).astype(int),(coords[:,0]*(atlas.shape[1]-1)).astype(int)]
    ref=np.zeros((len(centers),3),'uint8');ref[ids]=truth
    cv2.imwrite(str(args.out/'overhead-reference.jpg'),ref.reshape(241,201,3))
    output=bake(rig,args.out)
    u=np.rint((pts[:,0]+10)/20*(output.shape[1]-1)).astype(int)
    v=np.rint((12-pts[:,1])/24*(output.shape[0]-1)).astype(int)
    outside=np.hypot(np.maximum(abs(pts[:,0])-.96,0),np.maximum(abs(pts[:,1])-2.17,0))
    ground=(abs(pts[:,2])<.02)&(outside>.1)&(outside<2.8)
    error=np.abs(output[v,u].astype(float)-truth).mean(1)
    # Test a wider grid that reaches 10 m beyond each side.
    gx,gy=np.meshgrid(np.arange(-11,11.01,.1),np.arange(-12.2,12.21,.1))
    visible=np.zeros(gx.shape,dtype=int)
    for cam in rig["cameras"]:
        u,v,angle=project(gx,gy,0,cam)
        m=np.array(cam["world_to_camera"])
        origin=-m[:,:3].T @ m[:,3]
        axis=np.argmax(abs(origin[:2]/[.96,2.17]))
        outward=((gx,gy)[axis]-origin[axis])*np.sign(origin[axis])>=-.03
        visible += outward & (angle<np.pi/2) & (u>=0)&(u<w-1)&(v>=0)&(v<h-1)
    dist=np.hypot(np.maximum(abs(gx)-.96,0),np.maximum(abs(gy)-2.17,0))
    report=dict(near_ground_samples=int(ground.sum()),mean_absolute_rgb_error=float(error[ground].mean()))
    for lo,hi in [(0,5),(5,10)]:
        counts=visible[(dist>lo)&(dist<=hi)]
        report[f"ideal_ground_frustum_{lo}_{hi}m"]=dict(one_or_more=float((counts>=1).mean()),two_or_more=float((counts>=2).mean()))
    (args.out/'validation.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
