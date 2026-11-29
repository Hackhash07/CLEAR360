"""Standalone calibrated multi-camera RGB-D surround viewer.
Run from repo root: python -m scripts.surround_3d_lab --demo
"""
import argparse
import json
from pathlib import Path
import numpy as np

def surface(rgb, depth, K, T, radius=5., stride=3):
    """Rectified pinhole RGB, camera-Z depth, camera-to-vehicle transform."""
    if depth.shape != rgb.shape[:2] or stride < 1:
        raise ValueError("Depth and RGB sizes must match; stride must be positive")
    h,w = depth.shape
    y,x = np.mgrid[:h:stride,:w:stride]
    d = depth[y,x].astype(float)
    rays = np.stack((x,y,np.ones_like(x)),axis=-1) @ np.linalg.inv(K).T
    p = (rays*d[...,None]) @ T[:3,:3].T + T[:3,3]
    ok = np.isfinite(p).all(axis=-1) & (d > .1) & (np.linalg.norm(p[...,:2],axis=-1)<=radius)
    idx = np.arange(d.size).reshape(d.shape)
    a,b,c,e = idx[:-1,:-1],idx[:-1,1:],idx[1:,:-1],idx[1:,1:]
    f = np.concatenate([np.stack([a,c,b],-1).reshape(-1,3),np.stack([b,c,e],-1).reshape(-1,3)])
    flat = p.reshape(-1,3)
    f = f[ok.ravel()[f].all(axis=1)]
    q = flat[f]
    edges = np.linalg.norm(q-np.roll(q,1,axis=1),axis=2)
    z = d.ravel()[f]
    f = f[(edges.max(axis=1)<.35)&(np.ptp(z,axis=1)<.12+.06*z.min(axis=1))]
    used, inverse = np.unique(f,return_inverse=True)
    return flat[used], inverse.reshape(-1,3), rgb[y,x].reshape(-1,3)[used]/255.

def demo_views(n):
    # Synthetic ray-cast ground and boxes, not real camera data.
    h,w=360,640
    K=np.array([[260.,0,w/2],[0,260.,h/2],[0,0,1.]])
    y,x=np.mgrid[:h,:w]
    rays=np.stack((x,y,np.ones_like(x)),-1)@np.linalg.inv(K).T
    boxes=[(np.array([2.0,-1.5,0]),np.array([3.1,1.3,1.5]),[50,115,190]),
           (np.array([-3.,2.8,0]),np.array([3.,3.1,1.8]),[180,155,120]),
           (np.array([-2.8,-2.8,0]),np.array([-2.3,-2.3,1.2]),[210,100,50]),
           (np.array([-3.4,-1.5,0]),np.array([-3.1,1.5,.18]),[190,190,180])]
    for i in range(n):
        a=2*np.pi*i/n
        forward=np.array([np.sin(a),np.cos(a),-.23]);forward/=np.linalg.norm(forward)
        right=np.array([np.cos(a),-np.sin(a),0.])
        down=np.cross(forward,right)
        T=np.eye(4);T[:3,:3]=np.column_stack([right,down,forward]);T[:3,3]=[.95*np.sin(a),2.05*np.cos(a),1.15]
        o=T[:3,3]; v=rays@T[:3,:3].T
        with np.errstate(divide='ignore',invalid='ignore'):
            d=np.where(v[...,2]<-1e-8,-o[2]/v[...,2],np.inf)
            rgb=np.full((h,w,3),115,dtype=np.uint8)
            for lo,hi,color in boxes:
                t1=(lo-o)/v;t2=(hi-o)/v
                near=np.minimum(t1,t2).max(axis=-1);far=np.maximum(t1,t2).min(axis=-1)
                hit=(near>0)&(far>=near)&(near<d)
                d[hit]=near[hit];rgb[hit]=color
        yield rgb,d,K,T

def real_views(manifest, device):
    import cv2
    spec=json.loads(manifest.read_text())
    estimator=None
    for cam in spec["cameras"]:
        rgb=cv2.imread(str(manifest.parent/cam["image"]))
        if rgb is None: raise ValueError("Cannot read "+cam["image"])
        rgb=cv2.cvtColor(rgb,cv2.COLOR_BGR2RGB)
        if cam.get("depth"):
            d=np.load(manifest.parent/cam["depth"])
        else:
            if estimator is None:
                from depth.estimator import DepthEstimator
                estimator=DepthEstimator(device=device)
            d,_=estimator.estimate_depth(rgb)
        K=np.asarray(cam["K"],float);T=np.asarray(cam["T_vehicle_camera"],float)
        if K.shape!=(3,3) or T.shape!=(4,4) or not np.isfinite(K).all() or not np.isfinite(T).all() or not np.allclose(T[3],[0,0,0,1]) or not np.allclose(T[:3,:3].T@T[:3,:3],np.eye(3),atol=1e-3) or np.linalg.det(T[:3,:3])<0:
            raise ValueError("Invalid calibration")
        yield rgb,d,K,T

def main():
    p=argparse.ArgumentParser(description=__doc__)
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument("--demo",action="store_true");g.add_argument("--manifest",type=Path)
    p.add_argument("--cameras",type=int,default=8);p.add_argument("--radius",type=float,default=5)
    p.add_argument("--stride",type=int,default=3);p.add_argument("--device",default="cpu")
    p.add_argument("--output",type=Path,default=Path("surround_lab.ply"))
    p.add_argument("--no-view",action="store_true")
    a=p.parse_args()
    if a.cameras<1 or a.radius<=0 or a.stride<1:p.error("positive cameras, radius, stride required")
    import open3d as o3d
    mesh=o3d.geometry.TriangleMesh()
    for i,(rgb,d,K,T) in enumerate(demo_views(a.cameras) if a.demo else real_views(a.manifest,a.device)):
        v,f,c=surface(rgb,d,K,T,a.radius,a.stride)
        print(f"Camera {i+1}: {len(f)} visible triangles")
        m=o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(v),o3d.utility.Vector3iVector(f.astype(np.int32)))
        m.vertex_colors=o3d.utility.Vector3dVector(c);mesh+=m
    if not len(mesh.triangles):raise RuntimeError("No valid surface triangles")
    mesh.compute_vertex_normals()
    if not o3d.io.write_triangle_mesh(str(a.output),mesh):raise RuntimeError("Export failed")
    print("Saved",a.output,"|", "synthetic demo" if a.demo else "experimental; depth may be inaccurate")
    car=o3d.geometry.TriangleMesh.create_box(1.8,4.3,1.4)
    car.translate([-0.9,-2.15,0]);car.paint_uniform_color([.25,.3,.35]);car.compute_vertex_normals()
    if not a.no_view:
        o3d.visualization.draw_geometries([mesh,car],window_name="CLEAR360 | experimental surround",lookat=[0,0,0],front=[.5,-.7,.8],up=[0,0,1],zoom=.65,mesh_show_back_face=True)
if __name__=="__main__":main()
