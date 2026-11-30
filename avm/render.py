"""Render a vehicle-centric photographic AVM. World axes: right, forward, up."""
import argparse
import base64
import hashlib
import json
import tempfile
import urllib.request
import webbrowser
from pathlib import Path

import cv2
import numpy as np
import trimesh

HERE = Path(__file__).resolve().parent
VIEWER = HERE.parent / "viewer"
CACHE = Path.home() / ".cache" / "clear360-avm"
THREE_SHA = "9274bbcec8d96168626c732b5d31c775aa8cfb7eaa0599bec0c175908a2c1ce2"


def download(url, target, digest=None):
    if target.exists() and (not digest or hashlib.sha256(target.read_bytes()).hexdigest() == digest):
        return
    target.parent.mkdir(exist_ok=True, parents=True)
    with urllib.request.urlopen(url, timeout=40) as response:
        data = response.read()
    if digest and hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("Unexpected renderer download")
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as tmp:
        tmp.write(data)
    Path(tmp.name).replace(target)


def sample():
    for cam in json.loads((HERE / "sample.json").read_text())["cameras"]:
        name = cam["file"]
        download("https://raw.githubusercontent.com/neozhaoliang/surround-view-system-introduction/master/images/" + name, CACHE / name)
    return HERE / "sample.json", CACHE


def surface(x, y):
    # Keep the first five metres outside the footprint planar. A quarter
    # circle joins the road tangentially to the upright background surface.
    cx, cy = np.clip(x, -.9, .9), np.clip(y, -2.15, 2.15)
    dx, dy = x-cx, y-cy
    distance = np.hypot(dx, dy)
    excess = np.maximum(distance-5., 0.)
    angle = np.minimum(excess, np.pi/2)
    radius = np.minimum(distance, 5.) + np.sin(angle)
    scale = radius / np.maximum(distance, 1e-8)
    height = 1. - np.cos(angle) + 2.5 * np.maximum(excess-np.pi/2, 0.)
    return cx+dx*scale, cy+dy*scale, height


def project(x, y, z, cam):
    matrix = np.asarray(cam["world_to_camera"])
    a,b,c = [row[0]*x + row[1]*y + row[2]*z + row[3] for row in matrix]
    radius = np.hypot(a,b)
    angle = np.arctan2(radius,c)
    fx,fy,cx,cy = cam["intrinsics"]
    if cam["model"] == "fisheye":
        k1,k2,k3,k4 = cam["distortion"]
        t = angle**2
        scale = angle*(1+t*(k1+t*(k2+t*(k3+t*k4)))) / np.maximum(radius,1e-8)
    elif cam["model"] == "pinhole":
        scale = 1/np.maximum(c,1e-8)
    else:
        raise ValueError("Expected fisheye or rectified pinhole")
    return (fx*a*scale+cx).astype('f'), (fy*b*scale+cy).astype('f'), angle


def bake(rig, folder, width=1200):
    x,y = np.meshgrid(np.linspace(-10,10,width,dtype='f'), np.linspace(12,-12,round(width*1.2),dtype='f'))
    x, y, z = surface(x,y)
    total = np.zeros(x.shape + (3,), 'f')
    weights = np.zeros_like(x)
    for cam in rig["cameras"]:
        image = cv2.imread(str(folder / cam["file"]))
        if image is None or list(image.shape[1::-1]) != cam["size"]:
            raise ValueError(f"Missing image or calibration size mismatch: {cam['file']}")
        u,v,theta = project(x,y,z,cam)
        h,w = image.shape[:2]
        margin = np.minimum.reduce([u,v,w-1-u,h-1-v])
        weight = np.clip(margin/24,0,1)*np.maximum(np.cos(theta),0)**4
        # Exclude rays crossing the vehicle footprint before reaching the surface.
        center = -np.linalg.solve(np.asarray(cam['world_to_camera'])[:,:3],np.asarray(cam['world_to_camera'])[:,3])
        outward = np.array([center[0]/.9, center[1]/2.15])
        axis = np.argmax(abs(outward))
        coordinate = (x,y)[axis]
        weight *= (coordinate-center[axis])*np.sign(outward[axis]) >= -.03
        color = cv2.remap(image,u,v,cv2.INTER_LINEAR).astype('f')
        overlap = (weight>.08) & (weights>.08)
        if overlap.sum()>100:
            old = total[overlap]/weights[overlap,None]
            gain = np.clip(np.mean(old)/max(np.mean(color[overlap]),1),.85,1.18)
            color *= gain
        total += color*weight[:,:,None]
        weights += weight
    rgb = np.clip(total/np.maximum(weights[:,:,None],1e-8),0,255).astype('uint8')
    rgb[weights<1e-5] = [47,43,39]
    return rgb


def packed(a, dtype):
    return base64.b64encode(np.asarray(a,dtype=dtype).tobytes()).decode()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--rig', type=Path, help="JSON calibration alongside camera images")
    parser.add_argument('--output',type=Path,default=Path('avm-preview.html'))
    parser.add_argument('--no-open',action='store_true')
    args=parser.parse_args()
    path,folder=(args.rig,args.rig.parent) if args.rig else sample()
    rig=json.loads(path.read_text())
    atlas=bake(rig,folder)
    model=trimesh.load(VIEWER/'creta_2022_white.ply',process=False)
    three=CACHE/'three-128.js'
    download('https://cdn.jsdelivr.net/npm/three@0.128.0/build/three.min.js',three,THREE_SHA)
    scene=dict(label=rig['label'], positions=packed(model.vertices,'<f4'),indices=packed(model.faces,'<u4'),
               colors=packed(model.visual.vertex_colors[:,:3],'u1'),
               atlas=base64.b64encode(cv2.imencode('.jpg',atlas,[cv2.IMWRITE_JPEG_QUALITY,94])[1]).decode())
    scene["cameras"] = []
    for cam in rig["cameras"]:
        matrix = np.asarray(cam["world_to_camera"])
        inverse = np.linalg.inv(matrix[:, :3])
        image = cv2.imread(str(folder / cam["file"]))
        scale = min(1., 960 / max(image.shape[:2]))
        image = cv2.resize(image, (max(1,round(image.shape[1]*scale)), max(1,round(image.shape[0]*scale))), interpolation=cv2.INTER_AREA)
        jpeg = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, 93])[1]
        scene["cameras"].append({**cam, "inverse": inverse.tolist(),
            "center": (-inverse @ matrix[:, 3]).tolist(), "jpeg": base64.b64encode(jpeg).decode()})
    html=(HERE/'orbit.html').read_text().replace('/* THREE */',three.read_text()).replace('/* DATA */',json.dumps(scene).replace('<','\\u003c'))
    html = html.replace("/* STEREO */", (HERE/'stereo.js').read_text())
    licenses = (HERE/'SAMPLE-LICENSE').read_text() + '\n' + (HERE/'THREE-LICENSE').read_text()
    args.output.write_text(html + '<!--\n' + licenses + '\n-->')
    print(args.output.resolve())
    if not args.no_open:
        webbrowser.open(args.output.resolve().as_uri())


if __name__=='__main__':
    main()
