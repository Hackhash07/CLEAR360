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
    # Preserve the immediate road plane, then rise smoothly toward the periphery.
    distance = np.hypot(np.maximum(abs(x)-.9, 0), np.maximum(abs(y)-2.15, 0))
    return np.minimum(4.5, .13 * np.maximum(distance-2.8, 0)**2)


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
    z = surface(x,y)
    total = np.zeros(x.shape + (3,), 'f')
    weights = np.zeros_like(x)
    # Keep the most central observation for overlap areas where averaging would
    # superimpose incompatible edges from upright objects at different depths.
    strongest = np.zeros_like(x)
    preferred = np.zeros(x.shape + (3,), np.uint8)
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
        better = weight > strongest
        preferred[better] = np.clip(color[better], 0, 255).astype(np.uint8)
        np.maximum(weight, strongest, out=strongest)
        total += color*weight[:,:,None]
        weights += weight
    rgb = np.clip(total/np.maximum(weights[:,:,None],1e-8),0,255).astype('uint8')
    # Use a smooth transition so small exposure differences keep the original blend.
    # Work in strips to bound temporary memory on integrated-memory machines.
    for start in range(0, len(rgb), 96):
        block = rgb[start:start+96]
        best = preferred[start:start+96].astype('f')
        difference = np.max(np.abs(best - block), axis=2)
        mix = np.clip((difference - 12) / 32, 0, 1)[:, :, None]
        block[:] = np.rint(block + mix * (best - block)).astype(np.uint8)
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
    for camera in rig["cameras"]:
        original = cv2.imread(str(folder / camera["file"]))
        height, width = original.shape[:2]
        scale = min(1, 960 / max(height, width))
        preview = cv2.resize(original, (max(1, round(width*scale)), max(1, round(height*scale))), interpolation=cv2.INTER_AREA)
        encoded = cv2.imencode(".jpg", preview, [cv2.IMWRITE_JPEG_QUALITY, 88])[1]
        matrix = np.asarray(camera["world_to_camera"])
        center = -np.linalg.solve(matrix[:, :3], matrix[:, 3])
        scene["cameras"].append({**camera, "center": center.tolist(), "jpeg": base64.b64encode(encoded).decode()})
    html=(HERE/'orbit.html').read_text().replace('/* THREE */',three.read_text()).replace('/* DATA */',json.dumps(scene).replace('<','\\u003c'))
    licenses = (HERE/'SAMPLE-LICENSE').read_text() + '\n' + (HERE/'THREE-LICENSE').read_text()
    args.output.write_text(html + '<!--\n' + licenses + '\n-->')
    print(args.output.resolve())
    if not args.no_open:
        webbrowser.open(args.output.resolve().as_uri())


if __name__=='__main__':
    main()
