# CLEAR360 photographic surround viewer

From the repository root, run `python -m avm.render`. The first run downloads the four sample camera PNGs and a SHA-256-pinned Three.js r128 build. The generated HTML embeds the vehicle, texture and renderer and can be opened offline. On an existing desktop install, Mode 1 → Close Views → Open 3D surround demo launches the same path. Orbit by dragging, zoom by scrolling, or select a viewpoint.

For a separate lightweight environment, install numpy, opencv-python-headless and trimesh. For the optional simulator also install embreex and scipy. Run:

```sh
python avm/simulate.py --cameras 8 --out parking-inputs
python -m avm.render --rig parking-inputs/rig.json
```

## Real camera inputs

Select **Open calibrated camera set** in Mode 1 or pass the path to the rig JSON with `--rig`. Keep the images beside the manifest. Use sample.json as a schema example. The cameras array may contain any number of calibrated cameras. Each record specifies the image file, calibration resolution [width,height], intrinsics [fx,fy,cx,cy] in pixels and a 3x4 world-to-camera transformation. Use metres, +X vehicle right, +Y forward and +Z up. Optical coordinates are X right, Y down and Z forward. Supply undistorted images for pinhole cameras or original OpenCV fisheye images with the four polynomial coefficients. Match exposure times and capture at the same instant. Images from another installation require its calibration.

## Rendering and validation

The CPU projects an approximately 20 by 24 metre curved textured surface into each source camera once per still set. The central zone is planar for road detail. The outer zone rises to approximate background surfaces. Lens-aware sampling, incidence and boundary weighting, outward-sector masking and limited overlap brightness equalization produce one texture. WebGL renders that texture and the existing vertex-coloured Creta mesh while orbiting. Gray indicates missing projection coverage. The display has no metric clearance overlay.

The real demo uses Zhao Liang’s calibration matrices and ground homographies. Sample scale is approximate (110 pixels per model metre); no physical scale reference was validated. The source and license are https://github.com/neozhaoliang/surround-view-system-introduction and SAMPLE-LICENSE. Three.js licensing is in THREE-LICENSE.

The simulator ray traces cameras mounted around the perimeter of the existing textured parking courtyard scenario. It exports ordinary camera JPEGs and a calibration manifest. Its reference image and numerical comparison are generated separately. The display process reads only rig data, JPEGs and the ego vehicle. The default simulated layout uses eight cameras with 45-degree yaw spacing, 115-degree horizontal rectilinear field of view, 32-degree downward pitch and 0.95-metre height. The four- and six-camera cases use the same optics and evenly spaced yaw. These are comparison layouts, not measured mounting locations. Ideal ground visibility counts omit occlusion by other objects. The near-ground colour error includes seam, occlusion and sampling effects and does not assess metric depth.

The bowl and blend design follows Texas Instruments’ automotive surround-view description (https://www.ti.com/lit/wp/spry270a/spry270a.pdf). Projecting all pixels onto a road plane stretches tall objects; a curved periphery helps background appearance but cannot locate individual pillars. Correcting their position needs measured depth or synchronized stereo with sufficient overlap, confidence and occlusion handling. That is an outstanding part of the driver experience. Offline projection and interactive display timing must be evaluated separately for live deployment.

### Downward parking cameras

To reproduce the camera coverage comparison, render the same courtyard twice:

```sh
python avm/simulate.py --road-rig --cameras 6 --out road-only
python avm/simulate.py --road-rig --cameras 6 --down-cameras --out road-and-down
python -m avm.render --rig road-and-down/rig.json
```

The simulated road cameras are level at 1.55 m with a 70° horizontal field of view. Four supplementary 145° horizontal rectilinear cameras point 63° downward at the front and rear face centres (0.82 m high) and side face midpoints (0.98 m high). Each exports an image and calibration through the same pipeline as the outward cameras. The side locations assume clear lines of sight along the exterior. For a real vehicle, calibrate actual lens distortion and check bodywork occlusion. A road-only recording contains no matching downward frames.

### Reuse the same viewer with new photos

Run `python -m avm.photo_app` once to create CLEAR360-Studio.html. Keep the file and reopen it offline. The four-camera sample calibration is included. For another rig choose Change calibration and select that installation's rig.json. Choose a photo set, assign unmatched filenames to their camera slots, then select Generate surround view. New photo set retains calibration and clears the previous images. The app remembers the rig across launches when local browser storage is available. Photos and rendered views stay in the page and are released when replaced or closed.
