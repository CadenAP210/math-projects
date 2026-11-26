# Elevation source

`terrain.npz` is built by `scripts/prepare_data.py` from nine zoom-13 tiles of the AWS Terrain Tiles dataset
(Terrarium encoding, height = R × 256 + G + B / 256 − 32768 metres), read from
<https://s3.amazonaws.com/elevation-tiles-prod/terrarium/>. The script crops 512 × 512 pixels centred on the
summit of Mount St. Helens (46.1912° N, 122.1944° W) and averages them down to 256 × 256.

- Terrain Tiles are produced by Mapzen/Tilezen and hosted on the Registry of Open Data on AWS.
- In this area the data comes from the USGS 3D Elevation Program (3DEP), which is in the public domain.
