# Kubric Objects

The data files for each object have been downloaded from:
`https://storage.googleapis.com/kubric-public/assets/KuBasic/<object_name>.tar.gz`.

The physical simulations are computed with `collision_geometry.obj` files, which are
simplified / coarser meshes compared to the `visual_geometry.obj`, used to generate the
MP4 videos of each dataset sample.

The benchmark uses the base masses from the KuBasic asset metadata and the centers of mass from the URDF inertial origins, listed in `inertial.json`.
