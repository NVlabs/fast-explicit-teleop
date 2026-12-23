# Headless check of the assistance algorithms of
# "Fast Explicit-Input Assistance for Teleoperation in Clutter" (IROS 2024).
#
# Isaac Sim is NOT installed: the authors' suggestion code runs unmodified on
# usd-core, trimesh and NVIDIA Warp, with small stand-ins for the simulator
# (docker/demo/isaac_stubs.py). There is no robot, no camera view, no SpaceMouse.
#
#   docker build -t fast-explicit-teleop:demo .
#   docker run --rm fast-explicit-teleop:demo              # CPU
#   docker run --rm --gpus all fast-explicit-teleop:demo   # CPU and GPU (Fig. 7)
FROM python:3.9-slim-bookworm

# Warp 0.x compiles its CPU kernels with the host compiler; OpenSCAD is the
# README's dependency for trimesh booleans and is not used by the code run here.
RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates curl g++ \
 && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir --retries 10 --timeout 60 \
    numpy==1.23.5 scipy==1.10.1 numpy-quaternion==2022.4.3 trimesh==3.23.5 networkx==2.8.8 \
    usd-core==22.11 warp-lang==0.6.1 matplotlib==3.6.3 h5py==3.8.0 mujoco==2.3.7

# NVIDIA's decision framework (Apache-2.0), one file of the public Isaac Sim source,
# downloaded here and not copied into the repository
RUN mkdir -p /opt/isaacsim_df \
 && curl -fsSL --retry 8 --retry-all-errors -o /opt/isaacsim_df/df.py \
    https://raw.githubusercontent.com/isaac-sim/IsaacSim/v5.0.0/source/extensions/isaacsim.cortex.framework/isaacsim/cortex/framework/df.py \
 && echo "8ae0dad74864ef45085fa744641dd715e81b9ae7dbae922a52f2b876d18be871  /opt/isaacsim_df/df.py" | sha256sum -c -

COPY srl /opt/fast-explicit-teleop/srl
COPY data /opt/fast-explicit-teleop/data
COPY docker/demo /opt/demo

RUN useradd --create-home teleop
USER teleop
WORKDIR /home/teleop
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
CMD ["python", "/opt/demo/demo.py"]
