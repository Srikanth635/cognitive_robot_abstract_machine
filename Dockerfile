# syntax=docker/dockerfile:1
# All of CRAM with ROS 2 and every package of this repository, kr_systems included.
#
#   docker build -t cram .
#   docker run -it cram
#
# The image of .github/docker is the one of the CI: it holds the ROS workspace but none of
# the packages. This one builds the same workspace with the same scripts and adds them.

# ROS 2 Jazzy runs on Ubuntu 24.04, whose Python is the 3.12 that CRAM requires.
ARG FROM_IMAGE=ros:jazzy
FROM $FROM_IMAGE

SHELL ["/bin/bash", "-c"]

# %% ROS workspace: robots, kitchens and messages
# The paths are those that .github/docker/entrypoint.sh sources.
ENV OVERLAY_WS=/opt/ros/overlay_ws
COPY .github/docker/setup_ros_workspace.sh .github/docker/setup_workspace.py /tmp/
RUN bash /tmp/setup_ros_workspace.sh \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

# %% Python environment
WORKDIR /opt/ros
RUN python3 -m venv cram-env --system-site-packages \
    && cram-env/bin/pip install --no-cache-dir uv

# %% CRAM
# The CPU build of PyTorch, which spares gigabytes of GPU libraries. For a GPU, build with
#   --build-arg PYTORCH_INDEX=https://pypi.org/simple
ARG PYTORCH_INDEX=https://download.pytorch.org/whl/cpu
WORKDIR /opt/ros/cognitive_robot_abstract_machine
COPY . .
RUN --mount=type=cache,target=/opt/ros/.uv_cache \
    source $OVERLAY_WS/install/setup.bash \
    && source /opt/ros/cram-env/bin/activate \
    && export UV_INDEX=$PYTORCH_INDEX UV_INDEX_STRATEGY=unsafe-best-match UV_LINK_MODE=copy \
    && bash scripts/install_dependencies.sh default \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

# The database interfaces are generated and not part of the repository.
RUN source $OVERLAY_WS/install/setup.bash \
    && source /opt/ros/cram-env/bin/activate \
    && python scripts/regenerate_all_orm.py

# %% start
COPY .github/docker/entrypoint.sh /entrypoint.sh
ENTRYPOINT ["bash", "/entrypoint.sh"]
CMD ["bash"]
