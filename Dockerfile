FROM python:3.12-slim-bookworm@sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HOME=/tmp XLA_PYTHON_CLIENT_PREALLOCATE=false
WORKDIR /work
COPY docker/requirements-*.lock /opt/mcs/
ARG BACKEND=cpu
RUN --mount=type=cache,target=/root/.cache/pip \
    python -m pip install --only-binary=:all: -r /opt/mcs/requirements-${BACKEND}.lock \
    && python -m pip check && JAX_PLATFORMS=cpu python -c "import jax, optax; print(jax.devices())"
CMD ["python", "-m", "mcs", "--help"]
