FROM mcs-jax:record
RUN pip install --disable-pip-version-check --no-cache-dir --only-binary=:all: mapbox-vector-tile==2.2.0
ENTRYPOINT ["python", "/code/build.py"]
