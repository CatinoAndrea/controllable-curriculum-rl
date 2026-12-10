FROM nvcr.io/nvidia/jax:23.10-py3
WORKDIR /repo
COPY requirements.txt /opt/curriculum-rl/requirements.txt
# Prevent dependency resolution from replacing NVIDIA's bundled JAX/Jaxlib.
RUN python -c "from importlib.metadata import version; print('jax=='+version('jax')); print('jaxlib=='+version('jaxlib'))" > /tmp/jax-constraints.txt \
    && python -m pip install --no-cache-dir -c /tmp/jax-constraints.txt -r /opt/curriculum-rl/requirements.txt \
    && python -c "from importlib.metadata import version; from pathlib import Path; assert Path('/tmp/jax-constraints.txt').read_text().splitlines() == ['jax=='+version('jax'), 'jaxlib=='+version('jaxlib')]" \
    && rm /tmp/jax-constraints.txt
ENV PYTHONDONTWRITEBYTECODE=1 \
    XLA_PYTHON_CLIENT_PREALLOCATE=false \
    WANDB_MODE=disabled \
    MPLBACKEND=Agg \
    PYTHONPATH=/repo:/repo/vendor \
    CURRICULUM_WORK_DIR=/work
CMD ["bash"]
