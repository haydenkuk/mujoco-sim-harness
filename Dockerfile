FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MUJOCO_GL=osmesa \
    MUJOCO_MODEL_PATH=/app/models/boston_dynamics_spot/scene.xml \
    RECORD_VIDEO=1


RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    libosmesa6-dev \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*


WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

RUN git clone --depth 1 --filter=blob:none --sparse https://github.com/google-deepmind/mujoco_menagerie /tmp/menagerie && \
    cd /tmp/menagerie && \
    git sparse-checkout set boston_dynamics_spot unitree_go2 && \
    mkdir -p /app/models && \
    cp -r boston_dynamics_spot unitree_go2 /app/models/ && \
    rm -rf /tmp/menagerie

COPY pyproject.toml .
COPY src/ ./src/
COPY tests/ ./tests/

RUN pip install --no-cache-dir -e .

RUN mkdir -p /app/baselines /app/artifacts

CMD ["pytest"]