FROM python:3.12-slim
WORKDIR /app

# WITH_ML=1 also installs sentence-transformers (CPU PyTorch) for real embeddings.
ARG WITH_ML=0
COPY requirements.txt requirements-ml.txt ./
RUN pip install --no-cache-dir -r requirements.txt \
 && if [ "$WITH_ML" = "1" ]; then pip install --no-cache-dir -r requirements-ml.txt; fi

COPY llmgw ./llmgw
COPY config.docker.yaml ./config.docker.yaml
ENV LLMGW_CONFIG=/app/config.docker.yaml PYTHONUNBUFFERED=1
