FROM ubuntu:22.04

RUN apt-get update && \
    apt-get install -y --no-install-recommends ca-certificates curl python3 python3-pip && \
    rm -rf /var/lib/apt/lists/*

ENV OLLAMA_VERSION=v0.5.7
RUN curl -fsSL "https://github.com/ollama/ollama/releases/download/${OLLAMA_VERSION}/ollama-linux-amd64.tgz" -o /tmp/ollama.tgz \
 && tar -C /usr -xzf /tmp/ollama.tgz \
 && rm /tmp/ollama.tgz \
 && /usr/bin/ollama --version

RUN pip3 install --no-cache-dir streamlit==1.39.0 requests>=2.31.0

WORKDIR /app
COPY app.py /app/app.py

ENV HOME=/tmp
ENV OLLAMA_MODELS=/tmp/.ollama
ENV OLLAMA_HOST=127.0.0.1:11434
ENV OLLAMA_ORIGINS="*"
ENV OLLAMA_BASE_URL=http://127.0.0.1:11434
ENV MODEL_TO_PULL=deepseek-r1:1.5b

CMD sh -c '\
  mkdir -p "$OLLAMA_MODELS"; \
  /usr/bin/ollama serve & \
  echo "⏳ Waiting for Ollama API..." && \
  for i in $(seq 1 90); do \
    curl -fsS http://127.0.0.1:11434/api/version && break || sleep 1; \
  done; \
  echo "✅ Ollama API is ready"; \
  /usr/bin/ollama pull "$MODEL_TO_PULL" || true; \
  echo "✅ Model pulled: $MODEL_TO_PULL"; \
  exec streamlit run /app/app.py --server.port=${PORT:-7860} --server.address=0.0.0.0 \
'
