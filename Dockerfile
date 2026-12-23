FROM python:3.12-slim

WORKDIR /app

# Minimal system libs for OpenCV
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md ./
COPY part1_lip_reader ./part1_lip_reader
COPY chrome_extension ./chrome_extension

RUN pip install --no-cache-dir -e ".[server,gemini,openai]"

RUN mkdir -p /app/data

ENV DATA_DIR=/app/data
ENV LIPREAD_STT_BACKEND=gemini
ENV LIPREAD_BACKEND=gemini
ENV SESSION_IDLE_MINUTES=30
ENV PORT=8080

EXPOSE 8080

CMD ["sh", "-c", "lipread serve --host 0.0.0.0 --port ${PORT:-8080}"]
