FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8765

COPY shop_assistant ./shop_assistant
COPY 验收 ./验收

EXPOSE 8765

CMD ["sh", "-c", "python3 -B -m shop_assistant.web --host 0.0.0.0 --port ${PORT:-8765}"]
