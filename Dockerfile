FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 HOME=/tmp
WORKDIR /app
COPY requirements.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt
COPY explainmed/ explainmed/
COPY data/example/ data/example/
COPY scripts/container_dashboard.py scripts/dashboard_smoke.py scripts/
USER 10001:10001
EXPOSE 8765
HEALTHCHECK --interval=10s --timeout=5s --start-period=20s --retries=3 \
  CMD ["python", "scripts/dashboard_smoke.py", "--health-only"]
CMD ["python", "scripts/container_dashboard.py"]
