FROM python:3.13.9-slim
WORKDIR study
COPY pyproject.toml .
COPY code code
COPY protocol protocol
RUN pip install --no-cache-dir .
CMD ["python", "-m", "roundhistory.study", "--help"]
