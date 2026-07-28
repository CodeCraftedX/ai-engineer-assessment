FROM python:3.12-slim
WORKDIR /app
# Install the package first (better layer caching); deps come from pyproject.
COPY pyproject.toml ./
COPY src ./src
RUN pip install --no-cache-dir .
# Then the rest (data/, etc.)
COPY . .
EXPOSE 5000
CMD ["python", "-m", "lumen_qa"]
