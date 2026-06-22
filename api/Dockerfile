# Build:  docker build -t mlops-api api/
# Run:    docker run -p 8080:8080 mlops-api

FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY main.py .

EXPOSE 8080

CMD ["fastapi", "run", "main.py", "--port", "8080"]
