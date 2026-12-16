# Container image for the FluWatch ASEAN dashboard (reproducible deployment).
# Build:  docker build -t fluwatch-asean .
# Run:    docker run -p 8501:8501 fluwatch-asean   then open http://localhost:8501
FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app.py .
COPY data/raw ./data/raw
EXPOSE 8501
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
