FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
# CPU-only torch for sentence-transformers: the default Linux wheel pulls ~3 GB of CUDA libraries.
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
EXPOSE 5000
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "5000"]