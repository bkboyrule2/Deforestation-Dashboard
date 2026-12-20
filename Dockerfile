FROM python:3.12-slim

WORKDIR /app

# Install CPU-only PyTorch wheels first to keep image compact on CPU Spaces
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Ensure writable checkpoint/cache directories for non-root HF Spaces user
RUN mkdir -p /app/checkpoints && chmod -R 777 /app/checkpoints

ENV HOME=/tmp \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

EXPOSE 7860

CMD ["streamlit", "run", "src/app_bitemporal.py", "--server.port=7860", "--server.address=0.0.0.0"]
