FROM python:3.12-slim

# Install git so ingest.py can clone public GitHub repositories
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    && rm -rf /var/lib/apt/lists/*

# Hugging Face Spaces runs containers as non-root UID 1000
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH

WORKDIR $HOME/app

# Install Python dependencies first for faster rebuilds
COPY --chown=user:user requirements.txt $HOME/app/
RUN pip install --no-cache-dir --upgrade -r requirements.txt

# Copy app source files with user permissions
COPY --chown=user:user . $HOME/app

# Writable folders for cloned repos & cached FastEmbed model
RUN mkdir -p $HOME/app/repos $HOME/app/data

EXPOSE 7860

CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "7860"]
