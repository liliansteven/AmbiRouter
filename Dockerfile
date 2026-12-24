# Router service image. LLMs are served by Ollama (separate container / host); artifacts mounted at runtime.
FROM python:3.12-slim
WORKDIR /app
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir sentence-transformers faiss-cpu networkx pandas numpy scikit-learn \
        tiktoken requests pyyaml fastapi uvicorn
COPY src/ src/
COPY configs/ configs/
ENV PYTHONPATH=/app/src
EXPOSE 8000
# docker run -v $PWD/artifacts:/app/artifacts -e OLLAMA=http://host.docker.internal:11434 -p 8000:8000 ambirouter
CMD ["uvicorn", "ambirouter.service:app", "--host", "0.0.0.0", "--port", "8000", "--app-dir", "src"]
