FROM python:3.12-slim
WORKDIR /app
COPY . /app
EXPOSE 8000
# No dependencies to install: standard library only.
# Pass DEEPSEEK_API_KEY at runtime via -e if desired; never bake it into the image.
CMD ["python3", "-m", "enterprise_rag_pro", "serve", "--host", "0.0.0.0", "--port", "8000"]
