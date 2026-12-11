FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt requirements-image.txt ./
RUN pip install --no-cache-dir -r requirements.txt \
 && pip install --no-cache-dir -r requirements-image.txt --index-url https://download.pytorch.org/whl/cpu
COPY . .
# Train the tabular model at build time so the image is self-contained (takes ~seconds).
RUN python -m ml.train_tabular
EXPOSE 8000 8501
