FROM python:3.11-slim

WORKDIR /app

# Install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy app files
COPY api.py .
COPY data/ ./data/

# Set environment
ENV PORT=12000
ENV API_KEY=ipl2026_predictor_key_abc123xyz789

# Expose port
EXPOSE 12000

# Run the app
CMD ["python", "api.py"]
