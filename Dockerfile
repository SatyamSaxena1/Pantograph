FROM python:3.9-slim

# Set the working directory
WORKDIR /app

# Copy the requirements file
COPY requirements.txt .

# Install dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy the source code
COPY src/ ./src/

# Copy scripts
COPY scripts/ ./scripts/

# Set the entry point for the application
CMD ["python", "src/main.py"]