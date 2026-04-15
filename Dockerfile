# Multi-stage Dockerfile for Depth-Anything-Novus

# Stage 1: Python Backend
FROM python:3.10-slim as python-backend

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
COPY python/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy Python code
COPY python/ ./python/

# Stage 2: Frontend Build
FROM node:18-alpine as frontend-build

WORKDIR /app

# Copy package files
COPY package.json package-lock.json* ./

# Install dependencies
RUN npm ci --only=production

# Copy frontend code
COPY src/ ./src/
COPY public/ ./public/
COPY index.html vite.config.ts tsconfig.json tsconfig.node.json ./
COPY tailwind.config.js postcss.config.js ./

# Build frontend
RUN npm run build

# Stage 3: Production
FROM python:3.10-slim

WORKDIR /app

# Install runtime dependencies
RUN apt-get update && apt-get install -y \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    nginx \
    && rm -rf /var/lib/apt/lists/*

# Copy Python environment
COPY --from=python-backend /usr/local/lib/python3.10/site-packages /usr/local/lib/python3.10/site-packages
COPY --from=python-backend /app/python ./python

# Copy built frontend
COPY --from=frontend-build /app/dist ./frontend

# Copy nginx config
COPY docker/nginx.conf /etc/nginx/sites-available/default

# Expose ports
EXPOSE 8000 80

# Start script
COPY docker/start.sh ./
RUN chmod +x start.sh

CMD ["./start.sh"]
