#!/bin/bash
set -e

# Start nginx
service nginx start

# Start Python inference server
cd /app/python
python inference.py
