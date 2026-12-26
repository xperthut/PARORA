#!/bin/bash

set -e

# Run from project root so the Dockerfile can access both protein-viz-agent/ and logo/
cd "$(dirname "$0")"
mkdir -p protein-viz-agent/structures protein-viz-agent/membranes protein-viz-agent/prepared protein-viz-agent/logs protein-viz-agent/projects protein-viz-agent/jobs_docker

docker rm -f $(docker ps -a -q --filter ancestor=parora) 2>/dev/null || true
docker rmi -f parora 2>/dev/null || true
docker build -t parora -f protein-viz-agent/Dockerfile .
# jobs/ records process ids, which mean nothing across the container boundary:
# the container gets its own directory so it never starts or kills a host job.
docker run -p 8501:8501 \
  -e OLLAMA_HOST=http://host.docker.internal:11434 \
  -v "$(pwd)/protein-viz-agent/structures:/app/structures" \
  -v "$(pwd)/protein-viz-agent/membranes:/app/membranes" \
  -v "$(pwd)/protein-viz-agent/prepared:/app/prepared" \
  -v "$(pwd)/protein-viz-agent/logs:/app/logs" \
  -v "$(pwd)/protein-viz-agent/projects:/app/projects" \
  -v "$(pwd)/protein-viz-agent/jobs_docker:/app/jobs" \
  parora
