# Demo environment for the CS 6301.002 project "OnsetGate".
#   docker build -t onsetgate .
#   docker run --rm -v "$PWD/out:/project/demo/out" onsetgate                 # the 8-step demo
#   docker run --rm -v "$PWD/results:/project/results" onsetgate \
#          scripts/reproduce_results.sh E24 E29                                # selected experiments
FROM python:3.11-slim

RUN apt-get update \
 && apt-get install -y --no-install-recommends fonts-dejavu-core \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /project
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY sim/ sim/
COPY demo/ demo/
COPY scripts/ scripts/
COPY results/reference/ results/reference/
RUN chmod +x scripts/*.sh

ENV LRFHSS_CODEBOOK=driver MPLBACKEND=Agg PYTHONUNBUFFERED=1
CMD ["scripts/run_demo.sh"]
