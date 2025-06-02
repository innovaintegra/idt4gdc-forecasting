FROM quay.io/jupyter/pytorch-notebook:cuda12-python-3.11.8

COPY requirements.txt /tmp/
RUN pip install --no-cache-dir -r /tmp/requirements.txt