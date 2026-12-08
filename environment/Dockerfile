# hash:sha256:ee60588091fbad96476b285d35b8a97f55c8280d10472a1eda0dd883a656a820
ARG REGISTRY_HOST
FROM $REGISTRY_HOST/codeocean/mambaforge3:24.5.0-0-python3.12.4-ubuntu22.04

ARG DEBIAN_FRONTEND=noninteractive
ARG GIT_ASKPASS
COPY git-ask-pass /

RUN conda install -y \
        jupyterlab==4.6.4 \
    && conda clean -ya

RUN pip install -U --no-cache-dir \
    aind-data-access-api==1.10.0 \
    boto3==1.43.106 \
    s3fs==2026.9.0 \
    scikit-optimize==0.10.2 \
    spikeinterface[full]==0.105.4
