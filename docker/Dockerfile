# hash:sha256:ba3bc6dd94b4735a26bc21d68601e5e296e160837bea39621492b162c598e929
FROM registry.codeocean.com/codeocean/ubuntu:18.04

ARG DEBIAN_FRONTEND=noninteractive

# install some important stuff
# ---
RUN apt-get update && apt-get install -y apt-transport-https
RUN apt-get install -y -qq curl git
RUN apt-get install -y software-properties-common
RUN apt-get update
RUN add-apt-repository universe
RUN apt update
RUN apt install -y git
RUN apt install -y vim
RUN apt install -y -qq python2.7 python-pip
RUN apt-get install -y --no-install-recommends python-tk python3-tk libglu1-mesa-dev libgl1-mesa-dev libosmesa6-dev xvfb ffmpeg patchelf libglfw3 libglfw3-dev zlib1g zlib1g-dev swig
RUN apt-get update && apt-get -y install cmake protobuf-compiler


# Miniconda
# ---
ENV PATH="/root/miniconda3/bin:${PATH}"
ARG PATH="/root/miniconda3/bin:${PATH}"

RUN apt-get install -y wget && rm -rf /var/lib/apt/lists/*

RUN wget \
    https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh \
    && mkdir /root/.conda \
    && bash Miniconda3-latest-Linux-x86_64.sh -b \
    && rm -f Miniconda3-latest-Linux-x86_64.sh
RUN conda --version

# Create ATARI environment
# ---
COPY atari.yml .
RUN conda env create -f atari.yml
