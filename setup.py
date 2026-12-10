from setuptools import setup, find_packages

setup(
    name="dikmen-spiking-neurons",
    version="1.3.0",
    author="İsmail Can Dikmen",
    author_email="can.dikmen@istinye.edu.tr",
    description="39 spiking neuron models across 8 families for neuromorphic edge computing",
    long_description=open("README.md").read(),
    long_description_content_type="text/markdown",
    url="https://github.com/candikmen/dikmen-spiking-neurons",
    packages=find_packages(),
    python_requires=">=3.8",
    install_requires=[
        "torch>=1.10",
    ],
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: Apache Software License",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Intended Audience :: Science/Research",
    ],
    keywords="spiking neural network, neuromorphic, LIF, hazard function, SNN",
)
