"""Minimal setup for editable installs (pip install -e .)"""
from setuptools import find_packages, setup

setup(
    name="tep-fault-detection",
    version="1.0.0",
    description="Deep learning for Tennessee Eastman Process fault detection",
    packages=find_packages(),
    python_requires=">=3.9",
)
