from setuptools import setup, find_namespace_packages, find_packages

setup(
    name="lia",
    version="0.1.0",
    packages=find_packages(),#find_namespace_packages(include=["src", "src.*"]),
    python_requires=">=3.8",
)
