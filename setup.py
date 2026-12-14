from pathlib import Path

from setuptools import setup, find_packages

readme = Path(__file__).with_name("README.md").read_text(encoding="utf-8")

with open("requirements.txt") as f:
    install_requires = [line.strip() for line in f if line.strip() and not line.startswith("#")]

setup(
    name="borg-nlp",
    version="0.1.4",
    description="A complete NLP processing pipeline using DeBERTa-v3 and adapters",
    long_description=readme,
    long_description_content_type="text/markdown",
    keywords=[
        "adapters",
        "deberta-v3",
        "deberta-v3-large",
        "dependency-parser",
        "lemma",
        "lemmatization",
        "lemmatizer",
        "multilingual",
        "multilingual-nlp",
        "nlp",
        "nlp-deep-learning",
        "nlp-library",
        "nlp-machine-learning",
        "nlp-parsing",
        "parsing",
        "part-of-speech",
        "part-of-speech-tagger",
        "part-of-speech-tagging",
        "peft",
        "peft-fine-tuning",
    ],
    project_urls={
        "Homepage": "https://github.com/racai-ai/borg-nlp",
        "Source": "https://github.com/racai-ai/borg-nlp",
        "Issues": "https://github.com/racai-ai/borg-nlp/issues",
        "PyPI": "https://pypi.org/project/borg-nlp/",
        "Hugging Face": "https://huggingface.co/racai/borg",
        "Paper": "https://arxiv.org/abs/2612.10975",
    },
    packages=find_packages(include=["borg", "src", "src.*", "eval"]),
    package_data={"src.pipeline.hf": ["config.json"]},
    entry_points={
        "console_scripts": ["borg=borg.cli:main"],
    },
    install_requires=install_requires,
    python_requires=">=3.8",
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: Apache Software License",
        "Operating System :: OS Independent",
    ],
)
