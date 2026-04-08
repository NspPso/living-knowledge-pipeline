# Living Knowledge Pipeline

Living Knowledge Pipeline is a Python project that turns scattered notes, project files, study materials, and documents into a structured local knowledge base.

It ingests source files, compiles source-backed wiki notes, builds search indexes, runs lint checks, answers questions against the compiled material, and exports digest-style outputs.

## Why I built it

I wanted a better way to organize project notes, course material, and working documents without leaving them trapped across folders, chat history, and one-off files. This project is designed to make knowledge easier to search, reuse, and build on over time.

## Features

- ingest local source files into a structured workspace
- compile source-backed markdown notes
- build search and concept indexes
- lint the wiki for maintenance issues
- answer questions against the compiled knowledge base
- export digest articles, slides, and charts
- support local fallback mode and optional OpenAI-backed synthesis

## Stack

- Python
- OpenAI API integration
- Markdown-first knowledge storage
- CLI workflow

## Project structure

- `living_knowledge_pipeline/`: core package
- `tests/`: unit tests
- `knowledge_pipeline.toml`: local pipeline configuration
- `requirements.txt`: optional dependencies for richer extraction and LLM-backed workflows

## Quick start

```powershell
python -m pip install -r requirements.txt
python -m living_knowledge_pipeline.cli doctor
python -m living_knowledge_pipeline.cli run
python -m living_knowledge_pipeline.cli search "your query"
```

## Notes

- The project can run in local fallback mode without an API key.
- OpenAI-backed compile and Q&A features require `OPENAI_API_KEY`.
- The checked-in config is a safe starter config meant to be customized locally.
