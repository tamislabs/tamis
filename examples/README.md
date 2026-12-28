# Examples

| File | What it shows | Needs |
|---|---|---|
| [quickstart.py](quickstart.py) | compress, print the kept text and where it came from | nothing else |
| [anthropic_claude.py](anthropic_claude.py) | compress, then ask Claude | `anthropic`, an API credential |
| [openai_chat.py](openai_chat.py) | compress to a budget in your model's tokens, then ask an OpenAI model | `openai`, `tiktoken`, `OPENAI_API_KEY`, `OPENAI_MODEL` |
| [langchain_retriever.py](langchain_retriever.py) | wrap a LangChain retriever | `tamis[langchain]`, `langchain-community` |
| [llama_index_query_engine.py](llama_index_query_engine.py) | a LlamaIndex node postprocessor | `tamis[llama-index]`, `OPENAI_API_KEY` (LlamaIndex defaults) |
| [agent_tool_output.py](agent_tool_output.py) | a coding agent's test log, kept in whole lines (experimental) | nothing else |

Run them from the repository root, e.g. `python examples/quickstart.py`. They share a small made-up help centre in
[sample_docs.py](sample_docs.py). The first run downloads the model (about 600 MB) into the Hugging Face cache.

For Claude: `ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart`.
The example uses `claude-opus-5-6`, which needs an organization with 30-day data retention; under zero data
retention, use `claude-opus-5-5`.
