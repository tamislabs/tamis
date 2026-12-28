# Security

## Reporting a vulnerability

Please report security problems privately through GitHub: open the repository's **Security** tab and choose
**Report a vulnerability**. Do not open a public issue for them. We aim to reply within a week.

## Scope

Tamis runs locally. It sends nothing anywhere: no telemetry, no API calls. The only network access is the one-time
download of the model weights from Hugging Face, done by `huggingface_hub` / `transformers`.

- Tamis loads weights with `transformers`. Only load model folders or Hugging Face repos you trust: a model folder
  that holds pickle files instead of `safetensors` can run code when loaded.
- Tamis copies text from its input and never runs it. If you feed its output to an agent that executes commands,
  the usual prompt-injection care applies to the compressed text exactly as to the original.

## Supported versions

Security fixes go into the latest release.
