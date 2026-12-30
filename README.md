# GenAI on AWS — Document Summarization Pipeline Assessment

## Approach
This submission outlines a practical, serverless **Document Summarization Pipeline** on AWS designed for low cost, strong data privacy, and reliable operation without managing servers or GPUs. The architecture ([architecture.md](architecture.md)) uses **Amazon S3** (KMS-encrypted) for storage, **Amazon EventBridge** and **AWS Step Functions** for event-driven orchestration, **AWS Lambda** (passing PDFs natively to the model, with **Amazon Textract** only as an optional fallback for complex/chunked scans) for pre-processing, and **Amazon Bedrock** running **Anthropic Claude Haiku 5.5** (`anthropic.claude-haiku-5-5`) with **Bedrock Guardrails** for summarization. For the implementation task (Part 2, Option C), [retry_handler.py](retry_handler.py) demonstrates resilient API invocation with a mocked Bedrock call, transient vs. permanent error classification, exponential backoff with jitter, structured logging, and detailed success/failure reporting. Finally, [explanations.txt](explanations.txt) addresses hallucination risks, prompt injection defenses, and three concrete cost-optimization strategies.

## Assumptions & Running the Code
This assessment assumes standard enterprise workloads where documents (`.txt`, `.json`, `.pdf`) arrive asynchronously, sensitive data should remain within AWS account boundaries, and brief processing delays (seconds to a minute) are acceptable in exchange for reliability and pay-per-use pricing. Because no live AWS account or credentials are required, `retry_handler.py` uses only the Python standard library and simulates AWS Bedrock responses across three scenarios (transient recovery, retry exhaustion, and permanent fail-fast). You can run it locally with:

```bash
python retry_handler.py
```

## Deliverables
- `architecture.md` — Part 1: Service selection, ASCII data flow diagram, model selection, and cost/performance trade-offs.
- `retry_handler.py` — Part 2 (Option C): Mocked AWS Bedrock API caller with exponential backoff retry logic and logging.
- `explanations.txt` — Part 3: Critical thinking answers on hallucinations, prompt injection, and cost optimization.
- `README.md` — This overview of the approach, assumptions, and files.
