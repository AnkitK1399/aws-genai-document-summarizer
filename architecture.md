# Part 1: Architecture Design — Document Summarization Pipeline on AWS

## 1. Service Selection

### Storage — Amazon S3 (with AWS KMS encryption)
Amazon S3 stores both the uploaded input documents (`.txt`, `.json`, `.pdf`) and the generated summary files in separate encrypted buckets. It is highly durable, scales automatically for any document volume, and costs very little for storing files. Enabling AWS KMS server-side encryption ensures sensitive documents are never stored in plain text.

### Processing — AWS Lambda (with optional Amazon Textract fallback)
AWS Lambda handles reading files from S3, validating/cleaning text (for `.txt` and `.json`), and passing supported PDFs directly to Claude Haiku 5.5—which natively reads text, images, and PDFs without requiring a separate OCR step. For huge PDFs that need to be split into smaller chunks (under 100K tokens to avoid higher pricing), or scanned forms where sensitive details must be hidden before calling the AI, Lambda can use Amazon Textract first. Lambda is serverless, so we pay \$0 when idle and it scales automatically when many documents arrive at once (unlike an always-on EC2 instance).

### AI Model Inference — Amazon Bedrock
Amazon Bedrock provides serverless API access to foundation models without needing to deploy, patch, or manage GPU servers. All document data stays inside our AWS account boundaries and is not shared with third-party model providers for training, satisfying enterprise privacy requirements. It also integrates natively with AWS IAM and Amazon Bedrock Guardrails to block or redact sensitive data like credentials/PII before inference.

### Orchestration — Amazon EventBridge + AWS Step Functions
As soon as a user uploads a file to S3, Amazon EventBridge notices it and starts AWS Step Functions to run the pipeline step by step: check the file, prepare the text, call the AI model, and save the summary back to S3. Step Functions also retries automatically if a service is temporarily busy and shows a visual diagram of each run, so it is easy to spot where a file got stuck. This keeps the workflow reliable without writing a lot of extra code to connect the services together.

---

## 2. Data Flow Diagram

```text
  User uploads document (.txt / .json / .pdf)
                       │
                       ▼
        ┌─────────────────────────────┐
        │   Amazon S3 (Input Bucket)  │  ← Encrypted with AWS KMS
        └──────────────┬──────────────┘
                       │ Upload event (EventBridge)
                       ▼
        ┌─────────────────────────────┐
        │     AWS Step Functions      │  ← Orchestrates steps & retries
        └──────────────┬──────────────┘
                       │
                       ▼
        ┌─────────────────────────────┐
        │         AWS Lambda          │  ← Validates, cleans & chunks text
        │ (Optional Textract fallback)│     Passes PDFs natively to Haiku 5.5
        └──────────────┬──────────────┘
                       │ Sends clean text + prompt
                       │ (Guardrails redact secrets/PII)
                       ▼
        ┌─────────────────────────────┐
        │   Amazon Bedrock (Claude)   │  ← Generates concise summary
        └──────────────┬──────────────┘
                       │ Returns summary
                       ▼
        ┌─────────────────────────────┐
        │         AWS Lambda          │  ← Formats & writes final output
        └──────────────┬──────────────┘
                       │
                       ▼
        ┌─────────────────────────────┐
        │  Amazon S3 (Output Bucket)  │  ← Stores final summary (KMS encrypted)
        └──────────────┬──────────────┘
                       │
                       ▼
         Summary delivered / notified
         (e.g., S3 download link / SNS)
```

---

## 3. GenAI Model Selection

**Primary Model:** Anthropic Claude Haiku 5.5 (Amazon Bedrock ID: `anthropic.claude-haiku-5-5`)

**Why it is suitable for summarization:**
- **Cost-efficient tiered pricing:** Priced at \$0.10 per 1M input tokens and \$0.50 per 1M output tokens for prompts up to 100K tokens (jumping to \$0.50 / \$2.50 over 100K tokens)—about 20× cheaper than Claude Sonnet 5.6 (\$2.00 / \$10.00). Summarization is a high-input, low-output task, making token efficiency the biggest cost driver and strongly favoring chunking large documents under the 100K-token threshold.
- **Large context & multimodal inputs:** Supports a 1M-token context window, 128K max output, and native text, image, and PDF inputs, making it flexible for long reports as well as mixed-format documents.
- **Built-in cost levers:** Supports prompt caching (up to 90% savings on repeated system prompts/templates, 512-token minimum) and batch processing (50% discount for non-urgent bulk summarization jobs).
- **Fast, accurate & tunable:** Follows formatting instructions reliably (bullet points, executive summaries, JSON output) with low latency and low hallucination rates when grounded in source text. Adaptive thinking is enabled by default and can be tuned with the `effort` parameter (omitting `temperature`, `top_p`, and `top_k`) to balance speed/cost against summary depth.
- **Tokenizer caveat:** The Haiku 5.5 tokenizer counts roughly 30% more tokens for the same text than Haiku 4.5, so chunk-size estimation in the pre-processing step should include a safety buffer.
- **Privacy-ready:** Runs inside Amazon Bedrock with regional routing support (including India), keeping documents private inside AWS rather than sending them to external APIs.

**Fallback / Tiered option:** If a user uploads an unusually dense or complex document requiring deeper reasoning, the pipeline can optionally route it to Claude Sonnet 5.6 on Bedrock. (If an organization ever requires strict custom-weight self-hosting, an open-weight model like Gemma 4 or Qwen 4 could be deployed on Amazon SageMaker instead—though Bedrock is simpler and cheaper for most workloads.)

---

## 4. Cost and Performance Trade-offs

### 1. Model Size vs. Cost & Accuracy (Claude Haiku 5.5 vs. Claude Sonnet 5.6 / Opus 5.6)
- **Trade-off:** Larger models like Sonnet 5.6 or Opus 5.6 produce slightly richer nuance on complex documents, but cost 20×–40× more per token and respond more slowly.
- **Decision:** Default to Claude Haiku 5.5 because standard document summarization does not require heavy reasoning. Only escalate complex/long documents to Sonnet 5.6 if quality checks show it is needed.

### 2. Asynchronous Event-Driven vs. Real-Time Processing
- **Trade-off:** A real-time synchronous API gives users an immediate response, but risks API timeouts on large PDFs and struggles during traffic spikes.
- **Decision:** Use an asynchronous pipeline (S3 upload → EventBridge → Step Functions → Lambda). Users wait slightly longer (seconds to a minute instead of instant), but the pipeline handles large multi-chunk files reliably, supports automatic retries, and avoids paying for idle wait time. (For non-urgent bulk jobs, Bedrock Batch Inference on supported models can cut inference costs by another 50%.)

### 3. Serverless Managed (Lambda + Bedrock) vs. Self-Hosted (EC2 + SageMaker)
- **Trade-off:** Self-hosting an open-source model on EC2 or SageMaker gives full control over model weights and fine-tuning, but requires managing servers/GPUs and paying fixed hourly costs even when zero documents are uploaded.
- **Decision:** Choose serverless AWS services (Lambda + Bedrock) to achieve pay-per-use pricing, zero server maintenance, and instant scaling. For sensitive documents containing credentials, we redact secrets during pre-processing/guardrails before inference instead of paying to host a dedicated model.
