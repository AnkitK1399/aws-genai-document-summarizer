"""
Part 2 — Option C: Error Handling & Retry Logic
------------------------------------------------
Simulates calling an AWS Bedrock API (e.g., anthropic.claude-haiku-5-5) with:
- Clear separation between transient (retryable) and permanent (non-retryable) errors
- Exponential backoff with optional jitter to prevent retry storms
- Structured logging of every attempt, failure, and retry delay
- Detailed success/failure result dictionary for downstream orchestration (e.g., Step Functions)

No external libraries or AWS credentials are required.
"""

import logging
import random
import time
from typing import Any, Callable, Dict, List, Optional

# Configure structured logging so every attempt and failure is traceable
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("bedrock_retry")

# AWS Bedrock error codes considered transient (safe to retry)
TRANSIENT_ERROR_CODES = {
    "ThrottlingException",
    "ServiceUnavailableException",
    "InternalServerException",
    "ModelTimeoutException",
    "RequestTimeout",
}

# AWS Bedrock error codes considered permanent (fail fast; retrying will not help)
PERMANENT_ERROR_CODES = {
    "ValidationException",
    "AccessDeniedException",
    "ResourceNotFoundException",
    "ModelNotReadyException",
}


class MockAWSAPIError(Exception):
    """Represents a simulated AWS service error (similar to botocore ClientError)."""

    def __init__(self, error_code: str, message: str, http_status: int):
        super().__init__(message)
        self.error_code = error_code
        self.message = message
        self.http_status = http_status

    @property
    def is_transient(self) -> bool:
        """Returns True only for temporary errors worth retrying."""
        return self.error_code in TRANSIENT_ERROR_CODES or self.http_status in {429, 500, 502, 503, 504}


def mock_bedrock_invoke_model(
    document_id: str,
    model_id: str = "anthropic.claude-haiku-5-5",
    attempt: int = 1,
    scenario: str = "flaky",
) -> Dict[str, Any]:
    """
    Simulates invoking Amazon Bedrock to summarize a document.

    Scenarios (used for demonstration):
    - "flaky": Fails twice with transient errors, then succeeds on attempt 3.
    - "always_throttle": Always raises ThrottlingException (tests max retry exhaustion).
    - "permanent_error": Raises ValidationException (tests immediate fail-fast).
    - "random": Randomly succeeds or raises transient/permanent errors.
    """
    if scenario == "flaky":
        if attempt == 1:
            raise MockAWSAPIError(
                "ThrottlingException",
                "Rate exceeded for model anthropic.claude-haiku-5-5.",
                http_status=429,
            )
        if attempt == 2:
            raise MockAWSAPIError(
                "ServiceUnavailableException",
                "Bedrock endpoint temporarily unavailable.",
                http_status=503,
            )
    elif scenario == "always_throttle":
        raise MockAWSAPIError(
            "ThrottlingException",
            "Too many requests — account token quota reached.",
            http_status=429,
        )
    elif scenario == "permanent_error":
        raise MockAWSAPIError(
            "ValidationException",
            "Input prompt exceeds the allowed token limit for this request.",
            http_status=400,
        )
    elif scenario == "random":
        roll = random.random()
        if roll < 0.45:
            raise MockAWSAPIError(
                "ThrottlingException",
                "Rate exceeded for model.",
                http_status=429,
            )
        if roll < 0.65:
            raise MockAWSAPIError(
                "InternalServerException",
                "Unexpected internal error from Bedrock.",
                http_status=500,
            )
        if roll < 0.75:
            raise MockAWSAPIError(
                "AccessDeniedException",
                "IAM role lacks bedrock:InvokeModel permission.",
                http_status=403,
            )

    # Simulated successful Bedrock response
    return {
        "document_id": document_id,
        "model_id": model_id,
        "summary": (
            f"Concise summary generated for '{document_id}': "
            "The document outlines key objectives, risks, and recommended next steps."
        ),
        "input_tokens": 1840,
        "output_tokens": 112,
    }


def call_aws_with_retry(
    api_call: Callable[[int], Dict[str, Any]],
    max_retries: int = 3,
    base_delay: float = 1.0,
    max_delay: float = 16.0,
    use_jitter: bool = True,
) -> Dict[str, Any]:
    """
    Executes an AWS API call with exponential backoff retry logic.

    Parameters:
        api_call: Callable accepting the current 1-based attempt number.
        max_retries: Number of retries AFTER the initial attempt (total = max_retries + 1).
        base_delay: Starting backoff delay in seconds (doubles on each retry: 1s, 2s, 4s...).
        max_delay: Upper cap on backoff delay in seconds.
        use_jitter: Adds small random variation so concurrent Lambda calls don't retry together.

    Returns:
        Structured dictionary with success flag, payload (on success),
        attempt count, detailed error info (on failure), and attempt history.
    """
    total_allowed_attempts = max_retries + 1
    attempt_history: List[Dict[str, Any]] = []
    start_time = time.monotonic()

    for attempt in range(1, total_allowed_attempts + 1):
        try:
            logger.info("Attempt %d/%d: invoking AWS Bedrock API...", attempt, total_allowed_attempts)
            response = api_call(attempt)
            elapsed = round(time.monotonic() - start_time, 3)

            logger.info(
                "Attempt %d/%d succeeded in %.3fs (model=%s).",
                attempt,
                total_allowed_attempts,
                elapsed,
                response.get("model_id", "unknown"),
            )

            attempt_history.append({"attempt": attempt, "status": "success"})
            return {
                "success": True,
                "attempts": attempt,
                "elapsed_seconds": elapsed,
                "data": response,
                "error": None,
                "attempt_history": attempt_history,
            }

        except MockAWSAPIError as exc:
            is_retryable = exc.is_transient
            error_details = {
                "error_code": exc.error_code,
                "http_status": exc.http_status,
                "message": exc.message,
                "is_transient": is_retryable,
            }
            attempt_history.append({"attempt": attempt, "status": "failed", **error_details})

            # Case 1: Permanent error — do NOT retry
            if not is_retryable:
                logger.error(
                    "Attempt %d/%d failed with PERMANENT error [%s / HTTP %d]: %s. "
                    "Aborting immediately without retrying.",
                    attempt,
                    total_allowed_attempts,
                    exc.error_code,
                    exc.http_status,
                    exc.message,
                )
                return {
                    "success": False,
                    "attempts": attempt,
                    "elapsed_seconds": round(time.monotonic() - start_time, 3),
                    "data": None,
                    "error": {**error_details, "reason": "non_retryable_error"},
                    "attempt_history": attempt_history,
                }

            # Case 2: Transient error, retries exhausted
            if attempt == total_allowed_attempts:
                logger.error(
                    "Attempt %d/%d failed with TRANSIENT error [%s / HTTP %d]: %s. "
                    "All retry attempts exhausted.",
                    attempt,
                    total_allowed_attempts,
                    exc.error_code,
                    exc.http_status,
                    exc.message,
                )
                return {
                    "success": False,
                    "attempts": attempt,
                    "elapsed_seconds": round(time.monotonic() - start_time, 3),
                    "data": None,
                    "error": {**error_details, "reason": "max_retries_exceeded"},
                    "attempt_history": attempt_history,
                }

            # Case 3: Transient error with retries left — wait using exponential backoff
            exponential_delay = min(base_delay * (2 ** (attempt - 1)), max_delay)
            delay = (
                round(random.uniform(exponential_delay * 0.5, exponential_delay), 2)
                if use_jitter
                else exponential_delay
            )

            logger.warning(
                "Attempt %d/%d failed with TRANSIENT error [%s / HTTP %d]: %s. "
                "Retrying in %.2fs (exponential backoff)...",
                attempt,
                total_allowed_attempts,
                exc.error_code,
                exc.http_status,
                exc.message,
                delay,
            )
            time.sleep(delay)

        except Exception as exc:  # Defensive catch for unexpected runtime errors
            error_details = {
                "error_code": type(exc).__name__,
                "http_status": None,
                "message": str(exc),
                "is_transient": False,
                "reason": "unexpected_exception",
            }
            attempt_history.append({"attempt": attempt, "status": "failed", **error_details})
            logger.exception("Unexpected non-AWS exception on attempt %d/%d.", attempt, total_allowed_attempts)
            return {
                "success": False,
                "attempts": attempt,
                "elapsed_seconds": round(time.monotonic() - start_time, 3),
                "data": None,
                "error": error_details,
                "attempt_history": attempt_history,
            }

    # Unreachable fallback for type safety
    return {"success": False, "attempts": 0, "elapsed_seconds": 0.0, "data": None, "error": None, "attempt_history": []}


def _print_result(title: str, result: Dict[str, Any]) -> None:
    """Helper to display scenario results cleanly in the console."""
    print(f"\n--- {title} ---")
    print(f"Success         : {result['success']}")
    print(f"Attempts        : {result['attempts']}")
    print(f"Elapsed Seconds : {result['elapsed_seconds']}s")
    if result["success"]:
        print(f"Summary         : {result['data']['summary']}")
    else:
        err = result["error"]
        print(f"Error Code      : {err['error_code']} (HTTP {err['http_status']})")
        print(f"Failure Reason  : {err['reason']}")
        print(f"Transient?      : {err['is_transient']}")
        print(f"Message         : {err['message']}")


if __name__ == "__main__":
    # Scenario 1: Fails twice with transient errors, succeeds on the 3rd attempt
    res_flaky = call_aws_with_retry(
        api_call=lambda attempt: mock_bedrock_invoke_model("q4_report.pdf", attempt=attempt, scenario="flaky"),
        max_retries=3,
        base_delay=0.5,  # Short base delay for quick demo
    )
    _print_result("Scenario 1: Transient Failures → Eventual Success", res_flaky)

    # Scenario 2: Keeps getting throttled until max retries are exhausted
    res_exhausted = call_aws_with_retry(
        api_call=lambda attempt: mock_bedrock_invoke_model("bulk_upload.txt", attempt=attempt, scenario="always_throttle"),
        max_retries=2,
        base_delay=0.5,
    )
    _print_result("Scenario 2: Transient Failures → Max Retries Exhausted", res_exhausted)

    # Scenario 3: Permanent error fails immediately without wasting retries
    res_permanent = call_aws_with_retry(
        api_call=lambda attempt: mock_bedrock_invoke_model("invalid_doc.json", attempt=attempt, scenario="permanent_error"),
        max_retries=3,
        base_delay=0.5,
    )
    _print_result("Scenario 3: Permanent Error → Fail Fast", res_permanent)
