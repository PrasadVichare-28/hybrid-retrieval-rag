"""
RAGAS Evaluation Script
========================
Evaluates retrieval and generation quality of the hybrid RAG pipeline
using the RAGAS framework.

Metrics evaluated:
  - faithfulness      : Are the resolution steps grounded in the retrieved context?
                        (measures hallucination — lower = LLM made things up)
  - answer_relevancy  : Is the response relevant to the question asked?
  - context_precision : Are the retrieved entries actually relevant to the query?
                        (measures retrieval quality — are we fetching the right KB rows?)
  - context_recall    : Does the retrieved context cover what's needed to answer?

Why these four?
  faithfulness + answer_relevancy = generation quality
  context_precision + context_recall = retrieval quality
  Together they tell you WHERE the pipeline is weak — retrieval or generation.

Usage:
    python evaluate.py                          # run all 20 test queries
    python evaluate.py --output results.json    # save results to file
    python evaluate.py --top-k 3 --alpha 0.5   # test different retrieval settings

Output:
    Prints a score table to the terminal.
    Optionally saves full per-query results to JSON for deeper analysis.
"""

import argparse
import json
import os
import sys
from datetime import datetime
from typing import Optional

import pandas as pd
from datasets import Dataset
from ragas import evaluate
from ragas.metrics import (
    answer_relevancy,
    context_precision,
    context_recall,
    faithfulness,
)
from rich.console import Console
from rich.table import Table

from src.config import settings
from src.llm import generate_response
from src.retrieval import HybridRetriever

console = Console()

# ---------------------------------------------------------------------------
# Test dataset — 20 realistic support complaints with ground-truth answers
# ---------------------------------------------------------------------------
# Each entry has:
#   question    : the complaint text
#   ground_truth: the expected category/resolution (used by context_recall)
#
# These cover all 9 KB categories. Designed to test edge cases:
#   - Exact keyword matches ("UPI", "OTP") → TF-IDF should shine
#   - Paraphrased complaints → semantic search should shine
#   - Ambiguous complaints → hybrid blend should win
TEST_QUERIES = [
    {
        "question": "I paid via UPI but my order was not placed. Money got deducted from my account.",
        "ground_truth": "Payment UPI Failure — verify transaction ID, check with bank, retry or request refund if amount debited.",
    },
    {
        "question": "My account is locked and I cannot log in even after resetting my password.",
        "ground_truth": "Account locked — verify identity, unlock via OTP, reset credentials through support.",
    },
    {
        "question": "The package I received was completely crushed. The product inside is broken.",
        "ground_truth": "Delivery Package Damaged — raise return request, upload photos, refund or replacement initiated.",
    },
    {
        "question": "I returned my item 3 weeks ago but still haven't received my refund.",
        "ground_truth": "Payment Refund Not Received — check return status, verify bank details, escalate if past SLA.",
    },
    {
        "question": "The app keeps crashing every time I open it. I have tried reinstalling.",
        "ground_truth": "Technical App Crash — clear cache, update app, report device details to support.",
    },
    {
        "question": "Someone made a purchase from my account without my knowledge.",
        "ground_truth": "Fraud Unauthorized Transaction — freeze account, report to bank, raise fraud complaint.",
    },
    {
        "question": "My coupon code says invalid at checkout but it was valid yesterday.",
        "ground_truth": "Coupon Not Applied — verify expiry date, check terms, apply manually or contact support.",
    },
    {
        "question": "I received a totally different product than what I ordered.",
        "ground_truth": "Order Wrong Item Delivered — raise return request, correct item dispatched after verification.",
    },
    {
        "question": "The delivery agent marked my order as delivered but I never received it.",
        "ground_truth": "Order Marked Delivered but Not Received — check delivery location, file complaint, initiate investigation.",
    },
    {
        "question": "I am not able to complete KYC verification. It keeps failing.",
        "ground_truth": "Account KYC Verification Failed — re-upload clear documents, ensure details match, contact support.",
    },
    {
        "question": "My wallet balance is not reflecting after adding money.",
        "ground_truth": "Wallet Balance Not Updated — check transaction status, wait for processing, raise ticket if pending.",
    },
    {
        "question": "I subscribed to the premium plan but the benefits are not unlocked.",
        "ground_truth": "Subscription Benefits Not Unlocked — verify payment success, refresh account, contact support.",
    },
    {
        "question": "I didn't authorize the auto-renewal of my subscription. I want a refund.",
        "ground_truth": "Subscription Auto-Renewal Dispute — cancel subscription, raise refund request, review policy.",
    },
    {
        "question": "I got an OTP but it says expired when I enter it.",
        "ground_truth": "Payment OTP Not Received or expired — request new OTP, check network, try different payment method.",
    },
    {
        "question": "My cashback from last week's offer has not been credited yet.",
        "ground_truth": "Coupon Cashback Not Credited — verify offer terms, check processing time, raise complaint.",
    },
    {
        "question": "The search on your app is not working. Nothing shows up when I search.",
        "ground_truth": "Technical Search Not Working — clear app cache, update app, report issue with screenshots.",
    },
    {
        "question": "I was charged twice for the same order.",
        "ground_truth": "Payment Duplicate Charge — verify both transactions, initiate refund for duplicate charge.",
    },
    {
        "question": "My order has been in processing state for 5 days with no update.",
        "ground_truth": "Order Delayed — check estimated delivery, contact seller, escalate if beyond SLA.",
    },
    {
        "question": "I think my account has been hacked. I see login from unknown location.",
        "ground_truth": "Fraud Account Hacked — change password immediately, enable 2FA, report to security team.",
    },
    {
        "question": "The payment gateway is showing an error every time I try to pay.",
        "ground_truth": "Technical Payment Gateway Error — try different browser, clear cookies, use alternate payment method.",
    },
]


def run_evaluation(
    top_k: int = 5,
    alpha: float = 0.6,
    output_path: Optional[str] = None,
) -> dict:
    """
    Run the full RAGAS evaluation pipeline.

    For each test query:
      1. Retrieve top-k KB entries using HybridRetriever
      2. Generate LLM response using retrieved context
      3. Collect (question, answer, contexts, ground_truth) for RAGAS

    RAGAS then scores all four metrics across the full dataset.

    Args:
        top_k: Number of KB entries to retrieve per query.
        alpha: Semantic weight for hybrid scoring.
        output_path: If set, save full results to this JSON file.

    Returns:
        Dict of metric_name → score (float in [0, 1]).
    """
    settings.validate()

    console.print("\n[bold]Hybrid RAG — RAGAS Evaluation[/bold]")
    console.print(f"  Queries  : {len(TEST_QUERIES)}")
    console.print(f"  top_k    : {top_k}")
    console.print(f"  alpha    : {alpha}")
    console.print(f"  KB path  : {settings.KB_PATH}\n")

    retriever = HybridRetriever(alpha=alpha)

    questions, answers, contexts_list, ground_truths = [], [], [], []
    per_query_results = []

    for i, item in enumerate(TEST_QUERIES, 1):
        query = item["question"]
        gt = item["ground_truth"]
        console.print(f"  [{i:02d}/{len(TEST_QUERIES)}] {query[:70]}...")

        try:
            retrieved = retriever.retrieve(query, top_k=top_k)
            result = generate_response(query, retrieved)
        except Exception as exc:
            console.print(f"  [red]Failed: {exc}[/red]")
            continue

        # RAGAS expects:
        #   contexts: list of strings (the retrieved passages)
        #   answer: the generated response as a string
        answer_str = (
            f"Category: {result['category']}. "
            f"Subcategory: {result['subcategory']}. "
            f"Summary: {result['summary']}. "
            f"Steps: {' '.join(result['resolution_steps'])}"
        )
        ctx_strings = retrieved["issue_description"].tolist()

        questions.append(query)
        answers.append(answer_str)
        contexts_list.append(ctx_strings)
        ground_truths.append(gt)

        per_query_results.append({
            "query": query,
            "ground_truth": gt,
            "answer": answer_str,
            "category": result["category"],
            "subcategory": result["subcategory"],
            "confidence": result["confidence"],
            "top_retrieved": [
                {
                    "category": r["category"],
                    "subcategory": r["subcategory"],
                    "hybrid_score": float(r["hybrid_score"]),
                }
                for _, r in retrieved.iterrows()
            ],
        })

    if not questions:
        console.print("[red]No queries completed successfully. Aborting.[/red]")
        sys.exit(1)

    # Build RAGAS dataset
    ragas_dataset = Dataset.from_dict({
        "question": questions,
        "answer": answers,
        "contexts": contexts_list,
        "ground_truth": ground_truths,
    })

    console.print("\n[blue]Running RAGAS scoring...[/blue]")
    ragas_result = evaluate(
        ragas_dataset,
        metrics=[
            faithfulness,
            answer_relevancy,
            context_precision,
            context_recall,
        ],
    )

    scores = {
        "faithfulness": round(float(ragas_result["faithfulness"]), 4),
        "answer_relevancy": round(float(ragas_result["answer_relevancy"]), 4),
        "context_precision": round(float(ragas_result["context_precision"]), 4),
        "context_recall": round(float(ragas_result["context_recall"]), 4),
    }

    # Print results table
    table = Table(title="RAGAS Evaluation Results", show_header=True, header_style="bold")
    table.add_column("Metric", style="cyan")
    table.add_column("Score", justify="right")
    table.add_column("Interpretation", style="dim")

    interpretations = {
        "faithfulness": "% of answer grounded in context (higher = less hallucination)",
        "answer_relevancy": "% of answer relevant to the question",
        "context_precision": "% of retrieved context that is relevant",
        "context_recall": "% of needed context that was retrieved",
    }

    for metric, score in scores.items():
        color = "green" if score >= 0.7 else "yellow" if score >= 0.5 else "red"
        table.add_row(
            metric,
            f"[{color}]{score:.4f}[/{color}]",
            interpretations[metric],
        )

    console.print(table)

    # Save detailed results if requested
    if output_path:
        output = {
            "timestamp": datetime.utcnow().isoformat(),
            "config": {"top_k": top_k, "alpha": alpha, "kb_path": settings.KB_PATH},
            "scores": scores,
            "per_query": per_query_results,
        }
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        with open(output_path, "w") as f:
            json.dump(output, f, indent=2)
        console.print(f"\n[green]Full results saved to: {output_path}[/green]")

    return scores


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate the hybrid RAG pipeline using RAGAS.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--top-k", type=int, default=5, help="KB entries to retrieve per query (default: 5).")
    parser.add_argument("--alpha", type=float, default=0.6, help="Semantic weight (default: 0.6).")
    parser.add_argument("--output", default=None, help="Save full results to this JSON file.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_evaluation(top_k=args.top_k, alpha=args.alpha, output_path=args.output)
