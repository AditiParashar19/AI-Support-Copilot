
import os
import json
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from datasets import Dataset

from google import genai
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEmbeddings

import sys
from pathlib import Path

# Add the project root directory to Python's import path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from rag import create_vector_store, retrieve_documents, get_context

from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall
)

from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper


# --------------------------------------------------
# 1. Load environment variables
# --------------------------------------------------

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")

MODEL = os.getenv(
    "GEMINI_MODEL",
    "gemini-3.5-flash-lite"
)

if not API_KEY:
    raise ValueError("GEMINI_API_KEY is missing from .env")


# --------------------------------------------------
# 2. Initialize Gemini
# --------------------------------------------------

client = genai.Client(api_key=API_KEY)

# Gemini model used by Ragas to judge responses
evaluator_llm = ChatGoogleGenerativeAI(
    model=MODEL,
    google_api_key=API_KEY,
    temperature=0
)

ragas_llm = LangchainLLMWrapper(evaluator_llm)


# --------------------------------------------------
# 3. Initialize evaluation embeddings
# --------------------------------------------------

embedding_model = HuggingFaceEmbeddings(
    model_name=os.getenv(
        "EMBEDDING_MODEL",
        "sentence-transformers/all-MiniLM-L6-v2"
    )
)

ragas_embeddings = LangchainEmbeddingsWrapper(
    embedding_model
)


# --------------------------------------------------
# 4. Load evaluation dataset
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

DATASET_PATH = BASE_DIR / "eval_dataset.json"

PROMPT_PATH = (
    BASE_DIR.parent / "prompts" / "support_prompt.txt"
)

with open(DATASET_PATH, "r", encoding="utf-8") as file:
    evaluation_data = json.load(file)

with open(PROMPT_PATH, "r", encoding="utf-8") as file:
    prompt_template = file.read()


# --------------------------------------------------
# 5. Create FAISS vector store
# --------------------------------------------------

print("Creating knowledge base...")

vector_store = create_vector_store()

print("Knowledge base created successfully.")


# --------------------------------------------------
# 6. Run RAG for each evaluation question
# --------------------------------------------------

questions = []
answers = []
contexts = []
ground_truths = []

for index, item in enumerate(evaluation_data):

    question = item["question"]

    print(
        f"\nEvaluating question {index + 1}/"
        f"{len(evaluation_data)}: {question}"
    )

    # Retrieve documents using existing rag.py
    retrieved_docs = retrieve_documents(
        vector_store,
        question,
        top_k=3
    )

    # Prepare context using existing function
    context, sources = get_context(
        vector_store,
        question#,
        #top_k=3
    )

    # Extract individual retrieved chunks for Ragas
    retrieved_contexts = [
        doc.page_content for doc in retrieved_docs
    ]

    # Generate answer using the same Gemini logic as app.py
    prompt = prompt_template.format(
        context=context,
        question=question
    )

    response = client.models.generate_content(
        model=MODEL,
        contents=prompt
    )

    answer = response.text

    if not answer:
        raise RuntimeError(
            f"Empty Gemini response for: {question}"
        )

    questions.append(question)
    answers.append(answer)
    contexts.append(retrieved_contexts)
    ground_truths.append(item["ground_truth"])


# --------------------------------------------------
# 7. Prepare Ragas dataset
# --------------------------------------------------

ragas_dataset = Dataset.from_dict({
    "question": questions,
    "answer": answers,
    "contexts": contexts,
    "ground_truth": ground_truths
})


# --------------------------------------------------
# 8. Run Ragas evaluation
# --------------------------------------------------

print("\nStarting Ragas evaluation...")

results = evaluate(
    dataset=ragas_dataset,
    metrics=[
        faithfulness,
        answer_relevancy,
        context_precision,
        context_recall
    ],
    llm=ragas_llm,
    embeddings=ragas_embeddings
)


# --------------------------------------------------
# 9. Display and save results
# --------------------------------------------------

print("\n========== RAGAS EVALUATION RESULTS ==========")

print(results)

# Convert results into a DataFrame
results_df = results.to_pandas()

# Save individual question scores
output_path = BASE_DIR / "evaluation_results.csv"

results_df.to_csv(
    output_path,
    index=False
)

print(f"\nEvaluation results saved to: {output_path}")

# Display average scores
metric_columns = [
    "faithfulness",
    "answer_relevancy",
    "context_precision",
    "context_recall"
]

print("\n========== AVERAGE METRIC SCORES ==========")

print(results_df[metric_columns].mean())

print("\nEvaluation completed successfully!")
