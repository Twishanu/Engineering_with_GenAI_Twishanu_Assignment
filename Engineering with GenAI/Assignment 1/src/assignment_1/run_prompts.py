from typing import Literal
from pydantic import BaseModel, Field, ValidationError
from langchain_groq import ChatGroq
from dotenv import load_dotenv
import os
import json
import re
from langchain_core.output_parsers import StrOutputParser
from pathlib import Path


from langchain_core.prompts import ChatPromptTemplate

load_dotenv()
groq_api_key = os.getenv('GROQ_API_KEY')

ConflictCategory = Literal[
    "contradictory_results",
    "methodological_disagreement",
    "replication_failure",
    "definition_scope_mismatch",
    "effect_size_disagreement",
    "outdated_information",
]

class ConflictPrediction(BaseModel):
    conflicting_claim: str = Field(
        description="The main claim on which Paper A and Paper B disagree."
    )
    conflict_type: ConflictCategory = Field(
        description="One of the six valid conflict categories."
    )
    explanation: str = Field(
        description="Two to four sentences explaining the disagreement."
    )

model = ChatGroq(
    model="openai/gpt-oss-20b",
    api_key=groq_api_key,
    temperature=0.0,
    max_retries=2,
)

# 1...Direct Zero-Shot Prompt including a worked example below
ZERO_SHOT_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        (
            "You are a scientific literature analyst. Given text from Paper A and Paper B "
            "addressing the same research question, identify their disagreement and return ONLY "
            "a valid JSON object with the exact keys:\n"
            '- "conflicting_claim": the main claim on which the papers disagree\n'
            '- "conflict_type": exactly one of ["contradictory_results", '
            '"methodological_disagreement", "replication_failure", '
            '"definition_scope_mismatch", "effect_size_disagreement", "outdated_information"]\n'
            '- "explanation": two to four sentences explaining the disagreement.\n\n'
            "Do not include markdown code fences or any text outside the JSON object."
        ),
    ),
    (
        "human",
        "Paper A:\n{paper_a_text}\n\nPaper B:\n{paper_b_text}",
    ),
])

# 2..This one is the structured Evidence Comparison Prompt 
STRUCTURED_COMPARISON_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        (
            "You are a careful peer reviewer analyzing scientific disagreements between two papers. "
            "Before classifying the conflict, internally compare:\n"
            "1. Paper A's core claim, dataset/population, and methodology.\n"
            "2. Paper B's core claim, dataset/population, and methodology.\n"
            "3. Whether they directly contradict each other or differ due to setup, definitions, "
            "replication failure, effect magnitude, or newer evidence.\n\n"
            "Choose the single best category from:\n"
            '- "contradictory_results": opposing findings for the exact same question and setup.\n'
            '- "methodological_disagreement": different methods, data, or experimental setups lead to different conclusions.\n'
            '- "replication_failure": a later study fails to reproduce an earlier study\'s result.\n'
            '- "definition_scope_mismatch": apparent conflict stems from different definitions, populations, or conditions.\n'
            '- "effect_size_disagreement": same direction of effect, but substantially different magnitudes.\n'
            '- "outdated_information": an earlier claim is overturned by newer evidence.\n\n'
            "Return ONLY a valid JSON object with keys: "
            '"conflicting_claim", "conflict_type", and "explanation" (2 to 4 sentences). '
            "Do not include markdown formatting or extra commentary."
        ),
    ),
    (
        "human",
        (
            "Analyze the scientific conflict between these two papers:\n\n"
            "=== PAPER A ===\n{paper_a_text}\n\n"
            "=== PAPER B ===\n{paper_b_text}"
        ),
    ),
])

def parse_prediction(raw_text: str) -> ConflictPrediction:
    """Extracts and validates JSON against ConflictPrediction."""
    cleaned = raw_text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)

    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if not match:
        raise ValueError(f"No JSON object found in model output:\n{raw_text}")

    data = json.loads(match.group(0))
    return ConflictPrediction.model_validate(data)


def invoke_with_fallback(prompt: ChatPromptTemplate, inputs: dict) -> ConflictPrediction:
    """Tries structured output first, falling back to raw JSON parsing if needed."""
    try:
        structured_chain = prompt | model.with_structured_output(ConflictPrediction)
        result = structured_chain.invoke(inputs)
        if isinstance(result, ConflictPrediction):
            return result
    except Exception:
        pass

    raw_chain = prompt | model | StrOutputParser()
    raw_output = raw_chain.invoke(inputs)
    return parse_prediction(raw_output)


def main() -> None:
    input_path = Path("Data/texts.json")
    out_dir = Path("outputs")
    out_dir.mkdir(parents=True, exist_ok=True)

    pairs = json.loads(input_path.read_text(encoding="utf-8"))

    strategies = {
        "zero_shot": ZERO_SHOT_PROMPT,
        "structured_comparison": STRUCTURED_COMPARISON_PROMPT,
    }

    summary_results = []

    for pair in pairs:
        pair_id = pair["pair_id"]
        inputs = {
            "paper_a_text": pair["paper_a_text"],
            "paper_b_text": pair["paper_b_text"],
        }

        for strategy_name, prompt in strategies.items():
            print(f"Running [{strategy_name}] on [{pair_id}]...")
            try:
                prediction = invoke_with_fallback(prompt, inputs)
                record = {
                    "pair_id": pair_id,
                    "strategy": strategy_name,
                    "model": "openai/gpt-oss-20b",
                    **prediction.model_dump(),
                }
                out_file = out_dir / f"{pair_id}_{strategy_name}.json"
                out_file.write_text(json.dumps(record, indent=2), encoding="utf-8")
                summary_results.append(record)
                print(f"  -> Saved {out_file} ({prediction.conflict_type})")
            except (ValidationError, Exception) as exc:
                print(f"  -> ERROR:: {pair_id} ({strategy_name}): {exc}")

    combined_file = out_dir / "all_predictions.json"
    combined_file.write_text(json.dumps(summary_results, indent=2), encoding="utf-8")
    print(f"\nresults saved to {combined_file}")


if __name__ == "__main__":
    main()