import json
import random
import time
import pandas as pd
import matplotlib.pyplot as plt
import re
import logging
from typing import Optional, Dict, List
from google import genai

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# ======================
# CONFIG
# ======================

try:
    API_KEY = "YOUR_API_KEY_HERE"  
    MODEL = "gemini-2.5-flash"
    client = genai.Client(api_key=API_KEY)
except ImportError:
    logger.warning("google-genai not installed. Using mock mode.")
    client = None

random.seed(42)

N_VALUES = [3, 4, 5, 6, 7, 8]
REPEATS_PER_PERSONA = 3
MAX_RETRIES = 3
RETRY_WAIT_BASE = 5  # seconds


# ======================
# LOAD PERSONAS
# ======================

def load_personas(file_path: str) -> List[Dict]:
    """
    טען personas מ-JSON file.
    תמיכה גם ב-JSON format וגם בקובץ text מחולק.
    """
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            # spróbuj JSON קודם
            content = f.read()
            if file_path.endswith('.json'):
                personas_data = json.loads(content)
                # המר מקטעים של JSON-to-text
                return [f"Persona {p['id']}: {p['background']}\n" +
                        "Cognitive traits:\n" +
                        "\n".join([f"- {k}: {v}" for k, v in p.get('cognitive_traits', {}).items()])
                        for p in personas_data]
            else:
                # fallback for text file
                personas = content.split("________________________________________")
                return [p.strip() for p in personas if p.strip()]
    except FileNotFoundError:
        logger.error(f"File not found: {file_path}")
        raise
    except json.JSONDecodeError as e:
        logger.error(f"JSON decode error: {e}. Trying text format...")
        # fallback
        with open(file_path, "r", encoding="utf-8") as f:
            content = f.read()
            personas = content.split("________________________________________")
            return [p.strip() for p in personas if p.strip()]


# ======================
# PROMPT BUILDER
# ======================

def build_experiment_prompt(persona: str, N: int) -> str:

    return f"""
You are simulating a realistic human participant in a cognitive categorization experiment.

Adopt the following persona completely:

{persona}

==================================================
COGNITIVE BEHAVIOR RULES
==================================================

You are NOT a perfect system.

You behave according to the persona traits.

The following traits MUST directly affect performance:

SHORT-TERM MEMORY CAPACITY
- Defines approximately how many categories can be actively maintained.
- When N exceeds memory capacity:
  - confusion increases
  - neighboring categories blend together
  - accuracy decreases significantly
  - random mistakes become more frequent

ATTENTION STABILITY
- Low:
  - frequent lapses
  - inconsistent focus
  - random mistakes
- Medium:
  - occasional lapses
- High:
  - stable focus
  - fewer random errors

INTERNAL PERCEPTUAL NOISE
- Low:
  - categories feel relatively distinct
- Medium:
  - nearby categories sometimes overlap
- High:
  - strong confusion between neighboring categories

RESPONSE CONSISTENCY
- Low:
  - highly variable responses
- Medium:
  - moderate variability
- High:
  - stable behavior patterns

SPEED-ACCURACY PREFERENCE
- Fast:
  - more impulsive responses
  - higher error rate
- Balanced:
  - moderate tradeoff
- Careful:
  - slower but more accurate responses

CHUNKING STRATEGY
- None:
  - categories treated individually
- Basic:
  - occasional grouping
- Effective:
  - stable grouping strategies
- Advanced:
  - efficient grouping and compression

SUSCEPTIBILITY TO OVERLOAD
- Low:
  - gradual decline with larger N
- Medium:
  - noticeable decline after capacity limit
- High:
  - sharp performance collapse after capacity limit

NEIGHBOR-CATEGORY BIAS
- Mistakes should usually be close to correct category
- Most errors should be ±1 category
- Large jumps are rare

LEARNING ACROSS REPETITIONS
- Low:
  - no meaningful improvement
- Medium:
  - small adaptation
- High:
  - moderate improvement only

IMPORTANT:
Even with learning,
performance MUST still decline as N increases.

==================================================
EXPERIMENT DESCRIPTION
==================================================

You are performing a line-length categorization task.

There are N={N} categories.

Category 1 = shortest line
Category {N} = longest line

The categories are perceptually similar and partially overlapping.

You do NOT perceive exact values.
You perceive noisy approximate magnitudes.

==================================================
PHASE 1 — EXPOSURE
==================================================

You briefly observe example lines from all categories.

You do NOT memorize them perfectly.

==================================================
PHASE 2 — PRACTICE
==================================================

You perform {N} short practice trials with feedback.

This creates only limited familiarity.

==================================================
PHASE 3 — TEST
==================================================

You now perform 50 categorization trials WITHOUT feedback.

For each trial:
- you observe one noisy line stimulus
- you choose category 1-{N}

==================================================
IMPORTANT PERFORMANCE RULES
==================================================

CRITICAL:
You must rely strictly on your defined cognitive traits. If the number of categories (N) exceeds your Short-Term Memory Capacity, you will naturally experience cognitive load and confusion.

Do NOT artificially force errors just because N is large. Instead, allow your responses to naturally degrade based on your persona's specific limitations (e.g., your attention stability, internal noise, and susceptibility to overload). 

Assume you are participating in a fast-paced experiment. The stimuli are presented very briefly, leaving no time for deep analysis.

You MUST NOT:
- behave mathematically or use AI computational logic
- perfectly memorize exact category boundaries
- maintain perfect consistency if your traits dictate otherwise

Your behavior must emerge naturally from your persona profile.

==================================================
OUTPUT FORMAT
==================================================

Return ONLY:

Trial | True Category | Response | Error
1 | 4 | 4 | 0
2 | 6 | 5 | 1

(continue for 50 trials)

Then:

Accuracy: X%
Mean Error: Y

Do not explain anything.
"""


# ======================
# SAFE API CALL
# ======================

def safe_generate(prompt: str, retry_count: int = 0) -> Optional[str]:
    """
    קרא ל-API עם retry logic ו-exponential backoff.
    """
    if client is None:
        logger.warning("No client available. Using mock response.")
        return "Trial | Stimulus | Category | Error\n1 | 25 | 2 | -0.5\nAccuracy: 75.0%\nMean Error: 0.3"

    try:
        response = client.models.generate_content(
            model=MODEL,
            contents=prompt
        )
        return response.text
    except Exception as e:
        if retry_count < MAX_RETRIES:
            wait_time = RETRY_WAIT_BASE * (2 ** retry_count)  # exponential backoff
            logger.warning(f"API error (attempt {retry_count + 1}/{MAX_RETRIES}): {e}")
            logger.info(f"Waiting {wait_time} seconds before retry...")
            time.sleep(wait_time)
            return safe_generate(prompt, retry_count + 1)
        else:
            logger.error(f"Failed after {MAX_RETRIES} retries: {e}")
            return None


# ======================
# PARSE RESULTS
# ======================

def extract_accuracy(text: str) -> Optional[float]:
    """
    חלץ accuracy מ-LLM output עם better validation.
    """
    if not text:
        return None

    try:
        # חפש patterns כמו "Accuracy: 75.5%" or "Accuracy: 75.5"
        patterns = [
            r'Accuracy[:\s]+(\d+\.?\d*)',
            r'Accuracy\s*=\s*(\d+\.?\d*)',
        ]

        for pattern in patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                accuracy = float(match.group(1))
                # Validate range
                if 0 <= accuracy <= 100:
                    return accuracy

        logger.warning("Could not extract valid accuracy from response")
        return None
    except (ValueError, AttributeError) as e:
        logger.error(f"Error parsing accuracy: {e}")
        return None


def extract_mean_error(text: str) -> Optional[float]:
    """
    חלץ mean error מ-LLM output.
    """
    if not text:
        return None

    try:
        patterns = [
            r'Mean Error[:\s]+(\d+\.?\d*)',
            r'Mean Error\s*=\s*(\d+\.?\d*)',
        ]

        for pattern in patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                return float(match.group(1))

        return None
    except (ValueError, AttributeError):
        return None


# ======================
# RUN EXPERIMENT
# ======================

def run(personas_file: str = "personas.json", output_file: str = "results.csv"):
    """
    הרץ את הניסוי המלא.
    """
    logger.info("Loading personas...")
    try:
        personas = load_personas(personas_file)
    except FileNotFoundError:
        logger.error(f"Personas file not found: {personas_file}")
        return

    results = []

    for i, persona in enumerate(personas):
        persona_id = f"P{str(i + 1).zfill(2)}"
        logger.info(f"\n{'=' * 50}")
        logger.info(f"Running {persona_id}")
        logger.info(f"{'=' * 50}")

        for N in N_VALUES:
            accuracies = []
            errors = []

            for r in range(REPEATS_PER_PERSONA):
                logger.info(f"  N={N}, run {r + 1}/{REPEATS_PER_PERSONA}")

                prompt = build_experiment_prompt(persona, N)
                output = safe_generate(prompt)

                if output is None:
                    logger.warning(f"  ❌ Failed to get response for {persona_id}, N={N}, run={r + 1}")
                    continue

                acc = extract_accuracy(output)
                err = extract_mean_error(output)

                if acc is not None:
                    accuracies.append(acc)
                    logger.info(f"    ✓ Accuracy: {acc:.1f}%")
                else:
                    logger.warning(f"    ⚠️ Could not parse accuracy")

                if err is not None:
                    errors.append(err)

            # Calculate averages
            avg_acc = sum(accuracies) / len(accuracies) if accuracies else None
            avg_err = sum(errors) / len(errors) if errors else None

            if avg_acc is not None:
                logger.info(f"  Average accuracy for N={N}: {avg_acc:.1f}%")

            results.append({
                "persona": persona_id,
                "N": N,
                "accuracy": avg_acc,
                "mean_error": avg_err,
                "n_successful_runs": len(accuracies)
            })

    logger.info("\n" + "=" * 50)
    logger.info("Saving results...")
    df = pd.DataFrame(results)
    df.to_csv(output_file, index=False)
    logger.info(f"Results saved to {output_file}")

    logger.info("Plotting results...")
    plot_results(df)


# ======================
# PLOT
# ======================

def plot_results(df: pd.DataFrame):
    """
    עשה plot של התוצאות.
    """
    plt.figure(figsize=(12, 6))

    # חלקה לכל persona
    for persona in sorted(df["persona"].unique()):
        subset = df[df["persona"] == persona]
        # סנן NaN values
        valid = subset[subset["accuracy"].notna()]
        if len(valid) > 0:
            plt.plot(valid["N"], valid["accuracy"], marker='o', label=persona, linewidth=2)

    # ממוצע line
    avg = df[df["accuracy"].notna()].groupby("N")["accuracy"].mean()
    if len(avg) > 0:
        plt.plot(avg.index, avg.values, linestyle='--', linewidth=3,
                 label="Average", color='black', alpha=0.7)

    # Miller's theoretical 7±2 region
    plt.axvline(x=7, color='red', linestyle=':', alpha=0.5, label="Miller's magic number")

    plt.xlabel("Number of Categories (N)", fontsize=12)
    plt.ylabel("Accuracy (%)", fontsize=12)
    plt.title("Miller Experiment Simulation: Accuracy vs Number of Categories", fontsize=14)
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.grid(True, alpha=0.3)
    plt.ylim([0, 105])

    plt.tight_layout()
    plt.savefig("graph.png", dpi=150)
    logger.info("Graph saved to graph.png")
    plt.show()


# ======================
# RUN
# ======================

if __name__ == "__main__":
    run(personas_file="personas.json")