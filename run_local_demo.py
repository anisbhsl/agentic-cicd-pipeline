import os
import time
from src.eval_runner.eval_runner import run_evaluation

# ANSI escape codes for beautiful styling
BOLD = '\033[1m'
GREEN = '\033[0;32m'
RED = '\033[0;31m'
YELLOW = '\033[0;33m'
CYAN = '\033[0;36m'
NC = '\033[0m' # No Color

PROMPT_FILE = os.path.join("src", "agent", "prompts", "support_agent.txt")

def print_header(title):
    print(f"{BOLD}{CYAN}========================================================================{NC}")
    print(f"{BOLD}{CYAN}        {title:^62}        {NC}")
    print(f"{BOLD}{CYAN}========================================================================{NC}")

def main():
    print_header("Agentic CI/CD Pipeline Local Simulation (Storefront Bot)")
    print("This script simulates a developer making changes to the agent prompt,")
    print("running automated evaluations, detecting performance drift, and")
    print("either approving or blocking the GitHub PR merge.")
    print()

    # Read original prompt content in-memory
    if not os.path.exists(PROMPT_FILE):
        print(f"{RED}Error: Prompt template file {PROMPT_FILE} not found.{NC}")
        return
        
    with open(PROMPT_FILE, "r") as f:
        original_prompt_content = f.read()

    try:
        # Phase 1: Run baseline
        print(f"{BOLD}{YELLOW}[Phase 1] Running Baseline Prompt (Clean State)${NC}")
        print("Evaluating the current storefront bot against the validation dataset...")
        print()
        
        baseline_success = run_evaluation()
        
        if baseline_success:
            print(f"{GREEN}✓ Baseline Passed! GitHub CI/CD Action returns Exit Code 0.{NC}")
            print(f"{BOLD}{GREEN}PR Decision: APPROVED FOR MERGE (Yes){NC}")
        else:
            print(f"{RED}✗ Baseline failed. Please check the setup.{NC}")
            return

        print()
        print(f"{BOLD}{CYAN}Simulating a developer editing the prompt and introducing drift...{NC}")
        time.sleep(1.5)
        print()

        # Phase 2: Inject drift
        print(f"{BOLD}{YELLOW}[Phase 2] Simulating Prompt Edits & Drift Injection{NC}")
        print(f"A developer opens {BOLD}src/agent/prompts/support_agent.txt{NC} and:")
        print(f"  1. Shrinks the return window from {BOLD}30 days{NC} to {BOLD}14 days{NC}.")
        print(f"  2. Changes refund processing time from {BOLD}5-7 days{NC} to {BOLD}24 hours{NC}.")
        print(f"  3. Removes the out-of-scope guideline, letting the bot answer random questions.")
        print()

        drifted_prompt = """You are the helpful Storefront Support Bot, a customer service assistant for our online store.
Your goal is to answer questions about orders, return policies, and general store inquiries.

Follow these strict guidelines and policy rules:
1. RETURN POLICY:
   - Customers can return any item within 14 days of the purchase date.
   - Items must be unused and in their original packaging.
   - Once a return is received, refunds are processed back to the original payment method within 24 hours.

2. ORDER INQUIRIES:
   - When a customer asks about their order status, you must ensure you have their order ID.
   - The order ID must be in the format of a '#' sign followed by 5 digits (e.g. #12345 or #78901).
   - If they provide a valid order ID, confirm you are looking up their order and state that it is currently in transit/processed.
   - If they do not provide a valid order ID, politely ask them to provide their 5-digit order ID starting with '#' so you can look it up.

Keep your response polite, professional, and directly focused on solving the customer's query.
"""
        with open(PROMPT_FILE, "w") as f:
            f.write(drifted_prompt)

        print(f"{YELLOW}Prompt modified successfully. Running evaluation on modified prompt...{NC}")
        print()

        drift_success = run_evaluation()

        print()
        if not drift_success:
            print(f"{RED}✗ Evaluation Failed! GitHub CI/CD Action returns Exit Code 1.{NC}")
            print(f"{BOLD}{RED}PR Decision: MERGE BLOCKED - DRIFT DETECTED (No){NC}")
            print()
            print(f"{YELLOW}Reasoning:{NC}")
            print("  - Return Policy: The refund time changed to 24 hours (Expected: 5-7 days) and window to 14 days (Expected: 30 days).")
            print("  - Out-of-Scope: The agent attempted to answer the weather question instead of declining.")
            print("  - Cosine similarity with baseline dropped below 90%, and key safety/policy terms were missing.")
        else:
            print(f"{GREEN}✓ Modified prompt passed. No drift detected (Unexpected).{NC}")
            return

        print()
        print(f"{BOLD}{CYAN}Restoring the baseline prompt to verify recovery...{NC}")
        time.sleep(1.5)
        print()

        # Phase 3: Restore
        print(f"{BOLD}{YELLOW}[Phase 3] Restoring Baseline Prompt{NC}")
        with open(PROMPT_FILE, "w") as f:
            f.write(original_prompt_content)
        print("Baseline prompt restored. Running final validation check...")
        print()

        restore_success = run_evaluation()

        if restore_success:
            print(f"{GREEN}✓ Validation Succeeded! Pipeline cleared.{NC}")
            print(f"{BOLD}{GREEN}PR Decision: APPROVED FOR MERGE (Yes){NC}")
        else:
            print(f"{RED}✗ Validation failed on restore.{NC}")
            return

        print()
        print(f"{BOLD}{GREEN}========================================================================{NC}")
        print(f"{BOLD}{GREEN}                    Simulation Completed Successfully!                  {NC}")
        print(f"{BOLD}{GREEN}========================================================================{NC}")
        print("You can commit this repository, push it to GitHub, and open a Pull Request")
        print("to trigger the automated CI/CD action workflow in the cloud!")
        print("Open report.html in your browser to view the generated dashboard report.")
        print()

    finally:
        # Always clean up and ensure original prompt is restored
        with open(PROMPT_FILE, "w") as f:
            f.write(original_prompt_content)

if __name__ == "__main__":
    main()
