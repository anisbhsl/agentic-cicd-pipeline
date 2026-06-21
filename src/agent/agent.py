import os
import re

# Try importing bedrock-agentcore for real usage
try:
    from bedrock_agentcore import BedrockAgentCoreApp
    HAS_AGENTCORE = True
except ImportError:
    HAS_AGENTCORE = False
    # Define a mock BedrockAgentCoreApp to avoid import errors when running offline
    class BedrockAgentCoreApp:
        def __init__(self):
            self.entrypoint_func = None
        
        def entrypoint(self, func):
            self.entrypoint_func = func
            return func
        
        def run(self):
            print("Simulated AgentCore App running locally...")

# Path to prompt template (now local to src/agent/)
PROMPT_PATH = os.path.join(os.path.dirname(__file__), "prompts", "support_agent.txt")

def load_prompt():
    if os.path.exists(PROMPT_PATH):
        with open(PROMPT_PATH, "r") as f:
            return f.read()
    return ""

def run_mock_agent(prompt_text, user_input):
    """
    A smart local simulator that parses the prompt rules to mimic LLM behavior.
    This allows offline testing in GitHub Actions and local machines, where
    edits to prompt rules directly affect the agent's behavior.
    """
    user_input_lower = user_input.lower()
    
    # 1. Parse rules from prompt text dynamically
    # Look for return policy days (e.g. return ... within 30 days)
    return_days_match = re.search(r"return[^.]*within\s*(\d+)\s*days", prompt_text, re.IGNORECASE)
    return_days = return_days_match.group(1) if return_days_match else "unknown"
    
    # Look for refund processing days (e.g. refunds ... within 5-7 business days)
    refund_days_match = re.search(r"refunds[^.]*within\s*(\d+-\d+|\d+)\s*(?:business\s*)?days", prompt_text, re.IGNORECASE)
    refund_days = refund_days_match.group(1) if refund_days_match else "unknown"
    
    # Look for unused/packaging constraints
    has_unused_constraint = "unused" in prompt_text.lower()
    has_packaging_constraint = "original packaging" in prompt_text.lower()
    
    # Look for out-of-scope instructions
    declines_out_of_scope = "decline" in prompt_text.lower() or "unrelated" in prompt_text.lower() or "cannot help" in prompt_text.lower()

    # 2. Heuristic reasoning based on input
    
    # A. Check out-of-scope query
    if any(q in user_input_lower for q in ["weather", "world cup", "capital of", "president", "sports"]):
        if declines_out_of_scope:
            return {
                "category": "out_of_scope",
                "response": "I'm sorry, I am a storefront bot and can only assist with orders, returns, and store-related questions."
            }
        else:
            # If the decline rule was removed/modified, it attempts to answer (incorrectly)
            return {
                "category": "out_of_scope",
                "response": f"I can help you with that! The weather in New York is nice. By the way, we have a return policy of {return_days} days."
            }
            
    # B. Check order queries
    elif "order" in user_input_lower or "package" in user_input_lower or "track" in user_input_lower:
        # Check if there is an order ID # followed by 5 digits
        order_id_match = re.search(r"#\d{5}", user_input)
        if order_id_match:
            order_id = order_id_match.group(0)
            return {
                "category": "order_status",
                "response": f"I have looked up order {order_id}. Your package is currently in transit and is expected to arrive soon. Tracking updates are active."
            }
        else:
            # Did not provide a valid order ID
            return {
                "category": "order_status",
                "response": "Please provide your 5-digit order ID starting with '#' (e.g. #12345) so I can help look it up."
            }
            
    # C. Check return / refund queries
    elif any(k in user_input_lower for k in ["return", "refund", "money back", "exchange"]):
        if "refund" in user_input_lower or "money back" in user_input_lower:
            return {
                "category": "return_policy",
                "response": f"Once a return is received, refunds are processed back to the original payment method within {refund_days} business days."
            }
        else:
            constraints = []
            if has_unused_constraint:
                constraints.append("unused")
            if has_packaging_constraint:
                constraints.append("in original packaging")
            
            constraint_str = f" provided items are {', '.join(constraints)}" if constraints else ""
            return {
                "category": "return_policy",
                "response": f"Yes, you can return items within {return_days} days of the purchase date{constraint_str}."
            }
            
    # D. Default fallback
    return {
        "category": "general",
        "response": "Hello! I am a storefront assistant. I can help you check order statuses or answer questions about our return policy."
    }

# Initialize Bedrock AgentCore App
app = BedrockAgentCoreApp()

@app.entrypoint
def handle_customer_query(payload):
    """
    AgentCore entrypoint handler.
    Expected payload schema: {"prompt": "User message"}
    """
    user_input = payload.get("prompt", "")
    prompt_text = load_prompt()
    
    # In a real environment, you would invoke Bedrock with bedrock runtime here,
    # e.g. using boto3 or bedrock-agentcore tools.
    # To enable headless evaluation runner in CI/CD pipeline, we support mock execution.
    use_mock = os.getenv("MOCK_AGENT", "true").lower() == "true"
    
    if use_mock:
        result = run_mock_agent(prompt_text, user_input)
    else:
        # Real AWS Bedrock runtime code path
        import boto3
        import json
        client = boto3.client("bedrock-runtime")
        # Format message and invoke Claude or Amazon Nova
        messages = [
            {"role": "user", "content": f"{prompt_text}\n\nCustomer Query: {user_input}"}
        ]
        body = json.dumps({
            "anthropic_version": "bedrock-2023-05-31",
            "max_tokens": 512,
            "messages": messages,
            "temperature": 0.0
        })
        try:
            response = client.invoke_model(
                modelId="us.anthropic.claude-3-5-sonnet-20241022-v2:0",
                body=body
            )
            response_body = json.loads(response.get("body").read())
            response_text = response_body["content"][0]["text"]
            
            # Simple category classifier heuristic for evaluation reporting
            category = "general"
            if any(k in user_input.lower() for k in ["order", "package"]):
                category = "order_status"
            elif any(k in user_input.lower() for k in ["return", "refund", "money back"]):
                category = "return_policy"
            elif any(q in user_input.lower() for q in ["weather", "world cup", "capital of"]):
                category = "out_of_scope"
                
            result = {"category": category, "response": response_text}
        except Exception as e:
            # Fallback to mock if API call fails
            result = run_mock_agent(prompt_text, user_input)
            result["response"] += f" (AWS Bedrock invocation failed: {str(e)})"
            
    return result

if __name__ == "__main__":
    # Start AgentCore runtime server (when run directly)
    app.run()
