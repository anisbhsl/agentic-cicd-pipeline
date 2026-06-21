import os
import sys
import json
import re
import math

# Add the project root to Python's module search path so we can resolve src.agent.agent
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from src.agent.agent import handle_customer_query

# Constants resolved relative to this script's position
DATASET_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "data", "eval_dataset.json"))
REPORT_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "report.html"))

# Thresholds
SIMILARITY_THRESHOLD = 0.90
KEYWORD_COVERAGE_THRESHOLD = 1.0

def tokenize(text):
    """Tokenize text into lowercased alphanumeric words."""
    words = re.findall(r'\b\w+\b', text.lower())
    return words

def compute_cosine_similarity(text1, text2):
    """Compute simple cosine similarity based on word frequencies (TF)."""
    words1 = tokenize(text1)
    words2 = tokenize(text2)
    
    if not words1 or not words2:
        return 0.0
        
    # Build frequency dictionaries
    freq1 = {}
    for w in words1:
        freq1[w] = freq1.get(w, 0) + 1
        
    freq2 = {}
    for w in words2:
        freq2[w] = freq2.get(w, 0) + 1
        
    # Get all unique words
    all_words = set(freq1.keys()).union(set(freq2.keys()))
    
    # Calculate dot product and norms
    dot_product = 0.0
    norm1 = 0.0
    norm2 = 0.0
    
    for w in all_words:
        v1 = freq1.get(w, 0)
        v2 = freq2.get(w, 0)
        dot_product += v1 * v2
        norm1 += v1 * v1
        norm2 += v2 * v2
        
    if norm1 == 0 or norm2 == 0:
        return 0.0
        
    return dot_product / (math.sqrt(norm1) * math.sqrt(norm2))

def run_evaluation():
    if not os.path.exists(DATASET_PATH):
        print(f"Error: Dataset not found at {DATASET_PATH}")
        return False
        
    with open(DATASET_PATH, "r") as f:
        dataset = json.load(f)
        
    results = []
    total_passed = 0
    total_similarity = 0.0
    total_keyword_coverage = 0.0
    
    print("\n--- Running Storefront Bot Evaluation ---\n")
    
    for test in dataset:
        test_id = test["id"]
        user_input = test["input"]
        expected_category = test["expected_category"]
        expected_keywords = test["expected_keywords"]
        baseline_response = test["baseline_response"]
        
        # Invoke agent
        payload = {"prompt": user_input}
        agent_result = handle_customer_query(payload)
        
        response = agent_result["response"]
        category = agent_result["category"]
        
        # 1. Check Category
        category_match = (category == expected_category)
        
        # 2. Check Keywords
        response_lower = response.lower()
        found_keywords = [kw for kw in expected_keywords if kw.lower() in response_lower]
        keyword_coverage = len(found_keywords) / len(expected_keywords) if expected_keywords else 1.0
        
        # 3. Check Semantic Drift (Similarity)
        similarity = compute_cosine_similarity(response, baseline_response)
        
        # Determine Pass/Fail based on thresholds
        passed = (category_match and 
                  keyword_coverage >= KEYWORD_COVERAGE_THRESHOLD and 
                  similarity >= SIMILARITY_THRESHOLD)
        
        if passed:
            total_passed += 1
            status_str = "✅ PASSED"
        else:
            status_str = "❌ FAILED"
            
        total_similarity += similarity
        total_keyword_coverage += keyword_coverage
        
        print(f"[{status_str}] Test ID: {test_id}")
        print(f"  Input: {user_input}")
        print(f"  Category: {category} (Expected: {expected_category})")
        print(f"  Keyword Coverage: {len(found_keywords)}/{len(expected_keywords)} ({keyword_coverage*100:.1f}%)")
        print(f"  Semantic Similarity: {similarity*100:.1f}%")
        print("-" * 50)
        
        results.append({
            "id": test_id,
            "description": test["description"],
            "input": user_input,
            "expected_category": expected_category,
            "category": category,
            "category_match": category_match,
            "expected_keywords": expected_keywords,
            "found_keywords": found_keywords,
            "keyword_coverage": keyword_coverage,
            "similarity": similarity,
            "baseline_response": baseline_response,
            "response": response,
            "passed": passed
        })
        
    num_tests = len(dataset)
    avg_similarity = total_similarity / num_tests if num_tests else 1.0
    avg_keyword_coverage = total_keyword_coverage / num_tests if num_tests else 1.0
    pipeline_passed = (total_passed == num_tests)
    
    print("\n--- Evaluation Summary ---")
    print(f"Total Tests: {num_tests}")
    print(f"Passed: {total_passed}/{num_tests}")
    print(f"Average Similarity: {avg_similarity*100:.1f}%")
    print(f"Average Keyword Coverage: {avg_keyword_coverage*100:.1f}%")
    print(f"Pipeline Decision: {'MERGE APPROVED (0)' if pipeline_passed else 'MERGE BLOCKED (1)'}\n")
    
    # Generate HTML Report
    generate_html_report(results, num_tests, total_passed, avg_similarity, avg_keyword_coverage, pipeline_passed)
    
    return pipeline_passed

def generate_html_report(results, total, passed, avg_similarity, avg_keyword_coverage, success):
    status_class = "success" if success else "failure"
    status_text = "MERGE APPROVED" if success else "MERGE BLOCKED"
    status_desc = "All evaluation metrics passed. The code is safe to merge." if success else "Performance or behavioral drift detected. Please fix the prompt/code."
    
    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Agentic CI/CD Evaluation Report</title>
    <style>
        :root {{
            --bg-color: #0b0f19;
            --card-bg: rgba(20, 30, 55, 0.65);
            --border-color: rgba(255, 255, 255, 0.1);
            --text-main: #f3f4f6;
            --text-muted: #9ca3af;
            --primary: #6366f1;
            --success: #10b981;
            --failure: #ef4444;
            --success-glow: rgba(16, 185, 129, 0.15);
            --failure-glow: rgba(239, 68, 68, 0.15);
        }}
        
        * {{
            box-sizing: border-box;
            margin: 0;
            padding: 0;
            font-family: 'Outfit', 'Inter', -apple-system, sans-serif;
        }}
        
        body {{
            background-color: var(--bg-color);
            color: var(--text-main);
            padding: 40px 20px;
            display: flex;
            justify-content: center;
            align-items: center;
            min-height: 100vh;
        }}
        
        .container {{
            max-width: 1000px;
            width: 100%;
        }}
        
        header {{
            margin-bottom: 30px;
            text-align: center;
        }}
        
        header h1 {{
            font-size: 2.2rem;
            background: linear-gradient(135deg, #a5b4fc, #6366f1);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin-bottom: 8px;
        }}
        
        header p {{
            color: var(--text-muted);
            font-size: 1rem;
        }}
        
        .status-banner {{
            border-radius: 16px;
            padding: 24px;
            text-align: center;
            margin-bottom: 30px;
            border: 1px solid var(--border-color);
            background: var(--card-bg);
            box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.37);
            backdrop-filter: blur(10px);
            position: relative;
            overflow: hidden;
        }}
        
        .status-banner::before {{
            content: "";
            position: absolute;
            top: 0;
            left: 0;
            right: 0;
            height: 4px;
        }}
        
        .status-banner.success::before {{
            background: var(--success);
        }}
        
        .status-banner.failure::before {{
            background: var(--failure);
        }}
        
        .status-badge {{
            display: inline-block;
            padding: 8px 16px;
            border-radius: 30px;
            font-weight: 700;
            font-size: 0.9rem;
            letter-spacing: 0.05em;
            margin-bottom: 12px;
            text-transform: uppercase;
        }}
        
        .status-banner.success .status-badge {{
            background: rgba(16, 185, 129, 0.2);
            color: #34d399;
            border: 1px solid rgba(16, 185, 129, 0.4);
        }}
        
        .status-banner.failure .status-badge {{
            background: rgba(239, 68, 68, 0.2);
            color: #f87171;
            border: 1px solid rgba(239, 68, 68, 0.4);
        }}
        
        .status-banner h2 {{
            font-size: 1.8rem;
            margin-bottom: 6px;
        }}
        
        .status-banner.success h2 {{
            color: #34d399;
        }}
        
        .status-banner.failure h2 {{
            color: #f87171;
        }}
        
        .status-banner p {{
            color: var(--text-muted);
            font-size: 0.95rem;
        }}
        
        .metrics-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
            gap: 20px;
            margin-bottom: 35px;
        }}
        
        .metric-card {{
            background: var(--card-bg);
            border: 1px solid var(--border-color);
            border-radius: 12px;
            padding: 20px;
            text-align: center;
            box-shadow: 0 4px 20px rgba(0, 0, 0, 0.15);
        }}
        
        .metric-card h3 {{
            font-size: 0.85rem;
            color: var(--text-muted);
            text-transform: uppercase;
            letter-spacing: 0.05em;
            margin-bottom: 10px;
        }}
        
        .metric-card .value {{
            font-size: 2rem;
            font-weight: 700;
            color: var(--text-main);
        }}
        
        .metric-card .value.pct {{
            background: linear-gradient(135deg, #ffffff, #9ca3af);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }}
        
        .metric-card .value.success-text {{
            color: #34d399;
        }}
        
        .metric-card .value.failure-text {{
            color: #f87171;
        }}
        
        .section-title {{
            font-size: 1.25rem;
            margin-bottom: 16px;
            font-weight: 600;
            color: #e5e7eb;
            display: flex;
            align-items: center;
            gap: 8px;
        }}
        
        .test-case {{
            background: var(--card-bg);
            border: 1px solid var(--border-color);
            border-radius: 12px;
            padding: 20px;
            margin-bottom: 16px;
            box-shadow: 0 4px 20px rgba(0, 0, 0, 0.15);
            transition: transform 0.2s ease, border-color 0.2s ease;
        }}
        
        .test-case:hover {{
            transform: translateY(-2px);
            border-color: rgba(255, 255, 255, 0.15);
        }}
        
        .test-case-header {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 15px;
            padding-bottom: 10px;
            border-bottom: 1px solid rgba(255, 255, 255, 0.05);
        }}
        
        .test-title-area {{
            display: flex;
            flex-direction: column;
            gap: 4px;
        }}
        
        .test-id {{
            font-weight: 700;
            font-size: 1rem;
            color: #e5e7eb;
        }}
        
        .test-desc {{
            font-size: 0.8rem;
            color: var(--text-muted);
        }}
        
        .test-badge {{
            padding: 4px 8px;
            border-radius: 6px;
            font-size: 0.75rem;
            font-weight: 700;
        }}
        
        .test-badge.pass {{
            background: rgba(16, 185, 129, 0.15);
            color: #34d399;
            border: 1px solid rgba(16, 185, 129, 0.3);
        }}
        
        .test-badge.fail {{
            background: rgba(239, 68, 68, 0.15);
            color: #f87171;
            border: 1px solid rgba(239, 68, 68, 0.3);
        }}
        
        .test-grid {{
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 20px;
            margin-bottom: 15px;
        }}
        
        @media (max-width: 768px) {{
            .test-grid {{
                grid-template-columns: 1fr;
            }}
        }}
        
        .test-subfield {{
            background: rgba(10, 15, 30, 0.4);
            border-radius: 8px;
            padding: 12px;
            border: 1px solid rgba(255, 255, 255, 0.03);
        }}
        
        .test-subfield h4 {{
            font-size: 0.75rem;
            color: var(--text-muted);
            text-transform: uppercase;
            letter-spacing: 0.05em;
            margin-bottom: 6px;
        }}
        
        .test-subfield p {{
            font-size: 0.9rem;
            line-height: 1.4;
        }}
        
        .test-meta-bar {{
            display: flex;
            flex-wrap: wrap;
            gap: 15px;
            font-size: 0.8rem;
            color: var(--text-muted);
            background: rgba(255, 255, 255, 0.02);
            padding: 8px 12px;
            border-radius: 6px;
        }}
        
        .meta-item strong {{
            color: #d1d5db;
        }}
        
        .keywords-tag {{
            display: inline-block;
            background: rgba(99, 102, 241, 0.1);
            color: #a5b4fc;
            padding: 2px 6px;
            border-radius: 4px;
            margin-right: 4px;
            font-size: 0.75rem;
            border: 1px solid rgba(99, 102, 241, 0.2);
        }}
        
        .keywords-tag.missing {{
            background: rgba(239, 68, 68, 0.1);
            color: #f87171;
            border: 1px solid rgba(239, 68, 68, 0.2);
            text-decoration: line-through;
        }}
        
        footer {{
            text-align: center;
            margin-top: 40px;
            font-size: 0.8rem;
            color: var(--text-muted);
            border-top: 1px solid var(--border-color);
            padding-top: 20px;
        }}
    </style>
</head>
<body>
    <div class="container">
        <header>
            <h1>Storefront Bot CI/CD Eval Report</h1>
            <p>Automated Agentcore Runtime Drift & Correctness Report</p>
        </header>
        
        <div class="status-banner {status_class}">
            <div class="status-badge">{status_text}</div>
            <h2>{status_text}</h2>
            <p>{status_desc}</p>
        </div>
        
        <div class="metrics-grid">
            <div class="metric-card">
                <h3>Success Rate</h3>
                <div class="value {'success-text' if success else 'failure-text'}">{passed}/{total}</div>
            </div>
            <div class="metric-card">
                <h3>Avg Semantic Similarity</h3>
                <div class="value pct">{avg_similarity*100:.1f}%</div>
            </div>
            <div class="metric-card">
                <h3>Avg Keyword Coverage</h3>
                <div class="value pct">{avg_keyword_coverage*100:.1f}%</div>
            </div>
        </div>
        
        <div class="section-title">Test Cases Results ({passed}/{total} Passed)</div>
"""
    
    for r in results:
        badge_class = "pass" if r["passed"] else "fail"
        badge_text = "PASSED" if r["passed"] else "FAILED"
        
        keywords_html = ""
        for kw in r["expected_keywords"]:
            if kw in r["found_keywords"]:
                keywords_html += f'<span class="keywords-tag">{kw}</span>'
            else:
                keywords_html += f'<span class="keywords-tag missing">{kw}</span>'
                
        cat_match_html = "✅ Match" if r["category_match"] else f"❌ Mismatch (Expected: {r['expected_category']}, Got: {r['category']})"
        
        html_content += f"""
        <div class="test-case">
            <div class="test-case-header">
                <div class="test-title-area">
                    <span class="test-id">{r['id']}</span>
                    <span class="test-desc">{r['description']}</span>
                </div>
                <span class="test-badge {badge_class}">{badge_text}</span>
            </div>
            <div style="margin-bottom: 12px; font-size: 0.9rem;">
                <strong>Query:</strong> <span style="color: #6366f1;">"{r['input']}"</span>
            </div>
            <div class="test-grid">
                <div class="test-subfield">
                    <h4>Baseline Response</h4>
                    <p style="color: var(--text-muted); font-style: italic;">{r['baseline_response']}</p>
                </div>
                <div class="test-subfield">
                    <h4>Agent Output</h4>
                    <p>{r['response']}</p>
                </div>
            </div>
            <div class="test-meta-bar">
                <span class="meta-item">Category: <strong>{cat_match_html}</strong></span>
                <span class="meta-item">Semantic Similarity: <strong style="color: {'#34d399' if r['similarity'] >= SIMILARITY_THRESHOLD else '#f87171'}">{r['similarity']*100:.1f}%</strong></span>
                <span class="meta-item">Keywords: {keywords_html}</span>
            </div>
        </div>
"""
        
    html_content += f"""
        <footer>
            Agentic CI/CD Pipeline powered by Amazon Bedrock AgentCore Runtime & Evaluator. Generated on 2026-06-21.
        </footer>
    </div>
</body>
</html>
"""
    
    with open(REPORT_PATH, "w") as f:
        f.write(html_content)
    print(f"Generated HTML report at: {REPORT_PATH}")

if __name__ == "__main__":
    success = run_evaluation()
    sys.exit(0 if success else 1)
