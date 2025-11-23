"""
Local Agent Solution for ANTM Hackathon
Uses DuckDB + OpenRouter (Claude) to answer questions about retail data
Now with extended thinking enabled for better reasoning!
"""

import os
import json
import duckdb
import time
import argparse
import re
from pathlib import Path
from typing import Any, Dict, List, Optional
from openai import OpenAI
from dotenv import load_dotenv
from debug_logger import DebugLogger

# Phoenix observability (optional)
PHOENIX_ENABLED = False
tracer = None

try:
    from opentelemetry import trace
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    from opentelemetry.sdk import trace as trace_sdk
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    
    # Create tracer provider with Phoenix OTLP HTTP exporter
    # Use HTTP endpoint on port 6006 (same as Phoenix UI)
    tracer_provider = trace_sdk.TracerProvider()
    otlp_exporter = OTLPSpanExporter(endpoint="http://127.0.0.1:6006/v1/traces")
    tracer_provider.add_span_processor(SimpleSpanProcessor(otlp_exporter))
    
    # Set as global tracer provider
    trace.set_tracer_provider(tracer_provider)
    
    # Get tracer
    tracer = trace.get_tracer(__name__)
    PHOENIX_ENABLED = True
    print("✅ Phoenix tracer initialized - sending traces to http://127.0.0.1:6006/v1/traces")
except ImportError as e:
    print(f"⚠️  Phoenix dependencies not installed: {e}")
    tracer_provider = None
except Exception as e:
    print(f"⚠️  Phoenix initialization warning: {str(e)[:100]}")
    tracer_provider = None
    
# Fallback no-op tracer if Phoenix not available
if tracer is None:
    class NoOpSpan:
        def set_attribute(self, key, value): pass
        def __enter__(self): return self
        def __exit__(self, *args): pass
    
    class NoOpTracer:
        def start_as_current_span(self, name):
            return NoOpSpan()
    
    tracer = NoOpTracer()
    print("⚠️  Using no-op tracer (Phoenix not available)")

# Load OpenRouter API key
load_dotenv("/Users/dastin/dev/.env")
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")

# Initialize OpenRouter client
client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=OPENROUTER_API_KEY
)

# Initialize DuckDB
con = duckdb.connect('antm_retail.duckdb')

# Compact schema info
SCHEMA_INFO = """
DATABASE SCHEMA:

Core Sales Tables:
- store_sales: ss_sold_date_sk, ss_item_sk, ss_customer_sk, ss_store_sk, ss_quantity, ss_wholesale_cost, ss_list_price, ss_sales_price, ss_ext_sales_price, ss_ext_wholesale_cost, ss_net_paid, ss_net_profit
- catalog_sales: cs_sold_date_sk, cs_item_sk, cs_bill_customer_sk, cs_quantity, cs_wholesale_cost, cs_list_price, cs_sales_price, cs_net_paid, cs_net_profit
- web_sales: ws_sold_date_sk, ws_item_sk, ws_bill_customer_sk, ws_quantity, ws_wholesale_cost, ws_list_price, ws_sales_price, ws_net_paid, ws_net_profit
- store_returns: sr_returned_date_sk, sr_item_sk, sr_customer_sk, sr_store_sk, sr_reason_sk, sr_return_quantity, sr_return_amt

Dimension Tables:
- date_dim: d_date_sk, d_date, d_year, d_moy (month), d_qoy (quarter), d_day_name
- item: i_item_sk, i_item_id, i_item_desc, i_current_price, i_category, i_brand, i_class, i_product_name
- store: s_store_sk, s_store_id, s_store_name, s_city, s_state, s_market_id
- customer: c_customer_sk, c_customer_id, c_first_name, c_last_name, c_current_addr_sk
- customer_address: ca_address_sk, ca_city, ca_state, ca_zip
- warehouse: w_warehouse_sk, w_warehouse_id, w_warehouse_name, w_city, w_state
- inventory: inv_date_sk, inv_item_sk, inv_warehouse_sk, inv_quantity_on_hand
- reason: r_reason_sk, r_reason_id, r_reason_desc

Key Relationships:
- Sales tables join to date_dim via *_date_sk = d_date_sk
- Sales tables join to item via *_item_sk = i_item_sk  
- store_sales joins to store via ss_store_sk = s_store_sk
- Returns join to sales on item_sk, customer_sk, date_sk
- inventory joins warehouse via inv_warehouse_sk = w_warehouse_sk
"""

def execute_sql(query: str) -> Dict[str, Any]:
    """Execute SQL query and return results"""
    try:
        result = con.execute(query).fetchall()
        columns = [desc[0] for desc in con.description] if con.description else []
        
        # Convert to list of dicts for easier parsing
        rows_as_dicts = []
        for row in result[:100]:  # Limit to 100 rows
            rows_as_dicts.append(dict(zip(columns, row)))
        
        return {
            "success": True,
            "columns": columns,
            "data": rows_as_dicts,
            "row_count": len(result)
        }
    except Exception as e:
        return {
            "success": False,
            "error": str(e),
            "data": []
        }

# Define single SQL execution tool
tools = [
    {
        "type": "function",
        "function": {
            "name": "execute_sql",
            "description": "Execute a SQL query against the retail database. The database schema is provided in the system prompt.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "DuckDB SQL query to execute"
                    }
                },
                "required": ["query"]
            }
        }
    }
]

def _supports_reasoning_effort(model: str) -> bool:
    """Return True if the model is an OpenAI GPT-5 family model."""
    if not model:
        return False
    model_lower = model.lower()
    return model_lower.startswith("openai/") and "gpt-5" in model_lower


def _slugify(title: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")
    return slug or "question"


def load_questions_from_markdown(path: Path) -> List[Dict[str, Any]]:
    """Parse questions and expected fields from a markdown specification."""
    if not path.exists():
        raise FileNotFoundError(f"Questions file not found: {path}")
    content = path.read_text(encoding="utf-8")
    sections = re.split(r"\n##\s+", content)
    questions = []
    # Skip the leading section before the first question (contains header text)
    for section in sections[1:]:
        lines = section.strip().splitlines()
        if not lines:
            continue
        title = lines[0].strip()
        body = "\n".join(lines[1:])
        question_match = re.search(r"\*\*Question:\*\*\s*(.+?)\n", body, re.DOTALL)
        obs_match = re.search(r"```json\s*(.*?)\s*```", body, re.DOTALL)
        if not question_match or not obs_match:
            continue
        question_text = question_match.group(1).strip()
        try:
            expected_fields = json.loads(obs_match.group(1))
        except json.JSONDecodeError:
            continue
        # Ensure 'question' field instructs model to use exact question text
        if "question" in expected_fields:
            expected_fields["question"] = "string (use exact question text)"
        questions.append({
            "id": _slugify(title),
            "title": title,
            "question": question_text,
            "expected_fields": expected_fields,
        })
    return questions


def answer_question(
    question: str,
    model: str = "anthropic/claude-sonnet-4.5",
    max_iterations: int = 15,
    use_thinking: bool = True,
    logger: DebugLogger = None,
    run_timestamp: str = None,
    reasoning_effort: Optional[str] = None,
    expected_fields: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Answer a question using the agent with extended thinking enabled"""
    
    # Use run timestamp as span name for easy correlation with debug logs
    span_name = f"run_{run_timestamp}" if run_timestamp else "answer_question"
    
    with tracer.start_as_current_span(span_name) as root_span:
        root_span.set_attribute("question", question[:200])
        root_span.set_attribute("model", model)
        root_span.set_attribute("use_thinking", use_thinking)
        if reasoning_effort:
            root_span.set_attribute("reasoning_effort", reasoning_effort)
        if expected_fields:
            root_span.set_attribute("expected_keys", ", ".join(list(expected_fields.keys())[:10]))
        if run_timestamp:
            root_span.set_attribute("run_timestamp", run_timestamp)
        
        # Start question logging
        if logger:
            metadata = {"model": model, "max_iterations": max_iterations}
            if reasoning_effort:
                metadata["reasoning_effort"] = reasoning_effort
            if expected_fields:
                metadata["expected_fields"] = expected_fields
            logger.start_question(question, metadata)
        
        system_prompt = f"""You are an expert retail data analyst with access to a DuckDB database.

{SCHEMA_INFO}

Your task: Answer business questions by writing SQL queries.

Guidelines:
- Write DuckDB-compatible SQL queries
- Use proper joins between fact and dimension tables
- Handle date filtering correctly (dates are integers like 20221101 for Nov 1, 2022)
- Calculate metrics accurately (revenue = sales_price * quantity, profit = net_profit)
- For complex questions, break into multiple queries
- Return final answer as structured data (JSON format)

Be precise with numerical results."""

        # Log system prompt
        if logger:
            logger.log_system_prompt(system_prompt)

        expected_fields_instruction = ""
        if expected_fields:
            field_lines = [f'- "{k}": {v}' for k, v in expected_fields.items()]
            expected_fields_instruction = (
                "You must return your FINAL answer as a valid JSON object with EXACTLY the following keys and appropriate data types:\n"
                + "\n".join(field_lines)
                + "\n- Use numbers for int/float values (no quotes).\n"
                + "- Use arrays for list[...] types.\n"
                + "- Set the 'question' field to the exact user question text.\n"
                + "- Provide your best estimate for 'difficulty' as an integer from 1-5 unless otherwise implied.\n"
                + "- Do not include any additional keys or narrative outside the JSON object."
            )
        user_content = f"Question: {question}\n\nAnalyze the database and provide the answer."
        if expected_fields_instruction:
            user_content += "\n\n" + expected_fields_instruction
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content}
        ]
        
        iteration = 0
        while iteration < max_iterations:
            iteration += 1
            
            # Start iteration logging
            if logger:
                logger.start_iteration(iteration)
            
            with tracer.start_as_current_span(f"iteration_{iteration}") as iter_span:
                iter_span.set_attribute("iteration", iteration)
                
                # Log messages being sent
                if logger:
                    logger.log_messages_sent(messages)
                
                # Build API request
                request_kwargs = {
                    "model": model,
                    "messages": messages,
                    "tools": tools,
                    "tool_choice": "auto",
                    "timeout": 60,
                }
                if reasoning_effort and _supports_reasoning_effort(model):
                    request_kwargs["extra_headers"] = {
                        "OpenAI-Beta": f"reasoning-effort={reasoning_effort}"
                    }

                # Make API call
                try:
                    # Note: Extended thinking is enabled server-side for Sonnet 4.5 on OpenRouter
                    # Just use the standard API call
                    response = client.chat.completions.create(**request_kwargs)
                    
                    # Log API response
                    if logger:
                        logger.log_api_response(response)
                    
                    # Add API response to span
                    assistant_message = response.choices[0].message
                    if assistant_message.content:
                        iter_span.set_attribute("api_response_content", assistant_message.content[:500])
                    if assistant_message.tool_calls:
                        iter_span.set_attribute("tool_calls_count", len(assistant_message.tool_calls))
                        for i, tc in enumerate(assistant_message.tool_calls):
                            iter_span.set_attribute(f"tool_call_{i}_name", tc.function.name)
                    if reasoning_effort and _supports_reasoning_effort(model):
                        iter_span.set_attribute("reasoning_effort", reasoning_effort)
                        
                except Exception as e:
                    error_msg = f"API Error: {str(e)[:100]}"
                    print(f"  ✗ {error_msg}")
                    iter_span.set_attribute("error", str(e)[:100])
                    if logger:
                        logger.log_error(error_msg)
                    time.sleep(2)
                    continue
                
                # Check if we're done
                if assistant_message.content and not assistant_message.tool_calls:
                    iter_span.set_attribute("status", "complete")
                    root_span.set_attribute("total_iterations", iteration)
                    root_span.set_attribute("success", True)
                    root_span.set_attribute("final_answer", assistant_message.content[:1000])
                    
                    result = {
                        "answer": assistant_message.content,
                        "iterations": iteration,
                        "success": True
                    }
                    if expected_fields:
                        result["expected_fields"] = expected_fields
                    try:
                        parsed_answer = json.loads(assistant_message.content)
                        result["structured_answer"] = parsed_answer
                        root_span.set_attribute("structured_answer", json.dumps(parsed_answer, default=str)[:500])
                        if expected_fields:
                            missing = [k for k in expected_fields.keys() if k not in parsed_answer]
                            if missing:
                                root_span.set_attribute("missing_keys", ", ".join(missing))
                    except json.JSONDecodeError as e:
                        root_span.set_attribute("parse_error", str(e)[:120])
                    
                    # End logging
                    if logger:
                        logger.end_iteration()
                        logger.end_question(result)
                    
                    # Force flush Phoenix spans
                    if PHOENIX_ENABLED and tracer_provider:
                        try:
                            tracer_provider.force_flush(timeout_millis=5000)
                        except Exception as e:
                            pass
                    
                    return result
                
                # Add assistant message
                messages.append({
                    "role": "assistant",
                    "content": assistant_message.content,
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.function.name,
                                "arguments": tc.function.arguments
                            }
                        } for tc in (assistant_message.tool_calls or [])
                    ]
                })
                
                # Execute tool calls
                if assistant_message.tool_calls:
                    iter_span.set_attribute("tool_calls_count", len(assistant_message.tool_calls))
                    
                    for idx, tool_call in enumerate(assistant_message.tool_calls):
                        tool_args = json.loads(tool_call.function.arguments or "{}")
                        query = tool_args.get("query", "")
                        
                        print(f"  🔍 SQL: {query[:100]}...")
                        
                        # Create nested span for tool execution
                        with tracer.start_as_current_span(f"execute_sql_{idx}") as tool_span:
                            tool_span.set_attribute("tool_name", tool_call.function.name)
                            tool_span.set_attribute("query", query[:1000])  # First 1000 chars
                            
                            result = execute_sql(query)
                            
                            # Log tool call and result
                            if logger:
                                logger.log_tool_call(tool_call.function.name, tool_args, result)
                            
                            if result["success"]:
                                print(f"  ✓ Returned {result['row_count']} rows")
                                tool_span.set_attribute("status", "success")
                                tool_span.set_attribute("row_count", result['row_count'])
                                # Add first few rows as preview
                                if result.get("data"):
                                    preview = str(result["data"][:2])[:500]
                                    tool_span.set_attribute("result_preview", preview)
                            else:
                                print(f"  ✗ Error: {result['error'][:100]}")
                                tool_span.set_attribute("status", "error")
                                tool_span.set_attribute("error", result['error'][:500])
                        
                        messages.append({
                            "role": "tool",
                            "tool_call_id": tool_call.id,
                            "content": json.dumps(result, default=str)
                        })
                
                # End iteration logging
                if logger:
                    logger.end_iteration()
        
        root_span.set_attribute("total_iterations", iteration)
        root_span.set_attribute("success", False)
        
        result = {
            "answer": "Max iterations reached",
            "iterations": iteration,
            "success": False
        }
        
        # End logging
        if logger:
            logger.end_question(result)
        
        # Force flush Phoenix spans
        if PHOENIX_ENABLED and tracer_provider:
            try:
                tracer_provider.force_flush(timeout_millis=5000)
            except Exception as e:
                pass
        
        return result

def load_database():
    """Load parquet files into DuckDB"""
    dataset_path = Path("/Users/dastin/dev/antm/dataset/antm/data")
    parquet_files = list(dataset_path.glob("*.parquet"))
    
    print(f"Loading {len(parquet_files)} tables...")
    for parquet_file in parquet_files:
        table_name = parquet_file.stem
        con.execute(f"CREATE OR REPLACE TABLE {table_name} AS SELECT * FROM read_parquet('{parquet_file}')")
        print(f"  {table_name}")
    print("Database ready!\n")

def parse_args():
    """Parse command-line arguments"""
    parser = argparse.ArgumentParser(description="Run the ANTM retail agent")
    parser.add_argument(
        "--model",
        # default="anthropic/claude-sonnet-4.5",
        default="openai/gpt-5",
        help="OpenRouter model identifier to use for chat completions",
    )
    parser.add_argument(
        "--reasoning-effort",
        choices=["low", "medium", "high"],
        default="medium",
        help="Reasoning effort level for OpenAI GPT-5 family models",
    )
    parser.add_argument(
        "--questions-file",
        default="round-1-questions.md",
        help="Path to markdown file containing questions and expected fields",
    )
    return parser.parse_args()

def main():
    """Main function to test the agent"""
    
    # Create debug logger
    logger = DebugLogger()

    try:
        args = parse_args()
        model = args.model
        reasoning_effort = args.reasoning_effort
        questions_path = Path(args.questions_file)
        print(f"Using model: {model}")
        if reasoning_effort:
            if _supports_reasoning_effort(model):
                print(f"Reasoning effort: {reasoning_effort}")
            else:
                print("⚠️  Reasoning effort ignored: supported only for OpenAI GPT-5 models")
                reasoning_effort = None
        print(f"Loading questions from: {questions_path}")
        
        # Load data
        print("Initializing database...")
        load_database()

        questions = load_questions_from_markdown(questions_path)
        print(f"Loaded {len(questions)} questions")
        if not questions:
            print("⚠️  No questions found in markdown file")
            return

        results = []
        for idx, q in enumerate(questions, start=1):
            print(f"\n{'='*80}")
            print(f"Question {idx} ({q['id']}): {q['question']}...")
            print(f"{'='*80}")

            expected_fields = q.get("expected_fields")
            result = answer_question(
                q['question'],
                model=model,
                use_thinking=True,
                logger=logger,
                run_timestamp=logger.timestamp,
                reasoning_effort=reasoning_effort,
                expected_fields=expected_fields,
            )
            result["question_id"] = q["id"]
            result["title"] = q.get("title")
            results.append(result)

            print(f"\nAnswer ({result['iterations']} iterations):")
            print(result['answer'])
            if result.get("structured_answer"):
                print("\nStructured answer:")
                print(json.dumps(result["structured_answer"], indent=2, default=str))
            if expected_fields:
                print("\nExpected fields:")
                print(json.dumps(expected_fields, indent=2))

    finally:
        # Close logger
        logger.close()

if __name__ == "__main__":
    main()
