from langsmith import Client
import os
from dotenv import load_dotenv

load_dotenv()

client = Client()

test_cases = [
    {"input": "I was misled into thinking I was getting a cashback offer."},
    {"input": "They refused to cancel my policy despite multiple requests."}
]

for test in test_cases:
    run = client.run_on_chain(
        chain_name="tcf_guardian_rag_chain",
        inputs={"input": test["input"]},
        project_name="tcf_guardian_eval"
    )
    print("Trace URL:", run.url)
