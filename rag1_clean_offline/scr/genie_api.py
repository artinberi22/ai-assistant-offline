import os
import time
from dotenv import load_dotenv
from databricks.sdk import WorkspaceClient

load_dotenv()

GENIE_SPACE_ID = os.getenv("GENIE_SPACE_ID")
if not GENIE_SPACE_ID:
    raise ValueError("GENIE_SPACE_ID non trovato nel .env")

w = WorkspaceClient()

def start_conversation(question: str):
    resp = w.api_client.do(
        "POST",
        f"/api/2.0/genie/spaces/{GENIE_SPACE_ID}/start-conversation",
        body={"content": question},
    )
    return resp["conversation"]["id"], resp["message"]["id"]

def poll_until_complete(conv_id: str, msg_id: str):
    url = f"/api/2.0/genie/spaces/{GENIE_SPACE_ID}/conversations/{conv_id}/messages/{msg_id}"

    for _ in range(60):
        resp = w.api_client.do("GET", url)

        if resp.get("status") == "COMPLETED":
            return resp

        if resp.get("status") in ("FAILED", "CANCELLED"):
            return {"error": "Genie request failed"}

        time.sleep(1)

    return {"error": "Timeout"}

def ask_genie(messages):
    last = messages[-1]["content"]
    conv, msg = start_conversation(last)
    result = poll_until_complete(conv, msg)

    if result.get("attachments"):
        return result["attachments"][0]

    return result
