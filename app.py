import streamlit as st
import requests
import uuid
import json
import os
import time
import re
from datetime import datetime

# -------------------------------
# CONFIG
# -------------------------------
st.set_page_config(page_title="My AI Chat", layout="wide")
st.title("🤖 My AI Chat")

API_URL = "https://router.huggingface.co/v1/chat/completions"

# -------------------------------
# LOAD TOKEN
# -------------------------------
try:
    hf_token = st.secrets["HF_TOKEN"]
except:
    hf_token = None

if not hf_token:
    st.error("❌ Hugging Face token missing")
    st.stop()

headers = {
    "Authorization": f"Bearer {hf_token}",
    "Content-Type": "application/json"
}

# -------------------------------
# FILE PATHS
# -------------------------------
CHAT_DIR = "chats"
MEMORY_FILE = "memory.json"
os.makedirs(CHAT_DIR, exist_ok=True)

# -------------------------------
# MEMORY FUNCTIONS
# -------------------------------
def load_memory():
    if os.path.exists(MEMORY_FILE):
        try:
            with open(MEMORY_FILE, "r") as f:
                return json.load(f)
        except:
            return {}
    return {}

def save_memory(mem):
    with open(MEMORY_FILE, "w") as f:
        json.dump(mem, f)

memory = load_memory()

# -------------------------------
# FORMAT MEMORY (CRITICAL)
# -------------------------------
def format_memory(mem):
    if not mem:
        return "No known user information."

    lines = []

    if "name" in mem:
        lines.append(f"The user's name is {mem['name']}.")

    if "interests" in mem:
        if isinstance(mem["interests"], list):
            lines.append(f"The user is interested in {', '.join(mem['interests'])}.")
        else:
            lines.append(f"The user is interested in {mem['interests']}.")

    if "preferences" in mem:
        lines.append(f"User preferences: {mem['preferences']}.")

    return " ".join(lines)

# -------------------------------
# CHAT FILE FUNCTIONS
# -------------------------------
def save_chat(chat_id, chat_data):
    with open(f"{CHAT_DIR}/{chat_id}.json", "w") as f:
        json.dump(chat_data, f)

def load_chats():
    chats = {}
    for file in os.listdir(CHAT_DIR):
        if file.endswith(".json"):
            try:
                with open(f"{CHAT_DIR}/{file}", "r") as f:
                    chats[file.replace(".json", "")] = json.load(f)
            except:
                continue
    return chats

def delete_chat_file(chat_id):
    path = f"{CHAT_DIR}/{chat_id}.json"
    if os.path.exists(path):
        os.remove(path)

# -------------------------------
# SESSION INIT
# -------------------------------
if "chats" not in st.session_state:
    st.session_state.chats = load_chats()

if "current_chat" not in st.session_state:
    st.session_state.current_chat = None

# -------------------------------
# CREATE CHAT
# -------------------------------
def create_new_chat():
    chat_id = str(uuid.uuid4())
    chat_data = {
        "messages": [],
        "title": "New Chat",
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M")
    }
    st.session_state.chats[chat_id] = chat_data
    save_chat(chat_id, chat_data)
    st.session_state.current_chat = chat_id

# -------------------------------
# SIDEBAR
# -------------------------------
st.sidebar.title("💬 Chats")

if st.sidebar.button("➕ New Chat"):
    create_new_chat()

# MEMORY PANEL
with st.sidebar.expander("🧠 User Memory"):
    st.json(memory)
    if st.button("Clear Memory"):
        memory = {}
        save_memory(memory)
        st.rerun()

if not st.session_state.chats:
    create_new_chat()

# -------------------------------
# CHAT LIST
# -------------------------------
for chat_id, chat_data in st.session_state.chats.items():
    col1, col2 = st.sidebar.columns([4, 1])

    if col1.button(
        f"{chat_data['title']} ({chat_data['timestamp']})",
        key=f"chat_{chat_id}"
    ):
        st.session_state.current_chat = chat_id

    if col2.button("✕", key=f"delete_{chat_id}"):
        delete_chat_file(chat_id)
        del st.session_state.chats[chat_id]

        if st.session_state.chats:
            st.session_state.current_chat = list(st.session_state.chats.keys())[0]
        else:
            st.session_state.current_chat = None

        st.rerun()

# -------------------------------
# ENSURE VALID CHAT
# -------------------------------
if (
    st.session_state.current_chat is None or
    st.session_state.current_chat not in st.session_state.chats
):
    if st.session_state.chats:
        st.session_state.current_chat = list(st.session_state.chats.keys())[0]
    else:
        create_new_chat()

chat_id = st.session_state.current_chat
chat = st.session_state.chats[chat_id]

# -------------------------------
# DISPLAY MESSAGES
# -------------------------------
for msg in chat["messages"]:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

# -------------------------------
# USER INPUT
# -------------------------------
user_input = st.chat_input("Type your message...")

if user_input:
    chat["messages"].append({"role": "user", "content": user_input})

    if chat["title"] == "New Chat":
        chat["title"] = user_input[:30]

    save_chat(chat_id, chat)

    with st.chat_message("user"):
        st.write(user_input)

    # -------------------------------
    # SYSTEM PROMPT (STRICT CONTROL)
    # -------------------------------
    memory_text = format_memory(memory)

    system_prompt = {
        "role": "system",
        "content": f"""
You are a helpful AI assistant.

You have VERIFIED user data:
{memory_text}

RULES:
- ONLY use this data
- DO NOT add new facts
- DO NOT guess or infer anything
- If unknown, say "I don't have that information yet"

If asked "what do you know about me":
→ ONLY return stored facts
"""
    }

    # -------------------------------
    # STREAMING RESPONSE
    # -------------------------------
    with st.chat_message("assistant"):
        placeholder = st.empty()
        full_response = ""

        payload = {
            "model": "meta-llama/Llama-3.2-1B-Instruct",
            "messages": [system_prompt] + chat["messages"],
            "max_tokens": 300,
            "stream": True
        }

        try:
            response = requests.post(API_URL, headers=headers, json=payload, stream=True)

            for line in response.iter_lines():
                if line:
                    decoded = line.decode("utf-8")

                    if decoded.startswith("data:"):
                        data_str = decoded.replace("data: ", "")

                        if data_str.strip() == "[DONE]":
                            break

                        try:
                            data_json = json.loads(data_str)
                            delta = data_json["choices"][0]["delta"].get("content", "")

                            full_response += delta
                            placeholder.markdown(full_response)

                            time.sleep(0.01)

                        except:
                            continue

            reply = full_response

        except Exception as e:
            reply = f"❌ Error: {e}"
            st.error(reply)

    chat["messages"].append({"role": "assistant", "content": reply})
    save_chat(chat_id, chat)

    # -------------------------------
    # MEMORY EXTRACTION (STRICT)
    # -------------------------------
    extraction_messages = [
        {
            "role": "system",
            "content": """
Extract ONLY explicit user facts.
Return STRICT JSON.

Allowed:
- name
- interests
- preferences

Do NOT infer anything.
"""
        },
        {
            "role": "user",
            "content": user_input
        }
    ]

    try:
        extract_payload = {
            "model": "meta-llama/Llama-3.2-1B-Instruct",
            "messages": extraction_messages,
            "max_tokens": 100
        }

        res = requests.post(API_URL, headers=headers, json=extract_payload)

        if res.status_code == 200:
            extracted = res.json()["choices"][0]["message"]["content"]

            match = re.search(r"\{.*\}", extracted, re.DOTALL)

            if match:
                extracted_json = json.loads(match.group())
                memory.update(extracted_json)
                save_memory(memory)

    except:
        pass