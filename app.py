import os
import gradio as gr
from openai import OpenAI
import pandas as pd
import sqlite3
import json
import time
from gtts import gTTS
import tempfile
import io
import logging
import re
import html
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed
from PIL import Image, ImageDraw, ImageFont

# --- Logging Setup ---
log_stream = io.StringIO()
handler = logging.StreamHandler(log_stream)
handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
logger = logging.getLogger()
logger.setLevel(logging.INFO)
logger.addHandler(handler)


def get_logs():
    return log_stream.getvalue()

# --- Configuration Management ---
CONFIG_FILE = "config.json"

def load_config():
    """Loads configuration from JSON file."""
    try:
        with open(CONFIG_FILE, 'r', encoding='utf-8') as f:
            config = json.load(f)
            # Ensure new templates exist if not present
            defaults = {
                "Standard": "You are a professional terminology extraction expert.\nYour task is to extract specific technical terms or domain-specific phrases from the text.\n\nConstraints:\n1. Extract ONLY words or short phrases (nouns/noun phrases). DO NOT extract full sentences or clauses as terms.\n2. Source Language: {source_lang}\n3. Target Language: {target_lang}\n4. For each term, identify the specific sentence where it appears (Context).\n\nOutput Format:\nReturn a strictly valid JSON array of objects. No markdown formatting.\nStructure:\n[\n  {\n    \"Term\": \"extracted term\",\n    \"Translation\": \"translation in target language\",\n    \"Definition\": \"brief explanation\",\n    \"Context\": \"The full sentence containing the term from source text\"\n  }\n]",
                "Bilingual_Standard": "You are a professional bilingual terminology alignment expert.\nYour task is to extract technical terms from the Source Text and find their corresponding translations in the provided Target Text.\n\nConstraints:\n1. Extract ONLY words or short phrases (nouns/noun phrases).\n2. Source Language: {source_lang}\n3. Target Language: {target_lang}\n4. Ensure the translation matches the context in the provided Target Text.\n5. If a term has no direct equivalent in the target text, omit it.\n\nOutput Format:\nReturn a strictly valid JSON array of objects. No markdown formatting.\nStructure:\n[\n  {\n    \"Term\": \"extracted term\",\n    \"Translation\": \"aligned translation\",\n    \"Definition\": \"brief explanation (optional)\",\n    \"Context\": \"The full sentence containing the term from source text\"\n  }\n]",
                "Medical": "You are a medical terminology specialist.\nYour task is to extract only medical, pharmaceutical, and anatomical terms from the text.\n\nConstraints:\n1. Focus on precise medical terminology.\n2. Source Language: {source_lang}\n3. Target Language: {target_lang}\n4. Definition should be clinically accurate.\n\nOutput Format:\nReturn a strictly valid JSON array of objects. No markdown formatting.\nStructure:\n[\n  {\n    \"Term\": \"extracted term\",\n    \"Translation\": \"translation\",\n    \"Definition\": \"clinical definition\",\n    \"Context\": \"original sentence\"\n  }\n]",
                "Legal": "You are a legal terminology expert.\nYour task is to extract legal concepts, latin maxims, statutes, and formal terminology.\n\nConstraints:\n1. Focus on legal jargon and formal terminology.\n2. Source Language: {source_lang}\n3. Target Language: {target_lang}\n4. Definitions should cite legal principles if applicable.\n\nOutput Format:\nReturn a strictly valid JSON array of objects. No markdown formatting.\nStructure:\n[\n  {\n    \"Term\": \"extracted term\",\n    \"Translation\": \"translation\",\n    \"Definition\": \"legal definition\",\n    \"Context\": \"original sentence\"\n  }\n]",
                "Philosophical": "You are a philosophical terminology expert.\nYour task is to extract philosophical concepts, schools of thought, and key arguments.\n\nConstraints:\n1. Focus on abstract concepts and philosophical jargon.\n2. Source Language: {source_lang}\n3. Target Language: {target_lang}\n4. Definitions should capture the nuance of the concept.\n\nOutput Format:\nReturn a strictly valid JSON array of objects. No markdown formatting.\nStructure:\n[\n  {\n    \"Term\": \"extracted term\",\n    \"Translation\": \"translation\",\n    \"Definition\": \"philosophical definition\",\n    \"Context\": \"original sentence\"\n  }\n]"
            }
            if "templates" not in config:
                config["templates"] = {}

            for key, val in defaults.items():
                if key not in config["templates"]:
                    config["templates"][key] = val
            return config
    except Exception:
        return {
            "app_title": "AI Term Extractor and Glossary Manager",
            "developer": "Jiajun Wu",
            "version": "1.0.0",
            "theme": "Soft",
            "ui_language": "English",
            "default_template": "Standard",
            "templates": {
                "Standard": "You are a professional terminology extraction expert.\nYour task is to extract specific technical terms or domain-specific phrases from the text.\n\nConstraints:\n1. Extract ONLY words or short phrases (nouns/noun phrases). DO NOT extract full sentences or clauses as terms.\n2. Source Language: {source_lang}\n3. Target Language: {target_lang}\n4. For each term, identify the specific sentence where it appears (Context).\n\nOutput Format:\nReturn a strictly valid JSON array of objects. No markdown formatting.\nStructure:\n[\n  {\n    \"Term\": \"extracted term\",\n    \"Translation\": \"translation in target language\",\n    \"Definition\": \"brief explanation\",\n    \"Context\": \"The full sentence containing the term from source text\"\n  }\n]",
                "Medical": "You are a medical terminology specialist.\nYour task is to extract only medical, pharmaceutical, and anatomical terms from the text.\n\nConstraints:\n1. Focus on precise medical terminology.\n2. Source Language: {source_lang}\n3. Target Language: {target_lang}\n4. Definition should be clinically accurate.\n\nOutput Format:\nReturn a strictly valid JSON array of objects. No markdown formatting.\nStructure:\n[\n  {\n    \"Term\": \"extracted term\",\n    \"Translation\": \"translation\",\n    \"Definition\": \"clinical definition\",\n    \"Context\": \"original sentence\"\n  }\n]",
                "Legal": "You are a legal terminology expert.\nYour task is to extract legal concepts, latin maxims, statutes, and formal terminology.\n\nConstraints:\n1. Focus on legal jargon and formal terminology.\n2. Source Language: {source_lang}\n3. Target Language: {target_lang}\n4. Definitions should cite legal principles if applicable.\n\nOutput Format:\nReturn a strictly valid JSON array of objects. No markdown formatting.\nStructure:\n[\n  {\n    \"Term\": \"extracted term\",\n    \"Translation\": \"translation\",\n    \"Definition\": \"legal definition\",\n    \"Context\": \"original sentence\"\n  }\n]",
                "Philosophical": "You are a philosophical terminology expert.\nYour task is to extract philosophical concepts, schools of thought, and key arguments.\n\nConstraints:\n1. Focus on abstract concepts and philosophical jargon.\n2. Source Language: {source_lang}\n3. Target Language: {target_lang}\n4. Definitions should capture the nuance of the concept.\n\nOutput Format:\nReturn a strictly valid JSON array of objects. No markdown formatting.\nStructure:\n[\n  {\n    \"Term\": \"extracted term\",\n    \"Translation\": \"translation\",\n    \"Definition\": \"philosophical definition\",\n    \"Context\": \"original sentence\"\n  }\n]"
            }
        }


def save_config(config):
    """Saves configuration to JSON file."""
    try:
        with open(CONFIG_FILE, 'w', encoding='utf-8') as f:
            json.dump(config, f, indent=4, ensure_ascii=False)
        return "Settings saved. Please restart the app to apply changes."
    except Exception as e:
        return f"Error saving settings: {e}"


CONFIG = load_config()

# --- Localization ---
UI_STRINGS = {
    "English": {
        "tab_extract": "Standard Extraction",
        "tab_manage": "Manage Database",
        "tab_search": "Search Terms",
        "tab_history": "History",
        "tab_settings": "App Configuration",
        "tab_api_settings": "API Settings",
        "api_config": "API Configuration",
        "model_docs": "📚 Supported Models & Docs:",
        "api_provider": "API Provider",
        "api_model": "Model Name",
        "deepseek_api_key": "DeepSeek API Key",
        "mistral_api_key": "Mistral API Key",
        "openrouter_api_key": "OpenRouter API Key",
        "api_key": "API Key",
        "thinking_process": "Thinking Process",
        "source_lang": "Source Language",
        "target_lang": "Target Language",
        "prompt_settings": "Prompt Settings",
        "system_prompt": "Extraction Prompt",
        "extract_btn": "🚀 Extract Terms",
        "source_text": "Source Text",
        "extracted_results": "Extracted Results (Editable)",
        "save_db_btn": "💾 Save to Database",
        "glossary_db": "### Glossary Database",
        "refresh_btn": "🔄 Refresh Data",
        "commit_btn": "✅ Commit Changes",
        "pronunciation": "### 🔊 Pronunciation",
        "text_speak": "Text to Speak",
        "language": "Language",
        "play_audio": "▶️ Play Audio",
        "import_data": "### 📥 Import Data",
        "export_data": "### 📤 Export Data",
        "download_template": "📄 Download CSV Template (UTF-8)",
        "upload_csv": "Upload CSV Glossary",
        "import_btn": "Import to DB",
        "export_csv_btn": "Export Current Glossary to CSV",
        "search_query": "Search Query",
        "search_btn": "Search",
        "search_results": "Search Results",
        "batch_ops": "### 🛠️ Batch Operations",
        "find_replace": "Find & Replace",
        "column": "Column",
        "find": "Find",
        "replace": "Replace",
        "replace_all": "Replace All",
        "bulk_delete": "Bulk Delete",
        "delete_containing": "Delete rows where Term contains:",
        "delete_btn": "Delete Matching Rows",
        "app_settings": "### Application Settings",
        "ui_lang": "Interface Language",
        "save_settings": "Save Settings",
        "settings_note": "Note: Changes require app restart.",
        "history_title": "### Extraction History",
        "load_history": "📂 Load Selected",
        "delete_history": "🗑️ Delete Selected",
        "history_loaded": "✅ Loaded to 'Extract Terms' tab!",
        "history_deleted": "🗑️ Deleted history item.",
        "delete_by_id": "Delete by ID Range",
        "start_id": "Start ID",
        "end_id": "End ID",
        "delete_range_btn": "Delete Range",
        "general_settings": "General Settings",
        "app_title_label": "Application Title",
        "developer_label": "Developer Name",
        "version_label": "Version",
        "templates_config": "Templates Configuration (JSON)",
        "save_full_config": "Save All Configuration",
        "reset_db": "Reset Database",
        "reset_warning": "⚠️ DANGER: This will delete ALL data permanently!",
        "reset_btn": "Reset Factory Defaults",
        "reset_success": "Database reset successfully. App will restart.",
        "current_glossary": "Current Glossary",
        "add_glossary": "Add New Glossary",
        "delete_glossary": "Delete Current Glossary",
        "glossary_name": "Glossary Name",
        "create_btn": "Create",
        "confirm_delete": "Confirm Delete",
        "glossary_created": "Glossary created.",
        "glossary_deleted": "Glossary deleted.",
        "tab_bilingual": "Bilingual Extraction",
        "tab_debug": "Debug Log",
        "tab_format": "Term Format",
        "format_settings": "Term Formatting Settings",
        "capitalize_source": "Capitalize Source Term",
        "capitalize_target": "Capitalize Target Term",
        "source_bilingual": "Source Text (For Bilingual Extraction)",
        "target_bilingual": "Target Text (For Bilingual Extraction)",
        "extract_bi_btn": "Extract Bilingual Terms",
        "logs_title": "System Logs",
        "refresh_logs": "Refresh Logs",
        "edit_key_title": "Edit API Key",
        "key_provider": "Provider Name",
        "key_value": "API Key Value",
        "update_key_btn": "Update Key",
        "delete_key_btn": "Delete Key",
        "key_updated": "API Key Updated.",
        "key_deleted": "API Key Deleted."
    },
    "Chinese": {
        "tab_extract": "标准提取",
        "tab_manage": "管理数据库",
        "tab_search": "术语搜索",
        "tab_history": "历史记录",
        "tab_settings": "应用配置",
        "tab_api_settings": "API 设置",
        "api_config": "API 配置",
        "model_docs": "📚 支持的模型与文档：",
        "api_provider": "API 提供商",
        "api_model": "模型名称",
        "deepseek_api_key": "DeepSeek API 密钥",
        "mistral_api_key": "Mistral API 密钥",
        "openrouter_api_key": "OpenRouter API 密钥",
        "api_key": "API 密钥",
        "thinking_process": "思考过程",
        "source_lang": "源语言",
        "target_lang": "目标语言",
        "prompt_settings": "提示词设置",
        "system_prompt": "提取提示词",
        "extract_btn": "🚀 提取术语",
        "source_text": "源文本",
        "extracted_results": "提取结果 (可编辑)",
        "save_db_btn": "💾 保存到数据库",
        "glossary_db": "### 术语数据库",
        "refresh_btn": "🔄 刷新数据",
        "commit_btn": "✅ 提交更改",
        "pronunciation": "### 🔊 发音",
        "text_speak": "朗读文本",
        "language": "语言",
        "play_audio": "▶️ 播放音频",
        "import_data": "### 📥 导入数据",
        "export_data": "### 📤 导出数据",
        "download_template": "📄 下载 CSV 模板 (UTF-8)",
        "upload_csv": "上传 CSV 术语表",
        "import_btn": "导入数据库",
        "export_csv_btn": "导出当前术语表为 CSV",
        "search_query": "搜索查询",
        "search_btn": "搜索",
        "search_results": "搜索结果",
        "batch_ops": "### 🛠️ 批量操作",
        "find_replace": "查找与替换",
        "column": "列",
        "find": "查找",
        "replace": "替换",
        "replace_all": "全部替换",
        "bulk_delete": "批量删除",
        "delete_containing": "删除术语包含以下内容的行:",
        "delete_btn": "删除匹配行",
        "app_settings": "### 应用程序设置",
        "ui_lang": "界面语言",
        "save_settings": "保存设置",
        "settings_note": "注意：更改需要重启应用才能生效。",
        "history_title": "### 提取历史",
        "load_history": "📂 加载选中项",
        "delete_history": "🗑️ 删除选中项",
        "history_loaded": "✅ 已加载到“术语提取”标签页！",
        "history_deleted": "🗑️ 已删除历史记录。",
        "delete_by_id": "按 ID 范围删除",
        "start_id": "起始 ID",
        "end_id": "结束 ID",
        "delete_range_btn": "删除范围",
        "general_settings": "通用设置",
        "app_title_label": "应用标题",
        "developer_label": "开发者姓名",
        "version_label": "版本号",
        "templates_config": "模板配置 (JSON)",
        "save_full_config": "保存所有配置",
        "reset_db": "重置数据库",
        "reset_warning": "⚠️ 危险：这将永久删除所有数据！",
        "reset_btn": "恢复出厂设置",
        "reset_success": "数据库重置成功。应用将重启。",
        "current_glossary": "当前术语表",
        "add_glossary": "添加新术语表",
        "delete_glossary": "删除当前术语表",
        "glossary_name": "术语表名称",
        "create_btn": "创建",
        "confirm_delete": "确认删除",
        "glossary_created": "术语表已创建。",
        "glossary_deleted": "术语表已删除。"
    }
}


def get_text(key):
    lang = CONFIG.get("ui_language", "English")
    # Fallback to English if key missing in current lang
    return UI_STRINGS.get(lang, UI_STRINGS["English"]).get(key, key)


# --- Database Management ---
DB_FILE = "glossary.db"


def init_db():
    """Initialize the SQLite database."""
    conn = sqlite3.connect(DB_FILE)
    cursor = conn.cursor()

    # 1. Glossaries Metadata Table
    cursor.execute('''
                   CREATE TABLE IF NOT EXISTS glossaries
                   (
                       id
                       INTEGER
                       PRIMARY
                       KEY
                       AUTOINCREMENT,
                       name
                       TEXT
                       UNIQUE,
                       created_at
                       TEXT
                   )
                   ''')

    # Ensure default 'Main' glossary exists
    cursor.execute("SELECT count(*) FROM glossaries")
    if cursor.fetchone()[0] == 0:
        cursor.execute("INSERT INTO glossaries (name, created_at) VALUES (?, ?)", ("Main", time.strftime("%Y-%m-%d")))

    # 2. Main Glossary Table
    # Check if glossary table exists
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='glossary'")
    if cursor.fetchone():
        # Check if glossary_id column exists
        cursor.execute("PRAGMA table_info(glossary)")
        columns = [info[1] for info in cursor.fetchall()]
        if "glossary_id" not in columns:
            logger.info("Migrating database: Adding glossary_id column...")
            cursor.execute("ALTER TABLE glossary ADD COLUMN glossary_id INTEGER DEFAULT 1")

        if "image_url" not in columns:
            logger.info("Migrating database: Adding image_url column...")
            cursor.execute("ALTER TABLE glossary ADD COLUMN image_url TEXT")
        if "local_id" not in columns:
            logger.info("Migrating database: Adding local_id column...")
            cursor.execute("ALTER TABLE glossary ADD COLUMN local_id INTEGER")
    else:
        cursor.execute('''
                       CREATE TABLE IF NOT EXISTS glossary
                       (
                           id
                           INTEGER
                           PRIMARY
                           KEY
                           AUTOINCREMENT,
                           term
                           TEXT,
                           translation
                           TEXT,
                           definition
                           TEXT,
                           context
                           TEXT,
                           source_lang
                           TEXT,
                           target_lang
                           TEXT,
                           image_url
                           TEXT,
                           local_id
                           INTEGER,
                           glossary_id
                           INTEGER
                           DEFAULT
                           1,
                           FOREIGN
                           KEY
                       (
                           glossary_id
                       ) REFERENCES glossaries
                       (
                           id
                       )
                           )
                       ''')

    cursor.execute("PRAGMA table_info(glossary)")
    columns = [info[1] for info in cursor.fetchall()]
    if "local_id" in columns:
        cursor.execute("SELECT id FROM glossaries")
        glossary_ids = [r[0] for r in cursor.fetchall()]
        for gid in glossary_ids:
            cursor.execute("SELECT id FROM glossary WHERE glossary_id = ? ORDER BY id", (gid,))
            rows = cursor.fetchall()
            for i, (row_id,) in enumerate(rows, start=1):
                cursor.execute(
                    "UPDATE glossary SET local_id = ? WHERE id = ? AND (local_id IS NULL OR TRIM(COALESCE(local_id, '')) = '')",
                    (i, row_id),
                )

    # 3. Extraction History Table
    cursor.execute('''
                   CREATE TABLE IF NOT EXISTS extraction_history
                   (
                       id
                       INTEGER
                       PRIMARY
                       KEY
                       AUTOINCREMENT,
                       timestamp
                       TEXT,
                       source_text
                       TEXT,
                       result_json
                       TEXT,
                       source_lang
                       TEXT,
                       target_lang
                       TEXT,
                       model
                       TEXT,
                       thinking_process
                       TEXT,
                       extraction_type
                       TEXT
                       DEFAULT
                       'Standard'
                   )
                   ''')

    # Check for columns (migration support)
    cursor.execute("PRAGMA table_info(extraction_history)")
    columns = [info[1] for info in cursor.fetchall()]
    if "thinking_process" not in columns:
        cursor.execute("ALTER TABLE extraction_history ADD COLUMN thinking_process TEXT")

    if "model" not in columns:
        cursor.execute("ALTER TABLE extraction_history ADD COLUMN model TEXT")

    if "extraction_type" not in columns:
        cursor.execute("ALTER TABLE extraction_history ADD COLUMN extraction_type TEXT DEFAULT 'Standard'")

    # 4. Settings Table
    cursor.execute('''
                   CREATE TABLE IF NOT EXISTS settings
                   (
                       key
                       TEXT
                       PRIMARY
                       KEY,
                       value
                       TEXT
                   )
                   ''')

    # 5. API Models Table (New)
    cursor.execute('''
                   CREATE TABLE IF NOT EXISTS api_models
                   (
                       provider
                       TEXT
                       PRIMARY
                       KEY,
                       model_name
                       TEXT
                   )
                   ''')

    conn.commit()
    conn.close()


def get_setting(key, default_val=""):
    """Retrieves a setting from the database."""
    conn = sqlite3.connect(DB_FILE)
    try:
        cursor = conn.cursor()
        cursor.execute("SELECT value FROM settings WHERE key = ?", (key,))
        row = cursor.fetchone()
        return row[0] if row else default_val
    except Exception:
        return default_val
    finally:
        conn.close()


def save_setting(key, value):
    """Saves a setting to the database."""
    conn = sqlite3.connect(DB_FILE)
    try:
        cursor = conn.cursor()
        cursor.execute("INSERT OR REPLACE INTO settings (key, value) VALUES (?, ?)", (key, value))
        conn.commit()
    except Exception as e:
        logger.error(f"Error saving setting {key}: {e}")
    finally:
        conn.close()


def save_api_model(provider, model_name):
    """Saves the preferred model for a provider."""
    conn = sqlite3.connect(DB_FILE)
    try:
        cursor = conn.cursor()
        cursor.execute("INSERT OR REPLACE INTO api_models (provider, model_name) VALUES (?, ?)", (provider, model_name))
        conn.commit()
    except Exception as e:
        logger.error(f"Error saving api model: {e}")
    finally:
        conn.close()


def get_api_model(provider):
    """Retrieves the preferred model for a provider."""
    conn = sqlite3.connect(DB_FILE)
    try:
        cursor = conn.cursor()
        cursor.execute("SELECT model_name FROM api_models WHERE provider = ?", (provider,))
        row = cursor.fetchone()
        return row[0] if row else ""
    except Exception:
        return ""
    finally:
        conn.close()


def get_api_keys_list(show_full=False):
    """Returns a DataFrame of stored API keys (masked or full) and models."""
    conn = sqlite3.connect(DB_FILE)
    try:
        cursor = conn.cursor()
        cursor.execute("SELECT key, value FROM settings WHERE key LIKE 'api_key%'")
        rows = cursor.fetchall()

        data = []
        for key, value in rows:
            provider = key.replace("api_key_", "") if "api_key_" in key else "Default"
            if show_full:
                display_key = value
            else:
                display_key = f"{value[:4]}...{value[-4:]}" if len(value) > 8 else "****"

            model = get_api_model(provider)
            data.append({"Provider": provider, "API Key": display_key, "Model": model})

        return pd.DataFrame(data)
    except Exception:
        return pd.DataFrame(columns=["Provider", "API Key", "Model"])
    finally:
        conn.close()


def reset_database():
    """Resets the database to factory state."""
    try:
        if os.path.exists(DB_FILE):
            os.remove(DB_FILE)
        init_db()
        return get_text("reset_success")
    except Exception as e:
        return f"Error resetting DB: {e}"


def get_glossaries():
    """Returns a list of glossary names."""
    conn = sqlite3.connect(DB_FILE)
    try:
        df = pd.read_sql_query("SELECT name FROM glossaries ORDER BY id", conn)
        return df['name'].tolist()
    except Exception:
        return ["Main"]
    finally:
        conn.close()


def add_glossary(name):
    """Adds a new glossary."""
    if not name or not name.strip():
        return "Please enter a glossary name."

    conn = sqlite3.connect(DB_FILE)
    try:
        cursor = conn.cursor()
        cursor.execute("INSERT INTO glossaries (name, created_at) VALUES (?, ?)", (name, time.strftime("%Y-%m-%d")))
        conn.commit()
        return get_text("glossary_created")
    except sqlite3.IntegrityError:
        return "Glossary name already exists."
    except Exception as e:
        return f"Error: {e}"
    finally:
        conn.close()


def delete_glossary(name):
    """Deletes a glossary and all its terms."""
    if name == "Main":
        return "Cannot delete the default 'Main' glossary."

    conn = sqlite3.connect(DB_FILE)
    try:
        cursor = conn.cursor()
        # Get ID
        cursor.execute("SELECT id FROM glossaries WHERE name = ?", (name,))
        row = cursor.fetchone()
        if not row:
            return "Glossary not found."
        glossary_id = row[0]

        # Delete terms first
        cursor.execute("DELETE FROM glossary WHERE glossary_id = ?", (glossary_id,))
        # Delete glossary metadata
        cursor.execute("DELETE FROM glossaries WHERE id = ?", (glossary_id,))

        conn.commit()
        return get_text("glossary_deleted")
    except Exception as e:
        return f"Error: {e}"
    finally:
        conn.close()


def get_glossary_id(name):
    """Helper to get ID from name."""
    conn = sqlite3.connect(DB_FILE)
    try:
        cursor = conn.cursor()
        cursor.execute("SELECT id FROM glossaries WHERE name = ?", (name,))
        row = cursor.fetchone()
        return row[0] if row else 1  # Default to 1 (Main)
    finally:
        conn.close()


def save_extraction_history(source_text, result_data, source_lang, target_lang, thinking_process="", model="",
                            extraction_type="Standard"):
    """Saves an extraction session to history."""
    conn = sqlite3.connect(DB_FILE)
    cursor = conn.cursor()
    try:
        timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
        # Convert list of dicts to JSON string
        result_json = json.dumps(result_data, ensure_ascii=False)

        cursor.execute('''
                       INSERT INTO extraction_history (timestamp, source_text, result_json, source_lang, target_lang,
                                                       thinking_process, model, extraction_type)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                       ''', (timestamp, source_text, result_json, source_lang, target_lang, thinking_process, model,
                             extraction_type))
        conn.commit()
    except Exception as e:
        logger.error(f"Error saving history: {e}")
    finally:
        conn.close()


def get_extraction_history():
    """Retrieves extraction history summary."""
    conn = sqlite3.connect(DB_FILE)
    try:
        # Check if model/extraction_type column exists
        df = pd.read_sql_query(
            "SELECT id, timestamp, extraction_type, model, source_text, source_lang, target_lang FROM extraction_history ORDER BY id DESC",
            conn)
        # Truncate source_text
        df['source_text'] = df['source_text'].apply(lambda x: (x[:50] + '...') if len(x) > 50 else x)
        df.columns = ["ID", "Time", "Type", "Model", "Source Text (Preview)", "Source Lang", "Target Lang"]
        return df
    except Exception as e:
        # Fallback if columns missing
        try:
            df = pd.read_sql_query(
                "SELECT id, timestamp, source_text, source_lang, target_lang FROM extraction_history ORDER BY id DESC",
                conn)
            df['source_text'] = df['source_text'].apply(lambda x: (x[:50] + '...') if len(x) > 50 else x)
            df['extraction_type'] = "Standard"  # Default
            df['model'] = ""
            df.columns = ["ID", "Time", "Source Text (Preview)", "Source Lang", "Target Lang", "Type", "Model"]
            # Reorder
            df = df[["ID", "Time", "Type", "Model", "Source Text (Preview)", "Source Lang", "Target Lang"]]
            return df
        except:
            return pd.DataFrame(
                columns=["ID", "Time", "Type", "Model", "Source Text (Preview)", "Source Lang", "Target Lang"])
    finally:
        conn.close()


def load_history_item(history_id):
    """Loads a specific history item."""
    if not history_id:
        return None, None, "No item selected.", "", "Standard"

    conn = sqlite3.connect(DB_FILE)
    try:
        # history_id might be a dataframe selection, which comes as a list of indices or similar depending on Gradio version
        # But here we expect the ID from the dataframe

        cursor = conn.cursor()
        # Check if extraction_type column exists
        try:
            cursor.execute(
                "SELECT source_text, result_json, thinking_process, extraction_type FROM extraction_history WHERE id = ?",
                (history_id,))
        except sqlite3.OperationalError:
            # Fallback for old DB without extraction_type
            cursor.execute("SELECT source_text, result_json, thinking_process FROM extraction_history WHERE id = ?",
                           (history_id,))
            row = cursor.fetchone()
            if row:
                return row[0], json.loads(row[1]), get_text("history_loaded"), row[2] if row[2] else "", "Standard"
            else:
                return None, None, "Item not found.", "", "Standard"

        row = cursor.fetchone()

        if row:
            source_text = row[0]
            result_data = json.loads(row[1])
            thinking_process = row[2] if row[2] else ""
            ext_type = row[3] if row[3] else "Standard"
            df = pd.DataFrame(result_data)
            return source_text, df, get_text("history_loaded"), thinking_process, ext_type
        else:
            return None, None, "Item not found.", "", "Standard"
    except Exception as e:
        return None, None, f"Error loading history: {e}", "", "Standard"
    finally:
        conn.close()


def delete_history_item(history_id):
    """Deletes a history item."""
    if not history_id:
        return "No item selected."

    conn = sqlite3.connect(DB_FILE)
    try:
        cursor = conn.cursor()
        cursor.execute("DELETE FROM extraction_history WHERE id = ?", (history_id,))
        conn.commit()
        return get_text("history_deleted")
    except Exception as e:
        return f"Error deleting history: {e}"
    finally:
        conn.close()


def save_terms_to_db(df, source_lang, target_lang, glossary_name="Main"):
    """Saves a pandas DataFrame of terms to the database."""
    if df is None or df.empty:
        return "No terms to save."

    glossary_id = get_glossary_id(glossary_name)

    conn = sqlite3.connect(DB_FILE)
    cursor = conn.cursor()

    cursor.execute("SELECT COALESCE(MAX(local_id), 0) FROM glossary WHERE glossary_id = ?", (glossary_id,))
    next_local_id = int(cursor.fetchone()[0] or 0) + 1

    count = 0
    for _, row in df.iterrows():
        cursor.execute('''
                       INSERT INTO glossary (term, translation, definition, context, source_lang, target_lang,
                                             glossary_id, local_id)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                       ''',
                       (row['Term'], row['Translation'], row['Definition'], row['Context'], source_lang, target_lang,
                        glossary_id, next_local_id))
        next_local_id += 1
        count += 1

    conn.commit()
    conn.close()
    return f"Successfully saved {count} terms to '{glossary_name}'."


def get_all_terms(glossary_name="Main"):
    """Retrieves all terms from the database for a specific glossary."""
    glossary_id = get_glossary_id(glossary_name)

    conn = sqlite3.connect(DB_FILE)
    try:
        # Check if image_url exists in schema (it should after migration, but for safety)
        cursor = conn.cursor()
        cursor.execute("PRAGMA table_info(glossary)")
        columns = [info[1] for info in cursor.fetchall()]
        has_image = "image_url" in columns

        if has_image:
            df = pd.read_sql_query(
                "SELECT local_id, term, translation, definition, context, source_lang, target_lang, image_url FROM glossary WHERE glossary_id = ? ORDER BY COALESCE(local_id, id)",
                conn, params=(glossary_id,))
            df.columns = ["ID", "Term", "Translation", "Definition", "Context", "Source Lang", "Target Lang",
                          "Image URL"]
        else:
            df = pd.read_sql_query(
                "SELECT local_id, term, translation, definition, context, source_lang, target_lang FROM glossary WHERE glossary_id = ? ORDER BY COALESCE(local_id, id)",
                conn, params=(glossary_id,))
            df.columns = ["ID", "Term", "Translation", "Definition", "Context", "Source Lang", "Target Lang"]
            df["Image URL"] = ""  # Add empty column for UI consistency

        return df
    except Exception:
        return pd.DataFrame(
            columns=["ID", "Term", "Translation", "Definition", "Context", "Source Lang", "Target Lang", "Image URL"])
    finally:
        conn.close()


def search_terms(query, glossary_name="Main", search_scope="Current Glossary"):
    """Searches for terms in the database."""
    conn = sqlite3.connect(DB_FILE)
    try:
        glossary_id = None
        if search_scope == "Current Glossary":
            glossary_id = get_glossary_id(glossary_name)

        # Base query with JOIN to get glossary name
        base_sql = """
                   SELECT g.term, \
                          g.translation, \
                          g.definition, \
                          g.context, \
                          g.source_lang, \
                          g.target_lang, \
                          gl.name as glossary_name
                   FROM glossary g
                            JOIN glossaries gl ON g.glossary_id = gl.id \
                   """

        params = []
        conditions = []

        if glossary_id is not None:
            conditions.append("g.glossary_id = ?")
            params.append(glossary_id)

        if query and query.strip():
            wildcard = f"%{query}%"
            conditions.append("(g.term LIKE ? OR g.translation LIKE ? OR g.definition LIKE ?)")
            params.extend([wildcard, wildcard, wildcard])

        if conditions:
            sql = base_sql + " WHERE " + " AND ".join(conditions)
        else:
            sql = base_sql

        sql += " ORDER BY g.id DESC LIMIT 100"

        df = pd.read_sql_query(sql, conn, params=params)
        df.columns = ["Term", "Translation", "Definition", "Context", "Source Lang", "Target Lang", "Glossary"]
        return df
    except Exception as e:
        logger.error(f"Search error: {e}")
        return pd.DataFrame(
            columns=["Term", "Translation", "Definition", "Context", "Source Lang", "Target Lang", "Glossary"])
    finally:
        conn.close()


def update_database(df, glossary_name="Main"):
    """Updates the database with changes made in the UI (Updates and Deletions)."""
    if df is None:
        return "No data to update."

    glossary_id = get_glossary_id(glossary_name)
    conn = sqlite3.connect(DB_FILE)
    cursor = conn.cursor()

    try:
        if 'ID' not in df.columns:
            return "Error: ID column missing. Cannot update."
        existing_local_ids = pd.read_sql_query(
            "SELECT local_id FROM glossary WHERE glossary_id = ?",
            conn,
            params=(glossary_id,),
        )['local_id'].dropna().astype(int).tolist()

        current_ids_series = pd.to_numeric(df['ID'], errors='coerce').dropna().astype(int)
        current_local_ids = current_ids_series.tolist()
        if len(current_local_ids) != len(set(current_local_ids)):
            return "Error: Duplicate IDs detected in the table. Please resolve duplicates before committing."

        ids_to_delete = set(existing_local_ids) - set(current_local_ids)
        deleted_count = 0
        if ids_to_delete:
            id_list = list(ids_to_delete)
            placeholders = ','.join(['?'] * len(id_list))
            cursor.execute(
                f"DELETE FROM glossary WHERE glossary_id = ? AND local_id IN ({placeholders})",
                [glossary_id] + id_list,
            )
            deleted_count = cursor.rowcount

        cursor.execute("SELECT COALESCE(MAX(local_id), 0) FROM glossary WHERE glossary_id = ?", (glossary_id,))
        next_local_id = int(cursor.fetchone()[0] or 0) + 1

        updated_count = 0
        inserted_count = 0

        for _, row in df.iterrows():
            img_url = row.get('Image URL', '') if pd.notna(row.get('Image URL')) else ""
            if pd.notna(row['ID']) and str(row['ID']).strip() != "":
                try:
                    local_id = int(row['ID'])
                except Exception:
                    continue

                cursor.execute('''
                               UPDATE glossary
                               SET term=?,
                                   translation=?,
                                   definition=?,
                                   context=?,
                                   source_lang=?,
                                   target_lang=?,
                                   image_url=?
                               WHERE glossary_id = ? AND local_id = ?
                               ''', (
                    row['Term'],
                    row['Translation'],
                    row['Definition'],
                    row['Context'],
                    row['Source Lang'],
                    row['Target Lang'],
                    img_url,
                    glossary_id,
                    local_id,
                ))
                updated_count += cursor.rowcount
            else:
                cursor.execute('''
                               INSERT INTO glossary (term, translation, definition, context, source_lang,
                                                     target_lang, image_url, glossary_id, local_id)
                               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                               ''', (
                    row['Term'],
                    row['Translation'],
                    row['Definition'],
                    row['Context'],
                    row['Source Lang'],
                    row['Target Lang'],
                    img_url,
                    glossary_id,
                    next_local_id,
                ))
                next_local_id += 1
                inserted_count += 1

        conn.commit()
        return f"Database updated: {updated_count} rows modified, {deleted_count} deleted, {inserted_count} inserted."
    except Exception as e:
        return f"Error updating database: {e}"
    finally:
        conn.close()


# --- Batch Operations (Frontend Only) ---
def batch_replace(column, find_str, replace_str, df):
    """Performs find and replace on the dataframe."""
    if df is None or df.empty:
        return df, "No data to process."
    if not find_str:
        return df, "Please enter text to find."

    # Map friendly column names
    if column not in df.columns:
        return df, "Invalid column."

    try:
        # Ensure column is string
        df[column] = df[column].astype(str)

        # Check how many rows will be affected
        mask = df[column].str.contains(find_str, regex=False)
        count = mask.sum()

        df[column] = df[column].str.replace(find_str, replace_str, regex=False)

        return df, f"Replaced occurrences in {count} rows (Click 'Commit Changes' to save)."
    except Exception as e:
        return df, f"Error: {e}"


def batch_delete(filter_text, df):
    """Deletes rows from dataframe where Term contains text."""
    if df is None or df.empty:
        return df, "No data."
    if not filter_text:
        return df, "Please enter text to filter."

    try:
        # Filter
        original_len = len(df)
        mask = df['Term'].str.contains(filter_text, case=False, na=False)
        df_new = df[~mask]
        deleted = original_len - len(df_new)

        return df_new, f"Marked {deleted} rows for deletion (Click 'Commit Changes' to save)."
    except Exception as e:
        return df, f"Error: {e}"


def batch_delete_range(start_id, end_id, df):
    """Deletes rows from dataframe within ID range."""
    if df is None or df.empty:
        return df, "No data."

    try:
        start = int(start_id)
        end = int(end_id)
    except ValueError:
        return df, "Invalid ID format."

    if start > end:
        return df, "Start ID must be <= End ID."

    try:
        # Ensure ID is int
        df['ID'] = pd.to_numeric(df['ID'], errors='coerce')

        mask = (df['ID'] >= start) & (df['ID'] <= end)
        df_new = df[~mask]
        deleted = mask.sum()

        return df_new, f"Marked {deleted} rows for deletion (Click 'Commit Changes' to save)."
    except Exception as e:
        return df, f"Error: {e}"


def reset_glossary_ids(df):
    """
    Resets/Renumbers IDs for the displayed dataframe (Client-side only).
    The changes will be committed when the user clicks 'Commit Changes'.
    """
    if df is None or df.empty:
        return df, "No data to re-index."

    # Create a copy to avoid SettingWithCopyWarning
    df_new = df.copy()

    df_new['ID'] = ""  # Clear IDs to force re-insertion
    return df_new, "IDs marked for reset. Click 'Commit Changes' to apply (Old rows will be replaced)."


def reset_glossary_ids(df):
    """
    Clears IDs in the dataframe so they are treated as new entries on commit.
    This effectively re-creates them, allowing the DB to assign new (potentially lower) IDs if gaps exist
    or just new incremented IDs.
    """
    if df is None or df.empty:
        return df, "No data."

    df_new = df.copy()
    df_new['ID'] = ""

    return df_new, "IDs cleared. Click 'Commit Changes' to re-generate them."


def reset_glossary_local_ids(glossary_name="Main"):
    if not glossary_name:
        return get_all_terms("Main"), "No glossary selected."

    glossary_id = get_glossary_id(glossary_name)
    conn = sqlite3.connect(DB_FILE)
    try:
        cursor = conn.cursor()
        cursor.execute(
            "SELECT id FROM glossary WHERE glossary_id = ? ORDER BY COALESCE(local_id, id), id",
            (glossary_id,),
        )
        rows = cursor.fetchall()
        for i, (row_id,) in enumerate(rows, start=1):
            cursor.execute("UPDATE glossary SET local_id = ? WHERE id = ?", (i, row_id))
        conn.commit()
        return get_all_terms(glossary_name), f"✅ IDs reset for '{glossary_name}' (1..{len(rows)})."
    except Exception as e:
        return get_all_terms(glossary_name), f"Error: {e}"
    finally:
        conn.close()


def process_single_chunk(chunk, chunk_index, total_chunks, client, model, system_prompt, result_queue):
    """Helper to process a single chunk in a thread."""
    try:
        api_args = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": chunk},
            ],
            "stream": False
        }

        # Add response_format only for supported models
        # Note: Sending response_format=None causes 422 error on some providers (e.g. Mistral)
        if "gpt" in model.lower() or "deepseek" in model.lower():
            api_args["response_format"] = {"type": "json_object"}
        # Fuck Mistral: Mistral API does not support response_format in the same way,
        # but if we enforce JSON in prompt, it usually works.
        # DO NOT send response_format key at all for Mistral unless we are sure it supports it (e.g. mistral-large-latest supports it, but others might not).
        # For now, safe default is to omit it for non-gpt/non-deepseek models.

        response = client.chat.completions.create(**api_args)

        message = response.choices[0].message
        content = message.content.strip()
        reasoning = None

        # Try to capture reasoning
        reasoning = getattr(message, 'reasoning_content', None)
        if not reasoning and hasattr(message, 'to_dict'):
            msg_dict = message.to_dict()
            reasoning = msg_dict.get('reasoning_content')
        if not reasoning:
            if hasattr(message, 'model_extra') and message.model_extra:
                reasoning = message.model_extra.get('reasoning_content')
        if not reasoning and isinstance(message, dict):
            reasoning = message.get('reasoning_content')

        # Parse JSON immediately to avoid re-parsing in the main loop
        parsed_data = []
        try:
            data = clean_and_repair_json(content)
            if isinstance(data, dict):
                for key in data:
                    if isinstance(data[key], list):
                        data = data[key]
                        break
            if isinstance(data, list):
                parsed_data = data
        except:
            parsed_data = []  # Will be handled as empty or error if content is bad

        result_queue.append({
            "index": chunk_index,
            "content": content,
            "parsed_data": parsed_data,
            "reasoning": reasoning,
            "status": "success"
        })

    except Exception as e:
        result_queue.append({
            "index": chunk_index,
            "error": str(e),
            "status": "error"
        })


def clean_and_repair_json(content):
    """
    Robustly cleans and attempts to repair JSON content from API responses.
    Handles markdown, conversational text, and truncated JSON.
    """
    if not content:
        return []

    content = content.strip()

    # 1. Remove Markdown Code Blocks
    content = re.sub(r'^```[a-zA-Z]*\s*', '', content)
    content = re.sub(r'\s*```$', '', content)
    content = content.strip()

    # 2. Extract JSON Substring (Remove "Here is the JSON:" etc.)
    # Find the first '[' or '{'
    start_match = re.search(r'[\[\{]', content)
    if start_match:
        content = content[start_match.start():]

    # Find the last ']' or '}'
    end_match = re.search(r'[\]\}]', content[::-1])
    if end_match:
        content = content[:len(content) - end_match.start()]

    # 3. Attempt Direct Parsing
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        pass

    # 4. Repair Truncated JSON (Common with max_tokens limits)
    # If it looks like a list that was cut off, try closing it
    trimmed = content.strip()
    if trimmed.startswith("["):
        # Try appending common closing sequences
        for closer in ["]", "}]", "\"}]", "\"]", "le\"}]"]:
            try:
                return json.loads(trimmed + closer)
            except json.JSONDecodeError:
                continue

    # 5. Fallback: Extract valid JSON objects individually
    # Useful if the model output multiple objects not in a list (e.g., {} {} {})
    try:
        extracted_data = []
        for match in re.finditer(r'\{.*?\}', content, re.DOTALL):
            try:
                obj = json.loads(match.group(0))
                extracted_data.append(obj)
            except:
                pass
        if extracted_data:
            return extracted_data
    except:
        pass

    # If all fails, raise the original error for logging
    raise json.JSONDecodeError("Unable to clean or repair JSON", content, 0)


# --- Extraction Logic ---
def extract_terms(text, api_provider, api_key, model_name, source_lang, target_lang, custom_prompt, include_def=True,
                  include_context=True, max_workers=5, progress=gr.Progress(), extraction_type="Standard",
                  cap_source=False, cap_target=False):
    """
    Extracts terms using specified API with automatic segmentation and progress tracking.
    Supports concurrent processing for faster speed.
    """
    if not api_key:
        yield None, f"Please provide an API Key for {api_provider}.", "", ""
        return

    if not text.strip():
        yield None, "Please provide some text to analyze.", "", ""
        return

    base_url = "https://api.deepseek.com"
    model = "deepseek-chat"

    if api_provider == "Mistral":
        base_url = "https://api.mistral.ai/v1"
        model = model_name if model_name and model_name.strip() else "mistral-tiny"
    elif api_provider == "OpenRouter":
        base_url = "https://openrouter.ai/api/v1"
        model = model_name if model_name and model_name.strip() else "openai/gpt-3.5-turbo"
    else:  # DeepSeek
        base_url = "https://api.deepseek.com"
        model = model_name if model_name and model_name.strip() else "deepseek-chat"

    # Client for main thread (not used in threads, new clients created or shared?)
    # OpenAI client is thread-safe? Yes usually.
    client = OpenAI(api_key=api_key, base_url=base_url)

    # 1. Automatic Segmentation
    MAX_CHUNK_SIZE = 10000  # Increased for modern models context window
    chunks = []
    current_chunk = []
    current_length = 0

    paragraphs = text.split('\n')

    for para in paragraphs:
        para_len = len(para)
        if current_length + para_len > MAX_CHUNK_SIZE and current_chunk:
            chunks.append("\n".join(current_chunk))
            current_chunk = []
            current_length = 0

        current_chunk.append(para)
        current_length += para_len + 1

    if current_chunk:
        chunks.append("\n".join(current_chunk))

    if not chunks:
        chunks = [text]

    all_data = []
    errors = []
    all_thinking = []
    total_chunks = len(chunks)

    thinking_process_text = ""
    current_status = ""

    # Initialize segmentation progress string
    segment_status_map = ["⏳ Pending"] * total_chunks

    def update_progress_display():
        info = "### Segmentation Progress\n"
        for idx, status in enumerate(segment_status_map):
            info += f"- **Segment {idx + 1}**: {status}\n"
        return info

    yield pd.DataFrame(columns=["Term", "Translation", "Definition",
                                "Context"]), "Starting concurrent extraction...", thinking_process_text, update_progress_display()

    # Dynamically adjust prompt based on optional fields
    prompt_modifiers = ""
    if not include_def:
        prompt_modifiers += "\n- DO NOT include the 'Definition' field in the output JSON."
    if not include_context:
        prompt_modifiers += "\n- DO NOT include the 'Context' field in the output JSON."

    final_prompt = custom_prompt.replace("{source_lang}", source_lang).replace("{target_lang}",
                                                                               target_lang) + prompt_modifiers

    # Concurrent Execution
    # Ensure max_workers is valid
    try:
        max_workers = int(max_workers)
        if max_workers < 1: max_workers = 1
    except:
        max_workers = 5

    results = []

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_chunk = {}
        for i, chunk in enumerate(chunks):
            if not chunk.strip():
                segment_status_map[i] = "⚪ Skipped (Empty)"
                continue

            segment_status_map[i] = "🔄 Processing..."
            # Update UI immediately
            yield pd.DataFrame(all_data) if all_data else pd.DataFrame(columns=["Term", "Translation", "Definition",
                                                                                "Context"]), f"Launched batch processing ({min(len(chunks), max_workers)} threads)...", thinking_process_text, update_progress_display()

            future = executor.submit(process_single_chunk, chunk, i, total_chunks, client, model, final_prompt, results)
            future_to_chunk[future] = i

        # Monitor completion
        completed_count = 0
        for future in as_completed(future_to_chunk):
            chunk_idx = future_to_chunk[future]
            completed_count += 1

            # Re-scan results to update status
            current_results_indices = [r['index'] for r in results]

            # Update all finished
            for r in results:
                idx = r['index']
                if r['status'] == 'success':
                    segment_status_map[idx] = "✅ Done"
                elif r['status'] == 'error':
                    segment_status_map[idx] = "❌ Error"

            # Collect data so far
            temp_all_data = []
            temp_thinking = []

            # Sort results by index to maintain order in display?
            sorted_results = sorted(results, key=lambda x: x['index'])

            for res in sorted_results:
                if res['status'] == 'success':
                    # Use pre-parsed data
                    if 'parsed_data' in res:
                        temp_all_data.extend(res['parsed_data'])

                    reasoning = res.get('reasoning')
                    if reasoning:
                        temp_thinking.append(f"#### Segment {res['index'] + 1}\n{reasoning}")

                elif res['status'] == 'error':
                    errors.append(f"Segment {res['index'] + 1}: {res['error']}")

            thinking_process_text = "\n\n".join(temp_thinking)

            df_preview = pd.DataFrame(temp_all_data) if temp_all_data else pd.DataFrame(
                columns=["Term", "Translation", "Definition", "Context"])
            yield df_preview, f"Processed {completed_count}/{total_chunks} segments. Found {len(temp_all_data)} terms.", thinking_process_text, update_progress_display()

    # Finalize
    # ... (same as before)

    # Need to update all_data from the final sorted results
    all_data = []
    sorted_results = sorted(results, key=lambda x: x['index'])
    for res in sorted_results:
        if res['status'] == 'success':
            if 'parsed_data' in res:
                all_data.extend(res['parsed_data'])
            else:
                # Fallback if parsed_data missing for some reason
                pass
        elif res['status'] == 'error':
            # Already handled
            pass

    # progress(1.0, desc="Finalizing...")

    if not all_data:
        msg = "No terms found."
        if errors:
            msg += f" Errors: {'; '.join(errors)}"
        yield pd.DataFrame(columns=["Term", "Translation", "Definition",
                                    "Context"]), msg, thinking_process_text, update_progress_display()
        return

    df = pd.DataFrame(all_data)
    expected_cols = ["Term", "Translation", "Definition", "Context"]
    for col in expected_cols:
        if col not in df.columns:
            df[col] = ""

    # Apply formatting
    if df is not None and not df.empty:
        if cap_source and "Term" in df.columns:
            df["Term"] = df["Term"].apply(lambda x: x[0].upper() + x[1:] if x and isinstance(x, str) else x)
        if cap_target and "Translation" in df.columns:
            df["Translation"] = df["Translation"].apply(
                lambda x: x[0].upper() + x[1:] if x and isinstance(x, str) else x)

    # Save to history
    save_extraction_history(text, all_data, source_lang, target_lang, thinking_process_text, model, extraction_type)

    status_msg = f"✅ Extraction complete! Processed {total_chunks} segments. Found {len(df)} terms."
    if errors:
        status_msg += f" (Note: {len(errors)} segments encountered issues)"

    yield df[expected_cols], status_msg, thinking_process_text, update_progress_display()


# --- CSV Import/Export Functions ---
def generate_template_csv():
    """Generates a template CSV file for users to download."""
    df = pd.DataFrame(columns=["Term", "Translation", "Definition", "Context", "Source Lang", "Target Lang"])
    df.loc[0] = ["Example Term", "示例术语", "Brief definition here", "Full sentence context.", "English", "Chinese"]
    filename = "term_extractor_template.csv"
    df.to_csv(filename, index=False, encoding='utf-8-sig')
    return filename


def export_glossary_to_csv(glossary_name="Main"):
    """Exports the current glossary to a CSV file."""
    df = get_all_terms(glossary_name)
    if df.empty:
        return None

    if "ID" in df.columns:
        df = df.drop(columns=["ID"])

    filename = f"glossary_export_{glossary_name}_{int(time.time())}.csv"
    df.to_csv(filename, index=False, encoding='utf-8-sig')
    return filename


def export_glossary_to_json(glossary_name="Main"):
    """Exports the current glossary to a JSON file."""
    df = get_all_terms(glossary_name)
    if df.empty:
        return None

    if "ID" in df.columns:
        df = df.drop(columns=["ID"])

    filename = f"glossary_export_{glossary_name}_{int(time.time())}.json"
    df.to_json(filename, orient='records', force_ascii=False, indent=4)
    return filename


def calculate_tn_via_ai(
    ref_glossary,
    eval_glossary,
    tn_source_text,
    tn_ai_prompt,
    api_provider,
    api_key,
    model_name,
    tn_chunk_chars,
    tn_num_samples,
):
    if not ref_glossary or not eval_glossary:
        return 0, "Please select both a reference and an evaluation glossary.", "Manual"

    if not api_key or not str(api_key).strip():
        return 0, "API key missing.", "Manual"

    if not tn_source_text or not isinstance(tn_source_text, str) or not tn_source_text.strip():
        return 0, "No source text provided.", "Manual"

    ref_df = get_all_terms(ref_glossary)
    eval_df = get_all_terms(eval_glossary)
    if ref_df.empty:
        return 0, f"Reference glossary '{ref_glossary}' is empty.", "Manual"
    if eval_df.empty:
        return 0, f"Evaluation glossary '{eval_glossary}' is empty.", "Manual"

    ref_terms = set(ref_df["Term"].astype(str).str.casefold().str.strip())
    eval_terms = set(eval_df["Term"].astype(str).str.casefold().str.strip())

    tp_set = eval_terms.intersection(ref_terms)
    fp_set = eval_terms.difference(ref_terms)
    fn_set = ref_terms.difference(eval_terms)

    tp = len(tp_set)
    fp = len(fp_set)
    fn = len(fn_set)

    provider = str(api_provider or "").strip() or "DeepSeek"
    model = str(model_name or "").strip()
    if not model:
        if provider == "Mistral":
            model = "mistral-tiny"
        elif provider == "OpenRouter":
            model = "openai/gpt-3.5-turbo"
        else:
            model = "deepseek-chat"

    base_url = get_base_url(provider)
    client = OpenAI(api_key=str(api_key).strip(), base_url=base_url)

    text = tn_source_text
    total_chars = len(text)
    total_tokens = len(re.findall(r"\b\w+\b", text.casefold()))

    try:
        chunk_chars = int(tn_chunk_chars) if tn_chunk_chars is not None else 3000
    except Exception:
        chunk_chars = 3000
    chunk_chars = max(800, min(chunk_chars, 12000))

    try:
        num_samples = int(tn_num_samples) if tn_num_samples is not None else 3
    except Exception:
        num_samples = 3
    num_samples = max(1, min(num_samples, 10))

    if total_chars <= chunk_chars:
        starts = [0]
    else:
        if num_samples == 1:
            starts = [0]
        else:
            span = total_chars - chunk_chars
            starts = [round(i * span / (num_samples - 1)) for i in range(num_samples)]

    ref_terms_list = sorted(t for t in ref_terms if t)[:200]
    eval_terms_list = sorted(t for t in eval_terms if t)[:200]

    prompt = str(tn_ai_prompt or "").strip()
    if not prompt:
        prompt = (
            "Task: estimate True Negatives (TN) for glossary evaluation.\n"
            "You will receive a source-text chunk. A 'candidate item' is a meaningful noun phrase (1–5 words) that could plausibly be extracted as a term.\n"
            "A 'TRUE term' is any candidate item that appears in the reference glossary terms list (match case-insensitively).\n"
            "Estimate how many distinct candidate items in this chunk are NOT true terms.\n"
            "non_term_candidates should also include meaningless words like \"the\", \"is\", \"and\", etc."
            "Return STRICT JSON object only with keys:\n"
            "non_term_candidates (integer), candidate_items (integer), rationale (string).\n"
            "The rationale must explain the reasoning at a high level and mention uncertainty if present."
        )

    def _call_ai(chunk_text, chunk_index, start_index, end_index):
        system_prompt = prompt.format(
            reference_glossary=ref_glossary,
            evaluated_glossary=eval_glossary,
            reference_terms=ref_terms_list,
            evaluated_terms=eval_terms_list,
            tp=tp,
            fp=fp,
            fn=fn,
            total_chars=total_chars,
            total_tokens=total_tokens,
            chunk_index=chunk_index,
            chunk_start=start_index,
            chunk_end=end_index,
            chunk_text=chunk_text,
            chunk_chars=chunk_chars,
            num_samples=num_samples,
        )
        api_args = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": chunk_text},
            ],
            "stream": False,
        }
        model_l = model.casefold()
        if "gpt" in model_l or "deepseek" in model_l:
            api_args["response_format"] = {"type": "json_object"}
        response = client.chat.completions.create(**api_args)
        content = (response.choices[0].message.content or "").strip()
        try:
            data = json.loads(content)
        except Exception:
            data = clean_and_repair_json(content)
        return data

    total_sample_tokens = 0
    total_sample_non_terms = 0
    per_chunk_lines = []

    for i, s in enumerate(starts, start=1):
        e = min(total_chars, s + chunk_chars)
        chunk = text[s:e]
        chunk_tokens = len(re.findall(r"\b\w+\b", chunk.casefold()))
        data = _call_ai(chunk, i, s, e)

        non_terms_i = 0
        cand_items_i = None
        rationale = ""
        if isinstance(data, dict):
            for k in ["non_term_candidates", "non_term_candidate_count", "non_terms"]:
                if k in data:
                    try:
                        non_terms_i = int(data.get(k))
                    except Exception:
                        non_terms_i = 0
                    break
            for k in ["candidate_items", "candidate_count", "candidates"]:
                if k in data:
                    cand_items_i = data.get(k)
                    break
            rationale = str(data.get("rationale") or "")

        total_sample_tokens += chunk_tokens
        total_sample_non_terms += non_terms_i

        rationale_preview = rationale.replace("\n", " ").strip()
        if len(rationale_preview) > 260:
            rationale_preview = rationale_preview[:260] + "..."

        per_chunk_lines.append(
            f"- Chunk {i}: chars {s}-{e} ({chunk_tokens} tokens)\n"
            f"  - non_term_candidates={non_terms_i}, candidate_items={cand_items_i}\n"
            f"  - rationale: {rationale_preview}"
        )

    if total_sample_tokens <= 0 or total_tokens <= 0:
        process = "TN estimation failed (empty token counts)."
        return 0, process, "Manual"

    non_term_rate = total_sample_non_terms / total_sample_tokens
    est_non_terms_total = non_term_rate * total_tokens
    tn_est = max(0, round(est_non_terms_total - fp))

    short_note = ""
    if total_chars <= chunk_chars:
        short_note = "- Note: Source Text is shorter than chunk size, so one chunk was used (scaling still applied).\n"

    process = (
        "### TN Estimation Process (AI)\n"
        f"- Reference glossary: {ref_glossary}\n"
        f"- Evaluated glossary: {eval_glossary}\n"
        f"- Provider: {provider}\n"
        f"- Model: {model}\n"
        f"- Prompt preview: {prompt.replace(chr(10), ' ')[:400]}\n"
        f"- Total chars: {total_chars}\n"
        f"- Total tokens (approx): {total_tokens}\n"
        f"- Samples: {len(starts)} × {chunk_chars} chars\n"
        + short_note
        + "\n".join(per_chunk_lines)
        + "\n\n"
        "### Proportional Scaling\n"
        f"- Sample non-term candidates total: {total_sample_non_terms}\n"
        f"- Sample token total: {total_sample_tokens}\n"
        f"- Non-term rate ≈ {non_term_rate:.6f} per token\n"
        f"- Estimated non-terms in full text ≈ {est_non_terms_total:.2f}\n"
        f"- FP (from glossary comparison) = {fp}\n"
        f"- TN ≈ round(estimated_non_terms_total - FP) = {tn_est}\n\n"
        "*Warning: AI-counted TN is approximate and for reference only.*"
    )

    return int(tn_est), process, "AI"


def evaluate_glossary_with_tn(
    ref_glossary,
    eval_glossary,
    tn_value,
    tn_source,
    tn_process,
):
    """Evaluates an extracted glossary against a reference glossary with optional TN support."""
    if not ref_glossary or not eval_glossary:
        return None, "Please select both a reference and an evaluation glossary."

    ref_df = get_all_terms(ref_glossary)
    eval_df = get_all_terms(eval_glossary)

    if ref_df.empty:
        return None, f"Reference glossary '{ref_glossary}' is empty."
    if eval_df.empty:
        return None, f"Evaluation glossary '{eval_glossary}' is empty."

    ref_terms = set(ref_df["Term"].astype(str).str.casefold().str.strip())
    eval_terms = set(eval_df["Term"].astype(str).str.casefold().str.strip())

    tp_set = eval_terms.intersection(ref_terms)
    fp_set = eval_terms.difference(ref_terms)
    fn_set = ref_terms.difference(eval_terms)

    tp = len(tp_set)
    fp = len(fp_set)
    fn = len(fn_set)

    try:
        tn = int(tn_value) if tn_value is not None else None
    except Exception:
        tn = None

    tn_source_text = str(tn_source or "").strip() or "Manual"

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

    accuracy = None
    specificity = None
    if tn is not None:
        total = tp + tn + fp + fn
        accuracy = (tp + tn) / total if total > 0 else 0.0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0

    metrics_data = [
        ["Precision", f"{precision:.4f}", "TP / (TP + FP)"],
        ["Recall", f"{recall:.4f}", "TP / (TP + FN)"],
        ["F1-Score", f"{f1:.4f}", "2 × (P × R) / (P + R)"],
        ["Accuracy", f"{accuracy:.4f}" if accuracy is not None else "N/A", "(TP + TN) / (TP + TN + FP + FN)"],
        ["Specificity", f"{specificity:.4f}" if specificity is not None else "N/A", "TN / (TN + FP)"]
    ]

    metrics_df = pd.DataFrame(metrics_data, columns=["Metric", "Score", "Details"])

    msg = (
        f"### Evaluation Results\n"
        f"- **Reference:** {ref_glossary} ({len(ref_terms)} terms)\n"
        f"- **Evaluated:** {eval_glossary} ({len(eval_terms)} terms)\n"
        f"- **TP:** {tp}\n"
        f"- **FP:** {fp}\n"
        f"- **FN:** {fn}\n"
        f"- **TN:** {tn if tn is not None else 'N/A'} (source: {tn_source_text})\n"
    )
    if tn_source_text == "AI":
        msg = msg + "\n" + "*Warning: AI-counted TN is approximate and for reference only.*\n"
    return metrics_df, msg


def generate_eval_report_html(metrics_df, status_msg, tn_process="", ref_glossary=None, eval_glossary=None):
    """Generates an HTML evaluation report and returns the file path."""
    if metrics_df is None:
        return None

    if not isinstance(metrics_df, pd.DataFrame):
        try:
            metrics_df = pd.DataFrame(metrics_df)
        except Exception:
            return None

    if metrics_df.empty:
        return None

    safe_status = html.escape(str(status_msg or ""))
    safe_tn_process = html.escape(str(tn_process or ""))
    tn_section = ""
    if str(tn_process or "").strip():
        tn_section = f"""
    <div class="card" style="margin-top: 18px;">
      <h2>AI TN Details</h2>
      <div class="summary"><pre>{safe_tn_process}</pre></div>
      <div class="note">AI rationales are shown above, but remain approximate and for reference only.</div>
    </div>
        """

    eval_table_section = ""
    fn_table_section = ""
    if ref_glossary and eval_glossary:
        ref_df = get_all_terms(ref_glossary)
        eval_df = get_all_terms(eval_glossary)

        if isinstance(ref_df, pd.DataFrame) and isinstance(eval_df, pd.DataFrame) and not eval_df.empty:
            ref_set = set(ref_df["Term"].astype(str).str.casefold().str.strip()) if "Term" in ref_df.columns else set()
            eval_keys = eval_df["Term"].astype(str).str.casefold().str.strip() if "Term" in eval_df.columns else pd.Series([], dtype=str)

            statuses = ["TP" if t in ref_set else "FP" for t in eval_keys.tolist()]
            eval_df2 = eval_df.copy()
            eval_df2.insert(0, "Status", statuses)

            fn_rows = []
            if isinstance(ref_df, pd.DataFrame) and not ref_df.empty and "Term" in ref_df.columns:
                eval_set = set(eval_keys.tolist())
                missing = ref_df[~ref_df["Term"].astype(str).str.casefold().str.strip().isin(eval_set)]
                for _, r in missing.iterrows():
                    fn_rows.append({"Status": "FN", "Term": r.get("Term", ""), "Translation": r.get("Translation", ""), "Definition": r.get("Definition", ""), "Context": r.get("Context", "")})
            fn_df2 = pd.DataFrame(fn_rows)

            def _badge(s):
                s = str(s)
                cls = "b-fn"
                if s == "TP":
                    cls = "b-tp"
                elif s == "FP":
                    cls = "b-fp"
                return f"<span class=\"badge2 {cls}\">{html.escape(s)}</span>"

            def _df_to_rows(df_):
                cols = list(df_.columns)
                thead = "".join(f"<th>{html.escape(str(c))}</th>" for c in cols)
                body = ""
                for _, rr in df_.iterrows():
                    tds = []
                    for c in cols:
                        v = rr.get(c, "")
                        if c == "Status":
                            tds.append(f"<td>{_badge(v)}</td>")
                        else:
                            tds.append(f"<td>{html.escape(str(v) if v is not None else '')}</td>")
                    body += "<tr>" + "".join(tds) + "</tr>\n"
                return thead, body

            eval_cols = ["Status"] + [c for c in ["ID", "Term", "Translation", "Definition", "Context", "Source Lang", "Target Lang", "Image URL"] if c in eval_df2.columns]
            eval_df2 = eval_df2[eval_cols]
            e_thead, e_body = _df_to_rows(eval_df2)
            eval_table_section = f"""
    <div class="card" style="margin-top: 18px;">
      <h2>Evaluated Glossary Entries (TP/FP)</h2>
      <div class="meta">Reference: {html.escape(str(ref_glossary))} • Evaluated: {html.escape(str(eval_glossary))}</div>
      <table style="margin-top: 12px;">
        <thead><tr>{e_thead}</tr></thead>
        <tbody>{e_body}</tbody>
      </table>
      <div class="meta" style="margin-top: 10px;">TN entries are not listed because TN represents non-terms not extracted into the evaluated glossary.</div>
    </div>
            """

            if not fn_df2.empty:
                fn_cols = [c for c in ["Status", "Term", "Translation", "Definition", "Context"] if c in fn_df2.columns]
                fn_df2 = fn_df2[fn_cols]
                f_thead, f_body = _df_to_rows(fn_df2)
                fn_table_section = f"""
    <div class="card" style="margin-top: 18px;">
      <h2>Missing Reference Terms (FN)</h2>
      <table style="margin-top: 12px;">
        <thead><tr>{f_thead}</tr></thead>
        <tbody>{f_body}</tbody>
      </table>
    </div>
                """

    rows_html = ""
    for _, row in metrics_df.iterrows():
        metric = html.escape(str(row.get("Metric", "")))
        score = html.escape(str(row.get("Score", "")))
        details = html.escape(str(row.get("Details", "")))
        rows_html += f"<tr><td>{metric}</td><td class=\"score\">{score}</td><td>{details}</td></tr>\n"

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Glossary Evaluation Report</title>
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap" rel="stylesheet">
  <style>
    :root {{
      --bg: #0b1220;
      --card: rgba(255,255,255,0.08);
      --card2: rgba(255,255,255,0.06);
      --border: rgba(255,255,255,0.14);
      --text: rgba(255,255,255,0.92);
      --muted: rgba(255,255,255,0.65);
      --accent: #7c3aed;
      --accent2: #22d3ee;
      --warn: #f59e0b;
      --shadow: 0 20px 60px rgba(0,0,0,0.35);
      --radius: 18px;
    }}

    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: Inter, ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, Arial, sans-serif;
      color: var(--text);
      background:
        radial-gradient(1200px 600px at 15% 10%, rgba(124,58,237,0.45), transparent 60%),
        radial-gradient(1000px 500px at 85% 25%, rgba(34,211,238,0.25), transparent 55%),
        linear-gradient(180deg, #050814 0%, #0b1220 100%);
    }}

    .wrap {{ max-width: 1040px; margin: 0 auto; padding: 40px 20px 56px; }}

    .hero {{
      border: 1px solid var(--border);
      background: linear-gradient(135deg, rgba(124,58,237,0.18) 0%, rgba(34,211,238,0.10) 100%);
      border-radius: calc(var(--radius) + 10px);
      padding: 26px 26px 22px;
      box-shadow: var(--shadow);
      position: relative;
      overflow: hidden;
    }}
    .hero::before {{
      content: "";
      position: absolute;
      inset: -2px;
      background: radial-gradient(600px 200px at 20% 20%, rgba(255,255,255,0.10), transparent 60%);
      pointer-events: none;
    }}
    .title-row {{
      display: flex;
      align-items: flex-start;
      justify-content: space-between;
      gap: 16px;
      position: relative;
    }}
    h1 {{
      margin: 0;
      font-size: 1.55rem;
      letter-spacing: -0.02em;
    }}
    .meta {{
      color: var(--muted);
      font-size: 0.92rem;
      margin-top: 8px;
      line-height: 1.45;
    }}
    .badge {{
      display: inline-flex;
      align-items: center;
      gap: 8px;
      padding: 8px 12px;
      border: 1px solid var(--border);
      background: rgba(0,0,0,0.18);
      border-radius: 999px;
      font-weight: 600;
      font-size: 0.88rem;
      white-space: nowrap;
    }}
    .dot {{
      width: 8px;
      height: 8px;
      border-radius: 50%;
      background: var(--warn);
      box-shadow: 0 0 0 4px rgba(245,158,11,0.18);
    }}
    .badge2 {{
      display: inline-flex;
      align-items: center;
      justify-content: center;
      padding: 4px 10px;
      border-radius: 999px;
      font-weight: 800;
      font-size: 0.78rem;
      letter-spacing: 0.04em;
      border: 1px solid rgba(255,255,255,0.18);
      background: rgba(255,255,255,0.06);
    }}
    .b-tp {{ background: rgba(34,197,94,0.18); border-color: rgba(34,197,94,0.35); color: rgba(220,252,231,0.95); }}
    .b-fp {{ background: rgba(239,68,68,0.18); border-color: rgba(239,68,68,0.35); color: rgba(254,226,226,0.95); }}
    .b-fn {{ background: rgba(245,158,11,0.18); border-color: rgba(245,158,11,0.35); color: rgba(255,237,213,0.95); }}

    .grid {{
      display: grid;
      grid-template-columns: 1.1fr 0.9fr;
      gap: 18px;
      margin-top: 18px;
    }}
    @media (max-width: 880px) {{
      .grid {{ grid-template-columns: 1fr; }}
    }}

    .card {{
      border: 1px solid var(--border);
      background: var(--card);
      border-radius: var(--radius);
      padding: 18px;
      backdrop-filter: blur(10px);
    }}
    .card h2 {{
      margin: 0 0 12px;
      font-size: 1.05rem;
      letter-spacing: -0.01em;
    }}
    .summary {{
      background: var(--card2);
      border: 1px solid rgba(255,255,255,0.10);
      border-radius: 14px;
      padding: 14px;
    }}
    .summary pre {{
      margin: 0;
      white-space: pre-wrap;
      word-break: break-word;
      font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", "Courier New", monospace;
      font-size: 0.92rem;
      line-height: 1.5;
      color: rgba(255,255,255,0.88);
    }}

    .note {{
      margin-top: 12px;
      border: 1px solid rgba(245,158,11,0.35);
      background: rgba(245,158,11,0.12);
      color: rgba(255,255,255,0.92);
      border-radius: 14px;
      padding: 12px 12px;
      font-weight: 600;
      line-height: 1.45;
    }}

    table {{
      width: 100%;
      border-collapse: separate;
      border-spacing: 0;
      overflow: hidden;
      border-radius: 14px;
      border: 1px solid rgba(255,255,255,0.12);
      background: rgba(0,0,0,0.12);
    }}
    thead th {{
      text-align: left;
      padding: 12px 12px;
      font-size: 0.85rem;
      letter-spacing: 0.06em;
      text-transform: uppercase;
      color: rgba(255,255,255,0.72);
      background: linear-gradient(180deg, rgba(255,255,255,0.08) 0%, rgba(255,255,255,0.04) 100%);
      border-bottom: 1px solid rgba(255,255,255,0.10);
    }}
    tbody td {{
      padding: 12px 12px;
      vertical-align: top;
      border-bottom: 1px solid rgba(255,255,255,0.08);
      color: rgba(255,255,255,0.88);
    }}
    tbody tr:nth-child(odd) td {{
      background: rgba(255,255,255,0.03);
    }}
    tbody tr:last-child td {{
      border-bottom: 0;
    }}
    .score {{
      font-weight: 800;
      color: #d6ccff;
    }}
    .footer {{
      margin-top: 18px;
      color: var(--muted);
      font-size: 0.92rem;
      text-align: center;
    }}
  </style>
</head>
<body>
  <div class="wrap">
    <div class="hero">
      <div class="title-row">
        <div>
          <h1>Glossary Evaluation Report</h1>
          <div class="meta">A tidy summary of extraction performance against a reference glossary.</div>
        </div>
        <div class="badge"><span class="dot"></span>AI-based TN (if used) is for reference</div>
      </div>
    </div>

    <div class="grid">
      <div class="card">
        <h2>Summary</h2>
        <div class="summary"><pre>{safe_status}</pre></div>
        <div class="note">If TN was estimated by AI, treat the result as approximate and use it as a reference only.</div>
      </div>

      <div class="card">
        <h2>Metrics</h2>
        <table>
          <thead>
            <tr><th>Metric</th><th>Score</th><th>Details</th></tr>
          </thead>
          <tbody>
            {rows_html}
          </tbody>
        </table>
        <div class="footer">Generated on {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}</div>
      </div>
    </div>
    {tn_section}
    {eval_table_section}
    {fn_table_section}
  </div>
</body>
</html>
"""

    filename = f"evaluation_report_{int(time.time())}.html"
    with open(filename, "w", encoding="utf-8") as f:
        f.write(html_doc)
    return filename


def evaluate_glossary(ref_glossary, eval_glossary):
    return evaluate_glossary_with_tn(ref_glossary, eval_glossary, None, "Manual", "")


def generate_standalone_html(glossary_name, title, subtitle, author, logo_url, theme_color, readonly=False):
    """Generates a standalone HTML file for the glossary with advanced editing and modern UI."""
    df = get_all_terms(glossary_name)
    if df.empty:
        return None

    # Keep ID column

    data = df.to_dict(orient='records')
    # Ensure all fields exist
    for record in data:
        for field in ['Term', 'Translation', 'Definition', 'Context', 'Image URL']:
            if field not in record:
                record[field] = ""
        if 'ID' not in record:
            record['ID'] = ""

    json_data = json.dumps(data, ensure_ascii=False)

    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{title}</title>
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap" rel="stylesheet">
    <style>
        :root {{
            --primary-gradient: linear-gradient(135deg, #6366f1 0%, #a855f7 100%);
            --secondary-gradient: linear-gradient(135deg, #3b82f6 0%, #2dd4bf 100%);
            --bg-color: #f8fafc;
            --card-bg: #ffffff;
            --text-primary: #1e293b;
            --text-secondary: #64748b;
            --border-color: #e2e8f0;
            --hover-bg: #f1f5f9;
            --shadow-sm: 0 1px 2px 0 rgb(0 0 0 / 0.05);
            --shadow-md: 0 4px 6px -1px rgb(0 0 0 / 0.1), 0 2px 4px -2px rgb(0 0 0 / 0.1);
            --shadow-lg: 0 10px 15px -3px rgb(0 0 0 / 0.1), 0 4px 6px -4px rgb(0 0 0 / 0.1);
            --radius-md: 0.5rem;
            --radius-lg: 0.75rem;
            --accent-color: #6366f1;
        }}

        /* Theme: Dark Modern */
        [data-theme="dark"] {{
            --primary-gradient: linear-gradient(135deg, #818cf8 0%, #c084fc 100%);
            --bg-color: #0f172a;
            --card-bg: #1e293b;
            --text-primary: #f1f5f9;
            --text-secondary: #94a3b8;
            --border-color: #334155;
            --hover-bg: #334155;
            --shadow-sm: 0 1px 2px 0 rgb(0 0 0 / 0.3);
            --shadow-md: 0 4px 6px -1px rgb(0 0 0 / 0.3);
            --accent-color: #818cf8;
        }}

        /* Theme: Ocean Breeze */
        [data-theme="ocean"] {{
            --primary-gradient: linear-gradient(135deg, #0ea5e9 0%, #3b82f6 100%);
            --bg-color: #f0f9ff;
            --card-bg: #ffffff;
            --text-primary: #0c4a6e;
            --text-secondary: #0369a1;
            --border-color: #bae6fd;
            --hover-bg: #e0f2fe;
            --accent-color: #0ea5e9;
        }}

        /* Theme: Sunset Glow */
        [data-theme="sunset"] {{
            --primary-gradient: linear-gradient(135deg, #f97316 0%, #ec4899 100%);
            --bg-color: #fff7ed;
            --card-bg: #ffffff;
            --text-primary: #7c2d12;
            --text-secondary: #c2410c;
            --border-color: #fed7aa;
            --hover-bg: #ffedd5;
            --accent-color: #f97316;
        }}

        * {{ box-sizing: border-box; }}

        body {{ 
            font-family: 'Inter', system-ui, -apple-system, sans-serif; 
            background-color: var(--bg-color); 
            color: var(--text-primary); 
            margin: 0; 
            padding: 0; 
            line-height: 1.6;
            transition: background-color 0.3s, color 0.3s;
        }}

        /* Header */
        header {{ 
            background: var(--primary-gradient); 
            color: white; 
            padding: 4rem 1rem; 
            text-align: center; 
            position: relative;
            clip-path: polygon(0 0, 100% 0, 100% 85%, 0 100%);
            margin-bottom: 2rem;
        }}

        .header-content {{
            max-width: 800px;
            margin: 0 auto;
            position: relative;
            z-index: 10;
        }}

        .logo-container {{
            width: 100px;
            height: 100px;
            margin: 0 auto 1.5rem;
            background: white;
            border-radius: 50%;
            padding: 0.5rem;
            box-shadow: var(--shadow-lg);
            display: flex;
            align-items: center;
            justify-content: center;
            cursor: pointer;
            transition: transform 0.3s;
            overflow: hidden;
            position: relative; /* Ensure it stays in flow */
            z-index: 10;
        }}

        .logo-container:hover {{ transform: scale(1.05); }}

        .logo-img {{
            max-width: 100%;
            max-height: 100%;
            border-radius: 50%;
            object-fit: cover;
        }}

        .editable-text {{
            border: 1px dashed transparent;
            border-radius: var(--radius-md);
            padding: 0.2rem 0.5rem;
            transition: all 0.2s;
            cursor: text;
        }}

        .editable-text:hover {{
            border-color: rgba(255,255,255,0.3);
            background: rgba(255,255,255,0.1);
        }}

        .editable-text:focus {{
            outline: none;
            background: rgba(255,255,255,0.2);
            border-color: white;
        }}

        h1 {{ 
            margin: 0; 
            font-size: 3rem; 
            font-weight: 800; 
            letter-spacing: -0.025em;
            text-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }}

        .subtitle {{ 
            font-size: 1.25rem; 
            opacity: 0.9; 
            margin-top: 0.5rem; 
            font-weight: 400;
        }}

        .meta {{ 
            margin-top: 1.5rem; 
            font-size: 0.9rem; 
            opacity: 0.8; 
            display: inline-flex;
            align-items: center;
            gap: 0.5rem;
            background: rgba(255,255,255,0.1);
            padding: 0.25rem 1rem;
            border-radius: 2rem;
        }}

        /* Container */
        .container {{ 
            max-width: 1600px; 
            margin: 0 auto; 
            padding: 0 1.5rem 4rem; 
        }}

        /* Controls Bar */
        .controls {{ 
            display: flex; 
            gap: 1rem; 
            margin-bottom: 2rem; 
            flex-wrap: wrap; 
            align-items: center; 
            background: var(--card-bg); 
            padding: 1.25rem; 
            border-radius: var(--radius-lg); 
            box-shadow: var(--shadow-md); 
            border: 1px solid var(--border-color);
            position: sticky;
            top: 1rem;
            z-index: 90;
            backdrop-filter: blur(8px);
        }}

        .search-box-wrapper {{
            flex: 2;
            position: relative;
            min-width: 250px;
        }}

        .search-icon {{
            position: absolute;
            left: 1rem;
            top: 50%;
            transform: translateY(-50%);
            color: var(--text-secondary);
            pointer-events: none;
        }}

        .search-box {{ 
            width: 100%; 
            padding: 0.8rem 1rem 0.8rem 2.8rem; 
            border: 1px solid var(--border-color); 
            border-radius: var(--radius-md); 
            font-size: 1rem; 
            background: var(--bg-color); 
            color: var(--text-primary);
            transition: all 0.2s;
        }}

        .search-box:focus {{
            outline: none;
            border-color: var(--accent-color);
            box-shadow: 0 0 0 3px rgba(99, 102, 241, 0.1);
        }}

        /* Buttons */
        .btn {{ 
            padding: 0.8rem 1.25rem; 
            border: none; 
            border-radius: var(--radius-md); 
            cursor: pointer; 
            font-weight: 600; 
            transition: all 0.2s; 
            font-size: 0.9rem; 
            display: inline-flex;
            align-items: center;
            gap: 0.5rem;
            box-shadow: var(--shadow-sm);
        }}

        .btn:active {{ transform: translateY(1px); }}

        .btn-primary {{ 
            background: var(--primary-gradient); 
            color: white; 
        }}

        .btn-primary:hover {{ 
            opacity: 0.95; 
            box-shadow: var(--shadow-md); 
            transform: translateY(-1px);
        }}

        .btn-secondary {{ 
            background-color: var(--bg-color); 
            color: var(--text-primary); 
            border: 1px solid var(--border-color);
        }}

        .btn-secondary:hover {{ 
            background-color: var(--hover-bg); 
            border-color: var(--text-secondary);
        }}

        select {{ 
            padding: 0.8rem 2rem 0.8rem 1rem; 
            border-radius: var(--radius-md); 
            border: 1px solid var(--border-color); 
            background-color: var(--bg-color); 
            color: var(--text-primary); 
            cursor: pointer;
            appearance: none;
            background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' fill='none' viewBox='0 0 24 24' stroke='%2364748b' stroke-width='2'%3E%3Cpath stroke-linecap='round' stroke-linejoin='round' d='M19 9l-7 7-7-7'%3E%3C/path%3E%3C/svg%3E");
            background-repeat: no-repeat;
            background-position: right 0.8rem center;
            background-size: 1rem;
        }}

        /* Table */
        .table-wrapper {{
            background: var(--card-bg);
            border-radius: var(--radius-lg);
            box-shadow: var(--shadow-md);
            border: 1px solid var(--border-color);
        }}

        .table-container {{ 
            overflow-x: auto; 
            width: 100%;
        }}

        table {{ 
            width: 100%; 
            border-collapse: collapse; 
            min-width: 900px; 
        }}

        th, td {{ 
            padding: 1.25rem 1.5rem; 
            text-align: left; 
            border-bottom: 1px solid var(--border-color); 
            vertical-align: top;
        }}

        th {{ 
            background-color: var(--bg-color); 
            color: var(--text-secondary); 
            font-weight: 700; 
            text-transform: uppercase; 
            font-size: 0.9rem; 
            letter-spacing: 0.05em; 
            position: sticky;
            top: 0;
            z-index: 20;
        }}

        tr:last-child td {{ border-bottom: none; }}
        tr:hover {{ background-color: var(--hover-bg); }}

        /* Column Specifics - Only for TD */
        td.col-id {{ width: 5%; color: var(--text-secondary); font-size: 0.85rem; }}
        td.col-img {{ width: 8%; text-align: center; }}
        td.col-term {{ font-weight: 700; color: var(--accent-color); width: 15%; font-size: 1.05rem; }}
        td.col-trans {{ font-weight: 500; width: 15%; }}
        td.col-def {{ color: var(--text-secondary); font-size: 0.95rem; width: 25%; line-height: 1.5; }}
        td.col-ctx {{ color: var(--text-secondary); font-style: italic; font-size: 0.9rem; width: 22%; padding: 0.5rem; }}
        td.col-actions {{ width: 10%; text-align: center; white-space: nowrap; }}

        /* Ensure THs override any column specific font styles */
        th.col-id, th.col-img, th.col-term, th.col-trans, th.col-def, th.col-ctx, th.col-actions {{
            font-weight: 700;
            font-size: 0.9rem;
            color: var(--text-secondary);
            text-transform: uppercase;
        }}

        /* Context Tooltip & Highlight */
        .ctx-wrapper {{ position: relative; cursor: help; border-bottom: 1px dotted var(--text-secondary); display: inline-block; width: 100%; }}
        .ctx-tooltip {{
            visibility: hidden;
            width: 350px;
            background-color: var(--card-bg);
            color: var(--text-primary);
            text-align: left;
            border-radius: 8px;
            padding: 12px;
            position: absolute;
            z-index: 200;
            bottom: auto; /* Changed from bottom: 100% to allow flexible positioning */
            top: 100%; /* Default to below */
            left: 50%;
            transform: translateX(-50%) translateY(10px);
            box-shadow: var(--shadow-lg);
            border: 1px solid var(--border-color);
            opacity: 0;
            transition: opacity 0.2s, transform 0.2s;
            font-style: normal;
            font-size: 0.95rem;
            line-height: 1.5;
            white-space: normal;
            pointer-events: none;
        }}

        /* Show tooltip on hover */
        .ctx-wrapper:hover .ctx-tooltip {{
            visibility: visible;
            opacity: 1;
            transform: translateX(-50%) translateY(5px);
        }}

        /* Adjust tooltip if it's the first row/too close to top */
        tr:first-child .ctx-tooltip, tr:nth-child(2) .ctx-tooltip {{
            bottom: auto;
            top: 100%;
            transform: translateX(-50%) translateY(10px);
        }}

        tr:first-child .ctx-wrapper:hover .ctx-tooltip, tr:nth-child(2) .ctx-wrapper:hover .ctx-tooltip {{
            transform: translateX(-50%) translateY(5px);
        }}

        /* Tooltip Arrow (Top) */
        .ctx-tooltip::after {{
            content: "";
            position: absolute;
            bottom: 100%;
            left: 50%;
            margin-left: -6px;
            border-width: 6px;
            border-style: solid;
            border-color: transparent transparent var(--card-bg) transparent;
        }}
        .ctx-tooltip::before {{
            content: "";
            position: absolute;
            bottom: 100%;
            left: 50%;
            margin-left: -7px;
            border-width: 7px;
            border-style: solid;
            border-color: transparent transparent var(--border-color) transparent;
            z-index: -1;
        }}

        mark.highlight {{
            background-color: rgba(255, 215, 0, 0.3);
            color: inherit;
            padding: 0 2px;
            border-radius: 2px;
            border-bottom: 2px solid #ffd700;
        }}
        [data-theme="dark"] mark.highlight {{ 
            background-color: rgba(255, 215, 0, 0.15); 
            color: #ffd700;
        }}

        /* Term Tooltip for Image */
        .term-wrapper {{ position: relative; cursor: help; display: inline-block; }}
        .term-tooltip {{
            visibility: hidden;
            width: 200px;
            background-color: var(--card-bg);
            color: var(--text-primary);
            text-align: center;
            border-radius: 8px;
            padding: 8px;
            position: absolute;
            z-index: 300;
            bottom: 100%;
            left: 50%;
            transform: translateX(-50%) translateY(-10px);
            box-shadow: var(--shadow-lg);
            border: 1px solid var(--border-color);
            opacity: 0;
            transition: opacity 0.2s, transform 0.2s;
            pointer-events: none;
        }}
        .term-wrapper:hover .term-tooltip {{
            visibility: visible;
            opacity: 1;
            transform: translateX(-50%) translateY(-5px);
        }}
        .term-tooltip img {{
            max-width: 100%;
            border-radius: 4px;
            display: block;
        }}

        /* Adjust term tooltip if it's the first row/too close to top */
        tr:first-child .term-tooltip, tr:nth-child(2) .term-tooltip {{
            bottom: auto;
            top: 100%;
            transform: translateX(-50%) translateY(10px);
        }}

        tr:first-child .term-wrapper:hover .term-tooltip, tr:nth-child(2) .term-wrapper:hover .term-tooltip {{
            transform: translateX(-50%) translateY(5px);
        }}

        .action-btn {{ 
            background: none; 
            border: none; 
            cursor: pointer; 
            font-size: 1.1rem; 
            margin: 0 0.25rem; 
            padding: 0.4rem; 
            border-radius: 4px; 
            color: var(--text-secondary);
            transition: all 0.2s; 
        }}

        .action-btn:hover {{ 
            background-color: var(--bg-color); 
            color: var(--text-primary);
            transform: scale(1.1);
        }}

        .edit-btn:hover {{ color: #3b82f6; background-color: #eff6ff; }}
        .delete-btn:hover {{ color: #ef4444; background-color: #fef2f2; }}

        /* Modal */
        .modal {{ 
            display: none; 
            position: fixed; 
            z-index: 1000; 
            left: 0; 
            top: 0; 
            width: 100%; 
            height: 100%; 
            overflow: auto; 
            background-color: rgba(0,0,0,0.4); 
            backdrop-filter: blur(4px); 
            animation: fadeIn 0.2s ease-out;
        }}

        @keyframes fadeIn {{ from {{ opacity: 0; }} to {{ opacity: 1; }} }}

        .modal-content {{ 
            background-color: var(--card-bg); 
            margin: 5% auto; 
            padding: 0; 
            border: 1px solid var(--border-color); 
            width: 90%; 
            max-width: 600px; 
            border-radius: var(--radius-lg); 
            box-shadow: var(--shadow-lg); 
            color: var(--text-primary); 
            transform: translateY(20px);
            animation: slideUp 0.3s ease-out forwards;
        }}

        @keyframes slideUp {{ to {{ transform: translateY(0); }} }}

        .modal-header {{ 
            padding: 1.5rem 2rem; 
            border-bottom: 1px solid var(--border-color); 
            display: flex; 
            justify-content: space-between; 
            align-items: center; 
        }}

        .modal-header h2 {{ margin: 0; font-size: 1.5rem; font-weight: 700; }}

        .close {{ 
            color: var(--text-secondary); 
            font-size: 24px; 
            cursor: pointer; 
            padding: 0.5rem;
            border-radius: 50%;
            transition: background 0.2s;
        }}

        .close:hover {{ background-color: var(--hover-bg); }}

        .modal-body {{ padding: 2rem; max-height: 70vh; overflow-y: auto; }}

        .form-group {{ margin-bottom: 1.5rem; }}
        .form-group label {{ display: block; margin-bottom: 0.5rem; font-weight: 600; color: var(--text-secondary); font-size: 0.9rem; text-transform: uppercase; letter-spacing: 0.05em; }}
        .form-group input, .form-group textarea {{ 
            width: 100%; 
            padding: 0.8rem; 
            border: 1px solid var(--border-color); 
            border-radius: var(--radius-md); 
            font-size: 1rem; 
            background: var(--bg-color); 
            color: var(--text-primary); 
            transition: border-color 0.2s;
            font-family: inherit;
        }}

        .form-group input:focus, .form-group textarea:focus {{
            outline: none;
            border-color: var(--accent-color);
            box-shadow: 0 0 0 3px rgba(99, 102, 241, 0.1);
        }}

        .form-group textarea {{ min-height: 100px; resize: vertical; }}

        .modal-footer {{ 
            padding: 1.5rem 2rem; 
            border-top: 1px solid var(--border-color); 
            text-align: right; 
            display: flex; 
            gap: 1rem; 
            justify-content: flex-end; 
            background-color: var(--bg-color);
            border-bottom-left-radius: var(--radius-lg);
            border-bottom-right-radius: var(--radius-lg);
        }}

        /* Logo Upload Overlay */
        .logo-overlay {{
            position: absolute;
            top: 0; left: 0; right: 0; bottom: 0;
            background: rgba(0,0,0,0.5);
            display: flex;
            align-items: center;
            justify-content: center;
            opacity: 0;
            transition: opacity 0.2s;
            color: white;
            font-size: 0.8rem;
            font-weight: 600;
        }}
        .logo-container:hover .logo-overlay {{ opacity: 1; }}

        /* Read-only overrides */
        body.readonly .col-actions, body.readonly .controls .edit-only {{ display: none !important; }}
        body.readonly .editable-text {{ border: none; cursor: default; pointer-events: none; }}
        body.readonly .logo-container {{ cursor: default; }}
        body.readonly .logo-overlay {{ display: none; }}

        @media (max-width: 768px) {{
            h1 {{ font-size: 2rem; }}
            .controls {{ flex-direction: column; align-items: stretch; }}
            .search-box-wrapper {{ width: 100%; }}
            .col-def, .col-ctx, .col-id {{ display: none; }} 
            .col-term, .col-trans {{ width: 35%; }}
        }}
    </style>
</head>
<body data-theme="default" class="{'readonly' if readonly else ''}">
    <header>
        <div class="header-content">
            <div class="logo-container" onclick="!document.body.classList.contains('readonly') && document.getElementById('logo-upload').click()">
                <img src="{logo_url if logo_url else 'https://cdn-icons-png.flaticon.com/512/201/201614.png'}" id="header-logo" class="logo-img" alt="Logo">
                <div class="logo-overlay">CHANGE LOGO</div>
            </div>
            <input type="file" id="logo-upload" style="display: none;" accept="image/*" onchange="updateLogo(this)">

            <h1 contenteditable="{str(not readonly).lower()}" id="editable-title" class="editable-text">{title}</h1>
            <p contenteditable="{str(not readonly).lower()}" id="editable-subtitle" class="subtitle editable-text">{subtitle}</p>

            <div class="meta">
                <span>Created by</span>
                <span contenteditable="{str(not readonly).lower()}" id="editable-author" class="editable-text">{author}</span>
            </div>
        </div>
    </header>

    <div class="container">
        <div class="controls">
            <div class="search-box-wrapper">
                <span class="search-icon">🔍</span>
                <input type="text" id="search-input" class="search-box" placeholder="Search terms, translations...">
            </div>

            <select id="theme-selector" onchange="changeTheme(this.value)">
                <option value="default">🎨 Theme: Modern Purple</option>
                <option value="dark">🌙 Theme: Dark Night</option>
                <option value="ocean">🌊 Theme: Ocean Breeze</option>
                <option value="sunset">🌅 Theme: Sunset Glow</option>
            </select>

            <button class="btn btn-primary edit-only" onclick="openAddModal()">
                <span>+</span> New Term
            </button>
            <button class="btn btn-secondary edit-only" onclick="exportHTML()">
                <span>💾</span> Save Changes
            </button>
            <button class="btn btn-secondary edit-only" onclick="exportReadOnly()">
                <span>🔒</span> Save as Read-Only
            </button>
            <button class="btn btn-secondary edit-only" onclick="document.getElementById('file-input').click()">
                <span>📂</span> Import
            </button>
            <input type="file" id="file-input" accept=".json" style="display: none;" onchange="importJSON(this)">
        </div>

        <div class="table-wrapper">
            <div class="table-container">
                <table>
                    <thead>
                        <tr>
                            <th class="col-id">ID</th>
                            <th class="col-term">Term</th>
                            <th class="col-trans">Translation</th>
                            <th class="col-def">Definition</th>
                            <th class="col-ctx">Context</th>
                            <th class="col-actions edit-only" style="text-align:center;">Actions</th>
                        </tr>
                    </thead>
                    <tbody id="glossary-body">
                        <!-- Rows injected here -->
                    </tbody>
                </table>
            </div>
        </div>

        <div id="no-results" style="text-align: center; padding: 4rem; color: var(--text-secondary); display: none;">
            <div style="font-size: 3rem; margin-bottom: 1rem;">😕</div>
            <p>No matching terms found.</p>
        </div>
    </div>

    <!-- Edit/Add Modal -->
    <div id="edit-modal" class="modal">
        <div class="modal-content">
            <div class="modal-header">
                <h2 id="modal-title">Edit Term</h2>
                <span class="close" onclick="closeModal()">&times;</span>
            </div>
            <div class="modal-body">
                <input type="hidden" id="edit-index">
                <div class="form-group">
                    <label>Term</label>
                    <input type="text" id="edit-term" placeholder="Enter term...">
                </div>
                <div class="form-group">
                    <label>Translation</label>
                    <input type="text" id="edit-translation" placeholder="Enter translation...">
                </div>
                <div class="form-group">
                    <label>Image URL</label>
                    <input type="text" id="edit-image" placeholder="https://example.com/image.jpg">
                </div>
                <div class="form-group">
                    <label>Definition</label>
                    <textarea id="edit-definition" placeholder="Enter definition (optional)..."></textarea>
                </div>
                <div class="form-group">
                    <label>Context</label>
                    <textarea id="edit-context" placeholder="Enter context sentence (optional)..."></textarea>
                </div>
            </div>
            <div class="modal-footer">
                <button class="btn btn-secondary" onclick="closeModal()">Cancel</button>
                <button class="btn btn-primary" onclick="saveTerm()">Save Changes</button>
            </div>
        </div>
    </div>

    <!-- Image View Modal -->
    <div id="img-modal" class="modal" onclick="closeImgModal()">
        <span class="close" style="position: absolute; top: 20px; right: 30px; color: white; z-index: 1001;">&times;</span>
        <img class="modal-content" id="img-view" style="margin: auto; display: block; width: 80%; max-width: 700px; background: transparent; box-shadow: none; border: none;">
    </div>

    <!-- Data Script Block - ID is crucial for export -->
    <script id="glossary-data-script">
        window.glossaryData = {json_data};
    </script>

    <script id="app-logic">
        // Initialize state
        let currentData = window.glossaryData || [];
        const tableBody = document.getElementById('glossary-body');
        const searchInput = document.getElementById('search-input');
        const modal = document.getElementById('edit-modal');
        const imgModal = document.getElementById('img-modal');
        const noResults = document.getElementById('no-results');

        // Helpers
        function escapeHtml(text) {{
            if (!text) return "";
            return text
                .replace(/&/g, "&amp;")
                .replace(/</g, "&lt;")
                .replace(/>/g, "&gt;")
                .replace(/"/g, "&quot;")
                .replace(/'/g, "&#039;");
        }}

        function highlightTerm(text, term) {{
            if (!text || !term) return escapeHtml(text);
            const lowerText = text.toLowerCase();
            const lowerTerm = term.toLowerCase();
            let result = "";
            let i = 0;
            let index = lowerText.indexOf(lowerTerm);

            while (index !== -1) {{
                result += escapeHtml(text.substring(i, index));
                result += '<mark class="highlight">' + escapeHtml(text.substring(index, index + term.length)) + '</mark>';
                i = index + term.length;
                index = lowerText.indexOf(lowerTerm, i);
            }}
            result += escapeHtml(text.substring(i));
            return result;
        }}

        // Render Table
        function renderTable(data) {{
            tableBody.innerHTML = '';
            if (data.length === 0) {{
                noResults.style.display = 'block';
                return;
            }}
            noResults.style.display = 'none';

            data.forEach((item, index) => {{
                // Find original index in main array to handle filtering correctly
                const originalIndex = currentData.indexOf(item); 

                const row = document.createElement('tr');
                const termHighlight = highlightTerm(item.Context || '', item.Term);

                // Image tooltip logic
                let termDisplay = escapeHtml(item.Term);
                if (item['Image URL']) {{
                    termDisplay = `
                        <div class="term-wrapper">
                            ${{termDisplay}}
                            <div class="term-tooltip">
                                <img src="${{item['Image URL']}}" alt="${{escapeHtml(item.Term)}}">
                            </div>
                        </div>
                    `;
                }}

                row.innerHTML = `
                    <td class="col-id">${{item.ID || index + 1}}</td>
                    <td class="col-term">${{termDisplay}}</td>
                    <td class="col-trans">${{escapeHtml(item.Translation)}}</td>
                    <td class="col-def">${{escapeHtml(item.Definition || '')}}</td>
                    <td class="col-ctx">
                        <div class="ctx-wrapper">
                            <span class="ctx-short">${{escapeHtml((item.Context || '').substring(0, 60))}}${{item.Context && item.Context.length > 60 ? '...' : ''}}</span>
                            <div class="ctx-tooltip">
                                ${{termHighlight}}
                            </div>
                        </div>
                    </td>
                    <td class="col-actions edit-only">
                        <button class="action-btn edit-btn" onclick="openEditModal(${{originalIndex}})" title="Edit">✎</button>
                        <button class="action-btn delete-btn" onclick="deleteTerm(${{originalIndex}})" title="Delete">🗑</button>
                    </td>
                `;
                tableBody.appendChild(row);
            }});
        }}

        // Search
        searchInput.addEventListener('input', (e) => {{
            const query = e.target.value.toLowerCase();
            const filtered = currentData.filter(item => 
                (item.Term && item.Term.toLowerCase().includes(query)) ||
                (item.Translation && item.Translation.toLowerCase().includes(query)) ||
                (item.Definition && item.Definition.toLowerCase().includes(query))
            );
            renderTable(filtered);
        }});

        // Add/Edit Operations
        function openAddModal() {{
            document.getElementById('modal-title').textContent = "Add New Term";
            document.getElementById('edit-index').value = "-1"; // -1 for new
            document.getElementById('edit-term').value = "";
            document.getElementById('edit-translation').value = "";
            document.getElementById('edit-image').value = "";
            document.getElementById('edit-definition').value = "";
            document.getElementById('edit-context').value = "";
            modal.style.display = 'block';
        }}

        function openEditModal(index) {{
            const item = currentData[index];
            document.getElementById('modal-title').textContent = "Edit Term";
            document.getElementById('edit-index').value = index;
            document.getElementById('edit-term').value = item.Term;
            document.getElementById('edit-translation').value = item.Translation;
            document.getElementById('edit-image').value = item['Image URL'] || "";
            document.getElementById('edit-definition').value = item.Definition;
            document.getElementById('edit-context').value = item.Context;
            modal.style.display = 'block';
        }}

        function saveTerm() {{
            const index = parseInt(document.getElementById('edit-index').value);
            const term = document.getElementById('edit-term').value;
            const translation = document.getElementById('edit-translation').value;
            const image = document.getElementById('edit-image').value;
            const definition = document.getElementById('edit-definition').value;
            const context = document.getElementById('edit-context').value;

            if (!term) {{ alert("Term is required!"); return; }}

            // Preserve ID if editing
            let id = "";
            if (index !== -1) {{
                id = currentData[index].ID;
            }}

            const newItem = {{ ID: id, Term: term, Translation: translation, Definition: definition, Context: context, "Image URL": image }};

            if (index === -1) {{
                currentData.push(newItem);
            }} else {{
                currentData[index] = newItem;
            }}

            closeModal();
            // Re-run search if active
            searchInput.dispatchEvent(new Event('input'));
        }}

        function deleteTerm(index) {{
            if (confirm("Are you sure you want to delete this term?")) {{
                currentData.splice(index, 1);
                searchInput.dispatchEvent(new Event('input'));
            }}
        }}

        function closeModal() {{
            modal.style.display = 'none';
        }}

        // Image Modal
        function viewImage(url) {{
            document.getElementById('img-view').src = url;
            imgModal.style.display = 'block';
        }}

        function closeImgModal() {{
            imgModal.style.display = 'none';
        }}

        // Theme Management
        function changeTheme(themeName) {{
            document.body.setAttribute('data-theme', themeName);
        }}

        // Logo Management
        function updateLogo(input) {{
            const file = input.files[0];
            if (file) {{
                const reader = new FileReader();
                reader.onload = function(e) {{
                    document.getElementById('header-logo').src = e.target.result;
                }};
                reader.readAsDataURL(file);
            }}
        }}

        // Import/Export
        function exportHTML() {{
            // 1. Get current document HTML
            const docClone = document.documentElement.cloneNode(true);

            // 2. Persist editable header fields
            docClone.querySelector('#editable-title').setAttribute('value', document.getElementById('editable-title').innerText);
            docClone.querySelector('#editable-subtitle').setAttribute('value', document.getElementById('editable-subtitle').innerText);
            docClone.querySelector('#editable-author').setAttribute('value', document.getElementById('editable-author').innerText);

            // 3. Persist logo
            const currentLogo = document.getElementById('header-logo').src;
            docClone.querySelector('#header-logo').src = currentLogo;

            // 4. Update the data script content in the clone
            const dataScript = docClone.querySelector('#glossary-data-script');
            if (dataScript) {{
                dataScript.textContent = `window.glossaryData = ${{JSON.stringify(currentData, null, 2)}};`;
            }}

            // 5. Serialize and download
            const htmlContent = "<!DOCTYPE html>\\n" + docClone.outerHTML;
            const blob = new Blob([htmlContent], {{type: 'text/html'}});
            const url = URL.createObjectURL(blob);
            const a = document.createElement('a');
            a.href = url;
            a.download = document.getElementById('editable-title').innerText.trim() + "_updated.html";
            document.body.appendChild(a);
            a.click();
            document.body.removeChild(a);
            URL.revokeObjectURL(url);
        }}

        function exportReadOnly() {{
            // 1. Get current document HTML
            const docClone = document.documentElement.cloneNode(true);

            // 2. Persist editable header fields
            docClone.querySelector('#editable-title').innerText = document.getElementById('editable-title').innerText;
            docClone.querySelector('#editable-subtitle').innerText = document.getElementById('editable-subtitle').innerText;
            docClone.querySelector('#editable-author').innerText = document.getElementById('editable-author').innerText;

            // 3. Persist logo
            const currentLogo = document.getElementById('header-logo').src;
            docClone.querySelector('#header-logo').src = currentLogo;

            // 4. Update the data script content in the clone
            const dataScript = docClone.querySelector('#glossary-data-script');
            if (dataScript) {{
                dataScript.textContent = `window.glossaryData = ${{JSON.stringify(currentData, null, 2)}};`;
            }}

            // 5. Make Read-Only
            docClone.querySelector('body').classList.add('readonly');
            // Remove edit-only elements to clean up DOM
            const editOnlyElements = docClone.querySelectorAll('.edit-only');
            editOnlyElements.forEach(el => el.remove());

            // 6. Serialize and download
            const htmlContent = "<!DOCTYPE html>\\n" + docClone.outerHTML;
            const blob = new Blob([htmlContent], {{type: 'text/html'}});
            const url = URL.createObjectURL(blob);
            const a = document.createElement('a');
            a.href = url;
            a.download = document.getElementById('editable-title').innerText.trim() + "_readonly.html";
            document.body.appendChild(a);
            a.click();
            document.body.removeChild(a);
            URL.revokeObjectURL(url);
        }}


        function importJSON(input) {{
            const file = input.files[0];
            if (!file) return;

            const reader = new FileReader();
            reader.onload = function(e) {{
                try {{
                    const imported = JSON.parse(e.target.result);
                    if (Array.isArray(imported)) {{
                        currentData = imported;
                        window.glossaryData = imported; // Update global ref
                        searchInput.value = ''; // Clear search
                        renderTable(currentData);
                        alert("Import successful! " + imported.length + " terms loaded.");
                    }} else {{
                        alert("Invalid JSON format. Expected an array of objects.");
                    }}
                }} catch (err) {{
                    alert("Error parsing JSON: " + err.message);
                }}
            }};
            reader.readAsText(file);
            input.value = ''; // Reset input
        }}

        // Initial Render
        renderTable(currentData);

        // Window click to close modal
        window.onclick = function(event) {{
            if (event.target == modal) {{
                closeModal();
            }}
        }}
    </script>
</body>
</html>"""

    filename = f"glossary_publish_{glossary_name}_{int(time.time())}.html"
    with open(filename, "w", encoding="utf-8") as f:
        f.write(html_content)

    return filename


def import_csv_to_db(file_obj, glossary_name="Main"):
    """Import a CSV file into the database."""
    if file_obj is None:
        return "No file selected."

    try:
        try:
            df = pd.read_csv(file_obj.name, encoding='utf-8-sig')
        except UnicodeDecodeError:
            df = pd.read_csv(file_obj.name, encoding='utf-8')

        required_cols = ["Term", "Translation"]
        missing = [col for col in required_cols if col not in df.columns]
        if missing:
            return f"Error: The CSV is missing required columns: {', '.join(missing)}"

        optionals = ["Definition", "Context", "Source Lang", "Target Lang"]
        for col in optionals:
            if col not in df.columns:
                df[col] = ""

        conn = sqlite3.connect(DB_FILE)
        cursor = conn.cursor()
        glossary_id = get_glossary_id(glossary_name)
        cursor.execute("SELECT COALESCE(MAX(local_id), 0) FROM glossary WHERE glossary_id = ?", (glossary_id,))
        next_local_id = int(cursor.fetchone()[0] or 0) + 1
        count = 0
        for _, row in df.iterrows():
            s_lang = row["Source Lang"] if pd.notna(row["Source Lang"]) and str(
                row["Source Lang"]).strip() else "English"
            t_lang = row["Target Lang"] if pd.notna(row["Target Lang"]) and str(
                row["Target Lang"]).strip() else "Chinese"

            cursor.execute('''
                           INSERT INTO glossary (glossary_id, local_id, term, translation, definition, context, source_lang, target_lang)
                           VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                           ''', (glossary_id, next_local_id, row['Term'], row['Translation'], row['Definition'], row['Context'], s_lang, t_lang))
            next_local_id += 1
            count += 1

        conn.commit()
        conn.close()
        return f"✅ Successfully imported {count} terms to '{glossary_name}'!"

    except Exception as e:
        return f"Import failed: {str(e)}"


# --- Term Formatting ---
def apply_formatting(df):
    """Apply formatting rules to the DataFrame."""
    if df is None or df.empty: return df

    settings = CONFIG.get("format_settings", {})
    cap_source = settings.get("capitalize_source", False)
    cap_target = settings.get("capitalize_target", False)

    try:
        if cap_source and "Term" in df.columns:
            df["Term"] = df["Term"].apply(lambda x: x[0].upper() + x[1:] if x and isinstance(x, str) else x)
        if cap_target and "Translation" in df.columns:
            df["Translation"] = df["Translation"].apply(
                lambda x: x[0].upper() + x[1:] if x and isinstance(x, str) else x)
    except Exception as e:
        logger.error(f"Formatting error: {e}")

    return df


def save_format_settings(cap_source, cap_target):
    CONFIG["format_settings"] = {
        "capitalize_source": cap_source,
        "capitalize_target": cap_target
    }
    save_config(CONFIG)
    return "Format settings saved."


# --- API Key Management ---
def update_api_key(provider, key_value):
    if not provider or not key_value:
        return "Both the Provider and the Key are required."

    save_setting(f"api_key_{provider}", key_value)
    return f"The Key for {provider} has been updated."


def delete_api_key(provider):
    if not provider:
        return "The Provider is required."

    conn = sqlite3.connect(DB_FILE)
    try:
        cursor = conn.cursor()
        cursor.execute("DELETE FROM settings WHERE key = ?", (f"api_key_{provider}",))
        conn.commit()
        return f"The Key for {provider} has been deleted."
    except Exception as e:
        return f"Error: {e}"
    finally:
        conn.close()


# --- Bilingual Extraction ---
def extract_bilingual_terms(source_text, target_text, api_provider, api_key, model_name, source_lang, target_lang,
                            custom_prompt, include_def=True, include_context=True, max_workers=5,
                            progress=gr.Progress(), cap_source=False, cap_target=False, extraction_type="Bilingual"):
    """Extract terms from parallel texts."""
    if not source_text.strip() or not target_text.strip():
        yield None, "Please provide both the source and the target texts.", "", ""
        return

    # Create a combined prompt
    combined_text = f"---SOURCE ({source_lang})---\n{source_text}\n\n---TARGET ({target_lang})---\n{target_text}"

    # Modify prompt to instruct alignment
    bilingual_instruction = "\n\nIMPORTANT: The user has provided parallel texts. Extract terms from the Source Text and find their corresponding translations in the Target Text. Ensure the translation matches the context in the provided Target Text."

    full_prompt = custom_prompt + bilingual_instruction

    # Call existing extraction logic
    # Since extract_terms is now a generator, we must iterate and yield
    generator = extract_terms(combined_text, api_provider, api_key, model_name, source_lang, target_lang, full_prompt,
                              include_def, include_context, max_workers, progress, extraction_type=extraction_type,
                              cap_source=cap_source, cap_target=cap_target)

    for result in generator:
        yield result


# --- TTS Function ---
def generate_tts_audio(text, lang_name):
    """Generate TTS audio using gTTS."""
    if not text or not text.strip():
        return None

    lang_map = {
        "English": "en",
        "Chinese": "zh-cn",
        "French": "fr",
        "Spanish": "es",
        "German": "de",
        "Japanese": "ja"
    }
    lang_code = lang_map.get(lang_name, "en")

    try:
        tts = gTTS(text=text, lang=lang_code)
        f = tempfile.NamedTemporaryFile(delete=False, suffix=".mp3")
        f.close()
        tts.save(f.name)
        return f.name
    except Exception as e:
        logger.error(f"TTS Error: {e}")
        return None


def clear_logs():
    """Clears the log buffer."""
    global log_stream
    log_stream.truncate(0)
    log_stream.seek(0)
    return ""


def generate_ai_template(api_provider, api_key, model_name, template_name, description, template_type="Standard"):
    """Generate a new extraction template using AI."""
    if not api_key:
        return "Please provide an API Key in the settings first."

    base_url = "https://api.deepseek.com"
    model = "deepseek-chat"

    if api_provider == "Mistral":
        base_url = "https://api.mistral.ai/v1"
        model = model_name if model_name else "mistral-tiny"
    elif api_provider == "OpenRouter":
        base_url = "https://openrouter.ai/api/v1"
        model = model_name if model_name else "openai/gpt-3.5-turbo"
    else:
        base_url = "https://api.deepseek.com"
        model = model_name if model_name else "deepseek-chat"

    client = OpenAI(api_key=api_key, base_url=base_url)

    if template_type == "Bilingual":
        system_prompt = """You are an expert prompt engineer for bilingual terminology extraction and alignment. 
    Your task is to create a system prompt for an LLM that extracts terms from a Source Text and identifies their translations in a provided Target Text, based on the user's description.

    CRITICAL REQUIREMENT:
    The prompt you generate MUST strictly adhere to the following structure and instructions. Do not deviate from this format.

    Required Prompt Structure:
    1. Role Definition: "You are a professional bilingual terminology alignment expert..."
    2. Task Description: Extract terms from Source Text and find translations in Target Text.
    3. Constraints:
       - Extract ONLY words or short phrases (nouns/noun phrases).
       - Source Language: {source_lang}
       - Target Language: {target_lang}
       - Ensure the translation matches the context in the Target Text.
       - If there is no direct equivalent, omit the term.
    4. Output Format:
       - Return a strictly valid JSON array of objects.
       - Structure:
         [
           {
             "Term": "extracted term",
             "Translation": "aligned translation",
             "Definition": "brief explanation (optional)",
             "Context": "The full sentence containing the term from source text"
           }
         ]

    Return ONLY the generated prompt text, no markdown code blocks."""
    else:
        system_prompt = """You are an expert prompt engineer for terminology extraction. 
    Your task is to create a system prompt for an LLM that extracts terms based on the user's description.

    CRITICAL REQUIREMENT:
    The prompt you generate MUST strictly adhere to the following structure and instructions. Do not deviate from this format.

    Required Prompt Structure:
    1. Role Definition: "You are a professional terminology extraction expert..."
    2. Task Description: Extract specific technical terms or domain-specific phrases.
    3. Constraints:
       - Extract ONLY words or short phrases (nouns/noun phrases).
       - Source Language: {source_lang}
       - Target Language: {target_lang}
       - For each term, identify the specific sentence where it appears (Context).
    4. Output Format:
       - Return a strictly valid JSON array of objects.
       - Structure:
         [
           {
             "Term": "extracted term",
             "Translation": "translation in target language",
             "Definition": "brief explanation",
             "Context": "The full sentence containing the term from source text"
           }
         ]

    Return ONLY the generated prompt text, no markdown code blocks."""

    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user",
                 "content": f"Create a {template_type} extraction prompt for: {description}. Target audience: {template_name}."}
            ]
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        return f"Error generating template: {e}"


# --- Summary Image Generation ---
def generate_summary_image(source_text, df, thinking_process, source_lang, target_lang, api_provider, model_name,
                           target_text=None, settings=None):
    """Generate an image summary of the extraction with an advanced design."""

    # 1. Set up the Image
    width = 1200
    # Estimate height based on content
    # Header: 150px
    # Settings: 100px
    # Source/Target Text: ~250px
    # Table Header: 50px
    # Terms: 50px per term * 10 = 500px
    # Thinking: ~200px
    # Footer: 50px
    height = 1400

    # Dark Mode Theme
    color_bg = "#1e1e1e"
    color_card_bg = "#2d2d2d"
    color_title = "#00e5ff"  # Cyan
    color_header = "#3498db"  # Blue
    color_text = "#ecf0f1"  # Light Gray
    color_subtext = "#bdc3c7"
    color_border = "#444444"
    color_accent = "#9b59b6"  # Purple

    img = Image.new('RGB', (width, height), color=color_bg)
    draw = ImageDraw.Draw(img)

    # Fonts (Load default if custom not found)
    try:
        # Try to load Microsoft YaHei for Chinese support
        font_path = "C:/Windows/Fonts/msyh.ttc"
        if not os.path.exists(font_path):
            font_path = "arial.ttf"  # Fallback

        font_title = ImageFont.truetype(font_path, 40)
        font_header = ImageFont.truetype(font_path, 24)
        font_text = ImageFont.truetype(font_path, 18)
        font_small = ImageFont.truetype(font_path, 14)
        font_mono = ImageFont.truetype("consola.ttf", 14)  # For thinking
    except:
        # Fallback to default
        font_title = ImageFont.load_default()
        font_header = ImageFont.load_default()
        font_text = ImageFont.load_default()
        font_small = ImageFont.load_default()
        font_mono = ImageFont.load_default()

    # --- Draw Content ---
    y = 40
    margin = 50

    # 1. Title
    draw.text((margin, y), "Extraction Summary", fill=color_title, font=font_title)
    y += 60

    # 2. Metadata
    meta_text = f"Source: {source_lang}  |  Target: {target_lang}  |  Model: {api_provider}/{model_name}  |  Date: {time.strftime('%Y-%m-%d %H:%M')}"
    draw.text((margin, y), meta_text, fill=color_subtext, font=font_small)
    y += 40

    # Separator
    draw.line((margin, y, width - margin, y), fill=color_border, width=2)
    y += 30

    # 3. Settings (New)
    if settings:
        draw.text((margin, y), "⚙️ Extraction Settings", fill=color_header, font=font_header)
        y += 35

        settings_str = " | ".join([f"{k}: {v}" for k, v in settings.items()])
        draw.rectangle((margin, y, width - margin, y + 40), fill=color_card_bg, outline=color_border)
        draw.text((margin + 20, y + 10), settings_str, fill=color_text, font=font_small)
        y += 60

    # 4. Source & Target Text Preview
    # If bilingual, show side-by-side or stacked
    if target_text:
        # Stacked for simplicity and width
        draw.text((margin, y), "📝 Source Text", fill=color_header, font=font_header)
        y += 35

        # Source Box
        source_preview = source_text[:300].replace('\n', ' ') + ("..." if len(source_text) > 300 else "")
        lines = []
        words = source_preview.split()
        current_line = ""
        for word in words:
            test_line = current_line + " " + word if current_line else word
            if len(test_line) * 9 < (width - 2 * margin - 40):
                current_line = test_line
            else:
                lines.append(current_line)
                current_line = word
        if current_line: lines.append(current_line)

        box_height = len(lines) * 25 + 20
        draw.rectangle((margin, y, width - margin, y + box_height), fill=color_card_bg, outline=color_border)
        ty = y + 10
        for line in lines:
            draw.text((margin + 20, ty), line, fill=color_text, font=font_text)
            ty += 25
        y += box_height + 20

        # Target Box
        draw.text((margin, y), "🎯 Target Text", fill=color_header, font=font_header)
        y += 35

        target_preview = target_text[:300].replace('\n', ' ') + ("..." if len(target_text) > 300 else "")
        lines = []
        words = target_preview.split()
        current_line = ""
        for word in words:
            test_line = current_line + " " + word if current_line else word
            if len(test_line) * 9 < (width - 2 * margin - 40):
                current_line = test_line
            else:
                lines.append(current_line)
                current_line = word
        if current_line: lines.append(current_line)

        box_height = len(lines) * 25 + 20
        draw.rectangle((margin, y, width - margin, y + box_height), fill=color_card_bg, outline=color_border)
        ty = y + 10
        for line in lines:
            draw.text((margin + 20, ty), line, fill=color_text, font=font_text)
            ty += 25
        y += box_height + 30

    else:
        # Standard Source Only
        draw.text((margin, y), "📝 Source Text (Preview)", fill=color_header, font=font_header)
        y += 35

        source_preview = source_text[:400].replace('\n', ' ') + ("..." if len(source_text) > 400 else "")
        lines = []
        words = source_preview.split()
        current_line = ""
        for word in words:
            test_line = current_line + " " + word if current_line else word
            if len(test_line) * 9 < (width - 2 * margin - 40):
                current_line = test_line
            else:
                lines.append(current_line)
                current_line = word
        if current_line: lines.append(current_line)

        box_height = len(lines) * 25 + 20
        draw.rectangle((margin, y, width - margin, y + box_height), fill=color_card_bg, outline=color_border)
        ty = y + 10
        for line in lines:
            draw.text((margin + 20, ty), line, fill=color_text, font=font_text)
            ty += 25
        y += box_height + 30

    # 5. Extracted Terms Table
    term_count = len(df) if df is not None else 0
    draw.text((margin, y), f"✅ Extracted Terms ({term_count})", fill="#2ecc71", font=font_header)  # Green
    y += 35

    # Table Header
    col_widths = [250, 250, 550]  # Term, Trans, Context
    headers = ["Term", "Translation", "Context"]
    x = margin
    draw.rectangle((margin, y, width - margin, y + 30), fill="#34495e")  # Dark Header
    for i, h in enumerate(headers):
        draw.text((x + 10, y + 5), h, fill="#ecf0f1", font=font_text)
        x += col_widths[i]
    y += 30

    # Table Rows
    if df is not None and not df.empty:
        for idx, row in df.head(10).iterrows():
            x = margin
            term = str(row.get('Term', ''))[:30]
            trans = str(row.get('Translation', ''))[:30]
            ctx = str(row.get('Context', ''))[:70] + "..."

            # Row bg
            if idx % 2 == 0:
                draw.rectangle((margin, y, width - margin, y + 30), fill="#2c3e50")  # Dark row
            else:
                draw.rectangle((margin, y, width - margin, y + 30), fill="#34495e")  # Slightly lighter dark row

            draw.text((x + 10, y + 5), term, fill="#ecf0f1", font=font_text)
            x += col_widths[0]
            draw.text((x + 10, y + 5), trans, fill="#ecf0f1", font=font_text)
            x += col_widths[1]
            draw.text((x + 10, y + 5), ctx, fill="#95a5a6", font=font_small)

            y += 30

        if len(df) > 10:
            draw.text((width // 2 - 100, y + 10), f"... and {len(df) - 10} more terms ...", fill="#7f8c8d",
                      font=font_small)
            y += 40
    else:
        draw.text((margin + 10, y + 5), "No terms extracted.", fill="#e74c3c", font=font_text)
        y += 30

    y += 30

    # 6. Thinking Process Snippet
    if thinking_process:
        draw.text((margin, y), "🧠 Thinking Process (Snippet)", fill=color_accent, font=font_header)
        y += 35

        thinking_preview = thinking_process[:600].replace('\n', ' ') + "..."
        lines = []
        words = thinking_preview.split()
        current_line = ""
        for word in words:
            test_line = current_line + " " + word if current_line else word
            if len(test_line) * 7 < (width - 2 * margin - 40):
                current_line = test_line
            else:
                lines.append(current_line)
                current_line = word
        if current_line: lines.append(current_line)

        box_height = len(lines) * 20 + 20
        draw.rectangle((margin, y, width - margin, y + box_height), fill="#2c2c54", outline="#474787")

        ty = y + 10
        for line in lines:
            draw.text((margin + 20, ty), line, fill="#a29bfe", font=font_mono)
            ty += 20
        y += box_height + 20

    # Footer
    y = height - 40
    draw.text((width // 2 - 100, y), "Generated by AI Term Extractor", fill="#7f8c8d", font=font_small)

    # Save to temp file
    f = tempfile.NamedTemporaryFile(delete=False, suffix=".jpg")
    f.close()
    img.save(f.name, "JPEG", quality=90)
    return f.name


def generate_summary_html(source_text, df, thinking_process, source_lang, target_lang, api_provider, model_name,
                          target_text=None, settings=None):
    """Generates an HTML summary of the extraction with advanced design."""
    if df is None: df = pd.DataFrame()

    settings_html = ""
    prompt_html = ""

    if settings:
        # Separate Template (Prompt) from other settings for cleaner display
        prompt_content = settings.pop("Prompt Content", "")
        if prompt_content:
            prompt_html = f"<div class='section'><h2>📜 Extraction Prompt</h2><div class='text-box'>{prompt_content}</div></div>"

        settings_items = "".join([f"<span class='setting-tag'>{k}: {v}</span>" for k, v in settings.items()])
        settings_html = f"<div class='section'><h2>⚙️ Extraction Settings</h2><div class='settings-box'>{settings_items}</div></div>"

    source_html = f"<div class='section'><h2>📝 Source Text</h2><div class='text-box'>{source_text}</div></div>"

    target_html = ""
    if target_text:
        target_html = f"<div class='section'><h2>🎯 Target Text</h2><div class='text-box'>{target_text}</div></div>"

    html_content = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <meta charset="UTF-8">
        <title>Extraction Summary</title>
        <style>
            body {{ font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; line-height: 1.6; color: #ecf0f1; background-color: #1e1e1e; max-width: 1200px; margin: 0 auto; padding: 20px; }}
            h1 {{ color: #00e5ff; border-bottom: 2px solid #34495e; padding-bottom: 10px; text-transform: uppercase; letter-spacing: 1px; }}
            h2 {{ color: #3498db; margin-top: 0; }}
            .meta {{ color: #bdc3c7; font-size: 0.9em; margin-bottom: 20px; background: #2d2d2d; padding: 10px; border-radius: 5px; }}
            .section {{ margin-bottom: 30px; background: #2d2d2d; padding: 20px; border-radius: 8px; box-shadow: 0 4px 6px rgba(0,0,0,0.3); border: 1px solid #444; }}
            .text-box {{ background: #34495e; padding: 15px; border-left: 4px solid #3498db; white-space: pre-wrap; color: #ecf0f1; border-radius: 4px; }}
            .settings-box {{ display: flex; flex-wrap: wrap; gap: 10px; }}
            .setting-tag {{ background: #2c3e50; color: #00e5ff; padding: 5px 10px; border-radius: 15px; font-size: 0.9em; border: 1px solid #3498db; }}

            table {{ width: 100%; border-collapse: collapse; margin-top: 10px; color: #ecf0f1; }}
            th, td {{ border: 1px solid #444; padding: 12px; text-align: left; }}
            th {{ background-color: #34495e; color: #00e5ff; text-transform: uppercase; font-size: 0.9em; }}
            tr:nth-child(even) {{ background-color: #2c3e50; }}
            tr:hover {{ background-color: #3e5871; }}

            .thinking {{ background: #2c2c54; padding: 15px; border-left: 4px solid #9b59b6; font-family: 'Consolas', monospace; white-space: pre-wrap; color: #a29bfe; border-radius: 4px; }}

            /* Scrollbar */
            ::-webkit-scrollbar {{ width: 10px; }}
            ::-webkit-scrollbar-track {{ background: #1e1e1e; }}
            ::-webkit-scrollbar-thumb {{ background: #34495e; border-radius: 5px; }}
            ::-webkit-scrollbar-thumb:hover {{ background: #3498db; }}
        </style>
    </head>
    <body>
        <h1>Extraction Summary</h1>
        <div class="meta">
            <strong>Source:</strong> {source_lang} | 
            <strong>Target:</strong> {target_lang} | 
            <strong>Model:</strong> {api_provider}/{model_name} | 
            <strong>Date:</strong> {time.strftime('%Y-%m-%d %H:%M')}
        </div>

        {settings_html}
        {prompt_html}
        {source_html}
        {target_html}

        <div class="section">
            <h2>✅ Extracted Terms ({len(df)})</h2>
            {df.to_html(index=False, classes='table', border=0) if not df.empty else "<p>No terms extracted.</p>"}
        </div>

        <div class="section">
            <h2>🧠 Thinking Process</h2>
            <div class="thinking">{thinking_process}</div>
        </div>
    </body>
    </html>
    """

    f = tempfile.NamedTemporaryFile(delete=False, suffix=".html", mode='w', encoding='utf-8')
    f.write(html_content)
    f.close()
    return f.name


def generate_concise_summary_html(source_text, df, source_lang, target_lang, api_provider, model_name, target_text=None,
                                  settings=None):
    """Generates a concise HTML summary of the extraction."""
    if df is None: df = pd.DataFrame()

    # Truncate texts
    source_preview = source_text[:1000] + ("..." if len(source_text) > 1000 else "")
    target_preview = ""
    if target_text:
        target_preview = target_text[:1000] + ("..." if len(target_text) > 1000 else "")

    settings_html = ""
    prompt_html = ""

    if settings:
        prompt_content = settings.pop("Prompt Content", "")
        if prompt_content:
            prompt_html = f"""
            <details>
                <summary>📜 Extraction Prompt (Click to Expand)</summary>
                <div class='text-box'>{prompt_content}</div>
            </details>
            """

        settings_items = "".join([f"<span class='setting-tag'>{k}: {v}</span>" for k, v in settings.items()])
        settings_html = f"""
        <details open>
            <summary>⚙️ Extraction Settings</summary>
            <div class='settings-box'>{settings_items}</div>
        </details>
        """

    source_html = f"""
    <details>
        <summary>📝 Source Text Preview</summary>
        <div class='text-box'>{source_preview}</div>
    </details>
    """

    target_html = ""
    if target_preview:
        target_html = f"""
        <details>
            <summary>🎯 Target Text Preview</summary>
            <div class='text-box'>{target_preview}</div>
        </details>
        """

    html_content = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <meta charset="UTF-8">
        <title>Concise Extraction Summary</title>
        <style>
            body {{ font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; line-height: 1.6; color: #ecf0f1; background-color: #121212; max-width: 1000px; margin: 0 auto; padding: 20px; }}
            h1 {{ color: #00e5ff; border-bottom: 2px solid #333; padding-bottom: 10px; text-transform: uppercase; letter-spacing: 1.5px; font-size: 1.8em; text-align: center; margin-bottom: 30px; }}

            /* Meta Card */
            .meta {{ color: #bdc3c7; font-size: 0.9em; margin-bottom: 30px; background: #1e1e1e; padding: 15px; border-radius: 8px; border-left: 5px solid #00e5ff; display: flex; justify-content: space-between; flex-wrap: wrap; }}
            .meta div {{ margin: 5px 10px; }}

            /* Details & Summary */
            details {{ background: #1e1e1e; margin-bottom: 15px; border-radius: 8px; overflow: hidden; border: 1px solid #333; transition: all 0.3s ease; }}
            details:hover {{ border-color: #444; box-shadow: 0 4px 8px rgba(0,0,0,0.3); }}
            summary {{ padding: 15px; cursor: pointer; font-weight: bold; color: #3498db; list-style: none; user-select: none; background: #252525; transition: background 0.2s; }}
            summary:hover {{ background: #2d2d2d; color: #00e5ff; }}
            summary::after {{ content: '+'; float: right; font-weight: bold; }}
            details[open] summary::after {{ content: '-'; }}
            details[open] summary {{ border-bottom: 1px solid #333; }}

            .text-box {{ padding: 15px; white-space: pre-wrap; color: #ccc; font-size: 0.95em; background: #1a1a1a; }}
            .settings-box {{ padding: 15px; display: flex; flex-wrap: wrap; gap: 10px; }}
            .setting-tag {{ background: #2c3e50; color: #00e5ff; padding: 5px 12px; border-radius: 20px; font-size: 0.85em; border: 1px solid #3498db; box-shadow: 0 2px 4px rgba(0,0,0,0.2); }}

            /* Table */
            .table-container {{ background: #1e1e1e; padding: 20px; border-radius: 8px; border: 1px solid #333; margin-top: 30px; }}
            h2.table-title {{ color: #2ecc71; margin-top: 0; border-bottom: 1px solid #333; padding-bottom: 15px; margin-bottom: 20px; font-size: 1.4em; }}

            table {{ width: 100%; border-collapse: collapse; color: #ecf0f1; font-size: 0.95em; }}
            th, td {{ border-bottom: 1px solid #333; padding: 12px 15px; text-align: left; }}
            th {{ background-color: #252525; color: #3498db; text-transform: uppercase; font-size: 0.85em; letter-spacing: 0.5px; font-weight: 600; }}
            tr:nth-child(even) {{ background-color: #1a1a1a; }}
            tr:hover {{ background-color: #2d2d2d; transition: background 0.2s; }}

            /* Scrollbar */
            ::-webkit-scrollbar {{ width: 8px; }}
            ::-webkit-scrollbar-track {{ background: #121212; }}
            ::-webkit-scrollbar-thumb {{ background: #333; border-radius: 4px; }}
            ::-webkit-scrollbar-thumb:hover {{ background: #444; }}
        </style>
    </head>
    <body>
        <h1>Concise Extraction Summary</h1>
        <div class="meta">
            <div><strong>Source:</strong> {source_lang}</div>
            <div><strong>Target:</strong> {target_lang}</div>
            <div><strong>Model:</strong> {api_provider}/{model_name}</div>
            <div><strong>Date:</strong> {time.strftime('%Y-%m-%d %H:%M')}</div>
        </div>

        {settings_html}
        {prompt_html}
        {source_html}
        {target_html}

        <div class="table-container">
            <h2 class="table-title">✅ Extracted Terms ({len(df)})</h2>
            {df.to_html(index=False, classes='table', border=0) if not df.empty else "<p>No terms extracted.</p>"}
        </div>
    </body>
    </html>
    """

    f = tempfile.NamedTemporaryFile(delete=False, suffix=".html", mode='w', encoding='utf-8')
    f.write(html_content)
    f.close()
    return f.name


def generate_bilingual_concise_summary_html(s_text, t_text, df, s_lang, t_lang, prov, model, settings=None):
    return generate_concise_summary_html(s_text, df, s_lang, t_lang, prov, model, target_text=t_text, settings=settings)


def generate_bilingual_summary_html(s_text, t_text, df, thinking, s_lang, t_lang, prov, model, settings=None):
    return generate_summary_html(s_text, df, thinking, s_lang, t_lang, prov, model, target_text=t_text,
                                 settings=settings)


def get_base_url(provider):
    if provider == "Mistral":
        return "https://api.mistral.ai/v1"
    elif provider == "OpenRouter":
        return "https://openrouter.ai/api/v1"
    else:  # DeepSeek
        return "https://api.deepseek.com"


def generate_cross_ref_report_html(log_text, thinking_log, df):
    """Generates an advanced HTML report for cross-referenced extraction."""
    if df is None: df = pd.DataFrame()

    # Parse logs to extract voting details if possible, or just display raw log
    # We can try to structure the log content a bit better
    log_html = f"<div class='log-box'>{log_text.replace(chr(10), '<br>')}</div>"

    thinking_html = ""
    if thinking_log:
        thinking_html = f"""
         <h2>🧠 Consolidated Thinking Process</h2>
         <div class='log-box' style='background: #34495e;'>{thinking_log.replace(chr(10), '<br>')}</div>
         """

    # Process dataframe for better display
    # Add color coding to Status
    def color_status(val):
        if "Unanimous" in val:
            return f"<span class='badge success'>{val}</span>"
        elif "Voted In" in val:
            return f"<span class='badge warning'>{val}</span>"
        else:
            return f"<span class='badge default'>{val}</span>"

    # We can't easily apply function to df for to_html, but we can do it after or use style
    # Let's generate a clean table

    rows_html = ""
    for _, row in df.iterrows():
        status = row.get('Status', '')
        status_badge = color_status(status)

        rows_html += f"""
        <tr>
            <td>{row.get('Term', '')}</td>
            <td>{row.get('Translation', '')}</td>
            <td>{row.get('Sources', '')}</td>
            <td>{status_badge}</td>
        </tr>
        """

    html_content = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <meta charset="UTF-8">
        <title>Cross-Referenced Extraction Report</title>
        <style>
            body {{ font-family: 'Segoe UI', sans-serif; background: #f4f6f9; color: #333; margin: 0; padding: 40px; }}
            .container {{ max-width: 1200px; margin: 0 auto; background: white; padding: 30px; border-radius: 10px; box-shadow: 0 4px 15px rgba(0,0,0,0.05); }}
            h1 {{ color: #2c3e50; border-bottom: 2px solid #3498db; padding-bottom: 15px; }}
            h2 {{ color: #34495e; margin-top: 30px; }}
            .log-box {{ background: #2c3e50; color: #ecf0f1; padding: 20px; border-radius: 5px; font-family: 'Consolas', monospace; max-height: 400px; overflow-y: auto; white-space: pre-wrap; }}

            table {{ width: 100%; border-collapse: collapse; margin-top: 20px; }}
            th, td {{ padding: 12px 15px; border-bottom: 1px solid #ddd; text-align: left; }}
            th {{ background: #f8f9fa; color: #7f8c8d; text-transform: uppercase; font-size: 0.85em; letter-spacing: 1px; }}
            tr:hover {{ background: #f1f1f1; }}

            .badge {{ padding: 5px 10px; border-radius: 15px; font-size: 0.8em; font-weight: bold; color: white; }}
            .badge.success {{ background: #2ecc71; }}
            .badge.warning {{ background: #f39c12; }}
            .badge.default {{ background: #95a5a6; }}

            .meta {{ margin-bottom: 30px; color: #7f8c8d; font-size: 0.9em; }}
        </style>
    </head>
    <body>
        <div class="container">
            <h1>📊 Cross-Referenced Extraction Report</h1>
            <div class="meta">Generated on {time.strftime('%Y-%m-%d %H:%M')}</div>

            <h2>📝 Process Log</h2>
            {log_html}

            {thinking_html}

            <h2>✅ Finalized Glossary ({len(df)} Terms)</h2>
            <table>
                <thead>
                    <tr>
                        <th>Term</th>
                        <th>Translation</th>
                        <th>Found By</th>
                        <th>Status</th>
                    </tr>
                </thead>
                <tbody>
                    {rows_html}
                </tbody>
            </table>
        </div>
    </body>
    </html>
    """

    f = tempfile.NamedTemporaryFile(delete=False, suffix=".html", mode='w', encoding='utf-8')
    f.write(html_content)
    f.close()
    return f.name


def run_cross_referenced_extraction(
        source_text, target_text, mode, providers_data,
        source_lang, target_lang, std_prompt, bi_prompt, vote_prompt,
        include_def, include_context, max_voting_workers=5,
        progress=gr.Progress()
):
    """
    Runs extraction across multiple providers and merges results.
    """
    prompt = std_prompt if mode == "Standard" else bi_prompt

    if not source_text.strip():
        return None, "Please provide source text.", ""

    # Parse providers
    # providers_data comes from gr.Dataframe
    if hasattr(providers_data, 'values'):
        providers_list = providers_data.values.tolist()
    else:
        providers_list = providers_data

    # Filter empty rows: [Provider, API Key, Model]
    valid_providers = []
    for row in providers_list:
        if len(row) >= 2 and row[0]:
            provider_name = row[0]
            raw_key = row[1] if len(row) > 1 else ""

            # Handle masked keys from "Load Saved Keys"
            if "..." in raw_key or raw_key == "****":
                stored_key = get_setting(f"api_key_{provider_name}", "")
                if raw_key == "****":
                    raw_key = stored_key
                elif stored_key and raw_key.startswith(stored_key[:4]) and raw_key.endswith(stored_key[-4:]):
                    raw_key = stored_key

            if raw_key:
                valid_providers.append({
                    "provider": provider_name,
                    "key": raw_key,
                    "model": row[2] if len(row) > 2 else ""
                })

    if len(valid_providers) < 2:
        return None, "Please configure at least 2 valid providers for cross-referencing.", ""

    results_map = {}
    logs = []
    global_thinking_accumulator = []
    logs.append(f"### 🚀 Starting Cross-Referenced Extraction")
    logs.append(f"**Providers:** {', '.join([p['provider'] for p in valid_providers])}")

    # 1. Extraction Phase
    for idx, prov in enumerate(valid_providers):
        p_name = prov['provider']
        p_model = prov['model']
        logs.append(f"\n#### 🤖 Agent {idx + 1}: {p_name}")

    progress(0.1, desc="Starting concurrent extraction...")

    # Concurrent Execution
    def process_provider(prov_data):
        p_name = prov_data['provider']
        p_model = prov_data['model']
        p_key = prov_data['key']

        retries = 3
        last_error = ""

        for attempt in range(retries):
            try:
                # Run extraction
                if mode == "Standard":
                    gen = extract_terms(
                        source_text, p_name, p_key, p_model,
                        source_lang, target_lang, prompt,
                        include_def, include_context, max_workers=5,
                        extraction_type="Cross-Ref"
                    )
                else:
                    gen = extract_bilingual_terms(
                        source_text, target_text, p_name, p_key, p_model,
                        source_lang, target_lang, prompt,
                        include_def, include_context, max_workers=5,
                        extraction_type="Cross-Ref"
                    )

                final_df = None
                thinking_log = ""
                # Consume generator
                for item in gen:
                    if isinstance(item, tuple):
                        final_df = item[0]
                    elif isinstance(item, str) and "Thinking Process:" in item:
                        thinking_log = item

                count = len(final_df) if final_df is not None else 0

                return {
                    "status": "success",
                    "provider": p_name,
                    "df": final_df,
                    "count": count,
                    "thinking": thinking_log
                }
            except Exception as e:
                last_error = str(e)
                # Wait a bit before retry
                time.sleep(1)

        return {
            "status": "error",
            "provider": p_name,
            "error": f"Failed after {retries} attempts. Last error: {last_error}"
        }

    with ThreadPoolExecutor(max_workers=len(valid_providers)) as executor:
        future_to_prov = {executor.submit(process_provider, p): p for p in valid_providers}

        completed_count = 0
        for future in as_completed(future_to_prov):
            completed_count += 1
            res = future.result()

            # Real-time progress update
            progress(completed_count / len(valid_providers), desc=f"Finished {res['provider']}")

            if res['status'] == "success":
                results_map[res['provider']] = res['df']
                logs.append(f"- **{res['provider']}**: Found **{res['count']}** terms.")
                if res.get('thinking'):
                    # Log thinking into separate accumulator for the dedicated panel
                    thinking_content = f"### 🧠 {res['provider']}\n{res['thinking']}\n\n"
                    global_thinking_accumulator.append(thinking_content)

                    # Also keep a short note in the main log
                    logs.append(f"  (Thinking process recorded)")
            else:
                results_map[res['provider']] = pd.DataFrame()
                logs.append(f"- **{res['provider']}**: ❌ Error: {res['error']}")
                # Prompt user for new credentials?
                # In a batch process, pausing for input is tricky in Gradio without breaking the flow.
                # We will log it clearly. Implementing a true "pause and prompt" requires a state machine approach
                # which is complex here. For now, we report the failure.
                logs.append(f"  ⚠️ Please check API key for {res['provider']} and try again.")

    # 2. Comparison Phase
    logs.append("\n### ⚖️ Comparison & Voting")
    progress(0.9, desc="Comparing results...")

    term_pool = {}

    for p_name, df in results_map.items():
        if df is None or df.empty: continue

        for _, row in df.iterrows():
            term = str(row.get('Term', '')).strip()
            trans = str(row.get('Translation', '')).strip()
            if not term: continue

            # Normalization key (Case-insensitive)
            # Use just the term as key to detect translation conflicts
            # key = (term.lower(), trans.lower())
            term_key = term.lower()

            # We need to handle:
            # 1. Same Term, Same Translation (Merge)
            # 2. Same Term, Different Translation (Conflict -> Vote)

            # Let's structure term_pool by term first
            if term_key not in term_pool:
                term_pool[term_key] = {}

            # Then by translation (normalized)
            trans_key = trans.lower()

            if trans_key not in term_pool[term_key]:
                term_pool[term_key][trans_key] = {
                    'term': term,  # Keep original casing of first encounter
                    'trans': trans,
                    'def': str(row.get('Definition', '')),
                    'ctx': str(row.get('Context', '')),
                    'providers': set(),
                    'votes_yes': 0,
                    'votes_no': 0,
                    'vote_details': []
                }

            entry = term_pool[term_key][trans_key]
            entry['providers'].add(p_name)

            # Keep longest definition/context - DISABLED as per user request
            # "if two entries has exactly the same ST and translation, then simply randomly choose a definition and context"
            # Since we iterate providers, the first one encountered populates the entry.
            # Subsequent matches are just added to 'providers' set.
            # So we effectively "randomly" (order-dependent) pick one and stick with it.
            # if len(row.get('Definition', '')) > len(entry['def']):
            #     entry['def'] = row.get('Definition', '')
            # if len(row.get('Context', '')) > len(entry['ctx']):
            #     entry['ctx'] = row.get('Context', '')

    final_rows = []
    candidates = []
    total_providers = len(valid_providers)

    # Flatten the pool and identify conflicts
    for term_key, trans_map in term_pool.items():
        # Case 3: Exact same entries (same term, same translation) across different AIs
        # Logic: If multiple providers found the same (term, trans), they are already merged in 'entry'.
        # If we have multiple translations for the same term:
        if len(trans_map) > 1:
            # Case 2: Same term, different translations.
            # Treat ALL variations as candidates for voting to pick the best one.
            # Or should we merge them?
            # User requirement: "let all AIs vote to get one final version, instead of including two."
            # So we treat them all as candidates.
            for t_key, data in trans_map.items():
                candidates.append(data)
        else:
            # Only one translation found for this term.
            # Check if it was unanimous or needs verification.
            # If found by all providers -> Unanimous
            # If found by some -> Candidate (disputed existence)

            # Case 3 (Implicit): If different AIs found exactly the same entries... Just randomly keep one.
            # Our data structure ALREADY merges them into one 'entry' object.
            # So we don't have duplicates. We just have one entry with multiple providers.

            entry = list(trans_map.values())[0]
            if len(entry['providers']) == total_providers:
                entry['status'] = 'Accepted (Unanimous)'
                entry['confidence'] = 'High'
                final_rows.append(entry)
            else:
                candidates.append(entry)

    logs.append(f"- **Unanimous Entries:** {len(final_rows)}")
    logs.append(f"- **Disputed Entries:** {len(candidates)}")

    # 3. Voting Phase
    if candidates:
        logs.append("\n#### 🗳️ AI Voting in progress...")
        progress(0.95, desc="AI Voting on disputed terms (Full List)...")

        # Prepare ONE big prompt with ALL candidates
        items_text = ""
        for i, c in enumerate(candidates):
            # Ensure def and ctx are strings, handling nan or None
            def_text = str(c.get('def', ''))
            ctx_text = str(c.get('ctx', ''))
            if def_text.lower() == 'nan': def_text = ""
            if ctx_text.lower() == 'nan': ctx_text = ""

            # Provide context for better decision making
            items_text += f"Item {i + 1}: Term='{c['term']}', Translation='{c['trans']}'\n"
            items_text += f"  - Definition: {def_text[:200]}...\n"
            items_text += f"  - Context: {ctx_text[:200]}...\n"

        # Use user provided vote prompt or default
        default_vote_prompt = """You are a terminology expert. Vote on whether to keep these terms based on their accuracy, relevance, and the provided definition/context.

        IMPORTANT:
        1. Be aware that some terms might be hallucinations from other AI models. Verify them critically.
        2. If multiple translations exist for the same term, vote YES only for the most accurate/standard one and NO for the others.
        3. Return ONLY a valid JSON object. Do not include any other text, explanation, or markdown formatting (like ```json).

        Structure:
        {
          "Item 1": "YES",
          "Item 2": "NO"
        }"""

        sys_prompt = vote_prompt if vote_prompt and vote_prompt.strip() else default_vote_prompt

        # Sequential Voting - Send the WHOLE glossary to each AI
        for prov in valid_providers:
            logs.append(f"  - Requesting vote from {prov['provider']}...")
            retries = 3
            last_error = ""
            success = False

            for attempt in range(retries):
                try:
                    client = OpenAI(api_key=prov['key'], base_url=get_base_url(prov['provider']))
                    curr_model = prov['model'] or "deepseek-chat"

                    api_args = {
                        "model": curr_model,
                        "messages": [
                            {"role": "system", "content": sys_prompt},
                            {"role": "user",
                             "content": f"Vote on these terms based on their definition and context:\n{items_text}"}
                        ],
                        "stream": False
                    }

                    if "gpt" in curr_model.lower() or "deepseek" in curr_model.lower():
                        api_args["response_format"] = {"type": "json_object"}
                    # Fix for Mistral: Do NOT send response_format key

                    response = client.chat.completions.create(**api_args)
                    content = response.choices[0].message.content

                    votes = clean_and_repair_json(content)

                    # Tally immediately
                    for i, c in enumerate(candidates):
                        item_key = f"Item {i + 1}"
                        vote = votes.get(item_key, "NO")

                        if isinstance(vote, str) and "YES" in vote.upper():
                            c['votes_yes'] += 1
                        else:
                            c['votes_no'] += 1
                        c['vote_details'].append(f"{prov['provider']}: {vote}")

                    success = True
                    break  # Success, exit retry loop

                except Exception as e:
                    last_error = str(e)
                    time.sleep(1)

            if not success:
                logs.append(f"    ⚠️ Voting failed for {prov['provider']}: {last_error}")

        # Final Tally & Compilation
        accepted_candidates = 0
        for c in candidates:
            # Simple Majority or at least positive balance?
            if c['votes_yes'] > c['votes_no']:
                c['status'] = f"Voted In ({c['votes_yes']} vs {c['votes_no']})"
                c['confidence'] = 'Medium'
                final_rows.append(c)
                accepted_candidates += 1
            else:
                c['status'] = f"Rejected ({c['votes_yes']} vs {c['votes_no']})"
                # Include rejected terms in final glossary with Rejected status
                final_rows.append(c)

        logs.append(f"- **Voted In:** {accepted_candidates}")
    logs.append(f"- **Rejected:** {len(candidates) - accepted_candidates}")

    # 4. Final Compilation
    # Sort by term
    final_rows.sort(key=lambda x: x['term'])

    final_df = pd.DataFrame([
        {
            "Term": d['term'],
            "Translation": d['trans'],
            "Definition": d['def'],
            "Context": d['ctx'],
            "Sources": ", ".join(d['providers']),
            "Status": d['status'],
            "Votes": ", ".join(d['vote_details']) if 'vote_details' in d else ""
        } for d in final_rows
    ])

    # Collect all thinking processes into one string
    all_thinking = ""
    for p_name, data in results_map.items():
        pass

    return final_df, "\n\n".join(logs), "\n\n".join(global_thinking_accumulator)


# --- Gradio Interface ---
def create_interface():
    init_db()

    global CONFIG
    CONFIG = load_config()

    # Theme Selection
    theme_name = CONFIG.get("theme", "Soft")
    theme_map = {
        "Soft": gr.themes.Soft(),
        "Default": gr.themes.Default(),
        "Base": gr.themes.Base(),
        "Monochrome": gr.themes.Monochrome(),
        "Glass": gr.themes.Glass()
    }
    theme = theme_map.get(theme_name, gr.themes.Soft())

    with gr.Blocks(title=CONFIG.get("app_title", "AI Term Extractor")) as demo:
        # Header with Config Info
        gr.Markdown(f"# 📚 {CONFIG.get('app_title')}")
        gr.Markdown(f"**Developer:** {CONFIG.get('developer')} | **Version:** {CONFIG.get('version')}")

        # --- Shared Components (Defined early for access across tabs) ---
        api_provider_dropdown = gr.Dropdown(
            choices=["DeepSeek", "Mistral", "OpenRouter"],
            value=get_setting("api_provider", "DeepSeek"),
            label=get_text("api_provider"),
            scale=1,
            render=False
        )
        model_name_input = gr.Textbox(
            label=get_text("api_model"),
            placeholder="deepseek-chat / mistral-tiny / openai/gpt-3.5-turbo",
            info="Optional. Leave empty for default.",
            value=get_setting("api_model", ""),
            scale=2,
            render=False
        )
        api_key_input = gr.Textbox(
            label=get_text("api_key"),
            type="text",  # Changed from password to text
            placeholder="sk-...",
            value=get_setting("api_key_DeepSeek", os.getenv("DEEPSEEK_API_KEY", "")),
            render=False
        )

        with gr.Tabs():
            # --- Tab Group: Extraction ---
            with gr.TabItem("Extraction"):
                with gr.Tabs() as mode_tabs:
                    # --- Tab 0: Prompt Settings (Moved here) ---
                    with gr.TabItem(get_text("prompt_settings"), id="tab_prompt_settings"):
                        gr.Markdown(get_text("prompt_settings").replace("### ", ""))

                        # Shared Settings
                        with gr.Row():
                            source_lang = gr.Textbox(label=get_text("source_lang"), value="English", scale=1)
                            target_lang = gr.Textbox(label=get_text("target_lang"), value="Chinese", scale=1)

                        concurrent_slider = gr.Slider(minimum=1, maximum=20, value=5, step=1,
                                                      label="Max Concurrent Requests (Speed)")

                        with gr.Tabs():
                            # Standard Settings
                            with gr.TabItem("Standard Extraction Settings"):
                                with gr.Row():
                                    include_def_chk = gr.Checkbox(label="Include Definition", value=True)
                                    include_context_chk = gr.Checkbox(label="Include Context", value=True)

                                with gr.Row():
                                    cap_source_chk = gr.Checkbox(label="Capitalize Source Term", value=False)
                                    cap_target_chk = gr.Checkbox(label="Capitalize Target Term", value=False)

                                prompt_templates = CONFIG.get("templates", {})
                                std_template_names = [k for k in prompt_templates.keys() if "Bilingual" not in k]

                                std_template_selector = gr.Dropdown(
                                    choices=std_template_names,
                                    label="Select Standard Template",
                                    value="Standard" if "Standard" in std_template_names else std_template_names[
                                        0] if std_template_names else None
                                )

                                prompt_input = gr.Textbox(
                                    label="Standard System Prompt",
                                    value=prompt_templates.get("Standard", ""),
                                    lines=15,
                                    max_lines=30,
                                    interactive=True
                                )

                                def update_std_prompt(name):
                                    cfg = load_config()
                                    return cfg.get("templates", {}).get(name, "")

                                std_template_selector.change(fn=update_std_prompt, inputs=[std_template_selector],
                                                             outputs=[prompt_input])

                            # Bilingual Settings
                            with gr.TabItem("Bilingual Extraction Settings"):
                                with gr.Row():
                                    bi_include_def_chk = gr.Checkbox(label="Include Definition", value=True)
                                    bi_include_context_chk = gr.Checkbox(label="Include Context", value=True)

                                with gr.Row():
                                    bi_cap_source_chk = gr.Checkbox(label="Capitalize Source Term", value=False)
                                    bi_cap_target_chk = gr.Checkbox(label="Capitalize Target Term", value=False)

                                bi_template_names = [k for k in
                                                     prompt_templates.keys()]  # Allow all, but maybe prioritize Bilingual
                                # Ideally filter or have specific ones. Let's show all for flexibility but default to Bilingual_Standard if exists

                                bi_template_selector = gr.Dropdown(
                                    choices=bi_template_names,
                                    label="Select Bilingual Template",
                                    value="Bilingual_Standard" if "Bilingual_Standard" in bi_template_names else "Standard"
                                )

                                bi_prompt_input = gr.Textbox(
                                    label="Bilingual System Prompt",
                                    value=prompt_templates.get("Bilingual_Standard",
                                                               prompt_templates.get("Standard", "")),
                                    lines=15,
                                    max_lines=30,
                                    interactive=True
                                )

                                bi_template_selector.change(fn=update_std_prompt, inputs=[bi_template_selector],
                                                            outputs=[bi_prompt_input])

                        # Shared components for extraction tabs to access
                        # We need to make sure these values are accessible in other tabs
                        # Gradio components are shared by reference if defined in scope.

                    # --- Tab 1: Extract ---
                    with gr.TabItem(get_text("tab_extract"), id="tab_extract"):
                        # Main Content: Two Columns
                        with gr.Row():
                            # Left Column: Source Input
                            with gr.Column(scale=1):
                                text_input = gr.Textbox(
                                    label=get_text("source_text"),
                                    placeholder="Paste text here...",
                                    lines=15
                                )
                                extract_btn = gr.Button(get_text("extract_btn"), variant="primary", size="lg")
                                status_msg = gr.Markdown("")

                                with gr.Accordion("Thinking & Progress", open=True):  # Open by default
                                    segment_status = gr.Markdown("### Segmentation Progress")
                                    thinking_output = gr.Markdown("")

                            # Right Column: Results
                            with gr.Column(scale=1):
                                staging_df = gr.Dataframe(
                                    label=get_text("extracted_results"),
                                    headers=["Term", "Translation", "Definition", "Context"],
                                    interactive=True,
                                    wrap=True
                                )
                                with gr.Row():
                                    glossary_selector = gr.Dropdown(
                                        choices=get_glossaries(),
                                        value="Main",
                                        label=get_text("current_glossary"),
                                        scale=2,
                                        interactive=True
                                    )
                                    save_btn = gr.Button(get_text("save_db_btn"), variant="secondary", scale=1)

                                with gr.Row():
                                    export_html_btn = gr.Button("📄 Export Summary (HTML)", size="sm")
                                    export_concise_btn = gr.Button("📑 Concise Summary (HTML)", size="sm")
                                summary_file = gr.File(label="Download Summary", visible=False)

                                save_status = gr.Markdown("")

                    # --- Tab 1.5: Bilingual Extraction ---
                    with gr.TabItem(get_text("tab_bilingual"), id="tab_bilingual"):
                        gr.Markdown("### " + get_text("tab_bilingual"))
                        with gr.Row():
                            with gr.Column(scale=1):
                                bi_source = gr.Textbox(label=get_text("source_bilingual"), lines=10)
                                bi_target = gr.Textbox(label=get_text("target_bilingual"), lines=10)

                                # Use shared settings? Or duplicate?
                                # User might want different settings.
                                # But Prompt Settings tab implies global settings.
                                # Let's reuse the checkboxes from Prompt Settings tab for consistency?
                                # Or keep local overrides?
                                # User request: "Make the Prompt Settings panel a sub-tab next to Standard Extraction and Bilingual Extraction."
                                # This implies shared settings.
                                # So we remove local checkboxes here and use global ones.

                                bi_extract_btn = gr.Button(get_text("extract_bi_btn"), variant="primary")

                            with gr.Column(scale=1):
                                bi_staging_df = gr.Dataframe(
                                    label=get_text("extracted_results"),
                                    headers=["Term", "Translation", "Definition", "Context"],
                                    interactive=True,
                                    wrap=True
                                )
                                bi_save_btn = gr.Button(get_text("save_db_btn"), variant="secondary")

                                with gr.Row():
                                    bi_export_html_btn = gr.Button("📄 Export Summary (HTML)", size="sm")
                                    bi_export_concise_btn = gr.Button("📑 Concise Summary (HTML)", size="sm")
                                bi_summary_file = gr.File(label="Download Summary", visible=False)

                                bi_status = gr.Markdown("")

                                with gr.Accordion("Thinking & Progress", open=True):  # Open by default
                                    bi_segment_status = gr.Markdown("### Segmentation Progress")
                                    bi_thinking = gr.Markdown("")

                        bi_extract_btn.click(
                            fn=extract_bilingual_terms,
                            inputs=[bi_source, bi_target, api_provider_dropdown, api_key_input, model_name_input,
                                    source_lang, target_lang, prompt_input, include_def_chk, include_context_chk,
                                    gr.State(5), bi_cap_source_chk, bi_cap_target_chk],
                            outputs=[bi_staging_df, bi_status, bi_thinking, bi_segment_status]
                        )

                        bi_save_btn.click(
                            fn=save_terms_to_db,
                            inputs=[bi_staging_df, source_lang, target_lang, glossary_selector],
                            outputs=[bi_status]
                        )

                    # --- Tab 1.8: Cross-Referenced Extraction ---
                    with gr.TabItem("Cross-Referenced Extraction"):
                        gr.Markdown("### 🔗 Cross-Referenced Extraction (Multi-Agent)")

                        with gr.Row():
                            with gr.Column(scale=1):
                                gr.Markdown("#### 1. Configure Providers")
                                saved_keys_btn = gr.Button("📂 Load Saved Keys", size="sm")

                                providers_table = gr.Dataframe(
                                    headers=["Provider", "API Key", "Model"],
                                    datatype=["str", "str", "str"],
                                    # row_count=3, # Deprecated
                                    # col_count=(3, "fixed"), # Deprecated
                                    label="Providers Configuration",
                                    interactive=True,
                                    value=[
                                        ["DeepSeek", "", "deepseek-chat"],
                                        ["Mistral", "", "mistral-tiny"],
                                        ["OpenRouter", "", "openai/gpt-3.5-turbo"]
                                    ]
                                )

                                def load_masked_keys_for_config():
                                    # Load full keys for extraction use
                                    df = get_api_keys_list(show_full=True)
                                    # Columns are already ["Provider", "API Key", "Model"] from update
                                    return df

                                saved_keys_btn.click(
                                    fn=load_masked_keys_for_config,
                                    outputs=[providers_table]
                                )

                                gr.Markdown("#### 2. Input Text")
                                cross_mode = gr.Radio(["Standard", "Bilingual"], label="Extraction Mode",
                                                      value="Standard")
                                cross_source = gr.Textbox(label="Source Text", lines=10)
                                cross_target = gr.Textbox(label="Target Text (Bilingual Only)", lines=10, visible=False)

                                def toggle_cross_target(val):
                                    return gr.update(visible=(val == "Bilingual"))

                                cross_mode.change(fn=toggle_cross_target, inputs=[cross_mode], outputs=[cross_target])

                                # Voting Prompt Config
                                with gr.Accordion("🗳️ Voting Prompt Configuration", open=False):
                                    cross_vote_prompt = gr.Textbox(
                                        label="System Prompt for AI Voting",
                                        value="""You are a terminology expert. Vote on whether to keep these terms based on their accuracy, relevance, and the provided definition/context.

IMPORTANT:
1. Be aware that some terms might be hallucinations from other AI models. Verify them critically.
2. If multiple translations exist for the same term, vote YES only for the most accurate/standard one and NO for the others.

Return a valid JSON object where keys are 'Item 1', 'Item 2'... and values are 'YES' or 'NO'.
Example: {"Item 1": "YES", "Item 2": "NO"}""",
                                        lines=10,
                                        max_lines=10
                                    )

                                    cross_concurrent_slider = gr.Slider(
                                        minimum=1, maximum=20, value=5, step=1,
                                        label="Max Concurrent Requests for Voting (Speed)"
                                    )

                                cross_run_btn = gr.Button("🚀 Start Cross-Referenced Extraction", variant="primary")

                            with gr.Column(scale=1):
                                gr.Markdown("#### 3. Results & Voting")

                                # Thinking Process Accordion
                                cross_thinking_box = gr.Markdown(label="Thinking Process")

                                cross_progress_box = gr.Markdown("Process Log will appear here...", label="Process Log",
                                                                 line_breaks=True)

                                cross_results_df = gr.Dataframe(
                                    label="Finalized Glossary",
                                    headers=["Term", "Translation", "Definition", "Context", "Sources", "Status",
                                             "Votes"],
                                    interactive=True
                                )

                                cross_save_btn = gr.Button("💾 Save Final Glossary to Database", variant="secondary")
                                cross_save_status = gr.Markdown("")

                                cross_export_btn = gr.Button("📄 Export Process Report (HTML)")
                                cross_report_file = gr.File(label="Download Report", visible=False)

                        cross_run_btn.click(
                            fn=run_cross_referenced_extraction,
                            inputs=[
                                cross_source, cross_target, cross_mode, providers_table,
                                source_lang, target_lang, prompt_input, bi_prompt_input, cross_vote_prompt,
                                include_def_chk, include_context_chk, cross_concurrent_slider
                            ],
                            outputs=[cross_results_df, cross_progress_box, cross_thinking_box]
                        )

                        cross_save_btn.click(
                            fn=save_terms_to_db,
                            inputs=[cross_results_df, source_lang, target_lang, glossary_selector],
                            outputs=[cross_save_status]
                        )

                        cross_export_btn.click(
                            fn=generate_cross_ref_report_html,
                            inputs=[cross_progress_box, cross_thinking_box, cross_results_df],
                            outputs=[cross_report_file]
                        ).then(lambda: gr.File(visible=True), outputs=[cross_report_file])

            # --- Tab Group: Glossary Management ---
            with gr.TabItem("Glossary"):
                with gr.Tabs():
                    # --- Tab 2: Manage & Study ---
                    with gr.TabItem(get_text("tab_manage")):
                        with gr.Row():
                            # Left: Database Table
                            with gr.Column(scale=3):
                                gr.Markdown(get_text("glossary_db"))

                                # Glossary Management Row
                                with gr.Row(variant="panel"):
                                    view_glossary_selector = gr.Dropdown(
                                        choices=get_glossaries(),
                                        value="Main",
                                        label=get_text("current_glossary"),
                                        scale=2,
                                        interactive=True
                                    )
                                    refresh_btn = gr.Button(get_text("refresh_btn"), size="sm", scale=1)

                                with gr.Accordion(get_text("add_glossary"), open=False):
                                    with gr.Row():
                                        new_glossary_name = gr.Textbox(label=get_text("glossary_name"),
                                                                       placeholder="e.g. Medical, Legal")
                                        create_glossary_btn = gr.Button(get_text("create_btn"), variant="primary")
                                        create_status = gr.Markdown("")

                                with gr.Accordion(get_text("batch_ops"), open=False):
                                    with gr.Row():
                                        with gr.Column():
                                            gr.Markdown(f"**{get_text('find_replace')}**")
                                            col_dropdown = gr.Dropdown(
                                                choices=["Term", "Translation", "Definition", "Context", "Source Lang",
                                                         "Target Lang"],
                                                label=get_text("column"),
                                                value="Translation"
                                            )
                                            find_input = gr.Textbox(label=get_text("find"), lines=1)
                                            replace_input = gr.Textbox(label=get_text("replace"), lines=1)
                                            replace_btn = gr.Button(get_text("replace_all"), size="sm")
                                            replace_status = gr.Markdown("")

                                        with gr.Column():
                                            gr.Markdown(f"**{get_text('bulk_delete')}**")
                                            delete_filter = gr.Textbox(label=get_text("delete_containing"),
                                                                       placeholder="e.g. error")
                                            delete_btn = gr.Button(get_text("delete_btn"), variant="stop", size="sm")
                                            delete_status = gr.Markdown("")

                                            gr.Markdown("---")
                                            gr.Markdown(f"**{get_text('delete_by_id')}**")
                                            with gr.Row():
                                                start_id = gr.Number(label=get_text("start_id"), precision=0)
                                                end_id = gr.Number(label=get_text("end_id"), precision=0)
                                            del_range_btn = gr.Button(get_text("delete_range_btn"), variant="stop",
                                                                      size="sm")
                                            del_range_status = gr.Markdown("")

                                db_view = gr.Dataframe(
                                    label="Data",
                                    headers=["ID", "Term", "Translation", "Definition", "Context", "Source Lang",
                                             "Target Lang", "Image URL"],
                                    interactive=True,
                                    wrap=True,
                                    elem_id="glossary_table"
                                )

                                with gr.Row():
                                    update_db_btn = gr.Button(get_text("commit_btn"), variant="primary")
                                    delete_glossary_btn = gr.Button(get_text("delete_glossary"), variant="stop")
                                    reset_id_btn = gr.Button("🔢 Reset/Compact IDs", variant="secondary", size="sm")

                                db_status = gr.Markdown("")

                            # Right: Tools (TTS & Import)
                            with gr.Column(scale=1, variant="panel"):
                                gr.Markdown(get_text("pronunciation"))
                                tts_input = gr.Textbox(label=get_text("text_speak"), placeholder="...")
                                tts_lang = gr.Dropdown(
                                    choices=["English", "Chinese", "French", "Spanish", "German", "Japanese"],
                                    value="English",
                                    label=get_text("language")
                                )
                                tts_btn = gr.Button(get_text("play_audio"))
                                tts_audio = gr.Audio(label="Output", interactive=False)

                                gr.Markdown("---")
                                gr.Markdown(get_text("import_data"))
                                download_template_btn = gr.Button(get_text("download_template"))
                                template_file = gr.File(label="Template", visible=False)

                                csv_upload = gr.File(label=get_text("upload_csv"), file_types=[".csv"])
                                import_btn = gr.Button(get_text("import_btn"))
                                import_status = gr.Markdown("")

                                gr.Markdown("---")
                                gr.Markdown(get_text("export_data"))
                                export_btn = gr.Button(get_text("export_csv_btn"))
                                export_file = gr.File(label="Download Export", visible=False)

                        # -- Event Handlers --

                        # Glossary Management
                        def update_glossary_choices(current_view, current_extract):
                            choices = get_glossaries()
                            default_value = "Main" if "Main" in choices else (choices[0] if choices else None)
                            view_value = current_view if current_view in choices else default_value
                            extract_value = current_extract if current_extract in choices else default_value
                            return (
                                gr.update(choices=choices, value=view_value),
                                gr.update(choices=choices, value=extract_value),
                            )

                        create_glossary_btn.click(
                            fn=add_glossary,
                            inputs=[new_glossary_name],
                            outputs=[create_status]
                        ).then(
                            fn=update_glossary_choices,
                            inputs=[view_glossary_selector, glossary_selector],
                            outputs=[view_glossary_selector, glossary_selector]
                        ).then(
                            fn=lambda: "", outputs=[new_glossary_name]
                        )

                        delete_glossary_btn.click(
                            fn=delete_glossary,
                            inputs=[view_glossary_selector],
                            outputs=[db_status]
                        ).then(
                            fn=update_glossary_choices,
                            inputs=[view_glossary_selector, glossary_selector],
                            outputs=[view_glossary_selector, glossary_selector]
                        ).then(
                            fn=get_all_terms,
                            inputs=[view_glossary_selector],
                            outputs=[db_view]
                        )

                        # Batch Ops
                        replace_btn.click(
                            fn=batch_replace,
                            inputs=[col_dropdown, find_input, replace_input, db_view],
                            outputs=[db_view, replace_status]
                        )

                        delete_btn.click(
                            fn=batch_delete,
                            inputs=[delete_filter, db_view],
                            outputs=[db_view, delete_status]
                        )

                        del_range_btn.click(
                            fn=batch_delete_range,
                            inputs=[start_id, end_id, db_view],
                            outputs=[db_view, del_range_status]
                        )

                        # DB Refresh & Update
                        refresh_btn.click(fn=get_all_terms, inputs=[view_glossary_selector], outputs=[db_view])
                        update_db_btn.click(fn=update_database, inputs=[db_view, view_glossary_selector],
                                            outputs=[db_status])

                        reset_id_btn.click(
                            fn=reset_glossary_local_ids,
                            inputs=[view_glossary_selector],
                            outputs=[db_view, db_status]
                        )

                        # Update table when glossary changes
                        view_glossary_selector.change(
                            fn=get_all_terms,
                            inputs=[view_glossary_selector],
                            outputs=[db_view]
                        )

                        # TTS
                        def on_select(evt: gr.SelectData):
                            return str(evt.value)

                        db_view.select(fn=on_select, outputs=[tts_input])

                        tts_btn.click(
                            fn=generate_tts_audio,
                            inputs=[tts_input, tts_lang],
                            outputs=[tts_audio]
                        )

                    # --- Tab 2.5: Evaluate Glossary ---
                    with gr.TabItem("Evaluate Glossary"):
                        gr.Markdown("### 📊 Glossary Evaluation Metrics")
                        gr.Markdown("Compare an extracted glossary against a reference (gold standard) glossary.")

                        with gr.Row():
                            with gr.Column(scale=1):
                                ref_glossary_dropdown = gr.Dropdown(
                                    choices=get_glossaries(),
                                    label="Reference Glossary (Gold Standard)",
                                    interactive=True
                                )
                                eval_glossary_dropdown = gr.Dropdown(
                                    choices=get_glossaries(),
                                    label="Glossary to Evaluate",
                                    interactive=True
                                )
                                gr.Markdown("---")
                                gr.Markdown("#### True Negative (TN) Detector")
                                gr.Markdown("Optionally provide a manual TN count or estimate TN from the full Source Text.")

                                tn_source_state = gr.State("Manual")
                                tn_used_input = gr.Number(label="TN (used for metrics)", value=0, precision=0)
                                calc_tn_ai_btn = gr.Button("🤖 Calculate TN via AI", variant="secondary")
                                tn_process_md = gr.Markdown("")

                                with gr.Accordion("AI TN Settings (Optional)", open=False):
                                    gr.Markdown(
                                        "Chunk size (chars) = how many characters from the Source Text are sent to the AI per request.\n"
                                        "Number of samples = how many chunks we sample across the Source Text.\n"
                                        "If the Source Text is long, the app samples multiple chunks and scales the TN estimate proportionally.\n"
                                        "The TN prompt supports placeholders like {reference_glossary}, {evaluated_glossary}, {reference_terms}, {tp}, {fp}, {fn}, {chunk_index}, {chunk_start}, {chunk_end}, {chunk_text}.\n"
                                        "AI-counted results are for reference only; the AI rationale will be shown after you calculate TN."
                                    )
                                    tn_source_text = gr.Textbox(label="Full Source Text (ST)", lines=10)
                                    tn_ai_prompt = gr.Textbox(
                                        label="TN Prompt (Editable)",
                                        lines=12,
                                        value=(
                                            "Task: estimate True Negatives (TN) for glossary evaluation.\n"
                                            "You will receive a source-text chunk. A 'candidate item' is a meaningful noun phrase (1–5 words) that could plausibly be extracted as a term.\n"
                                            "A 'TRUE term' is any candidate item that appears in the reference glossary terms list (match case-insensitively).\n"
                                            "Estimate how many distinct candidate items in this chunk are NOT true terms.\n"
                                            "Return STRICT JSON object only with keys:\n"
                                            "non_term_candidates should also include meaningless words like \"the\", \"is\", \"and\", etc."
                                            "non_term_candidates (integer), candidate_items (integer), rationale (string).\n"
                                            "The rationale must explain the reasoning at a high level and mention uncertainty if present."
                                        ),
                                    )
                                    tn_chunk_chars = gr.Number(label="Chunk size (chars)", value=3000, precision=0)
                                    tn_num_samples = gr.Number(label="Number of samples", value=3, precision=0)

                                eval_calc_btn = gr.Button("🚀 Calculate Metrics", variant="primary")

                                gr.Markdown("""
                                **Metrics Explained:**
                                * **Precision:** Accuracy of extracted terms (TP / TP+FP)
                                * **Recall:** Completeness of extraction (TP / TP+FN)
                                * **F1-Score:** Harmonic mean of Precision & Recall
                                * **Accuracy:** (TP+TN) / Total
                                * **Specificity:** TN / (TN+FP)
                                """)

                            with gr.Column(scale=2):
                                eval_status = gr.Markdown("")
                                eval_results_table = gr.Dataframe(
                                    label="Detailed Results",
                                    headers=["Metric", "Score", "Details"],
                                    interactive=False
                                )
                                eval_export_btn = gr.Button("📄 Export Evaluation Report (HTML)", variant="secondary")
                                eval_report_file = gr.File(label="Download Report", visible=False)

                        def refresh_eval_choices():
                            choices = get_glossaries()
                            return gr.update(choices=choices), gr.update(choices=choices)

                        eval_refresh_btn = gr.Button("🔄 Refresh Glossary Lists", size="sm")
                        eval_refresh_btn.click(fn=refresh_eval_choices,
                                               outputs=[ref_glossary_dropdown, eval_glossary_dropdown])

                        eval_calc_btn.click(
                            fn=evaluate_glossary_with_tn,
                            inputs=[
                                ref_glossary_dropdown,
                                eval_glossary_dropdown,
                                tn_used_input,
                                tn_source_state,
                                tn_process_md,
                            ],
                            outputs=[eval_results_table, eval_status]
                        )

                        calc_tn_ai_btn.click(
                            fn=calculate_tn_via_ai,
                            inputs=[
                                ref_glossary_dropdown,
                                eval_glossary_dropdown,
                                tn_source_text,
                                tn_ai_prompt,
                                api_provider_dropdown,
                                api_key_input,
                                model_name_input,
                                tn_chunk_chars,
                                tn_num_samples,
                            ],
                            outputs=[tn_used_input, tn_process_md, tn_source_state],
                        )

                        eval_export_btn.click(
                            fn=generate_eval_report_html,
                            inputs=[eval_results_table, eval_status, tn_process_md, ref_glossary_dropdown, eval_glossary_dropdown],
                            outputs=[eval_report_file]
                        ).then(lambda: gr.update(visible=True), outputs=[eval_report_file])

                        # Import/Export
                        download_template_btn.click(
                            fn=generate_template_csv,
                            outputs=[template_file]
                        ).then(lambda: gr.File(visible=True), outputs=[template_file])

                        import_btn.click(
                            fn=import_csv_to_db,
                            inputs=[csv_upload, view_glossary_selector],
                            outputs=[import_status]
                        ).then(
                            fn=get_all_terms,
                            inputs=[view_glossary_selector],
                            outputs=[db_view]
                        )

                        export_btn.click(
                            fn=export_glossary_to_csv,
                            inputs=[view_glossary_selector],
                            outputs=[export_file]
                        ).then(lambda: gr.File(visible=True), outputs=[export_file])

                        # Load initially
                        demo.load(fn=get_all_terms, inputs=[view_glossary_selector], outputs=[db_view])

                    # --- Tab: Publish Glossary ---
                    with gr.TabItem("Publish Glossary"):
                        gr.Markdown("### 🌍 Publish Glossary")
                        gr.Markdown("Create a beautiful, shareable viewer for your terminology.")

                        with gr.Row():
                            with gr.Column(scale=1, variant="panel"):
                                gr.Markdown("#### 1. Select Data")
                                pub_glossary_selector = gr.Dropdown(
                                    choices=get_glossaries(),
                                    value="Main",
                                    label="Select Glossary to Publish"
                                )
                                pub_refresh_btn = gr.Button("🔄 Refresh List", size="sm")

                                gr.Markdown("**OR Import CSV**")
                                pub_csv_upload = gr.File(label="Upload CSV", file_types=[".csv"])
                                pub_import_btn = gr.Button("📥 Import CSV", size="sm")
                                pub_import_status = gr.Markdown("")

                                gr.Markdown("---")
                                gr.Markdown("#### 2. Branding & Settings")
                                pub_title = gr.Textbox(label="Title", value="My Terminology Glossary")
                                pub_subtitle = gr.Textbox(label="Subtitle",
                                                          value="English-Chinese Terminology Database")
                                pub_author = gr.Textbox(label="Author", value="Term Extractor User")
                                pub_logo = gr.Textbox(label="Logo URL (Optional)",
                                                      placeholder="https://example.com/logo.png")
                                pub_theme_color = gr.ColorPicker(label="Theme Color", value="#2563eb")

                                gr.Markdown("---")
                                gr.Markdown("#### 3. Actions")
                                pub_export_html_btn = gr.Button("✨ Generate HTML", variant="primary")
                                pub_export_json_btn = gr.Button("📦 Export Full JSON", variant="secondary")
                                pub_html_file = gr.File(label="Download HTML", visible=False)
                                pub_json_file = gr.File(label="Download JSON", visible=False)

                            with gr.Column(scale=3):
                                gr.Markdown("#### Preview & Edit")
                                gr.Markdown(
                                    "_You can edit terms directly here. Changes are local to this preview unless you save._")
                                pub_preview = gr.Dataframe(
                                    label="Glossary Preview",
                                    headers=["ID", "Term", "Translation", "Definition", "Context", "Source Lang",
                                             "Target Lang", "Image URL"],
                                    interactive=True,
                                    wrap=True
                                )
                                pub_save_btn = gr.Button("💾 Save Changes to Database", variant="secondary")
                                pub_status = gr.Markdown("")

                        # Event Handlers
                        def update_pub_preview(name):
                            return get_all_terms(name)

                        pub_glossary_selector.change(fn=update_pub_preview, inputs=[pub_glossary_selector],
                                                     outputs=[pub_preview])

                        pub_refresh_btn.click(fn=lambda: gr.Dropdown(choices=get_glossaries()),
                                              outputs=[pub_glossary_selector])

                        pub_import_btn.click(
                            fn=import_csv_to_db,
                            inputs=[pub_csv_upload],
                            outputs=[pub_import_status]
                        ).then(
                            fn=update_pub_preview,
                            inputs=[pub_glossary_selector],
                            outputs=[pub_preview]
                        )

                        pub_save_btn.click(
                            fn=update_database,
                            inputs=[pub_preview, pub_glossary_selector],
                            outputs=[pub_status]
                        )

                        pub_export_html_btn.click(
                            fn=lambda *args: generate_standalone_html(*args, readonly=False),
                            inputs=[pub_glossary_selector, pub_title, pub_subtitle, pub_author, pub_logo,
                                    pub_theme_color],
                            outputs=[pub_html_file]
                        ).then(lambda: gr.File(visible=True), outputs=[pub_html_file])

                        pub_export_json_btn.click(
                            fn=export_glossary_to_json,
                            inputs=[pub_glossary_selector],
                            outputs=[pub_json_file]
                        ).then(lambda: gr.File(visible=True), outputs=[pub_json_file])

                        # Initial Load
                        demo.load(fn=update_pub_preview, inputs=[pub_glossary_selector], outputs=[pub_preview])

                    # --- Tab 3: Search Glossary ---
                    with gr.TabItem(get_text("tab_search")):
                        gr.Markdown(f"### 🔍 {get_text('search_query')}")
                        with gr.Row():
                            search_scope = gr.Radio(
                                choices=["Current Glossary", "All Glossaries"],
                                value="Current Glossary",
                                label="Search Scope"
                            )
                            search_box = gr.Textbox(
                                label=get_text("search_query"),
                                placeholder="...",
                                scale=4
                            )
                            search_btn = gr.Button(get_text("search_btn"), variant="primary", scale=1)

                        gr.Markdown(f"### {get_text('search_results')}")
                        search_results = gr.Dataframe(
                            label=get_text("search_results"),
                            headers=["Term", "Translation", "Definition", "Context", "Source Lang", "Target Lang",
                                     "Glossary"],
                            interactive=False,
                            wrap=True
                        )

                        # Search Logic
                        search_btn.click(
                            fn=search_terms,
                            inputs=[search_box, view_glossary_selector, search_scope],
                            outputs=[search_results]
                        )
                        search_box.submit(
                            fn=search_terms,
                            inputs=[search_box, view_glossary_selector, search_scope],
                            outputs=[search_results]
                        )

                        demo.load(fn=lambda: search_terms("", "Main", "Current Glossary"), inputs=[],
                                  outputs=[search_results])

            # --- Tab 4: History ---
            with gr.TabItem(get_text("tab_history")):
                gr.Markdown(get_text("history_title"))

                with gr.Row():
                    with gr.Column(scale=3):
                        history_table = gr.Dataframe(
                            label="History",
                            headers=["ID", "Time", "Source Text (Preview)", "Source Lang", "Target Lang"],
                            interactive=False,
                            wrap=True,
                            elem_id="history_table"
                        )
                    with gr.Column(scale=1):
                        selected_id_box = gr.Textbox(label="Selected ID", interactive=False, visible=False)
                        load_hist_btn = gr.Button(get_text("load_history"), variant="primary")
                        del_hist_btn = gr.Button(get_text("delete_history"), variant="stop")
                        refresh_hist_btn = gr.Button(get_text("refresh_btn"))
                        hist_status = gr.Markdown("")

                # Event Handlers
                def select_history_row(evt: gr.SelectData, df):
                    try:
                        # evt.index is [row, col]
                        row_idx = evt.index[0]
                        # df is the dataframe
                        id_val = df.iloc[row_idx]['ID']
                        return id_val
                    except Exception:
                        return ""

                history_table.select(
                    fn=select_history_row,
                    inputs=[history_table],
                    outputs=[selected_id_box]
                )

                def load_history_adaptive(history_id):
                    source_text, df, msg, thinking, ext_type = load_history_item(history_id)

                    if not source_text:
                        # Return no updates except status
                        return (
                            gr.update(), gr.update(), gr.update(),  # Standard
                            gr.update(), gr.update(), gr.update(), gr.update(),  # Bilingual
                            gr.update(),  # Tabs
                            msg  # Status
                        )

                    if ext_type == "Bilingual":
                        # Parse source/target
                        try:
                            parts = source_text.split("\n\n---TARGET")
                            s_part = parts[0]
                            # Handle target part
                            t_part = "---TARGET" + parts[1] if len(parts) > 1 else ""

                            # Remove headers
                            s_text = re.sub(r"^---SOURCE.*?\n", "", s_part).strip()
                            t_text = re.sub(r"^---TARGET.*?\n", "", t_part).strip()
                        except Exception as e:
                            logger.error(f"Error parsing bilingual text: {e}")
                            s_text = source_text
                            t_text = ""

                        return (
                            gr.update(), gr.update(), gr.update(),  # Standard (no change or clear?)
                            s_text, t_text, df, thinking,  # Bilingual
                            gr.update(selected="tab_bilingual"),  # Switch tab
                            msg
                        )
                    else:
                        # Standard
                        return (
                            source_text, df, thinking,  # Standard
                            gr.update(), gr.update(), gr.update(), gr.update(),  # Bilingual
                            gr.update(selected="tab_extract"),  # Switch tab
                            msg
                        )

                load_hist_btn.click(
                    fn=load_history_adaptive,
                    inputs=[selected_id_box],
                    outputs=[
                        text_input, staging_df, thinking_output,  # Standard
                        bi_source, bi_target, bi_staging_df, bi_thinking,  # Bilingual
                        mode_tabs,  # Tabs
                        hist_status  # Status
                    ]
                )

                del_hist_btn.click(
                    fn=delete_history_item,
                    inputs=[selected_id_box],
                    outputs=[hist_status]
                ).then(
                    fn=get_extraction_history,
                    outputs=[history_table]
                )

                refresh_hist_btn.click(
                    fn=get_extraction_history,
                    outputs=[history_table]
                )

                # Load initially
                demo.load(fn=get_extraction_history, inputs=[], outputs=[history_table])

            # --- Tab Group: Settings ---
            with gr.TabItem("Settings"):
                with gr.Tabs():
                    # --- Tab 5: App Configuration ---
                    with gr.TabItem(get_text("tab_settings")):
                        gr.Markdown(get_text("app_settings"))

                        # API Configuration
                        with gr.Accordion(get_text("api_config"), open=True):
                            gr.Markdown(
                                f"**{get_text('model_docs')}** [DeepSeek](https://api-docs.deepseek.com/) | [Mistral](https://docs.mistral.ai/getting-started/models/) | [OpenRouter](https://openrouter.ai/models)")

                            with gr.Row():
                                api_provider_dropdown.render()
                                model_name_input.render()

                            api_key_input.render()

                            apply_api_btn = gr.Button("Apply API Settings", size="sm", variant="secondary")
                            api_status = gr.Markdown("")

                            with gr.Accordion("🔐 Manage API Keys", open=False):
                                gr.Markdown(
                                    "Edit keys directly in the table below and click 'Confirm Changes' to save.")

                                load_keys_btn = gr.Button("📂 Read API Keys from Database")

                                # Use list of lists for better editability support in some Gradio versions
                                keys_table = gr.Dataframe(
                                    headers=["Provider", "API Key (Full)", "Model"],
                                    datatype=["str", "str", "str"],
                                    interactive=True,
                                    label="Stored API Keys"
                                )

                                confirm_keys_btn = gr.Button("✅ Confirm Changes", variant="primary")
                                key_action_status = gr.Markdown("")

                                def load_editable_keys():
                                    conn = sqlite3.connect(DB_FILE)
                                    try:
                                        cursor = conn.cursor()
                                        cursor.execute("SELECT key, value FROM settings WHERE key LIKE 'api_key%'")
                                        rows = cursor.fetchall()

                                        data = []
                                        for key, value in rows:
                                            provider = key.replace("api_key_", "") if "api_key_" in key else "Default"
                                            model = get_api_model(provider)
                                            data.append([provider, value, model])

                                        # If empty, provide a template row
                                        if not data:
                                            data.append(["DeepSeek", "", "deepseek-chat"])

                                        return data
                                    finally:
                                        conn.close()

                                def save_editable_keys(df):
                                    if df is None: return "No data."

                                    # Handle different dataframe formats (pandas vs list of lists)
                                    if hasattr(df, 'values'):
                                        data = df.values.tolist()
                                    else:
                                        data = df

                                    saved_count = 0
                                    try:
                                        for row in data:
                                            # Row: [Provider, Key, Model]
                                            if len(row) >= 2 and row[0]:
                                                provider = str(row[0]).strip()
                                                key_val = str(row[1]).strip()
                                                model_val = str(row[2]).strip() if len(row) > 2 else ""

                                                if provider and key_val:
                                                    save_setting(f"api_key_{provider}", key_val)
                                                    if model_val:
                                                        save_api_model(provider, model_val)
                                                    saved_count += 1
                                        return f"✅ Saved {saved_count} API keys successfully!"
                                    except Exception as e:
                                        return f"Error saving keys: {e}"

                                load_keys_btn.click(fn=load_editable_keys, outputs=[keys_table])
                                # Load initially when opening accordion? No, explicit button is safer.

                                confirm_keys_btn.click(
                                    fn=save_editable_keys,
                                    inputs=[keys_table],
                                    outputs=[key_action_status]
                                )

                        with gr.Accordion(get_text("general_settings"), open=False):
                            with gr.Row():
                                app_title_input = gr.Textbox(label=get_text("app_title_label"),
                                                             value=CONFIG.get("app_title", ""))
                                developer_input = gr.Textbox(label=get_text("developer_label"),
                                                             value=CONFIG.get("developer", ""))
                                version_input = gr.Textbox(label=get_text("version_label"),
                                                           value=CONFIG.get("version", ""))

                            with gr.Row():
                                lang_selector = gr.Dropdown(
                                    choices=["English", "Chinese"],
                                    label=get_text("ui_lang"),
                                    value=CONFIG.get("ui_language", "English")
                                )
                                theme_dropdown = gr.Dropdown(
                                    choices=["Soft", "Default", "Base", "Monochrome", "Glass"],
                                    value=CONFIG.get("theme", "Soft"),
                                    label="UI Theme"
                                )

                        save_settings_btn = gr.Button(get_text("save_full_config"), variant="primary")
                        settings_status = gr.Markdown("")

                        def on_provider_change(provider):
                            # Load saved key for this provider
                            key = get_setting(f"api_key_{provider}", "")
                            # Load saved model for this provider
                            model = get_api_model(provider)
                            return key, model

                        api_provider_dropdown.change(
                            fn=on_provider_change,
                            inputs=[api_provider_dropdown],
                            outputs=[api_key_input, model_name_input]
                        )

                        def save_api_only(provider, model, key):
                            try:
                                save_setting("api_provider", provider)
                                save_setting("api_model", model)
                                # Save key specific to provider
                                save_setting(f"api_key_{provider}", key)
                                # Save model specific to provider
                                save_api_model(provider, model)
                                return f"✅ API Settings saved for {provider}!"
                            except Exception as e:
                                return f"Error: {e}"

                        apply_api_btn.click(
                            fn=save_api_only,
                            inputs=[api_provider_dropdown, model_name_input, api_key_input],
                            outputs=[api_status]
                        )

                        def on_key_select(evt: gr.SelectData, df):
                            try:
                                row_index = evt.index[0]
                                if isinstance(df, pd.DataFrame):
                                    provider = df.iloc[row_index]['Provider']
                                    # real_key = get_setting(f"api_key_{provider}", "") # Removed usage
                                    model = df.iloc[row_index]['Model']

                                    dropdown_update = gr.update(value=provider)
                                    if provider not in ["DeepSeek", "Mistral", "OpenRouter"]:
                                        dropdown_update = gr.update(
                                            choices=["DeepSeek", "Mistral", "OpenRouter", provider], value=provider)

                                    # Update global settings inputs
                                    return dropdown_update, model  # Removed edit_provider, edit_key
                                return gr.update(), ""
                            except Exception:
                                return gr.update(), ""

                        keys_table.select(
                            fn=on_key_select,
                            inputs=[keys_table],
                            outputs=[api_provider_dropdown, model_name_input]
                        )

                        def update_full_settings(title, dev, ver, lang, theme_val, api_prov, api_mod, api_k):
                            try:
                                new_config = load_config()
                                new_config["app_title"] = title
                                new_config["developer"] = dev
                                new_config["version"] = ver
                                new_config["ui_language"] = lang
                                new_config["theme"] = theme_val

                                save_setting("api_provider", api_prov)
                                save_setting("api_model", api_mod)
                                save_setting(f"api_key_{api_prov}", api_k)
                                save_api_model(api_prov, api_mod)

                                return save_config(new_config)
                            except Exception as e:
                                return f"Error saving settings: {e}"

                        save_settings_btn.click(
                            fn=update_full_settings,
                            inputs=[app_title_input, developer_input, version_input, lang_selector, theme_dropdown,
                                    api_provider_dropdown, model_name_input, api_key_input],
                            outputs=[settings_status]
                        )

                        gr.Markdown("---")
                        gr.Markdown(f"### {get_text('reset_db')}")
                        gr.Markdown(get_text("reset_warning"))
                        reset_btn = gr.Button(get_text("reset_btn"), variant="stop")
                        reset_status = gr.Markdown("")

                        reset_btn.click(
                            fn=reset_database,
                            outputs=[reset_status]
                        )

                        gr.Markdown(f"_{get_text('settings_note')}_")

                    # --- Tab 5.2: Template Configuration (New Sub-tab) ---
                    with gr.TabItem("Templates Configuration"):
                        gr.Markdown("### Manage Extraction Templates")

                        with gr.Row():
                            with gr.Column(scale=1):
                                gr.Markdown("#### AI Template Generator")
                                ai_temp_name = gr.Textbox(label="Target Audience/Name", placeholder="e.g. Finance, IT")
                                template_type_radio = gr.Radio(["Standard", "Bilingual"], label="Template Type",
                                                               value="Standard")
                                ai_temp_desc = gr.Textbox(label="Description",
                                                          placeholder="Describe what terms to extract...", lines=3)
                                gen_temp_btn = gr.Button("✨ Generate with AI", variant="primary")
                                gen_status = gr.Markdown("")

                                gr.Markdown("---")
                                with gr.Accordion("ℹ️ Template Variables Guide", open=True):
                                    gr.Markdown("""
                                     **Available Variables:**
                                     - `{source_lang}`: The source language (e.g. English)
                                     - `{target_lang}`: The target language (e.g. Chinese)

                                     **Warning:**
                                     AI-generated templates may not always be perfect. 
                                     Please **verify** the generated prompt structure and logic before saving.
                                     Ensure the JSON output format matches the requirements.
                                     """)

                            with gr.Column(scale=2):
                                gr.Markdown("#### Edit Templates")
                                # Dropdown needs to be dynamic
                                current_templates = CONFIG.get("templates", {})
                                template_keys = list(current_templates.keys())

                                selected_template = gr.Dropdown(choices=template_keys, label="Select Template to Edit",
                                                                value=template_keys[0] if template_keys else None)

                                # Rename feature
                                rename_input = gr.Textbox(label="Rename Template To:", placeholder="New Name")
                                with gr.Row():
                                    rename_btn = gr.Button("Rename")
                                    add_new_btn = gr.Button("➕ Add as New Template", variant="secondary")

                                template_content = gr.Code(label="Template Content",
                                                           value=current_templates.get("Standard", ""),
                                                           language="markdown", lines=15)

                                with gr.Row():
                                    save_temp_btn = gr.Button("💾 Save Template")
                                    delete_temp_btn = gr.Button("🗑️ Delete Template", variant="stop")
                                temp_action_status = gr.Markdown("")

                        def generate_and_fill(api_prov, api_k, api_mod, name, desc, t_type):
                            prompt = generate_ai_template(api_prov, api_k, api_mod, name, desc, template_type=t_type)
                            return prompt, f"Generated {t_type} prompt for {name}"

                        gen_temp_btn.click(
                            fn=generate_and_fill,
                            inputs=[api_provider_dropdown, api_key_input, model_name_input, ai_temp_name, ai_temp_desc,
                                    template_type_radio],
                            outputs=[template_content, gen_status]
                        )

                        def refresh_dropdowns():
                            cfg = load_config()
                            keys = list(cfg.get("templates", {}).keys())
                            # Update both config dropdown and extraction dropdown
                            return gr.update(choices=keys), gr.update(choices=keys)

                        def load_template_content(name):
                            cfg = load_config()
                            content = cfg.get("templates", {}).get(name, "")
                            # Make default templates read-only
                            is_interactive = name not in ["Standard", "Bilingual_Standard"]
                            return gr.update(value=content, interactive=is_interactive)

                        selected_template.change(
                            fn=load_template_content,
                            inputs=[selected_template],
                            outputs=[template_content]
                        )

                        def save_template(name, content):
                            if not name: return "Please select or enter a name.", gr.update(), gr.update(), gr.update()

                            if name in ["Standard", "Bilingual_Standard"]:
                                return "Cannot modify default templates. Please create a new one.", gr.update(), gr.update(), gr.update()

                            cfg = load_config()
                            if "templates" not in cfg: cfg["templates"] = {}
                            cfg["templates"][name] = content
                            save_config(cfg)

                            # Update dropdowns
                            all_keys = list(cfg["templates"].keys())
                            std_keys = [k for k in all_keys if "Bilingual" not in k]

                            return "Template saved.", gr.update(choices=all_keys, value=name), gr.update(
                                choices=std_keys), gr.update(choices=all_keys)

                        save_temp_btn.click(
                            fn=save_template,
                            inputs=[selected_template, template_content],
                            outputs=[temp_action_status, selected_template, std_template_selector, bi_template_selector]
                        )

                        def delete_template(name):
                            if name in ["Standard",
                                        "Bilingual_Standard"]: return "Cannot delete default templates.", gr.update(), gr.update(), gr.update()
                            cfg = load_config()
                            if name in cfg.get("templates", {}):
                                del cfg["templates"][name]
                                save_config(cfg)

                                all_keys = list(cfg["templates"].keys())
                                std_keys = [k for k in all_keys if "Bilingual" not in k]
                                val = all_keys[0] if all_keys else None

                                return f"Deleted {name}", gr.update(choices=all_keys, value=val), gr.update(
                                    choices=std_keys), gr.update(choices=all_keys)
                            return "Template not found.", gr.update(), gr.update(), gr.update()

                        delete_temp_btn.click(
                            fn=delete_template,
                            inputs=[selected_template],
                            outputs=[temp_action_status, selected_template, std_template_selector, bi_template_selector]
                        )

                        def rename_template(old_name, new_name):
                            if not old_name or not new_name: return "Invalid names.", gr.update(), gr.update(), gr.update()
                            if old_name == "Standard": return "Cannot rename Standard template.", gr.update(), gr.update(), gr.update()

                            cfg = load_config()
                            templates = cfg.get("templates", {})
                            if old_name in templates:
                                content = templates[old_name]
                                templates[new_name] = content
                                del templates[old_name]
                                save_config(cfg)

                                all_keys = list(templates.keys())
                                std_keys = [k for k in all_keys if "Bilingual" not in k]

                                return f"Renamed {old_name} to {new_name}", gr.update(choices=all_keys,
                                                                                      value=new_name), gr.update(
                                    choices=std_keys), gr.update(choices=all_keys)
                            return "Template not found.", gr.update(), gr.update(), gr.update()

                        def add_new_template(name, content):
                            if not name: return "Please enter a name for the new template.", gr.update(), gr.update(), gr.update()
                            cfg = load_config()
                            if "templates" not in cfg: cfg["templates"] = {}

                            if name in cfg["templates"]:
                                return "Template name already exists. Use Rename or Save to overwrite.", gr.update(), gr.update(), gr.update()

                            cfg["templates"][name] = content
                            save_config(cfg)

                            all_keys = list(cfg["templates"].keys())
                            std_keys = [k for k in all_keys if "Bilingual" not in k]

                            return f"Added new template: {name}", gr.update(choices=all_keys, value=name), gr.update(
                                choices=std_keys), gr.update(choices=all_keys)

                        add_new_btn.click(
                            fn=add_new_template,
                            inputs=[rename_input, template_content],
                            outputs=[temp_action_status, selected_template, std_template_selector, bi_template_selector]
                        )

                        rename_btn.click(
                            fn=rename_template,
                            inputs=[selected_template, rename_input],
                            outputs=[temp_action_status, selected_template, std_template_selector, bi_template_selector]
                        )

                    # --- Tab 6: Debug Log ---
                    with gr.TabItem(get_text("tab_debug")):
                        gr.Markdown("### " + get_text("logs_title"))
                        log_display = gr.Code(label="Logs", language=None, lines=20)
                        with gr.Row():
                            refresh_log_btn = gr.Button(get_text("refresh_logs"))
                            clear_log_btn = gr.Button("🗑️ Clear Logs", variant="stop")

                        refresh_log_btn.click(fn=get_logs, outputs=[log_display])
                        clear_log_btn.click(fn=clear_logs, outputs=[]).then(fn=get_logs, outputs=[log_display])
                        # Load initially
                        demo.load(fn=get_logs, outputs=[log_display])

        # --- Global Event Handlers ---
        # Note: These are placed here to ensure all components are defined

        extract_btn.click(
            fn=extract_terms,
            inputs=[text_input, api_provider_dropdown, api_key_input, model_name_input, source_lang, target_lang,
                    prompt_input, include_def_chk, include_context_chk, concurrent_slider, gr.State("Standard"),
                    cap_source_chk, cap_target_chk],
            outputs=[staging_df, status_msg, thinking_output, segment_status]
        )

        save_btn.click(
            fn=save_terms_to_db,
            inputs=[staging_df, source_lang, target_lang, glossary_selector],
            outputs=[save_status]
        )

        # Export Wrappers
        def export_std_wrapper(text, df, thinking, s_lang, t_lang, prov, model, prompt_name, inc_def, inc_ctx, cap_src,
                               cap_tgt, prompt_text, is_concise=False):
            settings = {
                "Template": prompt_name,
                "Prompt Content": prompt_text,
                "Include Definition": str(inc_def),
                "Include Context": str(inc_ctx),
                "Capitalize Source": str(cap_src),
                "Capitalize Target": str(cap_tgt)
            }
            if is_concise:
                return generate_concise_summary_html(text, df, s_lang, t_lang, prov, model, settings=settings)
            return generate_summary_html(text, df, thinking, s_lang, t_lang, prov, model, settings=settings)

        def export_bi_wrapper(s_text, t_text, df, thinking, s_lang, t_lang, prov, model, prompt_name, inc_def, inc_ctx,
                              cap_src, cap_tgt, prompt_text, is_concise=False):
            settings = {
                "Template": prompt_name,
                "Prompt Content": prompt_text,
                "Include Definition": str(inc_def),
                "Include Context": str(inc_ctx),
                "Capitalize Source": str(cap_src),
                "Capitalize Target": str(cap_tgt)
            }
            if is_concise:
                return generate_bilingual_concise_summary_html(s_text, t_text, df, s_lang, t_lang, prov, model,
                                                               settings=settings)
            return generate_bilingual_summary_html(s_text, t_text, df, thinking, s_lang, t_lang, prov, model,
                                                   settings=settings)

        # Export Handlers (Standard)
        export_html_btn.click(
            fn=lambda *args: export_std_wrapper(*args, is_concise=False),
            inputs=[text_input, staging_df, thinking_output, source_lang, target_lang, api_provider_dropdown,
                    model_name_input, std_template_selector, include_def_chk, include_context_chk, cap_source_chk,
                    cap_target_chk, prompt_input],
            outputs=[summary_file]
        ).then(lambda: gr.File(visible=True), outputs=[summary_file])

        export_concise_btn.click(
            fn=lambda *args: export_std_wrapper(*args, is_concise=True),
            inputs=[text_input, staging_df, thinking_output, source_lang, target_lang, api_provider_dropdown,
                    model_name_input, std_template_selector, include_def_chk, include_context_chk, cap_source_chk,
                    cap_target_chk, prompt_input],
            outputs=[summary_file]
        ).then(lambda: gr.File(visible=True), outputs=[summary_file])

        # Export Handlers (Bilingual)
        bi_export_html_btn.click(
            fn=lambda *args: export_bi_wrapper(*args, is_concise=False),
            inputs=[bi_source, bi_target, bi_staging_df, bi_thinking, source_lang, target_lang, api_provider_dropdown,
                    model_name_input, bi_template_selector, bi_include_def_chk, bi_include_context_chk, cap_source_chk,
                    cap_target_chk, bi_prompt_input],
            outputs=[bi_summary_file]
        ).then(lambda: gr.File(visible=True), outputs=[bi_summary_file])

        bi_export_concise_btn.click(
            fn=lambda *args: export_bi_wrapper(*args, is_concise=True),
            inputs=[bi_source, bi_target, bi_staging_df, bi_thinking, source_lang, target_lang, api_provider_dropdown,
                    model_name_input, bi_template_selector, bi_include_def_chk, bi_include_context_chk, cap_source_chk,
                    cap_target_chk, bi_prompt_input],
            outputs=[bi_summary_file]
        ).then(lambda: gr.File(visible=True), outputs=[bi_summary_file])

    return demo, theme


if __name__ == "__main__":
    # Fuck Gradio, Fix for Gradio 502 Proxy Error
    os.environ["NO_PROXY"] = "localhost,127.0.0.1"

    demo, theme = create_interface()
    demo.launch(theme=theme, server_name="127.0.0.1")