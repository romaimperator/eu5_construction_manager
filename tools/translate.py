import argparse
import os
import re
import sys
import json
import html
import hashlib
import time
import urllib.request
import urllib.parse
import urllib.error
from collections import Counter
import deepl
from dotenv import load_dotenv
import tomllib

# ==========================================
# CONFIGURATION
# ==========================================

load_dotenv()
AUTH_KEY = os.getenv("DEEPL_API_KEY")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_MODEL = "gemini-3-flash-preview"
GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"

if not AUTH_KEY:
	print("Error: DEEPL_API_KEY not found in .env file.")
	print("Please create a .env file with DEEPL_API_KEY=your_key_here")
	sys.exit(1)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(SCRIPT_DIR)
SUBMODS_DIR = os.path.join(ROOT_DIR, "submods")

BASE_LOC_PATH = os.path.join(ROOT_DIR, "main_menu", "localization")
CONFIG_PATH = os.path.join(SCRIPT_DIR, "config.toml")
METADATA_PATH = os.path.join(ROOT_DIR, ".metadata", "metadata.json")
WORKSHOP_DESCRIPTION_PATH = os.path.join(ROOT_DIR, "assets", "workshop", "workshop-description.bbcode")
WORKSHOP_TRANSLATIONS_DIR = os.path.join(ROOT_DIR, "assets", "workshop", "translations")
WORKSHOP_TRANSLATION_FILENAME = "workshop_{lang}.txt"
CHANGE_NOTES_PATH = os.path.join(ROOT_DIR, "assets", "workshop", "change-notes.bbcode")
CHANGE_NOTES_TRANSLATION_FILENAME = "change-notes_{lang}.txt"
WORKSHOP_TRANSLATION_TEMPLATE_PATH = os.path.join(WORKSHOP_TRANSLATIONS_DIR, "translation_template.txt")
WORKSHOP_TITLE_MARKER = "===WORKSHOP_TITLE==="
WORKSHOP_DESCRIPTION_MARKER = "===WORKSHOP_DESCRIPTION==="
WORKSHOP_NO_TRANSLATE_BELOW = "--NO-TRANSLATE-BELOW--"
WORKSHOP_ITEM_ID_TOKEN = "$item-id$"
CHANGE_NOTES_VERSION_RE = re.compile(r"^#\s*(v(.+?)(:\s*|\s*))$")

ALLOWED_WORKSHOP_DESCRIPTION_TRANSLATORS = {"deepl", "gemini-3-flash", "ollama"}
ALLOWED_WORKSHOP_TITLE_TRANSLATORS = {"deepl", "gemini-3-flash", "ollama"}
ALLOWED_LOCALIZATION_TRANSLATORS = {"deepl", "gemini-3-flash", "ollama"}

LANGUAGE_CONFIG = {
	"english": {"deepl": "EN", "loc_id": "l_english"},
	"french": {"deepl": "FR", "loc_id": "l_french"},
	"german": {"deepl": "DE", "loc_id": "l_german"},
	"spanish": {"deepl": "ES", "loc_id": "l_spanish"},
	"polish": {"deepl": "PL", "loc_id": "l_polish"},
	"russian": {"deepl": "RU", "loc_id": "l_russian"},
	"simp_chinese": {"deepl": "ZH", "loc_id": "l_simp_chinese"},
	"turkish": {"deepl": "TR", "loc_id": "l_turkish"},
	"braz_por": {"deepl": "PT", "loc_id": "l_braz_por"},
	"japanese": {"deepl": "JA", "loc_id": "l_japanese"},
	"korean": {"deepl": "KO", "loc_id": "l_korean"}
}

TARGET_LANGUAGES = {
	"english": "EN",
	"polish": "PL",
	"russian": "RU",
	"simp_chinese": "ZH",
	"spanish": "ES",
	"turkish": "TR",
	"braz_por": "PT-BR",
	"french": "FR",
	"german": "DE",
	"japanese": "JA",
	"korean": "KO"
}

LANGUAGE_DISPLAY_NAMES = {
	"english": "English",
	"polish": "Polish",
	"russian": "Russian",
	"simp_chinese": "Simplified Chinese",
	"spanish": "Spanish",
	"turkish": "Turkish",
	"braz_por": "Portuguese (Brazil)",
	"french": "French",
	"german": "German",
	"japanese": "Japanese",
	"korean": "Korean"
}

# Cache of source key/value hashes to avoid re-translating unchanged lines.
HASHES_PATH = os.path.join(SCRIPT_DIR, "dependencies", ".translate_hashes.json")
HASH_FILE_VERSION = 1

KEY_VALUE_RE = re.compile(r'^(\s*)([^:#]+):\d*\s*"(.*)"(.*)$')  # \d* allows a version number, as in KEY:0 "..."
HEADER_RE = re.compile(r'^\s*l_[^:]+:\s*$')
LOCK_RE = re.compile(r'#\s*LOCK\b')
XML_PLACEHOLDER_TAG = "locvar"
DEEPL_SPLIT_SENTENCES_LOCALIZATION = deepl.api_data.SplitSentences.OFF

LLM_LOC_MAX_ATTEMPTS = 3
LLM_LOC_LENGTH_FLOOR = 80
LLM_LOC_LENGTH_RATIO = 8

# The first request also loads the model into memory, which can take minutes for a large model.
OLLAMA_REQUEST_TIMEOUT = 600
OLLAMA_RETRY_TEMPERATURE = 0.7
# Context window in tokens for workshop titles, descriptions and change notes: room for the prompt, a
# description up to Steam's 8000-byte limit and its translation. Ollama's default can be smaller, and it cuts
# off a prompt that doesn't fit. Every workshop request uses the same size, since Ollama reloads the model
# when it changes.
OLLAMA_WORKSHOP_CONTEXT = 16384

# TranslateGemma's prompt and language codes, from https://ollama.com/library/translategemma.
TRANSLATEGEMMA_PROMPT = (
	"You are a professional {source_lang} ({source_code}) to {target_lang} ({target_code}) translator. "
	"Your goal is to accurately convey the meaning and nuances of the original {source_lang} text while "
	"adhering to {target_lang} grammar, vocabulary, and cultural sensitivities.\n"
	"Produce only the {target_lang} translation, without any additional explanations or commentary. "
	"Please translate the following {source_lang} text into {target_lang}:\n\n\n"
	"{text}"
)
TRANSLATEGEMMA_LANGUAGE_CODES = {
	"english": "en",
	"polish": "pl",
	"russian": "ru",
	"simp_chinese": "zh-Hans",
	"spanish": "es",
	"turkish": "tr",
	"braz_por": "pt-BR",
	"french": "fr",
	"german": "de",
	"japanese": "ja",
	"korean": "ko"
}
LEAKED_LOC_HEADER_RE = re.compile(r'(?:^|\\n)\s*l_[a-z_]+:')
LEAKED_LOC_KEY_RE = re.compile(r'(?:^|\\n)\s*[A-Za-z0-9_.\-]+:\d+\s*"')
BARE_QUOTE_RE = re.compile(r'(?<!\\)"')

# ==========================================
# LOGIC
# ==========================================

def _parse_positive_int(value, label):
	"""Parse a positive integer from config values."""
	try:
		parsed = int(value)
	except (TypeError, ValueError):
		print(f"Error: {label} must be an integer.")
		return None
	if parsed <= 0:
		print(f"Error: {label} must be a positive integer.")
		return None
	return parsed

def load_config(config_path):
	"""Load config.toml and validate required keys and values."""
	invalid = (None,) * 16

	if not os.path.exists(config_path):
		print(f"Error: Config file not found: {config_path}")
		return invalid

	try:
		with open(config_path, "rb") as f:
			data = tomllib.load(f)
	except Exception as e:
		print(f"Error reading config file: {e}")
		return invalid

	source_language = data.get("source_language")
	if not source_language:
		print(f"Error: source_language not set in {config_path}")
		return invalid

	source_language = str(source_language).strip().lower()

	if source_language not in LANGUAGE_CONFIG:
		valid = ", ".join(sorted(LANGUAGE_CONFIG.keys()))
		print(f"Error: Unsupported source_language '{source_language}'.")
		print(f"Supported values: {valid}")
		return invalid

	if "localization_translator" not in data:
		print(f"Error: localization_translator not set in {config_path}")
		return invalid
	localization_translator = data.get("localization_translator")
	if not isinstance(localization_translator, str):
		print("Error: localization_translator must be a string.")
		return invalid
	if localization_translator not in ALLOWED_LOCALIZATION_TRANSLATORS:
		valid = ", ".join(sorted(ALLOWED_LOCALIZATION_TRANSLATORS))
		print(f"Error: Unsupported localization_translator '{localization_translator}'.")
		print(f"Supported values: {valid}")
		return invalid

	if "gemini_localization_system_prompt" not in data:
		print(f"Error: gemini_localization_system_prompt not set in {config_path}")
		return invalid
	gemini_localization_system_prompt = data.get("gemini_localization_system_prompt")
	if not isinstance(gemini_localization_system_prompt, str) or not gemini_localization_system_prompt.strip():
		print("Error: gemini_localization_system_prompt must be a non-empty string.")
		return invalid

	if "translate_workshop_by_default" not in data:
		print(f"Error: translate_workshop_by_default not set in {config_path}")
		return invalid
	translate_workshop_by_default = data.get("translate_workshop_by_default")
	if not isinstance(translate_workshop_by_default, bool):
		print("Error: translate_workshop_by_default must be a boolean (true/false).")
		return invalid

	if "translate_submods_by_default" not in data:
		print(f"Error: translate_submods_by_default not set in {config_path}")
		return invalid
	translate_submods_by_default = data.get("translate_submods_by_default")
	if not isinstance(translate_submods_by_default, bool):
		print("Error: translate_submods_by_default must be a boolean (true/false).")
		return invalid

	translate_change_notes_by_default = data.get("translate_change_notes_by_default", False)
	if not isinstance(translate_change_notes_by_default, bool):
		print("Error: translate_change_notes_by_default must be a boolean (true/false).")
		return invalid

	if "workshop_description_translator" not in data:
		print(f"Error: workshop_description_translator not set in {config_path}")
		return invalid
	workshop_description_translator = data.get("workshop_description_translator")
	if not isinstance(workshop_description_translator, str):
		print("Error: workshop_description_translator must be a string.")
		return invalid
	if workshop_description_translator not in ALLOWED_WORKSHOP_DESCRIPTION_TRANSLATORS:
		valid = ", ".join(sorted(ALLOWED_WORKSHOP_DESCRIPTION_TRANSLATORS))
		print(f"Error: Unsupported workshop_description_translator '{workshop_description_translator}'.")
		print(f"Supported values: {valid}")
		return invalid

	if "workshop_title_translator" not in data:
		print(f"Error: workshop_title_translator not set in {config_path}")
		return invalid
	workshop_title_translator = data.get("workshop_title_translator")
	if not isinstance(workshop_title_translator, str):
		print("Error: workshop_title_translator must be a string.")
		return invalid
	if workshop_title_translator not in ALLOWED_WORKSHOP_TITLE_TRANSLATORS:
		valid = ", ".join(sorted(ALLOWED_WORKSHOP_TITLE_TRANSLATORS))
		print(f"Error: Unsupported workshop_title_translator '{workshop_title_translator}'.")
		print(f"Supported values: {valid}")
		return invalid

	if "gemini_description_system_prompt" not in data:
		print(f"Error: gemini_description_system_prompt not set in {config_path}")
		return invalid
	gemini_description_system_prompt = data.get("gemini_description_system_prompt")
	if not isinstance(gemini_description_system_prompt, str) or not gemini_description_system_prompt.strip():
		print("Error: gemini_description_system_prompt must be a non-empty string.")
		return invalid

	if "gemini_title_system_prompt" not in data:
		print(f"Error: gemini_title_system_prompt not set in {config_path}")
		return invalid
	gemini_title_system_prompt = data.get("gemini_title_system_prompt")
	if not isinstance(gemini_title_system_prompt, str) or not gemini_title_system_prompt.strip():
		print("Error: gemini_title_system_prompt must be a non-empty string.")
		return invalid

	gemini_additional_context = data.get("gemini_additional_context", "")
	if not isinstance(gemini_additional_context, str):
		print("Error: gemini_additional_context must be a string.")
		return invalid
	gemini_additional_context = gemini_additional_context.strip()

	workshop_name = data.get("workshop_name", "")
	if not isinstance(workshop_name, str):
		print("Error: workshop_name must be a string.")
		return invalid
	workshop_name = workshop_name.strip() or None

	gemini_request_interval = data.get("gemini_request_interval", 0)
	if isinstance(gemini_request_interval, bool) or not isinstance(gemini_request_interval, (int, float)) or gemini_request_interval < 0:
		print("Error: gemini_request_interval must be a number of seconds, 0 or greater.")
		return invalid

	ollama_host = data.get("ollama_host", "http://localhost:11434")
	if not isinstance(ollama_host, str) or not ollama_host.strip():
		print('Error: ollama_host must be a non-empty string, e.g. "http://localhost:11434".')
		return invalid

	ollama_model = data.get("ollama_model", "translategemma:27b")
	if not isinstance(ollama_model, str) or not ollama_model.strip():
		print('Error: ollama_model must be a non-empty string, e.g. "translategemma:27b".')
		return invalid

	# Defer validation — only required when workshop pages are actually translated.
	workshop_item_id = None
	raw_item_id = data.get("workshop_upload_item_id")
	if isinstance(raw_item_id, int) and raw_item_id > 0:
		workshop_item_id = raw_item_id

	return (
		source_language,
		translate_workshop_by_default,
		translate_submods_by_default,
		translate_change_notes_by_default,
		localization_translator,
		gemini_localization_system_prompt,
		workshop_description_translator,
		gemini_description_system_prompt,
		workshop_title_translator,
		gemini_title_system_prompt,
		gemini_additional_context,
		workshop_item_id,
		workshop_name,
		float(gemini_request_interval),
		ollama_host.strip(),
		ollama_model.strip()
	)

def parse_args():
	"""Parse command line arguments."""
	parser = argparse.ArgumentParser(
		description="Translate localization and optional workshop text."
	)
	parser.add_argument(
		"-m", "--mod",
		action="store_true",
		help="Translate mod localization files. When set, config defaults are ignored."
	)
	parser.add_argument(
		"-wp", "--workshop-pages",
		action="store_true",
		help="Translate workshop title/description pages. When set, config defaults are ignored."
	)
	parser.add_argument(
		"-s", "--submods",
		action="store_true",
		help="Include all submods under submods/*. When set, config defaults are ignored."
	)
	parser.add_argument(
		"-cn", "--change-notes",
		action="store_true",
		help="Translate change notes. When set, config defaults are ignored."
	)
	return parser.parse_args()

def resolve_translate_targets(args, translate_workshop_by_default, translate_submods_default, translate_cn_default):
	"""Resolve whether to translate mod, workshop pages, submods, and change notes."""
	if args.mod or args.workshop_pages or args.submods or args.change_notes:
		# CLI target flags override config defaults for this run.
		return args.mod, args.workshop_pages, args.submods, args.change_notes
	# No flags: use config defaults (mod localization always on).
	return True, translate_workshop_by_default, translate_submods_default, translate_cn_default

def build_translation_targets(include_submods, workshop_name=None):
	"""Build translation targets for the main mod and optional submods."""
	targets = [
		{
			"cache_key": "main",
			"log_prefix": "",
			"loc_base_path": BASE_LOC_PATH,
			"metadata_path": METADATA_PATH,
			"workshop_description_path": WORKSHOP_DESCRIPTION_PATH,
			"workshop_translations_dir": WORKSHOP_TRANSLATIONS_DIR,
			"workshop_template_path": WORKSHOP_TRANSLATION_TEMPLATE_PATH,
			"change_notes_path": CHANGE_NOTES_PATH,
			"title_override": workshop_name
		}
	]

	if not include_submods:
		return targets

	if not os.path.isdir(SUBMODS_DIR):
		print(f"Warning: --submods specified, but directory not found: {SUBMODS_DIR}")
		return targets

	for entry in sorted(os.scandir(SUBMODS_DIR), key=lambda e: e.name.lower()):
		if not entry.is_dir():
			continue
		submod_root = entry.path
		workshop_dir = os.path.join(submod_root, "workshop")
		translations_dir = os.path.join(workshop_dir, "translations")
		targets.append(
			{
				"cache_key": entry.name,
				"log_prefix": f"[submods/{entry.name}] ",
				"loc_base_path": os.path.join(submod_root, "main_menu", "localization"),
				"metadata_path": os.path.join(submod_root, ".metadata", "metadata.json"),
				"workshop_description_path": os.path.join(workshop_dir, "workshop-description.bbcode"),
				"workshop_translations_dir": translations_dir,
				"workshop_template_path": os.path.join(translations_dir, "translation_template.txt"),
				"change_notes_path": os.path.join(workshop_dir, "change-notes.bbcode"),
				"title_override": None
			}
		)

	return targets

def get_cache_bucket(hash_data, cache_key):
	"""Return the hash/cache bucket for the main mod or a specific submod."""
	if cache_key == "main":
		files = hash_data.setdefault("files", {})
		if not isinstance(files, dict):
			hash_data["files"] = {}
		return hash_data

	submods_cache = hash_data.setdefault("submods", {})
	if not isinstance(submods_cache, dict):
		submods_cache = {}
		hash_data["submods"] = submods_cache

	cache_bucket = submods_cache.setdefault(cache_key, {})
	if not isinstance(cache_bucket, dict):
		cache_bucket = {}
		submods_cache[cache_key] = cache_bucket

	files = cache_bucket.setdefault("files", {})
	if not isinstance(files, dict):
		cache_bucket["files"] = {}

	return cache_bucket

def get_file_language_hashes(cache_bucket):
	"""Return the per-source-file, per-language translated-source hashes for a cache bucket."""
	file_languages = cache_bucket.setdefault("file_languages", {})
	if not isinstance(file_languages, dict):
		file_languages = {}
		cache_bucket["file_languages"] = file_languages
	return file_languages

def get_file_language_keys(cache_bucket):
	"""
	Return the per-source-file, per-language keys already translated for languages that have not finished.
	Lets a run stopped by the Gemini daily quota or Ctrl+C resume at the next untranslated key.
	"""
	file_language_keys = cache_bucket.setdefault("file_language_keys", {})
	if not isinstance(file_language_keys, dict):
		file_language_keys = {}
		cache_bucket["file_language_keys"] = file_language_keys
	return file_language_keys

def record_language_keys(language_keys, folder_name, keys, source_hashes):
	"""Remember which keys hold a translation of their current source value for an unfinished language."""
	language_keys[folder_name] = {key: source_hashes[key] for key in keys if key in source_hashes}

def cache_path_key(rel_path):
	"""Cache key for a source file path; always '/'-separated so the cache matches on every OS."""
	return rel_path.replace("\\", "/")

def normalize_cache_path_keys(path_map):
	"""Rewrite '\\'-separated keys written by older runs on Windows. Returns True if any key changed."""
	changed = False
	for path in list(path_map.keys()):
		normalized = cache_path_key(path)
		if normalized != path:
			path_map.setdefault(normalized, path_map.pop(path))
			changed = True
	return changed

def get_translator():
	"""Create a DeepL Translator instance."""
	try:
		return deepl.Translator(AUTH_KEY)
	except Exception as e:
		print(f"Error initializing DeepL: {e}")
		return None

def load_hashes(path):
	"""
	Load the per-file, per-key hash cache. If missing or invalid, rebuild cleanly.
	"""
	if not os.path.exists(path):
		return {"version": HASH_FILE_VERSION, "files": {}}

	try:
		with open(path, "r", encoding="utf-8") as f:
			data = json.load(f)
		if not isinstance(data, dict):
			raise ValueError("Hash file must be a JSON object.")
		if data.get("version") != HASH_FILE_VERSION:
			raise ValueError("Unsupported hash file version.")
		files = data.get("files")
		if not isinstance(files, dict):
			raise ValueError("Hash file 'files' must be a JSON object.")
		return data
	except Exception as e:
		print(f"Warning: Failed to read hash file '{path}': {e}. Rebuilding.")
		return {"version": HASH_FILE_VERSION, "files": {}}

def save_hashes(path, data):
	"""
	Atomically persist the hash cache to disk.
	"""
	os.makedirs(os.path.dirname(path), exist_ok=True)
	tmp_path = path + ".tmp"
	with open(tmp_path, "w", encoding="utf-8", newline="\n") as f:
		json.dump(data, f, indent=2, sort_keys=True)
	os.replace(tmp_path, path)

def hash_text(text):
	"""
	Stable hash of the source value to detect changes.
	"""
	return hashlib.sha256(text.encode("utf-8")).hexdigest()

def translation_signature(text, translator_name):
	"""Hash source text together with the provider that translates it."""
	return hash_text(f"{translator_name}\n{text}")

def read_output_text(path):
	"""Read an output file, returning None when it is missing or unreadable."""
	if not os.path.exists(path):
		return None
	try:
		with open(path, "r", encoding="utf-8-sig") as f:
			return f.read()
	except (OSError, UnicodeDecodeError):
		return None

def mask_text_var(text):
	"""
	Replaces blocks with [VAR_0], [VAR_1], etc to prevent DeepL from breaking it.
	"""
	placeholders = []

	def replace_match(match):
		idx = len(placeholders)
		placeholders.append(match.group(0))
		return f'[VAR_{idx}]'

	# Single pass prevents already-masked [VAR_x] tokens from being re-masked.
	pattern = re.compile(
		r'(\\n|\[.*?\]|\$.*?\$|@[a-zA-Z0-9_]+!?|#[a-zA-Z0-9_]+|#!)'
	)
	text = pattern.sub(replace_match, text)

	return text, placeholders

def escape_xml(text):
	"""Escape XML special chars so DeepL XML tag handling stays valid."""
	return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

def unescape_xml(text):
	"""Reverse escape_xml using standard HTML entity unescape."""
	return html.unescape(text)

def mask_text_var_xml_from_masked(masked_text, placeholders):
	"""Convert [VAR_x] placeholders into XML tags for DeepL tag handling."""
	escaped = escape_xml(masked_text)
	def replace_match(match):
		try:
			idx = int(match.group(1))
			placeholder_text = placeholders[idx]
		except (ValueError, IndexError):
			placeholder_text = match.group(0)
		return f'<{XML_PLACEHOLDER_TAG} id="{match.group(1)}">{escape_xml(placeholder_text)}</{XML_PLACEHOLDER_TAG}>'
	return re.sub(r'\[VAR_(\d+)\]', replace_match, escaped)

def unmask_text_var(text, placeholders):
	"""
	Restores [VAR_0] -> Original Text.
	"""
	def restore_match(match):
		try:
			idx = int(match.group(1))
			if 0 <= idx < len(placeholders):
				return placeholders[idx]
		except ValueError:
			pass
		return match.group(0)

	# Regex matches: Optional [, whitespace, VAR_, Digit, whitespace, Optional ]
	return re.sub(r'\[?\s*VAR_(\d+)\s*\]?', restore_match, text)

def unmask_text_var_xml(text, placeholders):
	"""
	Restores <locvar id="0">...</locvar> -> Original Text.
	"""
	def restore_match(match):
		try:
			idx = int(match.group(1))
			if 0 <= idx < len(placeholders):
				return placeholders[idx]
		except ValueError:
			pass
		return match.group(0)

	# Replace paired tags with or without content.
	text = re.sub(
		rf'<{XML_PLACEHOLDER_TAG}\s+id=[\'"](\d+)[\'"]\s*>.*?</{XML_PLACEHOLDER_TAG}\s*>',
		restore_match,
		text,
		flags=re.DOTALL
	)
	# Replace self-closing tags.
	return re.sub(
		rf'<{XML_PLACEHOLDER_TAG}\s+id=[\'"](\d+)[\'"]\s*/\s*>',
		restore_match,
		text
	)

def normalize_localization_linebreaks(text):
	"""Convert raw line breaks to escaped \\n for single-line localization values."""
	text = text.replace("\r\n", "\n").replace("\r", "\n")
	return text.replace("\n", r"\n")

def missing_placeholder_indices(translated_text, placeholders):
	"""Return indices of placeholders missing from translated_text (VAR or XML-tagged)."""
	found_set = set(int(x) for x in re.findall(r'VAR_(\d+)', translated_text))
	found_set.update(
		int(x)
		for x in re.findall(rf'<{XML_PLACEHOLDER_TAG}\s+id=[\'"](\d+)[\'"]', translated_text)
	)

	missing = []
	for i, placeholder in enumerate(placeholders):
		if i in found_set:
			continue
		if placeholder == r"\n" and "\n" in translated_text:
			continue
		if placeholder and placeholder in translated_text:
			continue
		missing.append(i)
	return missing

def insert_missing_placeholders(text, placeholders, missing_indices):
	"""Append missing placeholders, keeping punctuation at the end if possible."""
	if not missing_indices:
		return text
	missing_tokens = [placeholders[i] for i in missing_indices]
	suffix = "".join(missing_tokens)
	if not text:
		return suffix

	match = re.search(r'([.!?。！？])\s*$', text)
	if match:
		# Keep sentence-ending punctuation last to avoid odd UI output.
		idx = match.start(1)
		return text[:idx] + suffix + text[idx:]
	return text + suffix

def translate_deepl_xml(translator, masked_text, placeholders, deepl_code, source_lang_deepl, split_sentences):
	"""Translate masked text using XML tag handling."""
	masked_xml = mask_text_var_xml_from_masked(masked_text, placeholders)
	result = translator.translate_text(
		masked_xml,
		target_lang=deepl_code,
		source_lang=source_lang_deepl,
		tag_handling="xml",
		non_splitting_tags=[XML_PLACEHOLDER_TAG],
		ignore_tags=[XML_PLACEHOLDER_TAG],
		split_sentences=split_sentences,
		preserve_formatting=True
	)
	translated_raw = normalize_localization_linebreaks(unescape_xml(result.text))
	missing = missing_placeholder_indices(translated_raw, placeholders)
	translated_text = unmask_text_var_xml(translated_raw, placeholders)
	translated_text = unmask_text_var(translated_text, placeholders)
	return translated_text, missing

def translate_deepl_plain(translator, masked_text, placeholders, deepl_code, source_lang_deepl, split_sentences):
	"""Translate masked text without XML tag handling."""
	result = translator.translate_text(
		masked_text,
		target_lang=deepl_code,
		source_lang=source_lang_deepl,
		split_sentences=split_sentences,
		preserve_formatting=True
	)
	translated_raw = normalize_localization_linebreaks(result.text)
	missing = missing_placeholder_indices(translated_raw, placeholders)
	translated_text = unmask_text_var(translated_raw, placeholders)
	return translated_text, missing

def validate_translation(translated_text, placeholders):
	"""
	Checks if DeepL dropped any tags.
	"""
	missing_indices = missing_placeholder_indices(translated_text, placeholders)

	if missing_indices:
		missing_tags = [placeholders[i] for i in missing_indices]
		return False, f"Missing tags: {missing_tags}"

	return True, "OK"

def cleanup_text(text):
	"""
	Cleans up common AI formatting errors.
	"""
	text = re.sub(r'\s+([,.])', r'\1', text) # Fix space before punctuation
	text = re.sub(r' +', ' ', text)          # Fix double spaces
	text = text.replace('[[', '[').replace(']]', ']') # Fix double brackets
	return text.strip()

def escape_bare_quotes(text):
	"""
	Escapes unescaped double quotes in a translated localization value.
	"""
	return BARE_QUOTE_RE.sub(r'\\"', text)

def should_auto_skip(masked_text):
	"""
	Returns True if the line should be skipped.
	Skips lines that are empty and lines with no letters outside placeholders.
	"""
	if not masked_text.strip():
		return True

	stripped = re.sub(r'\[VAR_\d+\]', '', masked_text)

	# [^\W\d_] matches any Unicode letter.
	return re.search(r'[^\W\d_]', stripped) is None

def parse_source_entries(lines):
	"""
	Parse all translatable key/value entries with NO-TRANSLATE flags.
	"""
	entries = []
	ignore_block_active = False

	for line in lines:
		if "# NO-TRANSLATE BELOW" in line:
			ignore_block_active = True
		if "# NO-TRANSLATE END" in line:
			ignore_block_active = False

		no_translate = ignore_block_active or ("# NO-TRANSLATE" in line)

		match = KEY_VALUE_RE.match(line)
		if match:
			indent = match.group(1)
			key = match.group(2)
			original_value = match.group(3)
			comment = match.group(4) if match.group(4) else ""
			# Skip self-referential keys (key == value)
			self_ref = (key.strip() == original_value)
			entries.append({
				"indent": indent,
				"key": key,
				"value": original_value,
				"comment": comment,
				"no_translate": no_translate or self_ref
			})

	return entries

def find_llm_localization_defect(translated_text, masked_text, placeholders):
	"""
	Returns why a language model's response is unusable as a localization value, or None if it is usable.
	"""
	if LEAKED_LOC_HEADER_RE.search(translated_text):
		return "contains a localization language header"
	if LEAKED_LOC_KEY_RE.search(translated_text):
		return "contains localization key lines"
	if "```" in translated_text:
		return "contains a markdown code fence"
	if "�" in translated_text:
		return "contains a broken character (U+FFFD)"
	if r"\n" in translated_text and r"\n" not in placeholders:
		return "adds line breaks the source does not have"
	length_cap = max(LLM_LOC_LENGTH_FLOOR, LLM_LOC_LENGTH_RATIO * len(masked_text))
	if len(translated_text) > length_cap:
		return f"is {len(translated_text)} characters for a {len(masked_text)} character source"
	return None

def translate_localization_value_gemini(
	masked_text,
	placeholders,
	target_language,
	key,
	target_folder_name,
	system_prompt,
	additional_context=""
):
	"""Translate a single localization value using Gemini."""
	prompt = _build_gemini_system_prompt(system_prompt, target_language, additional_context)
	payload = {
		"systemInstruction": {"parts": [{"text": prompt}]},
		"contents": [
			{"role": "user", "parts": [{"text": masked_text}]}
		]
	}

	def generate(attempt):
		response = _gemini_generate_content(payload)
		if response is None:
			return None
		text = _gemini_extract_text(response)
		if text is None:
			print("  [Error] Gemini API returned no text.")
		return text

	return translate_localization_value_llm("Gemini", generate, masked_text, placeholders, key, target_folder_name)

def translate_localization_value_ollama(
	masked_text,
	placeholders,
	target_language,
	key,
	target_folder_name,
	system_prompt,
	additional_context=""
):
	"""Translate a single localization value using a local Ollama model."""
	payload = _ollama_chat_payload(masked_text, target_language, target_folder_name, system_prompt, additional_context)

	def generate(attempt):
		# Greedy decoding first; a retry samples so it doesn't repeat the rejected answer.
		payload["options"] = {"temperature": 0 if attempt == 1 else OLLAMA_RETRY_TEMPERATURE}
		return _ollama_chat(payload)

	return translate_localization_value_llm("Ollama", generate, masked_text, placeholders, key, target_folder_name)

def translate_localization_value_llm(provider, generate, masked_text, placeholders, key, target_folder_name):
	"""
	Check a language model's translation of one localization value and restore its placeholders.
	generate(attempt) returns the model's text, or None when the request failed.
	An answer that drops placeholders is retried too; if every attempt drops some, the one missing the fewest is kept.
	"""
	best = None
	for attempt in range(1, LLM_LOC_MAX_ATTEMPTS + 1):
		translated_text = generate(attempt)
		if translated_text is None:
			return None

		translated_text = normalize_localization_linebreaks(translated_text.strip())
		defect = find_llm_localization_defect(translated_text, masked_text, placeholders)
		if defect is None:
			missing = missing_placeholder_indices(translated_text, placeholders)
			if best is None or len(missing) < len(best[1]):
				best = (translated_text, missing)
			if not missing:
				break
			defect = f"missing tags {[placeholders[i] for i in missing]}"
		print(
			f"  [WARNING] {target_folder_name} rejected {provider} output for '{key}' "
			f"on attempt {attempt}/{LLM_LOC_MAX_ATTEMPTS}: {defect}."
		)

	if best is None:
		return None

	translated_text, missing = best
	if missing:
		missing_tags = [placeholders[i] for i in missing]
		print(f"  [WARNING] {target_folder_name} issue in '{key}': Missing tags: {missing_tags}")
		translated_text = insert_missing_placeholders(translated_text, placeholders, missing)

	translated_text = unmask_text_var(translated_text, placeholders)
	return cleanup_text(translated_text)

# localization_translator values that translate each value with a language model.
LLM_LOCALIZATION_TRANSLATORS = {
	"gemini-3-flash": translate_localization_value_gemini,
	"ollama": translate_localization_value_ollama
}

def translate_value(
	translator,
	key,
	original_value,
	deepl_code,
	source_lang_deepl,
	target_folder_name,
	no_translate,
	localization_translator,
	gemini_localization_system_prompt,
	gemini_additional_context="",
	failed_keys=None
):
	"""
	Translate a single value with tag masking and validation.
	"""
	if no_translate:
		return original_value

	masked_text, placeholders = mask_text_var(original_value)

	if should_auto_skip(masked_text):
		return original_value

	if localization_translator in LLM_LOCALIZATION_TRANSLATORS:
		target_language = LANGUAGE_DISPLAY_NAMES.get(target_folder_name, target_folder_name)
		translated_text = LLM_LOCALIZATION_TRANSLATORS[localization_translator](
			masked_text,
			placeholders,
			target_language,
			key,
			target_folder_name,
			gemini_localization_system_prompt,
			gemini_additional_context
		)
		if translated_text is None:
			print(f"  [Error] Failed to translate line: {key} (no usable {localization_translator} translation)")
			if failed_keys is not None:
				failed_keys.add(key)
			return original_value
		return escape_bare_quotes(translated_text)

	try:
		split_sentences = DEEPL_SPLIT_SENTENCES_LOCALIZATION if placeholders else None

		translated_text, missing_xml = translate_deepl_xml(
			translator,
			masked_text,
			placeholders,
			deepl_code,
			source_lang_deepl,
			split_sentences
		)

		translated_plain = None
		missing_plain = None
		if missing_xml:
			translated_plain, missing_plain = translate_deepl_plain(
				translator,
				masked_text,
				placeholders,
				deepl_code,
				source_lang_deepl,
				split_sentences
			)

		# Choose the translation that preserves more placeholders.
		if missing_plain is not None and len(missing_plain) < len(missing_xml):
			translated_text = translated_plain
			missing = missing_plain
		else:
			missing = missing_xml

		if missing:
			missing_tags = [placeholders[i] for i in missing]
			print(f"  [WARNING] {target_folder_name} issue in '{key}': Missing tags: {missing_tags}")
			# If the engine drops tags, reinsert them rather than falling back to English.
			translated_text = insert_missing_placeholders(translated_text, placeholders, missing)

		translated_text = cleanup_text(translated_text)
		return escape_bare_quotes(translated_text)

	except Exception as e:
		print(f"  [Error] Failed to translate line: {key} ({e})")
		if failed_keys is not None:
			failed_keys.add(key)
		return original_value

def build_line(indent, key, text, comment):
	"""Format a localization key/value line with optional comment."""
	return f'{indent}{key}: "{text}"{comment}\n'

def is_locked_line(line):
	"""
	Detect a # LOCK comment on an output line to prevent overwrites.
	"""
	match = KEY_VALUE_RE.match(line)
	if not match:
		return False
	comment = match.group(4) if match.group(4) else ""
	return bool(LOCK_RE.search(comment))

def ensure_target_header(target_lines, new_lang_id):
	"""
	Ensure the localization header matches the target language.
	"""
	for i, line in enumerate(target_lines):
		if HEADER_RE.match(line.strip()):
			if line.strip() != f"{new_lang_id}:":
				target_lines[i] = f"{new_lang_id}:\n"
				return True
			return False
	return False

def build_target_key_index(lines):
	"""
	Build a key->line index for fast in-place updates.
	"""
	index = {}
	for i, line in enumerate(lines):
		match = KEY_VALUE_RE.match(line)
		if match:
			index[match.group(2)] = i
	return index

def prune_target_lines(target_lines, source_keys):
	"""Remove translated lines whose keys no longer exist in the source."""
	new_lines = []
	removed_count = 0
	for line in target_lines:
		match = KEY_VALUE_RE.match(line)
		if match and match.group(2) not in source_keys:
			removed_count += 1
			continue
		new_lines.append(line)
	return new_lines, removed_count

def update_target_lines(
	translator,
	target_lines,
	source_entries,
	changed_keys,
	deepl_code,
	source_lang_deepl,
	target_folder_name,
	localization_translator,
	gemini_localization_system_prompt,
	gemini_additional_context="",
	failed_keys=None,
	done_keys=None
):
	"""
	Update only keys that changed in the source (or are missing in the target).
	"""
	target_index = build_target_key_index(target_lines)
	file_changed = False

	for entry in source_entries:
		key = entry["key"]

		needs_update = key in changed_keys or key not in target_index
		if not needs_update:
			continue

		translated_text = translate_value(
			translator,
			key,
			entry["value"],
			deepl_code,
			source_lang_deepl,
			target_folder_name,
			entry["no_translate"],
			localization_translator,
			gemini_localization_system_prompt,
			gemini_additional_context,
			failed_keys
		)
		if done_keys is not None and (failed_keys is None or key not in failed_keys):
			done_keys.add(key)

		if key in target_index:
			line_index = target_index[key]
			existing_line = target_lines[line_index]
			if is_locked_line(existing_line):
				continue
			match = KEY_VALUE_RE.match(existing_line)
			if match:
				indent = match.group(1)
				comment = match.group(4) if match.group(4) else ""
				new_line = build_line(indent, key, translated_text, comment)
			else:
				new_line = build_line(entry["indent"], key, translated_text, entry["comment"])

			if new_line != existing_line:
				target_lines[line_index] = new_line
				file_changed = True
		else:
			new_line = build_line(entry["indent"], key, translated_text, entry["comment"])
			if target_lines and not target_lines[-1].endswith("\n"):
				target_lines[-1] = target_lines[-1] + "\n"
			target_lines.append(new_line)
			target_index[key] = len(target_lines) - 1
			file_changed = True

	return file_changed

def translate_source_lines(
	translator,
	source_lines,
	target_folder_name,
	deepl_code,
	source_lang_id,
	source_lang_deepl,
	localization_translator,
	gemini_localization_system_prompt,
	gemini_additional_context="",
	failed_keys=None,
	done_keys=None,
	new_lines=None
):
	"""
	Translate a full source file into a new target file.
	Lines are appended to new_lines when given, so a caller keeps the finished part if a run stops partway.
	"""
	new_lang_id = f"l_{target_folder_name}"
	if new_lines is None:
		new_lines = []
	ignore_block_active = False

	for line in source_lines:
		stripped_line = line.strip()

		# 1. Handle Language Header
		if stripped_line.startswith(f"{source_lang_id}:"):
			new_lines.append(f"{new_lang_id}:\n")
			continue

		# 2. Check for ignored lines
		if "# NO-TRANSLATE BELOW" in line:
			ignore_block_active = True
			new_lines.append(line)
			continue

		if "# NO-TRANSLATE END" in line:
			ignore_block_active = False
			new_lines.append(line)
			continue

		if ignore_block_active:
			new_lines.append(line)
			continue

		if "# NO-TRANSLATE" in line:
			new_lines.append(line)
			continue

		# 3. Parse Key-Value Pairs
		match = KEY_VALUE_RE.match(line)

		if match:
			indent = match.group(1)
			key = match.group(2)
			original_value = match.group(3)
			comment = match.group(4) if match.group(4) else ""
			self_ref = (key.strip() == original_value)

			translated_text = translate_value(
				translator,
				key,
				original_value,
				deepl_code,
				source_lang_deepl,
				target_folder_name,
				self_ref,
				localization_translator,
				gemini_localization_system_prompt,
				gemini_additional_context,
				failed_keys
			)
			if done_keys is not None and (failed_keys is None or key not in failed_keys):
				done_keys.add(key)

			new_lines.append(build_line(indent, key, translated_text, comment))
		else:
			# Copy comments / whitespace lines
			new_lines.append(line)

	return new_lines

def derive_target_filename(source_filename, source_lang_id, new_lang_id):
	"""Map a source localization filename to its target-language filename."""
	if source_lang_id in source_filename:
		return source_filename.replace(source_lang_id, new_lang_id)
	return source_filename

def process_file(
	translator,
	source_lines,
	source_entries,
	source_filepath,
	loc_base_path,
	target_folder_name,
	deepl_code,
	source_lang_id,
	source_lang_deepl,
	changed_keys,
	localization_translator,
	gemini_localization_system_prompt,
	gemini_additional_context,
	log_prefix,
	failed_keys=None,
	done_keys=None
):
	"""Translate/update one localization file for a single target language."""
	filename = os.path.basename(source_filepath)
	new_lang_id = f"l_{target_folder_name}"
	new_filename = derive_target_filename(filename, source_lang_id, new_lang_id)

	target_dir = os.path.join(loc_base_path, target_folder_name)
	os.makedirs(target_dir, exist_ok=True)
	target_filepath = os.path.join(target_dir, new_filename)

	# If the target doesn't exist yet, write a fully translated file.
	if not os.path.exists(target_filepath):
		print(f"{log_prefix}Translating {filename} -> {target_folder_name}...")
		new_lines = []
		try:
			translate_source_lines(
				translator,
				source_lines,
				target_folder_name,
				deepl_code,
				source_lang_id,
				source_lang_deepl,
				localization_translator,
				gemini_localization_system_prompt,
				gemini_additional_context,
				failed_keys,
				done_keys,
				new_lines
			)
		except (TranslationStopped, KeyboardInterrupt):
			# Keep the keys translated so far; the next run adds the missing ones.
			if new_lines:
				with open(target_filepath, 'w', encoding='utf-8-sig', newline='\n') as f:
					f.writelines(new_lines)
				print(f"{log_prefix}  Saved the part of {new_filename} translated before stopping.")
			raise
		with open(target_filepath, 'w', encoding='utf-8-sig', newline='\n') as f:
			f.writelines(new_lines)
		return

	with open(target_filepath, 'r', encoding='utf-8-sig') as f:
		target_lines = f.readlines()

	target_index = build_target_key_index(target_lines)
	source_keys = {entry["key"] for entry in source_entries}
	has_missing_keys = any(entry["key"] not in target_index for entry in source_entries)
	has_removed_keys = any(key not in source_keys for key in target_index)
	header_needs_update = False
	for line in target_lines:
		if HEADER_RE.match(line.strip()):
			header_needs_update = line.strip() != f"{new_lang_id}:"
			break

	# Skip work if nothing changed and the header matches.
	if not changed_keys and not has_missing_keys and not has_removed_keys and not header_needs_update:
		print(f"{log_prefix}No changes for {filename} -> {target_folder_name}; skipping.")
		return

	print(f"{log_prefix}Translating {filename} -> {target_folder_name}...")

	# Update only changed or missing keys; preserve everything else.
	file_changed = ensure_target_header(target_lines, new_lang_id)
	if has_removed_keys:
		target_lines, removed_count = prune_target_lines(target_lines, source_keys)
		if removed_count:
			file_changed = True
			print(f"{log_prefix}  Removed {removed_count} obsolete keys from {filename} -> {target_folder_name}.")
	lines_before_update = list(target_lines)
	try:
		file_changed = update_target_lines(
			translator,
			target_lines,
			source_entries,
			changed_keys,
			deepl_code,
			source_lang_deepl,
			target_folder_name,
			localization_translator,
			gemini_localization_system_prompt,
			gemini_additional_context,
			failed_keys,
			done_keys
		) or file_changed
	except (TranslationStopped, KeyboardInterrupt):
		# update_target_lines edits target_lines in place, so it holds every key translated so far.
		if file_changed or target_lines != lines_before_update:
			with open(target_filepath, 'w', encoding='utf-8-sig', newline='\n') as f:
				f.writelines(target_lines)
			print(f"{log_prefix}  Saved the keys translated in {new_filename} before stopping.")
		raise

	if file_changed:
		with open(target_filepath, 'w', encoding='utf-8-sig', newline='\n') as f:
			f.writelines(target_lines)
	else:
		print(f"{log_prefix}No output changes for {filename} -> {target_folder_name}.")

def remove_orphan_translations(loc_base_path, source_basenames, source_lang_id, source_language, log_prefix):
	"""Delete translated files whose source no longer exists."""
	for folder_name in TARGET_LANGUAGES:
		if folder_name == source_language:
			continue
		new_lang_id = f"l_{folder_name}"
		expected = {
			derive_target_filename(basename, source_lang_id, new_lang_id)
			for basename in source_basenames
		}
		target_dir = os.path.join(loc_base_path, folder_name)
		if not os.path.isdir(target_dir):
			continue
		for entry in os.scandir(target_dir):
			if not (entry.is_file() and entry.name.endswith(".yml")):
				continue
			if entry.name in expected:
				continue
			try:
				os.remove(entry.path)
				print(f"{log_prefix}Removed orphaned translation: {folder_name}/{entry.name}")
			except OSError as e:
				print(f"{log_prefix}  [Warning] Could not remove {folder_name}/{entry.name}: {e}")

def _remove_dev_suffix(name):
	"""Strip a trailing ' Dev' suffix from a mod name."""
	if name.endswith(" Dev"):
		return name[:-4].rstrip()
	return name.strip()

def load_workshop_title(metadata_path):
	"""Load the workshop title from metadata.json and remove dev suffix."""
	if not os.path.exists(metadata_path):
		return None
	try:
		with open(metadata_path, "r", encoding="utf-8-sig") as f:
			data = json.load(f)
	except Exception as e:
		print(f"Warning: Failed to read metadata file '{metadata_path}': {e}")
		return None

	title = data.get("name")
	if not title:
		print(f"Warning: Metadata 'name' not found in {metadata_path}")
		return None

	return _remove_dev_suffix(str(title))

def load_workshop_description(description_path):
	"""Read the workshop description source text."""
	if not os.path.exists(description_path):
		return None
	try:
		with open(description_path, "r", encoding="utf-8-sig") as f:
			return f.read()
	except Exception as e:
		print(f"Warning: Failed to read workshop description '{description_path}': {e}")
		return None

def split_workshop_description(text):
	"""Split workshop description into translatable and source variants."""
	if text is None:
		return None, None
	lines = text.splitlines(keepends=True)
	for idx, line in enumerate(lines):
		if line.strip() == WORKSHOP_NO_TRANSLATE_BELOW:
			translatable = "".join(lines[:idx])
			source_text = "".join(lines[:idx] + lines[idx + 1:])
			return translatable, source_text
	return text, text

def apply_workshop_item_id(text, item_id):
	"""Replace the $item-id$ token when an item id is available."""
	if text is None or item_id is None:
		return text
	return text.replace(WORKSHOP_ITEM_ID_TOKEN, str(item_id))

def parse_change_notes_entry(text, version=None):
	"""Extract a single versioned entry from change notes text.

	If version is None, returns the latest (topmost) entry body.
	Returns None if no version headers are found or no entry matches the requested version.
	The translate tool always returns only the body (no version header).
	"""
	entries = []
	current_version = None
	current_lines = []

	for line in text.splitlines(keepends=True):
		m = CHANGE_NOTES_VERSION_RE.match(line.strip())
		if m:
			if current_version is not None:
				entries.append((current_version, "".join(current_lines).strip()))
			current_version = m.group(2).strip()
			current_lines = []
		elif current_version is not None:
			current_lines.append(line)

	if current_version is not None:
		entries.append((current_version, "".join(current_lines).strip()))

	if not entries:
		return None

	if version is None:
		return entries[0][1] or None

	for entry_version, content in entries:
		if entry_version == version:
			return content or None

	return None

def build_workshop_translation_text(title, description):
	"""Build the combined workshop translation file content."""
	parts = []
	if title is not None:
		parts.append(f"{WORKSHOP_TITLE_MARKER}\n{title}\n")
	if description is not None:
		parts.append(f"{WORKSHOP_DESCRIPTION_MARKER}\n{description}")
	return "".join(parts)

def load_workshop_translation_template(template_path):
	"""Load the translation template text if present and valid."""
	if not os.path.exists(template_path):
		return None
	try:
		with open(template_path, "r", encoding="utf-8") as f:
			template = f.read()
	except Exception as e:
		print(f"Warning: Failed to read workshop translation template '{template_path}': {e}")
		return None

	if WORKSHOP_TITLE_MARKER not in template or WORKSHOP_DESCRIPTION_MARKER not in template:
		print(f"Warning: Workshop translation template '{template_path}' is missing required markers; ignoring it.")
		return None

	return template

def resolve_workshop_translation_template(primary_template_path, fallback_template_path):
	"""Load workshop template, falling back to fallback_template_path when needed."""
	template = load_workshop_translation_template(primary_template_path)
	if template is not None:
		return template

	primary_norm = os.path.normcase(os.path.normpath(primary_template_path))
	fallback_norm = os.path.normcase(os.path.normpath(fallback_template_path))
	if primary_norm == fallback_norm:
		return None

	return load_workshop_translation_template(fallback_template_path)

def render_workshop_translation_text(
	template,
	translated_title,
	translated_description,
	original_title,
	original_description,
	translated_language,
	original_language
):
	"""Render output using the template (or default format if missing)."""
	if not template:
		return build_workshop_translation_text(translated_title, translated_description)

	# Tokens are optional; missing values become empty strings.
	replacements = {
		"$Translated-Title$": translated_title or "",
		"$Original-Title$": original_title or "",
		"$Translated-Language$": translated_language or "",
		"$Original-Language$": original_language or "",
		"$Translated-Description$": translated_description or "",
		"$Original-Description$": original_description or ""
	}
	output = template
	for token, value in replacements.items():
		output = output.replace(token, value)
	# The description keeps its own final newline, so a template ending in a newline would leave a blank last line.
	return output.rstrip("\n") + "\n"

def translate_workshop_title(translator, title, deepl_code, source_lang_deepl):
	"""Translate the workshop title using DeepL."""
	try:
		result = translator.translate_text(
			title,
			target_lang=deepl_code,
			source_lang=source_lang_deepl
		)
		return cleanup_text(result.text)
	except Exception as e:
		print(f"  [Error] Failed to translate workshop title to {deepl_code}: {e}")
		return None

def translate_workshop_title_gemini(text, target_language, system_prompt, additional_context=""):
	"""Translate the workshop title using Gemini."""
	if text == "":
		return ""
	prompt = _build_gemini_system_prompt(system_prompt, target_language, additional_context)
	payload = {
		"systemInstruction": {"parts": [{"text": prompt}]},
		"contents": [
			{"role": "user", "parts": [{"text": text}]}
		]
	}

	response = _gemini_generate_content(payload)
	if response is None:
		return None

	translated_text = _gemini_extract_text(response)
	if translated_text is None:
		print("  [Error] Gemini API returned no text.")
		return None

	return cleanup_text(translated_text)

def translate_workshop_description(translator, text, deepl_code, source_lang_deepl):
	"""Translate the full workshop description using DeepL."""
	if text == "":
		return ""
	try:
		result = translator.translate_text(
			text,
			target_lang=deepl_code,
			source_lang=source_lang_deepl
		)
		translated_text = result.text
		if text.endswith("\n") and not translated_text.endswith("\n"):
			translated_text += "\n"
		return translated_text
	except Exception as e:
		print(f"  [Error] Failed to translate workshop description to {deepl_code}: {e}")
		return None

# Glossary text per target language display name, from config.toml's translation_glossary_<language> keys; set in main().
_translation_glossaries = {}

GLOSSARY_CONFIG_PREFIX = "translation_glossary_"

def load_translation_glossaries(config_path):
	"""
	Read the optional translation_glossary_<language folder> strings from config.toml.
	Returns them keyed by the language's display name, the form the prompt builders receive.
	"""
	try:
		with open(config_path, "rb") as f:
			data = tomllib.load(f)
	except Exception:
		# load_config already reported an unreadable config.
		return {}
	glossaries = {}
	for key, value in data.items():
		if not key.startswith(GLOSSARY_CONFIG_PREFIX):
			continue
		folder_name = key[len(GLOSSARY_CONFIG_PREFIX):]
		if folder_name not in LANGUAGE_DISPLAY_NAMES:
			print(f"Warning: {key} in config.toml names an unknown language folder '{folder_name}'; ignoring it.")
			continue
		if not isinstance(value, str):
			print(f"Warning: {key} in config.toml must be a string; ignoring it.")
			continue
		if value.strip():
			glossaries[LANGUAGE_DISPLAY_NAMES[folder_name]] = value.strip()
	return glossaries

def _build_gemini_system_prompt(template, target_language, additional_context=""):
	"""Fill the {target_language} placeholder in the system prompt and append additional context and the target language's glossary."""
	try:
		prompt = template.format(target_language=target_language)
	except Exception:
		prompt = template
	if additional_context:
		prompt += "\n\nAdditional context: " + additional_context
	glossary = _translation_glossaries.get(target_language)
	if glossary:
		prompt += f"\n\nGlossary: use these {target_language} terms for the mod's features and the game's concepts: " + glossary
	return prompt

class TranslationStopped(Exception):
	"""The translator can't serve any more requests this run; work finished so far is saved before stopping."""

class GeminiQuotaExhausted(TranslationStopped):
	"""Gemini reported a used-up daily quota; every later request this run would fail too."""

class OllamaUnavailable(TranslationStopped):
	"""The Ollama server can't be reached or doesn't have the configured model."""

# Spacing between Gemini requests; the interval is set from config.toml in main().
_gemini_pacing = {"interval": 0.0, "last_request": None, "announced": False}

def _wait_for_gemini_slot():
	"""Sleep until the configured interval has passed since the previous Gemini request."""
	last_request = _gemini_pacing["last_request"]
	if last_request is not None:
		remaining = last_request + _gemini_pacing["interval"] - time.monotonic()
		if remaining > 0:
			if not _gemini_pacing["announced"]:
				print(f"  Spacing Gemini requests {_gemini_pacing['interval']:g}s apart (gemini_request_interval in config.toml).")
				_gemini_pacing["announced"] = True
			time.sleep(remaining)
	_gemini_pacing["last_request"] = time.monotonic()

def _parse_gemini_quota_error(body):
	"""
	Read a Gemini 429 error body.
	Returns (suggested retry delay in seconds or None, whether a daily quota was hit).
	"""
	try:
		details = json.loads(body)["error"]["details"]
	except (ValueError, KeyError, TypeError):
		return None, False
	if not isinstance(details, list):
		return None, False

	retry_delay = None
	daily_quota = False
	for detail in details:
		if not isinstance(detail, dict):
			continue
		detail_type = str(detail.get("@type", ""))
		if detail_type.endswith("google.rpc.RetryInfo"):
			match = re.fullmatch(r"(\d+(?:\.\d+)?)s", str(detail.get("retryDelay", "")))
			if match:
				retry_delay = float(match.group(1))
		elif detail_type.endswith("google.rpc.QuotaFailure"):
			for violation in detail.get("violations") or []:
				if isinstance(violation, dict) and "PerDay" in str(violation.get("quotaId", "")):
					daily_quota = True
	return retry_delay, daily_quota

def _gemini_generate_content(payload):
	"""Call the Gemini generateContent API with retries."""
	if not GEMINI_API_KEY:
		print("Error: GEMINI_API_KEY not found in .env file.")
		print("Please create a .env file with GEMINI_API_KEY=your_key_here")
		return None

	url = f"{GEMINI_API_BASE}/{GEMINI_MODEL}:generateContent"
	query = urllib.parse.urlencode({"key": GEMINI_API_KEY})
	request_body = json.dumps(payload).encode("utf-8")

	max_attempts = 3
	base_delay = 2

	# Retry transient failures with exponential backoff.
	for attempt in range(1, max_attempts + 1):
		request = urllib.request.Request(
			f"{url}?{query}",
			data=request_body,
			headers={"Content-Type": "application/json"},
			method="POST"
		)

		_wait_for_gemini_slot()
		try:
			with urllib.request.urlopen(request, timeout=60) as response:
				raw = response.read().decode("utf-8")
			return json.loads(raw)
		except urllib.error.HTTPError as e:
			body = e.read().decode("utf-8", errors="ignore")
			delay = base_delay * (2 ** (attempt - 1))
			if e.code == 429:
				retry_delay, daily_quota = _parse_gemini_quota_error(body)
				if daily_quota:
					raise GeminiQuotaExhausted(body) from None
				if retry_delay is not None:
					# Wait as long as Gemini asks so the retry lands after the per-minute window resets.
					delay = max(delay, retry_delay)
			retryable = e.code in (429, 500, 502, 503, 504)
			if retryable and attempt < max_attempts:
				print(f"  [Warning] Gemini API request failed ({e.code}) on attempt {attempt}/{max_attempts}. Retrying in {delay:g}s...")
				time.sleep(delay)
				continue
			print(f"  [Error] Gemini API request failed ({e.code}): {body}")
			return None
		except urllib.error.URLError as e:
			if attempt < max_attempts:
				delay = base_delay * (2 ** (attempt - 1))
				print(f"  [Warning] Gemini API request failed ({e.reason}) on attempt {attempt}/{max_attempts}. Retrying in {delay}s...")
				time.sleep(delay)
				continue
			print(f"  [Error] Gemini API request failed: {e}")
			return None
		except Exception as e:
			if attempt < max_attempts:
				delay = base_delay * (2 ** (attempt - 1))
				print(f"  [Warning] Gemini API request failed ({e}) on attempt {attempt}/{max_attempts}. Retrying in {delay}s...")
				time.sleep(delay)
				continue
			print(f"  [Error] Gemini API request failed: {e}")
			return None

def _gemini_extract_text(response):
	"""Extract concatenated text from a Gemini response payload."""
	candidates = response.get("candidates") if isinstance(response, dict) else None
	if not candidates:
		return None
	content = candidates[0].get("content", {})
	parts = content.get("parts", []) if isinstance(content, dict) else []
	text_chunks = []
	for part in parts:
		text = part.get("text")
		if text:
			text_chunks.append(text)
	return "".join(text_chunks) if text_chunks else None

# Ollama server and model; set from config.toml in main(). think stays None for models that can't think.
_ollama_settings = {"host": "", "model": "", "source_language": "", "think": None}

def is_translategemma_model(model):
	"""True for Google's TranslateGemma models, which need their own prompt format."""
	return model.rsplit("/", 1)[-1].startswith("translategemma")

def _ollama_post(path, payload):
	"""
	POST a JSON request to the Ollama server and return the decoded response, or None if the request failed.
	Raises OllamaUnavailable when the server is down or the model isn't pulled, since every later request would fail too.
	"""
	request = urllib.request.Request(
		f"{_ollama_settings['host']}{path}",
		data=json.dumps(payload).encode("utf-8"),
		headers={"Content-Type": "application/json"},
		method="POST"
	)
	try:
		with urllib.request.urlopen(request, timeout=OLLAMA_REQUEST_TIMEOUT) as response:
			return json.loads(response.read().decode("utf-8"))
	except urllib.error.HTTPError as e:
		body = e.read().decode("utf-8", errors="ignore")
		if e.code == 404:
			model = _ollama_settings["model"]
			raise OllamaUnavailable(f"Ollama doesn't have the model '{model}' ({body.strip()}). Download it with: ollama pull {model}") from None
		print(f"  [Error] Ollama request failed ({e.code}): {body}")
		return None
	except urllib.error.URLError as e:
		raise OllamaUnavailable(
			f"Could not reach Ollama at {_ollama_settings['host']} ({e.reason}). "
			"Start the Ollama app or run: ollama serve"
		) from None
	except TimeoutError:
		print(f"  [Error] Ollama didn't answer within {OLLAMA_REQUEST_TIMEOUT}s.")
		return None

def prepare_ollama(host, model, source_language):
	"""Check that Ollama is running and has the model, and turn off thinking for models that support it."""
	_ollama_settings.update({"host": host.rstrip("/"), "model": model, "source_language": source_language, "think": None})
	if is_translategemma_model(model) and source_language not in TRANSLATEGEMMA_LANGUAGE_CODES:
		raise OllamaUnavailable(f"TranslateGemma has no language code for source_language '{source_language}'.")

	info = _ollama_post("/api/show", {"model": model})
	if info is None:
		raise OllamaUnavailable(f"Could not read the details of the Ollama model '{model}'.")
	# Thinking makes each value far slower and sometimes leaves the answer empty.
	if "thinking" in (info.get("capabilities") or []):
		_ollama_settings["think"] = False
	print(f"Translating with Ollama model '{model}' at {_ollama_settings['host']}.")

def _ollama_chat_payload(text, target_language, target_folder_name, system_prompt, additional_context=""):
	"""Build an /api/chat request that translates text into target_language with the configured model."""
	model = _ollama_settings["model"]
	if is_translategemma_model(model):
		# TranslateGemma is trained on one fixed user prompt and takes no system prompt.
		source_folder_name = _ollama_settings["source_language"]
		prompt = TRANSLATEGEMMA_PROMPT.format(
			source_lang=LANGUAGE_DISPLAY_NAMES[source_folder_name],
			source_code=TRANSLATEGEMMA_LANGUAGE_CODES[source_folder_name],
			target_lang=target_language,
			target_code=TRANSLATEGEMMA_LANGUAGE_CODES[target_folder_name],
			text=text
		)
		messages = [{"role": "user", "content": prompt}]
	else:
		messages = [
			{"role": "system", "content": _build_gemini_system_prompt(system_prompt, target_language, additional_context)},
			{"role": "user", "content": text}
		]
	payload = {"model": model, "messages": messages, "stream": False}
	if _ollama_settings["think"] is not None:
		payload["think"] = _ollama_settings["think"]
	return payload

def _ollama_chat(payload):
	"""Send an /api/chat request and return the model's text, or None if the request failed or the answer was empty."""
	response = _ollama_post("/api/chat", payload)
	if response is None:
		return None
	text = (response.get("message") or {}).get("content")
	if not text:
		print("  [Error] Ollama returned no text.")
		return None
	return text

def translate_workshop_text_ollama(text, target_language, target_folder_name, system_prompt, additional_context="", attempt=1):
	"""Translate a workshop title, description or change notes entry using a local Ollama model."""
	if text == "":
		return ""
	payload = _ollama_chat_payload(text, target_language, target_folder_name, system_prompt, additional_context)
	# Greedy decoding first; a retry samples so it doesn't repeat the rejected answer.
	payload["options"] = {"temperature": 0 if attempt == 1 else OLLAMA_RETRY_TEMPERATURE, "num_ctx": OLLAMA_WORKSHOP_CONTEXT}
	return _ollama_chat(payload)

def translate_workshop_title_ollama(text, target_language, target_folder_name, system_prompt, additional_context="", attempt=1):
	"""Translate the workshop title using a local Ollama model."""
	translated_text = translate_workshop_text_ollama(text, target_language, target_folder_name, system_prompt, additional_context, attempt)
	return None if translated_text is None else cleanup_text(translated_text)

def translate_workshop_description_ollama(text, target_language, target_folder_name, system_prompt, additional_context="", attempt=1):
	"""Translate the full workshop description or a change notes entry using a local Ollama model."""
	translated_text = translate_workshop_text_ollama(text, target_language, target_folder_name, system_prompt, additional_context, attempt)
	if not translated_text:
		return translated_text
	translated_text = translated_text.strip()
	if text.endswith("\n"):
		translated_text += "\n"
	return translated_text

def translate_workshop_description_gemini(text, target_language, system_prompt, additional_context=""):
	"""Translate the full workshop description using Gemini."""
	if text == "":
		return ""
	prompt = _build_gemini_system_prompt(system_prompt, target_language, additional_context)
	payload = {
		"systemInstruction": {"parts": [{"text": prompt}]},
		"contents": [
			{"role": "user", "parts": [{"text": text}]}
		]
	}

	response = _gemini_generate_content(payload)
	if response is None:
		return None

	translated_text = _gemini_extract_text(response)
	if translated_text is None:
		print("  [Error] Gemini API returned no text.")
		return None

	if text.endswith("\n") and not translated_text.endswith("\n"):
		translated_text += "\n"
	return translated_text

# Steam BBCode tags, with any argument, e.g. [h1], [/h1], [*] or [url=...].
BBCODE_TAG_RE = re.compile(
	r"\[(/?)(h[1-3]|b|i|u|strike|spoiler|noparse|hr|code|url|img|previewyoutube|quote|list|olist|\*|table|tr|th|td)(=[^\]]*)?\]",
	re.IGNORECASE
)
URL_RE = re.compile(r"https?://[A-Za-z0-9\-._~:/?#@!$&'()*+,;=%]+")
# Gemini and Ollama get this many tries at a workshop text whose answers change its BBCode tags or URLs.
# DeepL gets one, since it gives the same answer every time.
WORKSHOP_LLM_MAX_ATTEMPTS = 3

def workshop_markup(text):
	"""Count the BBCode tags (with their arguments) and the URLs outside tags in a workshop text."""
	markup = Counter(f"[{m.group(1)}{m.group(2).lower()}{m.group(3) or ''}]" for m in BBCODE_TAG_RE.finditer(text))
	# Trailing punctuation belongs to the sentence, which a translation may punctuate differently.
	markup.update(url.rstrip(".,;:!?)'") for url in URL_RE.findall(BBCODE_TAG_RE.sub(" ", text)))
	return markup

def find_workshop_markup_defect(source_text, translated_text):
	"""Describe how a translation's BBCode tags and URLs differ from the source's, or return None when they match."""
	source, translated = workshop_markup(source_text), workshop_markup(translated_text)
	if source == translated:
		return None
	parts = []
	for label, difference in (("missing", source - translated), ("unexpected", translated - source)):
		items = sorted(difference.elements())
		if items:
			shown = ", ".join(items[:6]) + (f" and {len(items) - 6} more" if len(items) > 6 else "")
			parts.append(f"{label} {shown}")
	return "; ".join(parts)

def translate_workshop_text_checked(
	kind,
	text,
	workshop_translator,
	translator,
	folder_name,
	deepl_code,
	source_lang_deepl,
	system_prompt,
	additional_context
):
	"""
	Translate a workshop title, description or change notes entry (kind) with workshop_translator and check that
	the answer keeps the source's BBCode tags and URLs. Gemini and Ollama answers that change them are retried.
	Returns the translation, or None when a request failed or every answer changed the markup; the caller then
	keeps the previous translation, and the next run tries again.
	"""
	target_language = LANGUAGE_DISPLAY_NAMES.get(folder_name, folder_name)
	is_title = kind == "title"
	max_attempts = WORKSHOP_LLM_MAX_ATTEMPTS if workshop_translator in ("gemini-3-flash", "ollama") else 1
	for attempt in range(1, max_attempts + 1):
		if workshop_translator == "gemini-3-flash":
			translate = translate_workshop_title_gemini if is_title else translate_workshop_description_gemini
			translated_text = translate(text, target_language, system_prompt, additional_context)
		elif workshop_translator == "ollama":
			translate = translate_workshop_title_ollama if is_title else translate_workshop_description_ollama
			translated_text = translate(text, target_language, folder_name, system_prompt, additional_context, attempt)
		else:
			translate = translate_workshop_title if is_title else translate_workshop_description
			translated_text = translate(translator, text, deepl_code, source_lang_deepl)
		if translated_text is None:
			return None
		defect = find_workshop_markup_defect(text, translated_text)
		if defect is None:
			return translated_text
		print(f"  [WARNING] {folder_name} rejected the {kind} translation on attempt {attempt}/{max_attempts}: {defect}.")
	if max_attempts > 1:
		retry_hint = "Run translate.py again to retry."
	else:
		setting = "workshop_title_translator" if is_title else "workshop_description_translator"
		retry_hint = f"DeepL gives the same answer every time; set {setting} to another translator to retry."
	print(f"  [Error] The {folder_name} {kind} translation changed the BBCode tags or URLs, so the previous one stays. {retry_hint}")
	return None

def translate_workshop_assets(
	translator,
	source_language,
	source_lang_deepl,
	hash_data,
	cache_bucket,
	workshop_description_translator,
	gemini_description_system_prompt,
	workshop_title_translator,
	gemini_title_system_prompt,
	gemini_additional_context,
	workshop_item_id,
	metadata_path,
	workshop_description_path,
	workshop_translations_dir,
	workshop_template_path,
	main_workshop_template_path,
	change_notes_path,
	log_prefix,
	translate_pages=True,
	title_override=None
):
	"""Translate workshop titles/descriptions and/or change notes."""
	title = None
	description = None
	translation_template = None

	if translate_pages:
		has_description_file = os.path.exists(workshop_description_path)
		if not has_description_file:
			print(f"{log_prefix}Workshop description not found: {workshop_description_path}; skipping workshop page translations.")
			return False

		title = title_override if title_override else load_workshop_title(metadata_path)
		raw_description = load_workshop_description(workshop_description_path)
		translatable_description, _ = split_workshop_description(raw_description)
		description = apply_workshop_item_id(translatable_description, workshop_item_id)
		if description is None:
			print(f"{log_prefix}Workshop description could not be read; skipping workshop page translations.")
			return False

		translation_template = resolve_workshop_translation_template(
			workshop_template_path,
			main_workshop_template_path
		)

	# Load change notes (optional — missing, empty, or disabled is silently skipped).
	# Only the latest (topmost) versioned entry is translated.
	change_notes = None
	raw_change_notes = load_workshop_description(change_notes_path) if change_notes_path else None
	if raw_change_notes is not None and raw_change_notes.strip():
		entry = parse_change_notes_entry(raw_change_notes, version=None)
		if entry is not None and entry.strip():
			change_notes = apply_workshop_item_id(entry, workshop_item_id)

	if description is None and change_notes is None:
		return False

	os.makedirs(workshop_translations_dir, exist_ok=True)

	workshop_cache = cache_bucket.setdefault("workshop", {})
	# Cache raw translated title/description per language so template changes don't force retranslation.
	translation_cache = workshop_cache.setdefault("translations", {})
	description_changed = False
	translator_changed = workshop_cache.get("description_translator") != workshop_description_translator
	description_hash = None
	description_signature = None
	if description is not None:
		description_hash = hash_text(description)
		description_signature = translation_signature(description, workshop_description_translator)
		# Re-translate when source text or provider changes.
		description_changed = workshop_cache.get("description_hash") != description_hash or translator_changed

	change_notes_changed = False
	change_notes_hash = None
	change_notes_signature = None
	change_notes_translator_changed = workshop_cache.get("change_notes_translator") != workshop_description_translator
	if change_notes is not None:
		change_notes_hash = hash_text(change_notes)
		change_notes_signature = translation_signature(change_notes, workshop_description_translator)
		change_notes_changed = workshop_cache.get("change_notes_hash") != change_notes_hash or change_notes_translator_changed

	title_changed = False
	title_hash = None
	title_signature = None
	title_translator_changed = workshop_cache.get("title_translator") != workshop_title_translator
	if title is not None:
		title_hash = hash_text(title)
		title_signature = translation_signature(title, workshop_title_translator)
		title_changed = workshop_cache.get("title_hash") != title_hash or title_translator_changed

	description_success = True
	title_success = True
	change_notes_success = True
	cache_changed = False

	for folder_name, deepl_code in TARGET_LANGUAGES.items():
		if folder_name == source_language:
			continue

		translation_path = os.path.join(
			workshop_translations_dir,
			WORKSHOP_TRANSLATION_FILENAME.format(lang=folder_name)
		)
		cache_entry = translation_cache.setdefault(folder_name, {})
		cached_title = cache_entry.get("title")
		cached_description = cache_entry.get("description")
		title_done = cached_title is not None and cache_entry.get("title_signature") == title_signature
		description_done = cached_description is not None and cache_entry.get("description_signature") == description_signature
		page_ready = True

		if title:
			if (cached_title is None or title_changed) and not title_done:
				print(f"{log_prefix}Translating workshop title -> {folder_name} ({workshop_title_translator})...")
				translated_title = translate_workshop_text_checked(
					"title",
					title,
					workshop_title_translator,
					translator,
					folder_name,
					deepl_code,
					source_lang_deepl,
					gemini_title_system_prompt,
					gemini_additional_context
				)
				if translated_title is not None:
					cached_title = translated_title
					cache_entry["title"] = translated_title
					cache_entry["title_signature"] = title_signature
					# Persist after each language so an interrupted run resumes at the next one.
					save_hashes(HASHES_PATH, hash_data)
					cache_changed = True
				else:
					title_success = False
			else:
				print(f"{log_prefix}Workshop title cached -> {folder_name}; skipping.")

		if description is not None:
			needs_description = (description_changed or cached_description is None) and not description_done
			if needs_description:
				print(f"{log_prefix}Translating workshop description -> {folder_name} ({workshop_description_translator})...")
				translated_description = translate_workshop_text_checked(
					"description",
					description,
					workshop_description_translator,
					translator,
					folder_name,
					deepl_code,
					source_lang_deepl,
					gemini_description_system_prompt,
					gemini_additional_context
				)
				if translated_description is None:
					# Leave this language's page as it is, but still do its change notes.
					description_success = False
					page_ready = False
				else:
					cached_description = translated_description
					cache_entry["description"] = translated_description
					cache_entry["description_signature"] = description_signature
					save_hashes(HASHES_PATH, hash_data)
					cache_changed = True
			else:
				print(f"{log_prefix}Workshop description unchanged -> {folder_name}; skipping.")

		if change_notes is not None:
			cached_change_notes = cache_entry.get("change_notes")
			change_notes_done = (
				cached_change_notes is not None
				and cache_entry.get("change_notes_signature") == change_notes_signature
			)
			needs_change_notes = (change_notes_changed or cached_change_notes is None) and not change_notes_done
			if needs_change_notes:
				print(f"{log_prefix}Translating change notes -> {folder_name} ({workshop_description_translator})...")
				translated_change_notes = translate_workshop_text_checked(
					"change notes",
					change_notes,
					workshop_description_translator,
					translator,
					folder_name,
					deepl_code,
					source_lang_deepl,
					gemini_description_system_prompt,
					gemini_additional_context
				)
				if translated_change_notes is not None:
					cached_change_notes = translated_change_notes
					cache_entry["change_notes"] = translated_change_notes
					cache_entry["change_notes_signature"] = change_notes_signature
					save_hashes(HASHES_PATH, hash_data)
					cache_changed = True
				else:
					change_notes_success = False
			else:
				print(f"{log_prefix}Change notes unchanged -> {folder_name}; skipping.")

			if cached_change_notes is not None:
				change_notes_translation_path = os.path.join(
					workshop_translations_dir,
					CHANGE_NOTES_TRANSLATION_FILENAME.format(lang=folder_name)
				)
				with open(change_notes_translation_path, "w", encoding="utf-8", newline="\n") as f:
					f.write(cached_change_notes)

		if translate_pages and page_ready and (cached_title is not None or cached_description is not None):
			translated_language = LANGUAGE_DISPLAY_NAMES.get(folder_name, folder_name)
			original_language = LANGUAGE_DISPLAY_NAMES.get(source_language, source_language)
			output = render_workshop_translation_text(
				translation_template,
				cached_title,
				cached_description,
				title,
				description,
				translated_language,
				original_language
			)
			if read_output_text(translation_path) != output:
				with open(translation_path, "w", encoding="utf-8", newline="\n") as f:
					f.write(output)

	if description is not None and description_changed and description_success:
		workshop_cache["description_hash"] = description_hash
		workshop_cache["description_translator"] = workshop_description_translator
		cache_changed = True

	if change_notes is not None and change_notes_changed and change_notes_success:
		workshop_cache["change_notes_hash"] = change_notes_hash
		workshop_cache["change_notes_translator"] = workshop_description_translator
		cache_changed = True

	if title is not None and title_changed and title_success:
		workshop_cache["title_hash"] = title_hash
		workshop_cache["title_translator"] = workshop_title_translator
		cache_changed = True

	return cache_changed

def main():
	"""Script entry point."""
	args = parse_args()

	translator = get_translator()
	if not translator:
		return

	(
		source_language,
		translate_workshop_by_default,
		translate_submods_by_default,
		translate_change_notes_by_default,
		localization_translator,
		gemini_localization_system_prompt,
		workshop_description_translator,
		gemini_description_system_prompt,
		workshop_title_translator,
		gemini_title_system_prompt,
		gemini_additional_context,
		workshop_item_id,
		workshop_name,
		gemini_request_interval,
		ollama_host,
		ollama_model
	) = load_config(CONFIG_PATH)
	if not source_language:
		return
	_gemini_pacing["interval"] = gemini_request_interval
	_translation_glossaries.update(load_translation_glossaries(CONFIG_PATH))

	source_lang_id = LANGUAGE_CONFIG[source_language]["loc_id"]
	source_lang_deepl = LANGUAGE_CONFIG[source_language]["deepl"]

	# Load existing hash cache to identify changed keys.
	hash_data = load_hashes(HASHES_PATH)
	hashes_modified = False

	translate_mod, translate_wp, include_submods, translate_cn = resolve_translate_targets(
		args, translate_workshop_by_default, translate_submods_by_default, translate_change_notes_by_default
	)

	if not translate_mod and not translate_wp and not include_submods and not translate_cn:
		print(
			"No translation targets selected. "
			"Enable defaults in config.toml or pass -m/-wp/-s/-cn."
		)
		return

	if translate_wp and (workshop_item_id is None or workshop_item_id <= 0):
		print("Error: workshop_upload_item_id must be a positive integer in config.toml for workshop page translation.")
		return

	uses_ollama = (
		(translate_mod and localization_translator == "ollama")
		or (translate_wp and "ollama" in (workshop_title_translator, workshop_description_translator))
		or (translate_cn and workshop_description_translator == "ollama")
	)
	if uses_ollama:
		prepare_ollama(ollama_host, ollama_model, source_language)

	targets = build_translation_targets(include_submods, workshop_name)
	if include_submods:
		active_submods = {target["cache_key"] for target in targets if target["cache_key"] != "main"}
		submods_cache = hash_data.get("submods")
		if isinstance(submods_cache, dict):
			for cache_key in list(submods_cache.keys()):
				if cache_key not in active_submods:
					del submods_cache[cache_key]
					hashes_modified = True

	for target in targets:
		cache_key = target["cache_key"]
		log_prefix = target["log_prefix"]
		loc_base_path = target["loc_base_path"]
		source_dir = os.path.join(loc_base_path, source_language)
		cache_bucket = get_cache_bucket(hash_data, cache_key)
		file_hashes = cache_bucket["files"]
		file_languages = get_file_language_hashes(cache_bucket)
		file_language_keys = get_file_language_keys(cache_bucket)
		# Caches written on Windows use '\\' separators; migrate them so lookups match on every OS.
		for path_map in (file_hashes, file_languages, file_language_keys):
			if normalize_cache_path_keys(path_map):
				hashes_modified = True
		processed_files = set()

		if translate_mod:
			if os.path.exists(source_dir):
				for root, _, files in os.walk(source_dir):
					for file in files:
						if not file.endswith(".yml"):
							continue

						source_filepath = os.path.join(root, file)
						with open(source_filepath, 'r', encoding='utf-8-sig') as f:
							source_lines = f.readlines()

						# Build per-key hashes from the source file.
						source_entries = parse_source_entries(source_lines)
						source_hashes = {}
						for entry in source_entries:
							source_hashes[entry["key"]] = hash_text(entry["value"])

						source_rel_path = cache_path_key(os.path.relpath(source_filepath, loc_base_path))
						processed_files.add(source_rel_path)
						source_file_hash = hash_text("".join(source_lines))

						# Determine which keys changed since last run.
						prev_hashes = file_hashes.get(source_rel_path, {})
						changed_keys = set()
						for key, current_hash in source_hashes.items():
							if prev_hashes.get(key) != current_hash:
								changed_keys.add(key)

						language_hashes = file_languages.setdefault(source_rel_path, {})
						language_keys = file_language_keys.setdefault(source_rel_path, {})
						failed_keys = set()
						for folder_name, deepl_code in TARGET_LANGUAGES.items():
							if folder_name == source_language:
								continue

							language_done = language_hashes.get(folder_name) == source_file_hash
							# Keys an earlier, stopped run already translated from the current source value.
							resumed_keys = {
								key for key, value_hash in language_keys.get(folder_name, {}).items()
								if source_hashes.get(key) == value_hash
							}
							language_failed_keys = set()
							language_done_keys = set()
							try:
								process_file(
									translator,
									source_lines,
									source_entries,
									source_filepath,
									loc_base_path,
									folder_name,
									deepl_code,
									source_lang_id,
									source_lang_deepl,
									set() if language_done else changed_keys - resumed_keys,
									localization_translator,
									gemini_localization_system_prompt,
									gemini_additional_context,
									log_prefix,
									language_failed_keys,
									language_done_keys
								)
							except (TranslationStopped, KeyboardInterrupt):
								record_language_keys(language_keys, folder_name, resumed_keys | language_done_keys, source_hashes)
								save_hashes(HASHES_PATH, hash_data)
								raise

							if language_failed_keys:
								failed_keys.update(language_failed_keys)
								# A later stop in this file would otherwise redo this language's successful keys.
								record_language_keys(language_keys, folder_name, resumed_keys | language_done_keys, source_hashes)
								save_hashes(HASHES_PATH, hash_data)
							elif not language_done:
								language_hashes[folder_name] = source_file_hash
								language_keys.pop(folder_name, None)
								# Persist after each language so an interrupted run resumes at the next one.
								save_hashes(HASHES_PATH, hash_data)

						# Every language ran, so the per-key hashes saved below take over from the partial progress.
						if file_language_keys.pop(source_rel_path, None):
							hashes_modified = True

						# Uncached keys are retried on the next run.
						if failed_keys:
							print(f"{log_prefix}  {len(failed_keys)} key(s) in {file} failed to translate; they will be retried on the next run.")
							for failed_key in failed_keys:
								source_hashes.pop(failed_key, None)

						# Persist updated hashes for this file.
						if prev_hashes != source_hashes:
							file_hashes[source_rel_path] = source_hashes
							hashes_modified = True

				# Drop cache entries for source files that no longer exist.
				for rel_path in list(file_hashes.keys()):
					if rel_path not in processed_files:
						del file_hashes[rel_path]
						hashes_modified = True

				for rel_path in list(file_languages.keys()):
					if rel_path not in processed_files:
						del file_languages[rel_path]
						hashes_modified = True

				for rel_path in list(file_language_keys.keys()):
					if rel_path not in processed_files:
						del file_language_keys[rel_path]
						hashes_modified = True

				remove_orphan_translations(
					loc_base_path,
					{os.path.basename(p) for p in processed_files},
					source_lang_id,
					source_language,
					log_prefix
				)
			else:
				print(f"{log_prefix}Localization source directory not found: {source_dir}; skipping localization translation.")
				if file_hashes:
					file_hashes.clear()
					hashes_modified = True
				if file_languages:
					file_languages.clear()
					hashes_modified = True
				if file_language_keys:
					file_language_keys.clear()
					hashes_modified = True

		if translate_wp or translate_cn:
			hashes_modified = translate_workshop_assets(
				translator,
				source_language,
				source_lang_deepl,
				hash_data,
				cache_bucket,
				workshop_description_translator,
				gemini_description_system_prompt,
				workshop_title_translator,
				gemini_title_system_prompt,
				gemini_additional_context,
				workshop_item_id,
				target["metadata_path"],
				target["workshop_description_path"],
				target["workshop_translations_dir"],
				target["workshop_template_path"],
				WORKSHOP_TRANSLATION_TEMPLATE_PATH,
				target["change_notes_path"] if translate_cn else None,
				log_prefix,
				translate_pages=translate_wp,
				title_override=target["title_override"]
			) or hashes_modified

	# Write cache only if something changed.
	if hashes_modified:
		save_hashes(HASHES_PATH, hash_data)

	print("Translation complete!")

if __name__ == "__main__":
	try:
		main()
	except GeminiQuotaExhausted as e:
		print(f"  [Error] Gemini daily quota used up: {e}")
		print("Stopping. Everything translated so far is saved; run translate.py again after the quota resets to continue where it stopped.")
		sys.exit(1)
	except OllamaUnavailable as e:
		print(f"  [Error] {e}")
		print("Stopping. Everything translated so far is saved; run translate.py again once Ollama is ready to continue where it stopped.")
		sys.exit(1)
	except KeyboardInterrupt:
		print("\nInterrupted. Everything translated so far is saved; run translate.py again to continue where it stopped.")
		sys.exit(130)
