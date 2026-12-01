# Prompt Engineering & Output Extraction (`prompt`)

Pure Xu prompt templating, versioned registry, few-shot similarity selection, and structured output extraction.

## Features
- **Templates**: `render_template` with required-variable validation, conditional blocks (`{{#if var}}...{{/if}}` with nesting), default fallbacks (`{{var|default}}`), and `extract_variables`.
- **Versioned Registry**: `PromptRegistry` (`register`, `get`, `render_messages`, `render_prompt`, `list_names`, `list_versions`, `remove`, `to_json`, `registry_from_json`).
- **Few-Shot Selection**: `#tensor.topk_cosine_f32`-accelerated `select_few_shot` and `format_few_shot_messages`.
- **Output Parsers**: `extract_json_block`, `extract_all_json_blocks`, and `extract_code_block(&raw, lang)`.
