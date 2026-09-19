# Prompt-Driven Screen Click Bot

This app supports both strict command prompts and optional **LLM-powered natural language** interpretation, including a **free local model setup** (Ollama).

## How prompts work now
You have two modes:

1. **Rule-based mode (default, no LLM)**
   - Fast and deterministic.
   - Accepts only command-shaped prompts like:
     - `click image "C:/path/button.png"`
     - `double click text "Start"`
     - `move to text "Inventory"`

2. **LLM mode (optional)**
   - Enable in GUI with **Use LLM interpreter** or in CLI with `--use-llm`.
   - You can write freer prompts like: “click the green start button on screen”.
   - The LLM converts that into a structured action (`kind`, `target_type`, `target`, `confidence`) which the app executes.
   - Default config now points to a **local Ollama endpoint** so you can run without paid API keys.


## Free local model setup (recommended)
Install and run Ollama locally, then pull a model:

```bash
ollama pull llama3.2
```

The app defaults already match Ollama OpenAI-compatible endpoint:
- endpoint: `http://localhost:11434/v1/chat/completions`
- model: `llama3.2`

So for CLI you can run:
```bash
python app.py --prompt 'click the green play button' --use-llm
```

No API key is required for localhost endpoints.

## Features
- Dark-themed desktop GUI with animated controls.
- Prompt-based automation commands.
- Optional LLM prompt interpreter for natural language.
- Image matching using OpenCV template matching.
- Text matching using OCR (`pytesseract` + system Tesseract install).
- Actions: `click`, `double click`, `move to`.
- Continuous scanner benchmark with configurable FPS and a minimum enforced setting of 15.
- Monitor/screen selection in both GUI and CLI.

## Windows 11 setup
1. Install Python 3.10+.
2. Create and activate a venv:
   ```bash
   python -m venv .venv
   .venv\Scripts\activate
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. (Optional, text prompts) install **Tesseract OCR** and ensure it's on PATH.
5. (Optional, remote hosted LLMs) set API key:
   ```bash
   set OPENAI_API_KEY=your_key_here
   ```

## Run
### GUI mode
```bash
python app.py
```

In GUI you can configure:
- scan FPS (min 15)
- monitor index
- LLM endpoint/model/API key
- LLM interpreter on/off

### CLI mode
```bash
python app.py --prompt 'click image "C:/path/to/button.png"' --monitor 2 --wait 1
python app.py --prompt 'double click text "Submit"' --dry-run --monitor 1
python app.py --prompt 'click text "Submit"' --scan-fps 20 --scan-seconds 5 --monitor 1
python app.py --prompt 'click the green play button' --use-llm
python app.py --prompt 'click the green play button' --use-llm --llm-endpoint https://api.openai.com/v1/chat/completions --llm-model gpt-4o-mini --llm-api-key YOUR_KEY
```

## Prompt format (rule-based mode)
- `click image <path> [confidence <0-1>]`
- `double click image <path> [confidence <0-1>]`
- `move to image <path> [confidence <0-1>]`
- `click text "<text>"`
- `double click text "<text>"`
- `move to text "<text>"`

## Safety notes
- Always test with dry-run before enabling real clicks.
- Keep confidence high enough to reduce false matches.
- The app controls your active mouse cursor.
