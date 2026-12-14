from __future__ import annotations

import shutil
from pathlib import Path

ROOT = Path.cwd()
CSS_PATH = ROOT / "assets" / "theme.css"
MARKER = "/* Agentic Pro textarea contrast fix */"

FIX = r'''

/* Agentic Pro textarea contrast fix */
/* Main workspace: light controls always use dark, readable text. */
.stApp textarea,
.stApp input[type="text"],
.stApp input[type="number"],
.stApp input[type="password"],
.stApp [data-baseweb="textarea"] textarea,
.stApp [data-baseweb="input"] input,
.stApp [data-testid="stTextArea"] textarea,
.stApp [data-testid="stTextInput"] input {
  color: #17213a !important;
  -webkit-text-fill-color: #17213a !important;
  caret-color: #4f46e5 !important;
  background-color: #ffffff !important;
  opacity: 1 !important;
}

/* Placeholders need their own contrast rule; they do not inherit reliably. */
.stApp textarea::placeholder,
.stApp input::placeholder,
.stApp [data-baseweb="textarea"] textarea::placeholder,
.stApp [data-baseweb="input"] input::placeholder {
  color: #74819a !important;
  -webkit-text-fill-color: #74819a !important;
  opacity: 1 !important;
}

/* Dark sidebar controls intentionally remain dark with light text. */
[data-testid="stSidebar"] textarea,
[data-testid="stSidebar"] input[type="text"],
[data-testid="stSidebar"] input[type="number"],
[data-testid="stSidebar"] input[type="password"],
[data-testid="stSidebar"] [data-baseweb="textarea"] textarea,
[data-testid="stSidebar"] [data-baseweb="input"] input,
[data-testid="stSidebar"] [data-testid="stTextArea"] textarea,
[data-testid="stSidebar"] [data-testid="stTextInput"] input {
  color: #f5f7ff !important;
  -webkit-text-fill-color: #f5f7ff !important;
  caret-color: #a8afff !important;
  background-color: #202d4b !important;
  border-color: rgba(210,220,245,.28) !important;
  opacity: 1 !important;
}

[data-testid="stSidebar"] textarea::placeholder,
[data-testid="stSidebar"] input::placeholder,
[data-testid="stSidebar"] [data-baseweb="textarea"] textarea::placeholder,
[data-testid="stSidebar"] [data-baseweb="input"] input::placeholder {
  color: #bdc8df !important;
  -webkit-text-fill-color: #bdc8df !important;
  opacity: 1 !important;
}

/* Disabled fields remain legible in both surfaces. */
.stApp textarea:disabled,
.stApp input:disabled {
  opacity: 1 !important;
  color: #64748b !important;
  -webkit-text-fill-color: #64748b !important;
  background-color: #eef2f7 !important;
}
[data-testid="stSidebar"] textarea:disabled,
[data-testid="stSidebar"] input:disabled {
  opacity: 1 !important;
  color: #cbd5e1 !important;
  -webkit-text-fill-color: #cbd5e1 !important;
  background-color: #293957 !important;
}
'''


def main() -> None:
    if not CSS_PATH.exists():
        raise SystemExit(
            "assets/theme.css was not found. Run this script from the Learner_agent "
            "project root after applying the Agentic Pro UI V2 patch."
        )

    current = CSS_PATH.read_text(encoding="utf-8")
    if MARKER in current:
        print("Textarea contrast fix is already present; no changes made.")
        return

    backup = CSS_PATH.with_name("theme.css.before_textarea_fix.bak")
    if not backup.exists():
        shutil.copy2(CSS_PATH, backup)

    CSS_PATH.write_text(current.rstrip() + FIX + "\n", encoding="utf-8")
    print("Textarea contrast fix applied.")
    print(f"Updated: {CSS_PATH}")
    print(f"Backup:  {backup}")
    print("Restart Streamlit to preview: Ctrl+C, then streamlit run app.py")


if __name__ == "__main__":
    main()
