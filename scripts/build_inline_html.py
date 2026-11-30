import base64
import re
from pathlib import Path

html_path = Path("index.html")
out_path = Path("index_inline.html")

html = html_path.read_text(encoding="utf-8")

def replace_src(match):
    src = match.group(1)
    file_path = Path(src)
    if file_path.is_file():
        ext = "png" if file_path.suffix.lower() == ".png" else "jpeg"
        b64 = base64.b64encode(file_path.read_bytes()).decode("utf-8")
        return f'src="data:image/{ext};base64,{b64}"'
    return match.group(0)

# Replace src="assets/..." and src='assets/...'
inlined = re.sub(r'src=["\'](assets/[^"\']+)["\']', replace_src, html)

# When embedded in Streamlit, hide internal fixed header to prevent double navbar
embedded_overrides = """
<style>
  header.fixed { display: none !important; }
  main { padding-top: 0 !important; }
</style>
</head>
"""
inlined = inlined.replace("</head>", embedded_overrides)

out_path.write_text(inlined, encoding="utf-8")
print(f"Generated {out_path} ({len(inlined)/1024:.1f} KB)")
